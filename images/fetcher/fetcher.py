#!/usr/bin/env python3
"""Node-level artifact fetcher: downloads the artifacts of the queue into /models, deletes them after release.

Protocol (all under MODELS_DIR/.fetch/):
  queue/<seq:06d>-<id>--<holder>.json   one file per (artifact, holder), processed in name order
  <id>.ready / <id>.failed              JSON markers the fetcher writes when the artifact is there / failed
  <id>--<holder>.release                written by a holder when it no longer needs the artifact
  attempt                               FETCH_ATTEMPT of the run attempt the queue belongs to
The artifact is deleted when every queued holder of its id has released it; the queue and release
files stay as a tombstone, so a restarted container does not download it again.
"""

import json
import logging
import os
import re
import shutil
import subprocess
import time
import urllib.parse
import urllib.request
from fnmatch import fnmatch
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
log = logging.getLogger("fetcher")

GIB = 1024**3
HEADROOM = 20 * GIB  # free space that stays untouched next to a download (the kubelet evicts Pods on a full disk)
DISK_RECHECK_SEC = 10
NETWORK_TIMEOUT_SEC = 60
HF_DOWNLOAD_TIMEOUT_SEC = 2 * 3600  # a stalled `hf download` is killed and retried (matches the sc-run artifact timeout)
RETRY_BACKOFF_SEC = (5, 30)  # waits between the 3 download attempts
# the files vLLM deploys, like vllm-common's download_weights (weights, config, tokenizer)
DEFAULT_HF_INCLUDE = ["*.safetensors", "*.json", "*.model", "*.txt", "tokenizer*"]
IDLE_SEC = 2
# https://huggingface.co/<org>/<repo>/resolve/<revision>/<path/to/file>; refs/... revisions contain slashes, so they use urllib
HF_RESOLVE_URL = re.compile(
    r"^https://huggingface\.co/(?P<repo>[^/]+/[^/]+)/resolve/(?!refs/)(?P<revision>[^/]+)/(?P<file>.+)$"
)
QUEUE_FILE = re.compile(r"^(?P<seq>\d{6})-(?P<id>[a-z0-9_]+)--(?P<holder>[a-z0-9_-]+)\.json$")


def write_json(path: Path, doc: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(doc))
    tmp.rename(path)


def seed_queue(queue_dir: Path, entries: list[dict]) -> None:
    """Write the controller's ordered FETCH_QUEUE entries as queue files, unless they exist."""
    for entry in entries:
        name = f"{entry['seq']:06d}-{entry['artifact']['id']}--{entry['holder']}.json"
        if not (queue_dir / name).exists():
            write_json(queue_dir / name, entry)


def read_queue(queue_dir: Path) -> list[tuple[str, str, dict]]:
    """(id, holder, artifact) of every queue file, in name order."""
    queue = []
    for path in sorted(queue_dir.glob("*.json")):
        match = QUEUE_FILE.match(path.name)
        if not match:
            continue
        try:
            artifact = json.loads(path.read_text())["artifact"]
        except (OSError, ValueError, KeyError):
            continue  # being written, or garbage: the next loop reads it again
        queue.append((match["id"], match["holder"], artifact))
    return queue


def artifact_files(artifact: dict, models_dir: Path) -> list[Path]:
    """The files and folders of an artifact in models_dir."""
    if "url" in artifact:
        target = models_dir / os.path.basename(artifact["url"])
        return [target, target.with_name(target.name + ".part"), hf_tmp_dir(target)]
    folder = "models--" + artifact["hf"].replace("/", "--")
    return [models_dir / folder, models_dir / ".locks" / folder]


def hf_tmp_dir(target: Path) -> Path:
    """Scratch folder of an `hf download` of the url artifact `target` (file, .cache metadata, xet cache)."""
    return target.with_name(target.name + ".hf")


def remove(path: Path) -> None:
    if path.is_dir():
        shutil.rmtree(path, ignore_errors=True)
    else:
        path.unlink(missing_ok=True)


def invalid(artifact: dict) -> str | None:
    """Why the artifact cannot be fetched, or None."""
    if "url" in artifact:
        if "?" in artifact["url"] or "#" in artifact["url"]:
            return "url must not contain a query string or fragment"
    elif "hf" not in artifact:
        return "artifact has neither url nor hf"
    return None


def artifact_size(artifact: dict) -> int | None:
    """Size in bytes from an HTTP HEAD or the Hugging Face API; None when unknown."""
    try:
        if "url" in artifact:
            request = urllib.request.Request(artifact["url"], method="HEAD")
            if token := os.environ.get("HF_TOKEN"):
                if HF_RESOLVE_URL.match(artifact["url"]):  # gated repos need the token that `hf download` uses
                    request.add_header("Authorization", f"Bearer {token}")
            with urllib.request.urlopen(request, timeout=NETWORK_TIMEOUT_SEC) as resp:
                return int(resp.headers["Content-Length"])
        from huggingface_hub import HfApi

        info = HfApi().model_info(artifact["hf"], revision=artifact.get("revision"), files_metadata=True)
        patterns = artifact.get("include", DEFAULT_HF_INCLUDE)
        return sum(f.size or 0 for f in info.siblings if any(fnmatch(f.rfilename, p) for p in patterns))
    except Exception as exc:
        log.warning("size of %s unknown: %s", artifact["id"], exc)
        return None


def download(artifact: dict, models_dir: Path) -> None:
    """Download the artifact into models_dir; raises on failure."""
    if "url" in artifact:
        target, part, tmp = artifact_files(artifact, models_dir)
        if match := HF_RESOLVE_URL.match(artifact["url"]):
            download_hf_file(match, target, tmp)
            return
        with urllib.request.urlopen(artifact["url"], timeout=NETWORK_TIMEOUT_SEC) as resp, open(part, "wb") as out:
            shutil.copyfileobj(resp, out, 1024 * 1024)
        part.rename(target)
        return
    cmd = ["hf", "download", artifact["hf"], "--cache-dir", str(models_dir)]
    for pattern in artifact.get("include", DEFAULT_HF_INCLUDE):
        cmd += ["--include", pattern]
    if artifact.get("revision"):
        cmd += ["--revision", artifact["revision"]]
    subprocess.run(cmd, check=True, capture_output=True, text=True)


def download_hf_file(match: re.Match, target: Path, tmp: Path) -> None:
    """Download one file of a Hugging Face repo with `hf download` (xet is much faster than plain HTTP) to target."""
    file, revision = urllib.parse.unquote(match["file"]), urllib.parse.unquote(match["revision"])
    cmd = ["hf", "download", match["repo"], file, "--revision", revision, "--local-dir", str(tmp)]
    # the xet chunk cache goes into tmp too, so it is removed with it and never counts against the disk
    env = {**os.environ, "HF_XET_CACHE": str(tmp / ".xet")}
    subprocess.run(cmd, check=True, capture_output=True, text=True, env=env, timeout=HF_DOWNLOAD_TIMEOUT_SEC)
    (tmp / file).rename(target)
    shutil.rmtree(tmp)


def tree_bytes(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file() and not f.is_symlink())


def needed_bytes(size: int | None) -> int:
    return int(size * 1.1) + HEADROOM if size else HEADROOM


def ready_bytes(fetch_dir: Path) -> int:
    """Bytes of all ready artifacts: space that releases can still free."""
    total = 0
    for path in fetch_dir.glob("*.ready"):
        try:
            total += json.loads(path.read_text())["bytes"]
        except (OSError, ValueError, KeyError):
            pass
    return total


def fail(fetch_dir: Path, id: str, error: str) -> None:
    log.error("%s failed: %s", id, error)
    write_json(fetch_dir / f"{id}.failed", {"id": id, "error": error[-1000:]})


def backoff(models_dir: Path, fetch_dir: Path, seconds: int) -> None:
    """Wait between download attempts, deleting released artifacts every second (their disk space is needed)."""
    for _ in range(seconds):
        released = released_ids(fetch_dir, read_queue(fetch_dir / "queue"))
        release_done(models_dir, fetch_dir, released)
        time.sleep(1)


def fetch(artifact: dict, models_dir: Path, fetch_dir: Path) -> None:
    """Download one artifact and write its .ready or .failed marker."""
    id = artifact["id"]
    started = time.monotonic()
    log.info("downloading %s", id)
    for attempt in range(len(RETRY_BACKOFF_SEC) + 1):
        try:
            download(artifact, models_dir)
            break
        except Exception as exc:
            error = getattr(exc, "stderr", None) or str(exc)
            log.warning("download of %s failed (attempt %d): %s", id, attempt + 1, error)
            for path in artifact_files(artifact, models_dir):
                remove(path)
            if attempt == len(RETRY_BACKOFF_SEC):
                fail(fetch_dir, id, error)
                return
            backoff(models_dir, fetch_dir, RETRY_BACKOFF_SEC[attempt])
            if id in released_ids(fetch_dir, read_queue(fetch_dir / "queue")):
                log.info("every holder released %s during the retry wait, giving up on it", id)
                return
    seconds = time.monotonic() - started
    path = artifact_files(artifact, models_dir)[0]
    size = tree_bytes(path)
    write_json(
        fetch_dir / f"{id}.ready",
        {
            "id": id,
            "path": str(path),
            "bytes": size,
            "seconds": round(seconds, 1),
            "mb_s": round(size / 1e6 / max(seconds, 0.001), 1),
        },
    )
    log.info("%s ready: %.1f MB in %.0f s", id, size / 1e6, seconds)


def released_ids(fetch_dir: Path, queue: list[tuple[str, str, dict]]) -> dict[str, dict]:
    """The artifacts (by id) whose every queued holder has released them."""
    holders: dict[str, set[str]] = {}
    artifacts: dict[str, dict] = {}
    for id, holder, artifact in queue:
        holders.setdefault(id, set()).add(holder)
        artifacts[id] = artifact
    return {
        id: artifacts[id]
        for id, queued in holders.items()
        if all((fetch_dir / f"{id}--{h}.release").exists() for h in queued)
    }


def release_done(models_dir: Path, fetch_dir: Path, released: dict[str, dict]) -> None:
    """Delete the released artifacts' files. The queue and release files stay as a tombstone."""
    for id, artifact in released.items():
        files = [path for path in artifact_files(artifact, models_dir) if path.exists()]
        ready = fetch_dir / f"{id}.ready"
        if not files and not ready.exists():
            continue
        log.info("all holders released %s, deleting it", id)
        ready.unlink(missing_ok=True)  # first: a crash must not leave a .ready without files
        for path in files:
            remove(path)


def next_artifact(fetch_dir: Path, queue: list[tuple[str, str, dict]], released: dict[str, dict]) -> dict | None:
    """The first queued artifact that is neither ready, failed nor released."""
    for id, _, artifact in queue:
        done = (fetch_dir / f"{id}.ready").exists() or (fetch_dir / f"{id}.failed").exists()
        if not done and id not in released:
            return artifact
    return None


def start_attempt(models_dir: Path, attempt: str) -> None:
    """Forget the queue of an earlier attempt; drop .ready markers whose files are gone."""
    fetch_dir = models_dir / ".fetch"
    marker = fetch_dir / "attempt"
    if attempt and (not marker.exists() or marker.read_text() != attempt):
        for pattern in ("queue/*", "*.release", "*.failed"):
            for path in fetch_dir.glob(pattern):
                path.unlink(missing_ok=True)
        marker.write_text(attempt)
    for path in fetch_dir.glob("*.ready"):
        try:
            exists = Path(json.loads(path.read_text())["path"]).exists()
        except (OSError, ValueError, KeyError):
            exists = False
        if not exists:
            path.unlink(missing_ok=True)


def run_once(models_dir: Path) -> bool:
    """One loop iteration: delete released artifacts, then download the next one if the disk allows.

    Returns True when it did something, so the caller can loop without waiting.
    """
    fetch_dir = models_dir / ".fetch"
    queue = read_queue(fetch_dir / "queue")
    released = released_ids(fetch_dir, queue)
    release_done(models_dir, fetch_dir, released)
    artifact = next_artifact(fetch_dir, queue, released)
    if artifact is None:
        time.sleep(IDLE_SEC)
        return False
    if reason := invalid(artifact):
        fail(fetch_dir, artifact["id"], reason)
        return True
    need = needed_bytes(artifact_size(artifact))
    free = shutil.disk_usage(models_dir).free
    if need > free:
        if need > free + ready_bytes(fetch_dir):
            fail(fetch_dir, artifact["id"], "insufficient disk")
            return True
        log.info("not enough free disk space for %s, waiting for releases", artifact["id"])
        time.sleep(DISK_RECHECK_SEC)
        return False
    fetch(artifact, models_dir, fetch_dir)
    return True


def main() -> None:
    models_dir = Path(os.environ.get("MODELS_DIR", "/models"))
    queue_dir = models_dir / ".fetch" / "queue"
    queue_dir.mkdir(parents=True, exist_ok=True)
    start_attempt(models_dir, os.environ.get("FETCH_ATTEMPT", ""))
    seed_queue(queue_dir, json.loads(os.environ.get("FETCH_QUEUE", "[]")))
    while True:
        run_once(models_dir)


if __name__ == "__main__":
    main()
