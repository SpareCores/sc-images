#!/usr/bin/env python3
"""Node-level artifact fetcher: downloads the artifacts of the queue into /models, deletes them after release.

Protocol (all under MODELS_DIR/.fetch/):
  queue/<seq:06d>-<id>--<holder>.json   one file per (artifact, holder), processed in name order
  <id>.ready / <id>.failed              JSON markers the fetcher writes when the artifact is there / failed
  <id>--<holder>.release                written by a holder when it no longer needs the artifact
The artifact is deleted when every queued holder of its id has released it.
"""

import json
import logging
import os
import re
import shutil
import subprocess
import time
import urllib.request
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
log = logging.getLogger("fetcher")

GIB = 1024**3
HEADROOM = 2 * GIB  # free space that stays untouched next to a download (the kubelet evicts Pods on a full disk)
DISK_RECHECK_SEC = 10
IDLE_SEC = 2
QUEUE_FILE = re.compile(r"^(?P<seq>\d{6})-(?P<id>[a-z0-9_]+)--(?P<holder>[a-z0-9_]+)\.json$")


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
            doc = json.loads(path.read_text())
        except (OSError, ValueError):
            continue  # being written, or garbage: the next loop reads it again
        queue.append((match["id"], match["holder"], doc.get("artifact", doc)))
    return queue


def artifact_files(artifact: dict, models_dir: Path) -> list[Path]:
    """The files and folders of an artifact in models_dir."""
    if "url" in artifact:
        target = models_dir / os.path.basename(artifact["url"].split("?")[0])
        return [target, target.with_name(target.name + ".part")]
    folder = "models--" + artifact["hf"].replace("/", "--")
    return [models_dir / folder, models_dir / ".locks" / folder]


def remove(path: Path) -> None:
    if path.is_dir():
        shutil.rmtree(path, ignore_errors=True)
    else:
        path.unlink(missing_ok=True)


def artifact_size(artifact: dict) -> int | None:
    """Size in bytes from an HTTP HEAD or the Hugging Face API; None when unknown."""
    try:
        if "url" in artifact:
            with urllib.request.urlopen(urllib.request.Request(artifact["url"], method="HEAD")) as resp:
                return int(resp.headers["Content-Length"])
        from huggingface_hub import HfApi

        info = HfApi().model_info(artifact["hf"], revision=artifact.get("revision"), files_metadata=True)
        return sum(f.size or 0 for f in info.siblings)
    except Exception as exc:
        log.warning("size of %s unknown: %s", artifact["id"], exc)
        return None


def download(artifact: dict, models_dir: Path) -> None:
    """Download the artifact into models_dir; raises on failure."""
    if "url" in artifact:
        target, part = artifact_files(artifact, models_dir)
        with urllib.request.urlopen(artifact["url"]) as resp, open(part, "wb") as out:
            shutil.copyfileobj(resp, out, 1024 * 1024)
        part.rename(target)
        return
    cmd = ["hf", "download", artifact["hf"], "--cache-dir", str(models_dir)]
    if artifact.get("revision"):
        cmd += ["--revision", artifact["revision"]]
    subprocess.run(cmd, check=True, capture_output=True, text=True)


def tree_bytes(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file() and not f.is_symlink())


def free_enough(models_dir: Path, size: int | None) -> bool:
    need = int(size * 1.1) + HEADROOM if size else HEADROOM
    return shutil.disk_usage(models_dir).free >= need


def fetch(artifact: dict, models_dir: Path, fetch_dir: Path) -> None:
    """Download one artifact and write its .ready or .failed marker."""
    id = artifact["id"]
    started = time.monotonic()
    log.info("downloading %s", id)
    try:
        download(artifact, models_dir)
    except Exception as exc:
        error = getattr(exc, "stderr", None) or str(exc)
        log.error("download of %s failed: %s", id, error)
        for path in artifact_files(artifact, models_dir):
            remove(path)
        write_json(fetch_dir / f"{id}.failed", {"id": id, "error": error[-1000:]})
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


def release_done(models_dir: Path, fetch_dir: Path, queue: list[tuple[str, str, dict]]) -> None:
    """Delete the artifacts that every queued holder has released, with their queue and release files."""
    holders: dict[str, set[str]] = {}
    artifacts: dict[str, dict] = {}
    for id, holder, artifact in queue:
        holders.setdefault(id, set()).add(holder)
        artifacts[id] = artifact
    for id, queued in holders.items():
        releases = {h: fetch_dir / f"{id}--{h}.release" for h in queued}
        if not all(path.exists() for path in releases.values()):
            continue
        log.info("all holders released %s, deleting it", id)
        for path in artifact_files(artifacts[id], models_dir):
            remove(path)
        (fetch_dir / f"{id}.ready").unlink(missing_ok=True)
        (fetch_dir / f"{id}.failed").unlink(missing_ok=True)
        for path in releases.values():
            path.unlink(missing_ok=True)
        for path in (fetch_dir / "queue").glob(f"??????-{id}--*.json"):
            path.unlink(missing_ok=True)


def next_artifact(fetch_dir: Path, queue: list[tuple[str, str, dict]]) -> dict | None:
    """The first queued artifact that is neither ready nor failed."""
    for id, _, artifact in queue:
        if not (fetch_dir / f"{id}.ready").exists() and not (fetch_dir / f"{id}.failed").exists():
            return artifact
    return None


def run_once(models_dir: Path) -> bool:
    """One loop iteration: delete released artifacts, then download the next one if the disk allows.

    Returns True when it did something, so the caller can loop without waiting.
    """
    fetch_dir = models_dir / ".fetch"
    queue = read_queue(fetch_dir / "queue")
    release_done(models_dir, fetch_dir, queue)
    queue = read_queue(fetch_dir / "queue")
    artifact = next_artifact(fetch_dir, queue)
    if artifact is None:
        time.sleep(IDLE_SEC)
        return False
    if not free_enough(models_dir, artifact_size(artifact)):
        log.info("not enough free disk space for %s, waiting for releases", artifact["id"])
        time.sleep(DISK_RECHECK_SEC)
        return False
    fetch(artifact, models_dir, fetch_dir)
    return True


def main() -> None:
    models_dir = Path(os.environ.get("MODELS_DIR", "/models"))
    queue_dir = models_dir / ".fetch" / "queue"
    queue_dir.mkdir(parents=True, exist_ok=True)
    seed_queue(queue_dir, json.loads(os.environ.get("FETCH_QUEUE", "[]")))
    while True:
        run_once(models_dir)


if __name__ == "__main__":
    main()
