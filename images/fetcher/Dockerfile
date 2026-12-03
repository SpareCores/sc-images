# Artifact fetcher: a long-lived Pod next to the benchmarks downloads model files into the node's
# shared /models directory at idle CPU and disk priority (util-linux: chrt, ionice).
FROM python:3.13-slim@sha256:168d3a5d10f2152f8e8d77b6843ac82c22a846cfefeef7afdf9aa630404e82a7
RUN apt-get update \
 && apt-get install -y --no-install-recommends util-linux \
 && rm -rf /var/lib/apt/lists/* \
 && pip install --no-cache-dir "huggingface_hub[cli]==1.33.0"
# classic cache layout: all files of a model stay in its models--org--repo folder, so deleting it frees the disk
ENV HF_HUB_DISABLE_SHARED_BLOBS=1
COPY fetcher.py /fetcher.py
VOLUME /models
ENTRYPOINT ["chrt", "--idle", "0", "ionice", "-c3", "python3", "/fetcher.py"]
