# Artifact fetcher: a long-lived Pod next to the benchmarks downloads model files into the node's
# shared /models directory at idle CPU and disk priority (util-linux: chrt, ionice).
FROM python:3.13-slim@sha256:168d3a5d10f2152f8e8d77b6843ac82c22a846cfefeef7afdf9aa630404e82a7
RUN apt-get update \
 && apt-get install -y --no-install-recommends util-linux \
 && rm -rf /var/lib/apt/lists/* \
 && pip install --no-cache-dir "huggingface_hub[cli]==1.33.0" hf_xet==1.8.2
# classic cache layout: all files of a model stay in its models--org--repo folder, so deleting it frees the disk
ENV HF_HUB_DISABLE_SHARED_BLOBS=1
# bound the memory of xet (hf_xet 1.8.2, pinned: the variable names are its own). Under a cgroup limit xet already derives
# 64/16/264 MB reconstruction buffers (the three BUFFER variables pin them in case the cgroup probe fails); what bounds
# its peak at about 0.5 GB for any file size is the fixed download concurrency (adaptive: up to 64; about 2 GB peak
# without a cgroup limit). The fetcher has no CPU limit, so the thread and malloc arena counts are capped for many-core nodes.
ENV HF_XET_FIXED_DOWNLOAD_CONCURRENCY=8 \
    HF_XET_RECONSTRUCTION_DOWNLOAD_BUFFER_SIZE=64mb \
    HF_XET_RECONSTRUCTION_DOWNLOAD_BUFFER_PERFILE_SIZE=16mb \
    HF_XET_RECONSTRUCTION_DOWNLOAD_BUFFER_LIMIT=264mb \
    TOKIO_WORKER_THREADS=4 \
    MALLOC_ARENA_MAX=2
COPY fetcher.py /fetcher.py
VOLUME /models
ENTRYPOINT ["chrt", "--idle", "0", "ionice", "-c3", "python3", "/fetcher.py"]
