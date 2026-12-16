# Artifact fetcher: a long-lived Pod next to the benchmarks downloads model files into the node's
# shared /models directory at idle CPU and disk priority (util-linux: chrt, ionice).
FROM python:3.13-slim@sha256:168d3a5d10f2152f8e8d77b6843ac82c22a846cfefeef7afdf9aa630404e82a7
RUN apt-get update \
 && apt-get install -y --no-install-recommends util-linux \
 && rm -rf /var/lib/apt/lists/* \
 && pip install --no-cache-dir "huggingface_hub[cli]==1.33.0" hf_xet==1.8.2
# classic cache layout: all files of a model stay in its models--org--repo folder, so deleting it frees the disk
ENV HF_HUB_DISABLE_SHARED_BLOBS=1
# tune xet (hf_xet 1.8.2, pinned: the variable names are its own) for speed at a bounded memory: measured on AWS, phi-4
# (9 GB) 690-780 MB/s and the 42 GB llama 70B GGUF 550-710 MB/s at 0.5-0.7 GiB anon memory (1.54 GiB with page cache).
# Small reconstruction buffers (64/16/264 MB, what xet derives under a small cgroup limit) cap the speed (22 MB/s on the
# 42 GB file), so they are larger here; MALLOC_ARENA_MAX=2 is what keeps the memory down, and the fetcher has no CPU
# limit, so the tokio threads are capped too.
ENV HF_XET_FIXED_DOWNLOAD_CONCURRENCY=32 \
    HF_XET_RECONSTRUCTION_DOWNLOAD_BUFFER_SIZE=256mb \
    HF_XET_RECONSTRUCTION_DOWNLOAD_BUFFER_PERFILE_SIZE=128mb \
    HF_XET_RECONSTRUCTION_DOWNLOAD_BUFFER_LIMIT=512mb \
    TOKIO_WORKER_THREADS=8 \
    MALLOC_ARENA_MAX=2
COPY fetcher.py /fetcher.py
VOLUME /models
ENTRYPOINT ["chrt", "--idle", "0", "ionice", "-c3", "python3", "/fetcher.py"]
