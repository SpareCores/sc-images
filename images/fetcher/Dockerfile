# Artifact fetcher: a long-lived Pod next to the benchmarks downloads model files into the node's
# shared /models directory at idle CPU and disk priority (util-linux: chrt, ionice).
FROM python:3.13-slim@sha256:168d3a5d10f2152f8e8d77b6843ac82c22a846cfefeef7afdf9aa630404e82a7
RUN apt-get update \
 && apt-get install -y --no-install-recommends util-linux \
 && rm -rf /var/lib/apt/lists/* \
 && pip install --no-cache-dir "huggingface_hub[cli]==1.33.0"
# classic cache layout: all files of a model stay in its models--org--repo folder, so deleting it frees the disk
ENV HF_HUB_DISABLE_SHARED_BLOBS=1
# bound the memory of xet (hf_xet 1.8.0), whose defaults scale with the memory it sees (about 2 GiB peak at 16 GiB), not
# with the file size: 8 parallel range downloads and small reconstruction buffers keep the peak near 0.5 GiB
ENV HF_XET_FIXED_DOWNLOAD_CONCURRENCY=8 \
    HF_XET_RECONSTRUCTION_DOWNLOAD_BUFFER_SIZE=64mb \
    HF_XET_RECONSTRUCTION_DOWNLOAD_BUFFER_PERFILE_SIZE=16mb \
    HF_XET_RECONSTRUCTION_DOWNLOAD_BUFFER_LIMIT=264mb
COPY fetcher.py /fetcher.py
VOLUME /models
ENTRYPOINT ["chrt", "--idle", "0", "ionice", "-c3", "python3", "/fetcher.py"]
