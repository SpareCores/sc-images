# when updating the build number, make sure both AMD64 and ARM64 builds are available
ARG RESOURCE_TRACKER_IMAGE=ghcr.io/sparecores/resource-tracker:main
ARG LLAMA_CPP_BUILD=b13119
FROM ${RESOURCE_TRACKER_IMAGE} AS resource_tracker

FROM ghcr.io/ggml-org/llama.cpp:full-cuda-${LLAMA_CPP_BUILD} AS base_amd64
RUN mv /app /llama_cpp_gpu
# The CUDA build includes the CPU backends for every x86-64 CPU generation, so servers
# without a CUDA device use the same build. The separate CPU image does not run here:
# it needs a newer glibc than the CUDA image has.
RUN ln -s /llama_cpp_gpu /llama_cpp_cpu

FROM ghcr.io/ggml-org/llama.cpp:full-${LLAMA_CPP_BUILD} AS base_arm64
RUN mv /app /llama_cpp_cpu

ARG TARGETARCH
FROM base_${TARGETARCH} AS final
# the base images have an externally managed Python (PEP 668)
RUN pip install --break-system-packages psutil
COPY --from=resource_tracker /usr/local/bin/resource-tracker /usr/local/bin/resource-tracker
VOLUME /models

COPY benchmark.py /benchmark.py
ENV TRACKER_QUIET=true
ENTRYPOINT ["/usr/local/bin/resource-tracker", "--", "/benchmark.py"]
