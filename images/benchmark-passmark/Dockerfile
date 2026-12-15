ARG RESOURCE_TRACKER_IMAGE=ghcr.io/sparecores/resource-tracker:main
FROM ${RESOURCE_TRACKER_IMAGE} AS resource_tracker

FROM ubuntu:24.04
RUN --mount=type=tmpfs,target=/tmp,rw \
    --mount=id=var_cache_apt,type=cache,target=/var/cache/apt,sharing=locked \
    --mount=id=var_lib_apt,type=cache,target=/var/lib/apt,sharing=locked \
    apt-get update --error-on=any && \
    apt-get install -y curl unzip sudo dmidecode

# Use local files, as they might be deleted from the mirrors
COPY pkgs/libtinfo5_6.4-2_amd64.deb pkgs/libncurses5_6.4-2_amd64.deb /tmp/amd64/
COPY pkgs/libtinfo5_6.2-0ubuntu2.1_arm64.deb pkgs/libncurses5_6.2-0ubuntu2.1_arm64.deb /tmp/arm64/

# PassMark 11.0 build 1004, archived in pkgs/: passmark.com serves only the latest release
COPY pkgs/PerformanceTest_Linux_x86-64_11.0.1004.zip /tmp/amd64/pt_linux.zip
COPY pkgs/PerformanceTest_Linux_ARM64_11.0.1004.zip /tmp/arm64/pt_linux.zip

RUN if [ "$(dpkg --print-architecture)" = "arm64" ]; then \
        PT_ZIP="/tmp/arm64/pt_linux.zip" && \
        LIBTINFO_DEB="/tmp/arm64/libtinfo5_6.2-0ubuntu2.1_arm64.deb" && \
        LIBNCURSES_DEB="/tmp/arm64/libncurses5_6.2-0ubuntu2.1_arm64.deb"; \
    else \
        PT_ZIP="/tmp/amd64/pt_linux.zip" && \
        LIBTINFO_DEB="/tmp/amd64/libtinfo5_6.4-2_amd64.deb" && \
        LIBNCURSES_DEB="/tmp/amd64/libncurses5_6.4-2_amd64.deb"; \
    fi && \
    unzip "$PT_ZIP" -d /usr/local && \
    rm "$PT_ZIP" && \
    if [ "$(dpkg --print-architecture)" = "arm64" ]; then \
        mv /usr/local/PerformanceTest/PerformanceTest_Linux_ARM64 /usr/local/bin/pt_linux; \
    else \
        mv /usr/local/PerformanceTest/PerformanceTest_Linux_x86-64 /usr/local/bin/pt_linux; \
    fi && \
    # Install local ncurses5 libraries
    dpkg -i "$LIBTINFO_DEB" "$LIBNCURSES_DEB" && \
    rm "$LIBTINFO_DEB" "$LIBNCURSES_DEB"

RUN chmod +x /usr/local/bin/pt_linux

ADD passmark.sh /usr/local/bin/passmark.sh
COPY --from=resource_tracker /usr/local/bin/resource-tracker /usr/local/bin/resource-tracker
# PassMark expects a terminal
ENV TERM=xterm
ENV TRACKER_QUIET=true
ENTRYPOINT ["/usr/local/bin/resource-tracker", "--"]
CMD ["/usr/local/bin/passmark.sh"]
