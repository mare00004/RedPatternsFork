# syntax=docker/dockerfile:1.7

# Choose base image with specific CUDA and Ubuntu version
# Not every combination of CUDA_VER and Ubuntu exists!
ARG CUDA_VER=12.8.1
ARG HDF5_VERSION=1.14.5
ARG UBUNTU_MIRROR=https://ftp.fau.de/ubuntu

# =========================
# Build stage
# =========================
FROM nvidia/cuda:${CUDA_VER}-devel-ubuntu24.04 AS build

ARG DEBIAN_FRONTEND=noninteractive
ARG HDF5_VERSION
ARG UBUNTU_MIRROR

# SHA256 for https://support.hdfgroup.org/releases/hdf5/v1_14/v1_14_5/downloads/hdf5-1.14.5.tar.gz
ARG HDF5_TGZ_SHA256=ec2e13c52e60f9a01491bb3158cb3778c985697131fc6a342262d32a26e58e44

RUN --mount=type=cache,target=/var/cache/apt,sharing=locked \
    --mount=type=cache,target=/var/lib/apt,sharing=locked \
    sed -i -E "s#^URIs: https?://(archive|security)\.ubuntu\.com/ubuntu/?#URIs: ${UBUNTU_MIRROR}#" /etc/apt/sources.list.d/ubuntu.sources \
 && apt-get -o Acquire::Check-Date=false -o Acquire::Check-Valid-Until=false --error-on=any update \
 && apt-get install -y --no-install-recommends \
    build-essential \
    cmake \
    wget \
    ca-certificates \
    zlib1g-dev \
    git \
  && rm -rf /var/lib/apt/lists/*

ENV HDF5_ROOT=/opt/hdf5

# Build HDF5 from source to match Ubuntu 24.04 (instead of using the Ubuntu 22.04 binary bundle)
RUN mkdir -p /tmp/hdf5-src \
 && cd /tmp/hdf5-src \
 && wget -q \
      "https://support.hdfgroup.org/releases/hdf5/v1_14/v1_14_5/downloads/hdf5-${HDF5_VERSION}.tar.gz" \
      -O "hdf5-${HDF5_VERSION}.tar.gz" \
 && echo "${HDF5_TGZ_SHA256}  hdf5-${HDF5_VERSION}.tar.gz" | sha256sum -c - \
 && tar -xzf "hdf5-${HDF5_VERSION}.tar.gz" \
 && cd "hdf5-${HDF5_VERSION}" \
 && ./configure --prefix="${HDF5_ROOT}" --enable-shared --disable-static \
 && make -j"$(nproc)" \
 && make install \
 && rm -rf /tmp/hdf5-src

ENV PATH=${HDF5_ROOT}/bin:$PATH
ENV LD_LIBRARY_PATH=${HDF5_ROOT}/lib:$LD_LIBRARY_PATH

# ------------------------------------------------------------------
# Build your project with CMake
# ------------------------------------------------------------------
WORKDIR /workspace

# Copy only what's needed to compile (better Docker cache hit rate)
COPY CMakeLists.txt CMakePresets.json ./
COPY cmake ./cmake
COPY include ./include
COPY src ./src
COPY third_party ./third_party

# Match the cluster's GPU requirement (compute capability >= 7.0): include
# Volta for older workers as well as the existing Ampere targets.
ARG CUDA_ARCH=70;80;86

RUN --mount=type=cache,target=/workspace/build \
    cmake -S . -B build \
      -DCMAKE_BUILD_TYPE=Release \
      -DHDF5_ROOT=${HDF5_ROOT} \
      "-DCMAKE_CUDA_ARCHITECTURES=${CUDA_ARCH}" \
  && cmake --build build --config Release -j"$(nproc)" \
  && cmake --install build --prefix /opt/red-patterns \
  && test -x /opt/red-patterns/bin/red-patterns

# =========================
# Runtime stage
# =========================
FROM nvidia/cuda:${CUDA_VER}-runtime-ubuntu24.04

ARG DEBIAN_FRONTEND=noninteractive
ARG IMAGE_REVISION=unknown
ARG UBUNTU_MIRROR

# uv-managed Python runtime for sweep orchestration inside the container.
COPY --from=ghcr.io/astral-sh/uv:0.13.8 /uv /uvx /bin/

RUN --mount=type=cache,target=/var/cache/apt,sharing=locked \
    --mount=type=cache,target=/var/lib/apt,sharing=locked \
    sed -i -E "s#^URIs: https?://(archive|security)\.ubuntu\.com/ubuntu/?#URIs: ${UBUNTU_MIRROR}#" /etc/apt/sources.list.d/ubuntu.sources \
 && apt-get -o Acquire::Check-Date=false -o Acquire::Check-Valid-Until=false --error-on=any update \
 && apt-get install -y --no-install-recommends \
    python3 \
 && rm -rf /var/lib/apt/lists/*

ENV UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=0

COPY pyproject.toml README.md uv.lock /opt/red-patterns/
COPY src/red_patterns /opt/red-patterns/src/red_patterns
COPY src/sweep /opt/red-patterns/src/sweep
WORKDIR /opt/red-patterns
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --only-group analysis \
 && uv pip install --no-deps . \
 && /opt/red-patterns/.venv/bin/python -c "import h5py, numpy, pydantic, red_patterns, sweep; assert pydantic.VERSION.startswith('2'), pydantic.VERSION" \
 && /opt/red-patterns/.venv/bin/red-patterns-analyze --help \
 && printf '%s\n' "$IMAGE_REVISION" > /opt/red-patterns/image-revision

# Copy the executable
COPY --from=build /opt/red-patterns/bin/red-patterns /bin/red-patterns

# Copy HDF5 install tree from the build stage into the runtime image
COPY --from=build /opt/hdf5 /opt/hdf5

ENV PATH=/opt/red-patterns/.venv/bin:$PATH
ENV LD_LIBRARY_PATH=/opt/hdf5/lib:$LD_LIBRARY_PATH

CMD ["/bin/bash"]
