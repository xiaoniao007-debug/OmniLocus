# Multi-stage reproducible Ubuntu 22.04 build for OmniLocus v1.0.0
FROM ubuntu:22.04 AS builder

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    ca-certificates \
    cmake \
    curl \
    g++ \
    make \
    zlib1g-dev \
    && rm -rf /var/lib/apt/lists/*

# Build HMMER 3.4 static libraries (libhmmer.a + libeasel.a) and headers
ARG HMMER_VERSION=3.4
WORKDIR /tmp/hmmer_build
RUN curl -fsSL "https://eddylab.org/software/hmmer/hmmer-${HMMER_VERSION}.tar.gz" -o hmmer.tar.gz \
    && tar -xzf hmmer.tar.gz \
    && cd "hmmer-${HMMER_VERSION}" \
    && ./configure --prefix=/opt/hmmer \
    && make -j"$(nproc)" \
    && make install \
    && mkdir -p /opt/hmmer/include/hmmer /opt/hmmer/include/easel /opt/hmmer/lib \
    && cp src/*.h /opt/hmmer/include/hmmer/ \
    && cp easel/*.h /opt/hmmer/include/easel/ \
    && cp src/libhmmer.a easel/libeasel.a /opt/hmmer/lib/ \
    && rm -rf /tmp/hmmer_build

# Build OmniLocus and run all 10 unit tests
WORKDIR /src/omnilocus
COPY CMakeLists.txt Makefile ./
COPY include ./include
COPY src ./src
COPY tests ./tests

RUN cmake -B /tmp/ol_build -S /src/omnilocus \
        -DCMAKE_BUILD_TYPE=Release \
        -DHMMER_PREFIX=/opt/hmmer \
    && cmake --build /tmp/ol_build -j"$(nproc)" \
    && ctest --test-dir /tmp/ol_build --output-on-failure \
    && cmake --install /tmp/ol_build --prefix /usr/local

# Minimal runtime image
FROM ubuntu:22.04 AS runtime

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    hmmer \
    libgomp1 \
    libstdc++6 \
    prodigal \
    zlib1g \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /usr/local/bin/omnilocus /usr/local/bin/omnilocus

WORKDIR /work
ENTRYPOINT ["omnilocus"]
CMD ["--help"]
