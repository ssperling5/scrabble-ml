# Multi-stage AlmaLinux 9 (RHEL-family) container for the C++20 Scrabble AI inference server.
#
# Build:
#   docker build -f deploy/Dockerfile -t scrabble-ml:latest .
# Run:
#   docker run --rm -p 8080:8080 scrabble-ml:latest

FROM almalinux:9 AS builder

RUN dnf install -y dnf-plugins-core && \
    dnf config-manager --set-enabled crb && \
    dnf install -y gcc-c++ cmake ninja-build git tar && \
    dnf clean all

WORKDIR /src
COPY cpp/ cpp/
COPY data/ data/
COPY models/ models/
COPY web/ web/

# Ensure public-domain ENABLE1 dictionary is present in clean CI builds
RUN if [ ! -f data/enable1.txt ]; then \
      curl -fsSL "https://raw.githubusercontent.com/dolph/dictionary/master/enable1.txt" -o data/enable1.txt; \
    fi

# Portable AVX2/FMA/BMI2 Release build (runs on modern x86_64 cloud hosts like Fly.io EPYC/Xeon)
RUN cmake -S cpp -B cpp/build -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DSCRABBLE_BUILD_TESTS=OFF \
      -DSCRABBLE_NATIVE_OPT=OFF \
      -DSCRABBLE_X86_V3_OPT=ON \
      -DSCRABBLE_WITH_ONNXRUNTIME=ON && \
    cmake --build cpp/build --target scrabble_server

RUN mkdir -p /opt/scrabble-ml/bin /opt/scrabble-ml/lib /opt/scrabble-ml/data /opt/scrabble-ml/models /opt/scrabble-ml/web && \
    cp cpp/build/scrabble_server /opt/scrabble-ml/bin/ && \
    cp -a cpp/build/_deps/onnxruntime_sdk-src/lib/libonnxruntime*.so* /opt/scrabble-ml/lib/ && \
    cp data/enable1.txt /opt/scrabble-ml/data/ && \
    cp models/value_mlp_v35_int8.onnx /opt/scrabble-ml/models/ && \
    cp web/index.html /opt/scrabble-ml/web/


FROM almalinux:9-minimal AS runtime

RUN microdnf install -y libstdc++ libgomp curl-minimal shadow-utils && \
    microdnf clean all && \
    useradd --system --no-create-home --shell /sbin/nologin scrabble

WORKDIR /opt/scrabble-ml
COPY --from=builder /opt/scrabble-ml /opt/scrabble-ml

ENV LD_LIBRARY_PATH=/opt/scrabble-ml/lib \
    PORT=8080 \
    SEARCH_THREADS=4 \
    MAX_SESSIONS=64 \
    MAX_CONCURRENT_SEARCHES=2

USER scrabble

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=3s --start-period=5s --retries=3 \
  CMD curl -fsS "http://127.0.0.1:${PORT}/healthz" || exit 1

CMD ["sh", "-c", "exec /opt/scrabble-ml/bin/scrabble_server --host 0.0.0.0 --port ${PORT} --dict /opt/scrabble-ml/data/enable1.txt --model /opt/scrabble-ml/models/value_mlp_v35_int8.onnx --web /opt/scrabble-ml/web/index.html --search-threads ${SEARCH_THREADS} --max-sessions ${MAX_SESSIONS} --max-concurrent-searches ${MAX_CONCURRENT_SEARCHES}"]
