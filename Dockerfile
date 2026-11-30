# Testbed image, CPU backend: for laptops, CI and outside reproduction (WB2 M4: "Dockerfile"; M8: an offline demo
# on a laptop). GPU runs on the CoE HPC use the Singularity image (apptainer/base.def + apptainer/testbed.def),
# built from the same pins: llama.cpp d812350, uv.lock, bfcl-eval 2026.3.23, tau2-bench-verified 864350a and
# apptainer/run-env-constraints.txt. See docs/environment.md.
#
#   docker build -t cmpe295a-testbed .
#   docker run --rm cmpe295a-testbed python -m pytest -q
#   docker run --rm -v $PWD/models:/models cmpe295a-testbed python -m testbed.run +experiment=<name> local=true
FROM python:3.12-slim-bookworm

ARG LLAMA_COMMIT=d81235049384534c167caea52b85a694f6103d14
ARG TAU2_COMMIT=864350a8971a8f8ee9e7b8472e2edc380a806b0c
ARG BFCL=bfcl-eval==2026.3.23

RUN apt-get update \
 && apt-get install -y --no-install-recommends git cmake build-essential ca-certificates curl \
 && rm -rf /var/lib/apt/lists/*

# llama.cpp at the pinned commit, portable CPU build (no -march=native, so the image runs on other machines)
RUN git clone --filter=blob:none https://github.com/ggml-org/llama.cpp /opt/llama.cpp \
 && git -C /opt/llama.cpp checkout -q "$LLAMA_COMMIT" \
 && cmake -S /opt/llama.cpp -B /opt/llama.cpp/build-cpu -DGGML_NATIVE=OFF -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release \
 && cmake --build /opt/llama.cpp/build-cpu -j"$(nproc)" \
        --target llama-server llama-quantize llama-perplexity llama-imatrix llama-bench

# Python environment from the lockfile; bfcl-eval without its unused SDK pins; tau2 under the run-env constraints
RUN pip install --no-cache-dir uv && uv venv -p /usr/local/bin/python3.12 /opt/venv
ENV PATH=/opt/venv/bin:$PATH VIRTUAL_ENV=/opt/venv
WORKDIR /opt/testbed
COPY pyproject.toml uv.lock apptainer/run-env-constraints.txt ./
RUN uv export --frozen --extra dev --no-emit-project --no-hashes -o requirements.lock.txt \
 && uv pip install -r requirements.lock.txt \
 && uv pip install --no-deps "$BFCL" \
 && git clone --filter=blob:none https://github.com/amazon-agi/tau2-bench-verified /opt/tau2-bench-verified \
 && git -C /opt/tau2-bench-verified checkout -q "$TAU2_COMMIT" \
 && uv pip install -c run-env-constraints.txt -e /opt/tau2-bench-verified mcp

COPY . .
RUN uv pip install --no-deps -e .

ENV LLAMA_DIR=/opt/llama.cpp \
    LLAMA_CPU_BIN=/opt/llama.cpp/build-cpu/bin/llama-server \
    LLAMA_QUANTIZE=/opt/llama.cpp/build-cpu/bin/llama-quantize \
    LLAMA_PERPLEXITY=/opt/llama.cpp/build-cpu/bin/llama-perplexity \
    LITELLM_LOCAL_MODEL_COST_MAP=True
CMD ["python", "-m", "pytest", "-q"]
