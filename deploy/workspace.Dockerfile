ARG LLAMA_IMAGE=ghcr.io/ggml-org/llama.cpp:full@sha256:d53ac2b7f7d91c21179ad646923c54e336fc3095b1d45dce5a0f4a1e7094a56f
FROM ${LLAMA_IMAGE}
WORKDIR /opt/weight-tool
COPY pyproject.toml README.md LICENSE ./
COPY wt ./wt
RUN python3 -m pip install --break-system-packages --no-cache-dir ".[operator]" && \
    test -f /app/convert_hf_to_gguf.py && test -x /app/llama-quantize
ENV WT_STATE_DIR=/data PYTHONUNBUFFERED=1 LD_LIBRARY_PATH=/app
EXPOSE 8090
ENTRYPOINT ["python3", "-m", "uvicorn", "wt.remote.server:configured_app", "--factory", "--host", "0.0.0.0", "--port", "8090", "--workers", "1", "--no-access-log"]

