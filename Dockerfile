FROM python:3.11-slim

WORKDIR /app
COPY requirements-lite.txt ./
RUN python -m pip install --no-cache-dir torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu \
    && python -m pip install --no-cache-dir -r requirements-lite.txt
COPY app/ app/
COPY src/ src/
COPY config/ config/
COPY scripts/download_weights.py scripts/download_lite_resources.py scripts/download_fast_resources.py scripts/entrypoint.sh scripts/
COPY data/sample_debug.jsonl data/sample_debug.jsonl
ENV GRADIO_SERVER_NAME=0.0.0.0
EXPOSE 7860
ENTRYPOINT ["/bin/sh", "/app/scripts/entrypoint.sh"]
