FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

ENV OMP_NUM_THREADS=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

COPY pyproject.toml README.md ./
RUN pip install --no-cache-dir -e . \
    && pip install --no-cache-dir numpy lightgbm onnxruntime transformers

COPY core/ core/
COPY services/ services/

# Download Tier-1A INT8 ONNX text engine bundle at build time (no PyTorch needed).
# Pass --build-arg DIOPTRA_TEXT_WEIGHTS_URL="" to skip downloading in offline builds.
ARG DIOPTRA_TEXT_WEIGHTS_URL="https://github.com/vignesh-nair07/Dioptra/releases/download/weights-v1/text_engine.tar.gz"
RUN if [ -n "$DIOPTRA_TEXT_WEIGHTS_URL" ]; then \
      mkdir -p services/models/weights/text_engine && \
      curl -fsSL "$DIOPTRA_TEXT_WEIGHTS_URL" | tar -xz -C services/models/weights/text_engine; \
    fi

EXPOSE 8000

CMD ["sh", "-c", "uvicorn services.gateway.app:app --host 0.0.0.0 --port ${PORT:-8000}"]
