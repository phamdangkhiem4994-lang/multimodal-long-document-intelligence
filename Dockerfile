FROM node:22-bookworm-slim AS frontend-build
WORKDIR /build/frontend
COPY frontend/package.json frontend/package-lock.json ./
COPY frontend/scripts/copy-pdf-assets.mjs ./scripts/
RUN npm ci
COPY frontend/index.html frontend/tsconfig.json frontend/vite.config.ts ./
COPY frontend/src/ ./src/
COPY frontend/public/favicon.svg ./public/
RUN npm run build

FROM python:3.12-slim-bookworm
WORKDIR /app
ENV PYTHONUNBUFFERED=1 \
    MLDI_RUNTIME_PROFILE=hosted-demo \
    MLDI_DATA_DIR=/tmp/dacn/data \
    MLDI_MODEL_DIR=/tmp/dacn/models \
    MLDI_TEXT_EMBEDDING_PROVIDER=hashing \
    MLDI_RERANKER_PROVIDER=heuristic \
    MLDI_OCR_PROVIDER=none \
    OPENBLAS_NUM_THREADS=1
COPY pyproject.toml README.md ./
COPY backend/app/ ./backend/app/
RUN pip install --no-cache-dir '.[api]' 'pymupdf==1.28.2' && useradd --system --uid 10001 dacn
COPY --from=frontend-build /build/frontend/dist/ ./frontend/dist/
USER dacn
EXPOSE 10000
CMD ["python", "-m", "app.api.hosted"]
