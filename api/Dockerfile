# NoteCheck API — build from the repo root:  docker build -t notecheck-api -f api/Dockerfile .
# Models are not in the image: mount the work folder (make api-docker) or set DENOM_MODEL / CHECK_MODEL_* paths.
FROM python:3.12-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 libgl1 && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch torchvision
COPY api/requirements.txt api/requirements.txt
RUN pip install --no-cache-dir -r api/requirements.txt
COPY config config
COPY pipeline pipeline
COPY api api
RUN useradd -m app && chown -R app /app
USER app
ENV NEPALINOTE_WORK=/work YOLO_CONFIG_DIR=/tmp/ultralytics
EXPOSE 8000
CMD ["uvicorn", "api.app:app_from_env", "--factory", "--host", "0.0.0.0", "--port", "8000"]
