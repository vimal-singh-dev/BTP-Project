FROM python:3.13-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 libsm6 libxext6 libxrender1 \
    && rm -rf /var/lib/apt/lists/*

COPY backend/requirements.txt /app/backend/requirements.txt
RUN pip install --no-cache-dir -r /app/backend/requirements.txt

COPY backend /app/backend
COPY frontend /app/frontend
COPY telemetry_sim /app/telemetry_sim
COPY ml/__init__.py /app/ml/__init__.py
COPY ml/preprocessing.py /app/ml/preprocessing.py
COPY ml/stream_a_model.py /app/ml/stream_a_model.py
COPY ml/stream_b_autoencoder.py /app/ml/stream_b_autoencoder.py
COPY ml/artifacts /app/ml/artifacts
COPY ml/checkpoints /app/ml/checkpoints

EXPOSE 8000
CMD ["uvicorn", "backend.app.main:app", "--host", "0.0.0.0", "--port", "8000"]
