FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TF_CPP_MIN_LOG_LEVEL=2 \
    TF_ENABLE_ONEDNN_OPTS=0 \
    PORT=7860

WORKDIR /app

COPY requirements-app.txt .
RUN pip install --no-cache-dir -r requirements-app.txt

COPY wafer_utils.py .
COPY app/ ./app/
COPY models/wafer_cnn.keras ./models/wafer_cnn.keras
COPY models/class_names.json ./models/class_names.json
COPY results/metrics.json ./results/metrics.json
COPY test_images/ ./test_images/

EXPOSE 7860

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
