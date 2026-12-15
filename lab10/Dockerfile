# Lab 10 (optional): container for the Fashion-MNIST service.
# The service runs the ONNX file with ONNX Runtime, so the image needs neither torch nor torchvision
# (only the serving dependencies in requirements-serve.txt). Build context = lab10/:
#   docker build -t lab10-fmnist lab10
#   docker run --rm -p 8010:8010 lab10-fmnist
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app/lab10

COPY requirements-serve.txt .
RUN pip install -r requirements-serve.txt

COPY configs/ configs/
COPY models/baseline.onnx models/model_card.json models/
COPY src/app.py src/inference.py src/preprocessing.py src/

RUN useradd --create-home appuser && mkdir -p logs && chown appuser logs
USER appuser
EXPOSE 8010
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8010/health')"
CMD ["uvicorn", "app:app", "--app-dir", "src", "--host", "0.0.0.0", "--port", "8010"]
