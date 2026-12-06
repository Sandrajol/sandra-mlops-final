FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    APP_ENV=dev

WORKDIR /app

COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt

COPY app.py inferencia.py historial.py ./
COPY templates/ ./templates/
COPY artefactos/modelo.onnx ./artefactos/modelo.onnx
COPY artefactos/metadata.json ./artefactos/metadata.json

RUN useradd --create-home --uid 10001 appuser
USER appuser

EXPOSE 8080

CMD ["waitress-serve", "--host=0.0.0.0", "--port=8080", "--call", "app:create_app"]