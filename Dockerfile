FROM python:3.12-slim-bookworm
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PORT=3000
COPY requirements.txt requirements-ocr.txt ./
RUN pip install --no-cache-dir -r requirements.txt -r requirements-ocr.txt
COPY . .
ARG PREPARE_MODELS=true
RUN if [ "$PREPARE_MODELS" = "true" ]; then python scripts/prepare_all.py && python -m dog_backend.compare --download && python -m dog_backend.poster --download-models; fi
EXPOSE 3000
CMD ["python", "dev_server.py", "--host", "0.0.0.0"]
