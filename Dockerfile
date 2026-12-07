FROM python:3.12-slim-bookworm
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PORT=3000
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
ARG PREPARE_MODELS=true
RUN if [ "$PREPARE_MODELS" = "true" ]; then python scripts/prepare_inference.py && python scripts/prepare_structure_assets.py; fi
EXPOSE 3000
CMD ["python", "dev_server.py", "--host", "0.0.0.0"]
