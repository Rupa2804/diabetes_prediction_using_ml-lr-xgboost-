FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py explainability.py features.py risk_model.py ./
COPY models ./models
COPY static ./static
COPY templates ./templates

RUN useradd --system --no-create-home appuser
USER appuser

# Hosts such as Render choose the port through $PORT
ENV PORT=8000
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/health')"
CMD ["sh", "-c", "exec uvicorn app:app --host 0.0.0.0 --port $PORT"]
