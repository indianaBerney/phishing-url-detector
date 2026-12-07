FROM python:3.12-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY features.py main.py ./

# Run as an unprivileged user, not as root.
RUN useradd --create-home appuser
USER appuser

# Cloud Run sets PORT (8080 by default).
CMD ["sh", "-c", "uvicorn main:app --host 0.0.0.0 --port ${PORT:-8080}"]
