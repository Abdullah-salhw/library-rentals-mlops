FROM python:3.11-slim

WORKDIR /app

# System deps needed by scikit-learn/pandas wheels stay minimal on slim image;
# no extra apt packages required for these pinned versions.

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Application code + trained artifacts
COPY app.py .
COPY model.pkl .
COPY scaler.pkl .

ENV PORT=5000
EXPOSE 5000

# Basic healthcheck against the /health endpoint
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:5000/health')" || exit 1

CMD ["gunicorn", "--bind", "0.0.0.0:5000", "--workers", "2", "--timeout", "60", "app:app"]
