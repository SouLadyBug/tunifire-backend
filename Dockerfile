FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .

# Build static susceptibility + a few cached-weather (2021) risk maps; needs no internet.
RUN python scripts/run_all.py --years 2021 --max-dates 5

# Hosts such as Render / Railway / Hugging Face Spaces provide $PORT (Spaces uses 7860).
EXPOSE 8000
CMD ["sh", "-c", "uvicorn api.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
