FROM python:3.11-slim

# libgomp1 потрібен LightGBM
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY demand ./demand
COPY api ./api

ENV PYTHONUNBUFFERED=1 PYTHONPATH=/app
EXPOSE 5000
# 1 воркер + 4 потоки: артефакти (~історія) завантажуються один раз у пам'ять
CMD ["gunicorn", "--bind", "0.0.0.0:5000", "--workers", "1", "--threads", "4", "--timeout", "60", "api.app:app"]
