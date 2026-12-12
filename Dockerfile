
FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    libglib2.0-0 \
    libgl1 \
    && rm -rf /var/lib/apt/lists/*

COPY app/requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

WORKDIR /project

COPY app/ ./app/
COPY model.pt .
COPY metrics.json .

EXPOSE 5000

CMD ["python", "app/main.py"]
