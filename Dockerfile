
FROM python:3.10-slim


ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

WORKDIR /app


RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*


COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt -i https://mirror-pypi.runflare.com/simple


COPY . .


RUN pip install --no-cache-dir -e .


RUN mkdir -p logs artifacts/models artifacts/raw artifacts/processed


EXPOSE 8080


CMD ["python", "web/application.py"]