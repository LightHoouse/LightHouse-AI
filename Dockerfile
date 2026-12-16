# syntax=docker/dockerfile:1
FROM python:3.13-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends curl && rm -rf /var/lib/apt/lists/*
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt
COPY lab_ai ./lab_ai
COPY contracts ./contracts
COPY data ./data
COPY scripts/serve.py ./serve.py
RUN useradd --system --uid 10001 lighthouse && chown -R lighthouse:lighthouse /app
USER lighthouse
ENV PYTHONUNBUFFERED=1
EXPOSE 8100
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8100/healthz')"
CMD ["python","serve.py"]
