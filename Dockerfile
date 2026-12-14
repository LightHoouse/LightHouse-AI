# syntax=docker/dockerfile:1
FROM python:3.13-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends curl libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt numpy==2.3.5 scikit-learn==1.8.0 xgboost-cpu==3.1.3
COPY lab_ai ./lab_ai
COPY ml ./ml
COPY artifacts/synthetic-v3 ./artifacts/synthetic-v3
RUN python -c "from lab_ai.shadow import model; model()"
ENV LAB_AI_SHADOW=1
COPY contracts ./contracts
COPY data ./data
COPY scripts/serve.py ./serve.py
RUN useradd --system --uid 10001 lighthouse && chown -R lighthouse:lighthouse /app
USER lighthouse
ENV PYTHONUNBUFFERED=1
EXPOSE 8100
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8100/healthz')"
CMD ["python","serve.py"]
