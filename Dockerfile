FROM python:3.12-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY src/ src/
COPY web/ web/
ENV PYTHONPATH=/app/src
EXPOSE 8000
# Ingest (clones the pinned docs commit, embeds, loads pgvector, seeds fake orders), then serve.
CMD ["sh", "-c", "python -m support_agent.ingest && python -c 'from support_agent.tools import seed_orders; seed_orders()' && uvicorn support_agent.api:app --host 0.0.0.0 --port 8000"]
