FROM python:3.11-slim

WORKDIR /app

COPY requirements/common.txt /app/common.txt
COPY requirements/prefect.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY src /app/src
COPY models /app/models
COPY scripts /app/scripts
COPY prefect.yaml /app/prefect.yaml
COPY pyproject.toml /app/pyproject.toml

ENV PYTHONPATH=/app/src

CMD ["prefect", "worker", "start", "--pool", "default-agent-pool"]
