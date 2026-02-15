FROM python:3.11-slim

WORKDIR /app

COPY requirements/common.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY src /app/src
COPY models /app/models
COPY pyproject.toml /app/pyproject.toml

ENV PYTHONPATH=/app/src

CMD ["uvicorn", "ml_pipeline.serving.app:app", "--host", "0.0.0.0", "--port", "8000"]
