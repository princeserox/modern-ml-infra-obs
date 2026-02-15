FROM python:3.11-slim

WORKDIR /app

COPY requirements /app/requirements
RUN pip install --no-cache-dir -r /app/requirements/tester.txt

COPY src /app/src
COPY models /app/models
COPY scripts /app/scripts
COPY tests /app/tests
COPY pyproject.toml /app/pyproject.toml

ENV PYTHONPATH=/app/src

CMD ["python", "-m", "ml_pipeline.testing.run"]
