# Fully pinned: base image tag + exact package versions (requirements.lock).
FROM python:3.12.7-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/app/src YUBI_OUT=/app/out
WORKDIR /app

COPY requirements.lock .
RUN pip install --no-cache-dir -r requirements.lock

COPY pyproject.toml README.md SUBMISSION.md run.py ./
COPY src ./src
COPY tests ./tests
COPY data ./data

# Default: end-to-end run on the sample data (about 30 s).  Tests: `docker run --rm IMAGE pytest`
CMD ["python", "-m", "yubi_bonds", "run"]
