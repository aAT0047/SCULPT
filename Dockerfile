FROM python:3.10-slim

WORKDIR /workspace/SCULPT

RUN apt-get update && apt-get install -y --no-install-recommends \
    git build-essential && \
    rm -rf /var/lib/apt/lists/*

COPY requirements.txt pyproject.toml README.md LICENSE ./
COPY sculpt ./sculpt
COPY checkpoints ./checkpoints
COPY demo ./demo
COPY demo_data ./demo_data
COPY tests ./tests

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu torch>=2.1 && \
    pip install --no-cache-dir -e .[dev]

CMD ["sculpt", "demo", "--device", "cpu"]
