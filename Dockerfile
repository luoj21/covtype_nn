# Temp stage, which installs dependencies
# Uses python 3 as base image
FROM python:3.11-slim AS builder

# Environmental speed ups
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Create virtual environment
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"


RUN python -m pip install --upgrade pip
# Install CPU-only PyTorch first
RUN python -m pip install --no-cache-dir \
    torch==2.8.0 \
    torchaudio==2.8.0 \
    --index-url https://download.pytorch.org/whl/cpu

# Copy requirements and install dependencies
COPY requirements.txt ./
RUN python -m pip install --no-cache-dir -r requirements.txt



# Final stage, which only receives the python venv and source code and builds the docker image
FROM python:3.11-slim AS prod

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH"

# Cd to work directory
WORKDIR insertWorkDir

# Copy installed python environment
COPY --from=builder /opt/venv /opt/venv

# Copy application source code (except things in .dockerignore) into the container
COPY . .

# Verify paths
RUN which python && \
    which pip && \
    echo $PATH

# Verify pytorch installation
# RUN python -c "import torch; print(torch.__version__)"

# Run 
CMD [ "python", "main.py" ]