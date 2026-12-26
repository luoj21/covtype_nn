# Uses python 3 as base image
FROM python:3.11-slim

# Environmental speed ups
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Install CPU-only PyTorch first
RUN pip install --upgrade pip && \
    pip install torch

# Cd to work directory
WORKDIR /Users/jasonluo/Documents/Neural_Net_Stuff/NN1

# Copy requirements and install dependencies
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# Copy everything (except things in .dockerignore) into the container
COPY . .

# Run 
CMD [ "python", "./train.py" ]