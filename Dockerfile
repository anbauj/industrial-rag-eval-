# Multi-Stage Production Dockerfile for Azure Container Apps (ACA)
FROM python:3.11-slim AS base

LABEL maintainer="Daksh Jain <djain_btech23@thapar.edu>"
LABEL org.opencontainers.image.title="Northwind Steel Industrial Agentic RAG & FinOps Platform"
LABEL org.opencontainers.image.description="Semantic Kernel Multi-Agent Orchestrator, Hybrid AI Search, OpenTelemetry FinOps & Entra ID Auth"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8080

WORKDIR /app

# Install minimal runtime dependencies
RUN pip install --no-cache-dir pytest

# Copy source code, SOP dataset, and evaluation suites
COPY data/ ./data/
COPY src/ ./src/
COPY evals/ ./evals/
COPY tests/ ./tests/
COPY main.py index.html ./

# Run automated verification tests during build stage
RUN pytest tests/

EXPOSE 8080

# Launch platform entrypoint
CMD ["python", "main.py"]
