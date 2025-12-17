# Production Dockerfile for Evidence Pack Q&A Assistant
# Multi-stage build for minimal image size

# Stage 1: Builder
FROM python:3.11-slim AS builder

WORKDIR /build

# Install build dependencies
RUN pip install --no-cache-dir build

# Copy source code
COPY pyproject.toml ./
COPY evidenceqa/ ./evidenceqa/
COPY samples/ ./samples/
COPY README.md ./

# Build wheel
RUN python -m build --wheel

# Stage 2: Runtime
FROM python:3.11-slim AS runtime

# Create non-root user
RUN useradd -m -s /bin/bash appuser

WORKDIR /app

# Copy wheel from builder and install
COPY --from=builder /build/dist/*.whl /tmp/
RUN pip install --no-cache-dir /tmp/*.whl && \
    rm /tmp/*.whl

# Copy sample documents (optional, can be mounted instead)
COPY --chown=appuser:appuser samples/ /app/samples/

# Switch to non-root user
USER appuser

# Set environment defaults
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# Default entrypoint is the CLI
ENTRYPOINT ["evidenceqa"]

# Default command shows help
CMD ["--help"]
