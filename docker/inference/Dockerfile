# =============================================================================
# Inference Container for Mistral 7B on AWS Inferentia2
# =============================================================================
# This Dockerfile builds an inference container with:
# - AWS Neuron SDK for Inferentia2
# - Optimum Neuron for model compilation
# - FastAPI for serving
# - Prometheus metrics support
# =============================================================================

FROM public.ecr.aws/neuron/pytorch-inference-neuronx:2.1.2-neuronx-py310-sdk2.19.1-ubuntu20.04

LABEL maintainer="EKS Neuron Demo Team"
LABEL description="Inferentia2 inference container for Mistral 7B"
LABEL version="1.0.0"

# Set environment variables
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Neuron-specific environment variables
ENV NEURON_RT_VISIBLE_CORES=0-1 \
    NEURON_RT_NUM_CORES=2 \
    NEURON_RT_EXEC_TIMEOUT=120 \
    NEURON_CC_FLAGS="--model-type=transformer"

# Server configuration
ENV HOST=0.0.0.0 \
    PORT=8000 \
    WORKERS=1

# Working directory
WORKDIR /app

# Install additional Python dependencies
RUN pip install --upgrade pip && \
    pip install \
    optimum-neuron==0.0.20 \
    transformers==4.36.2 \
    fastapi==0.109.0 \
    uvicorn[standard]==0.27.0 \
    pydantic==2.5.3 \
    prometheus-client==0.19.0 \
    httpx==0.26.0 \
    python-multipart==0.0.6 \
    huggingface_hub==0.20.2 \
    sentencepiece==0.1.99

# Copy inference scripts
COPY server.py /app/server.py
COPY compile_model.py /app/compile_model.py
COPY utils/ /app/utils/

# Create necessary directories
RUN mkdir -p /models /compiled

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:${PORT}/health || exit 1

# Expose port
EXPOSE ${PORT}

# Default command
CMD ["python", "/app/server.py"]

