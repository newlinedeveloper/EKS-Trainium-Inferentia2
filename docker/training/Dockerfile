# =============================================================================
# Training Container for Mistral 7B on AWS Trainium
# =============================================================================
# This Dockerfile builds a training container with:
# - AWS Neuron SDK for Trainium
# - PyTorch with XLA support
# - HuggingFace Transformers and Datasets
# - Distributed training utilities
# =============================================================================

FROM public.ecr.aws/neuron/pytorch-training-neuronx:2.1.2-neuronx-py310-sdk2.19.1-ubuntu20.04

LABEL maintainer="EKS Neuron Demo Team"
LABEL description="Trainium training container for Mistral 7B"
LABEL version="1.0.0"

# Set environment variables
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Neuron-specific environment variables
ENV NEURON_RT_VISIBLE_CORES=0-15 \
    NEURON_RT_NUM_CORES=16 \
    NEURON_RT_EXEC_TIMEOUT=300 \
    NEURON_CC_FLAGS="--model-type=transformer --distribution-strategy=llm-training" \
    XLA_USE_BF16=1 \
    MALLOC_ARENA_MAX=64

# Working directory
WORKDIR /app

# Install additional Python dependencies
RUN pip install --upgrade pip && \
    pip install \
    transformers==4.36.2 \
    datasets==2.16.1 \
    accelerate==0.25.0 \
    evaluate==0.4.1 \
    tensorboard==2.15.1 \
    wandb==0.16.2 \
    peft==0.7.1 \
    bitsandbytes==0.41.3 \
    scipy==1.11.4 \
    scikit-learn==1.3.2 \
    sentencepiece==0.1.99 \
    protobuf==4.25.2 \
    huggingface_hub==0.20.2

# Copy training scripts
COPY train.py /app/train.py
COPY utils/ /app/utils/

# Create necessary directories
RUN mkdir -p /models /data /checkpoints

# Health check script
COPY healthcheck.sh /app/healthcheck.sh
RUN chmod +x /app/healthcheck.sh

# Default command
CMD ["python", "/app/train.py"]

