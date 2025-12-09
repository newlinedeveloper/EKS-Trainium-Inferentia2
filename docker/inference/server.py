#!/usr/bin/env python3
"""
FastAPI inference server for Mistral 7B on AWS Inferentia2.

This server provides:
- REST API for text generation
- OpenAI-compatible chat completion endpoint
- Health checks and Prometheus metrics
- Automatic batching for improved throughput
"""

import os
import sys
import time
import logging
from typing import List, Optional, Dict, Any
from contextlib import asynccontextmanager

import torch
import uvicorn
from fastapi import FastAPI, HTTPException, Request, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, JSONResponse
from pydantic import BaseModel, Field
from prometheus_client import Counter, Histogram, Gauge, generate_latest, CONTENT_TYPE_LATEST

# Configure logging
logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
    level=logging.INFO,
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)

# Prometheus metrics
REQUEST_COUNT = Counter(
    "inference_requests_total",
    "Total number of inference requests",
    ["endpoint", "status"]
)
REQUEST_LATENCY = Histogram(
    "inference_request_duration_seconds",
    "Request latency in seconds",
    ["endpoint"],
    buckets=[0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0]
)
TOKENS_GENERATED = Counter(
    "inference_tokens_generated_total",
    "Total number of tokens generated"
)
MODEL_LOADED = Gauge(
    "inference_model_loaded",
    "Whether the model is loaded and ready"
)
ACTIVE_REQUESTS = Gauge(
    "inference_active_requests",
    "Number of currently active requests"
)

# Global model and tokenizer
model = None
tokenizer = None


# Pydantic models for API
class GenerationRequest(BaseModel):
    """Request model for text generation."""
    prompt: str = Field(..., description="Input prompt for generation")
    max_tokens: int = Field(default=256, ge=1, le=4096, description="Maximum tokens to generate")
    temperature: float = Field(default=0.7, ge=0.0, le=2.0, description="Sampling temperature")
    top_p: float = Field(default=0.9, ge=0.0, le=1.0, description="Top-p sampling parameter")
    top_k: int = Field(default=50, ge=1, le=100, description="Top-k sampling parameter")
    stop_sequences: Optional[List[str]] = Field(default=None, description="Stop sequences")
    stream: bool = Field(default=False, description="Stream the response")


class GenerationResponse(BaseModel):
    """Response model for text generation."""
    generated_text: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    generation_time_ms: float


class ChatMessage(BaseModel):
    """Chat message model."""
    role: str = Field(..., description="Role: system, user, or assistant")
    content: str = Field(..., description="Message content")


class ChatCompletionRequest(BaseModel):
    """OpenAI-compatible chat completion request."""
    model: str = Field(default="mistral-7b", description="Model name")
    messages: List[ChatMessage] = Field(..., description="List of chat messages")
    max_tokens: int = Field(default=256, ge=1, le=4096)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    top_p: float = Field(default=0.9, ge=0.0, le=1.0)
    stream: bool = Field(default=False)


class ChatCompletionResponse(BaseModel):
    """OpenAI-compatible chat completion response."""
    id: str
    object: str = "chat.completion"
    created: int
    model: str
    choices: List[Dict[str, Any]]
    usage: Dict[str, int]


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    model_loaded: bool
    neuron_cores: int


def load_model():
    """Load the compiled model for Inferentia2."""
    global model, tokenizer
    
    model_path = os.environ.get("MODEL_PATH", "/models/compiled/mistral-7b-neuron")
    
    logger.info(f"Loading model from {model_path}")
    
    try:
        from optimum.neuron import NeuronModelForCausalLM
        from transformers import AutoTokenizer
        
        # Load compiled model
        model = NeuronModelForCausalLM.from_pretrained(model_path)
        
        # Load tokenizer
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        
        MODEL_LOADED.set(1)
        logger.info("Model loaded successfully!")
        
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        MODEL_LOADED.set(0)
        raise


def unload_model():
    """Unload the model to free resources."""
    global model, tokenizer
    model = None
    tokenizer = None
    MODEL_LOADED.set(0)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage application lifecycle."""
    # Startup
    logger.info("Starting inference server...")
    load_model()
    yield
    # Shutdown
    logger.info("Shutting down inference server...")
    unload_model()


# Create FastAPI app
app = FastAPI(
    title="Mistral 7B Inference API",
    description="High-performance inference API for Mistral 7B on AWS Inferentia2",
    version="1.0.0",
    lifespan=lifespan,
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    neuron_cores = int(os.environ.get("NEURON_RT_NUM_CORES", 2))
    return HealthResponse(
        status="healthy" if model is not None else "unhealthy",
        model_loaded=model is not None,
        neuron_cores=neuron_cores,
    )


@app.get("/metrics")
async def metrics():
    """Prometheus metrics endpoint."""
    return StreamingResponse(
        iter([generate_latest()]),
        media_type=CONTENT_TYPE_LATEST,
    )


@app.post("/v1/generate", response_model=GenerationResponse)
async def generate(request: GenerationRequest):
    """Generate text from a prompt."""
    
    if model is None or tokenizer is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    ACTIVE_REQUESTS.inc()
    start_time = time.time()
    
    try:
        # Tokenize input
        inputs = tokenizer(
            request.prompt,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=4096 - request.max_tokens,
        )
        
        prompt_tokens = inputs["input_ids"].shape[1]
        
        # Generate
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=request.max_tokens,
                temperature=request.temperature if request.temperature > 0 else None,
                top_p=request.top_p,
                top_k=request.top_k,
                do_sample=request.temperature > 0,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        
        # Decode output
        generated_text = tokenizer.decode(
            outputs[0][prompt_tokens:],
            skip_special_tokens=True,
        )
        
        completion_tokens = len(outputs[0]) - prompt_tokens
        generation_time = (time.time() - start_time) * 1000
        
        # Update metrics
        REQUEST_COUNT.labels(endpoint="/v1/generate", status="success").inc()
        REQUEST_LATENCY.labels(endpoint="/v1/generate").observe(generation_time / 1000)
        TOKENS_GENERATED.inc(completion_tokens)
        
        return GenerationResponse(
            generated_text=generated_text,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            generation_time_ms=generation_time,
        )
        
    except Exception as e:
        REQUEST_COUNT.labels(endpoint="/v1/generate", status="error").inc()
        logger.error(f"Generation error: {e}")
        raise HTTPException(status_code=500, detail=str(e))
        
    finally:
        ACTIVE_REQUESTS.dec()


@app.post("/v1/chat/completions", response_model=ChatCompletionResponse)
async def chat_completions(request: ChatCompletionRequest):
    """OpenAI-compatible chat completions endpoint."""
    
    if model is None or tokenizer is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    ACTIVE_REQUESTS.inc()
    start_time = time.time()
    
    try:
        # Format messages into prompt
        prompt = format_chat_prompt(request.messages)
        
        # Tokenize
        inputs = tokenizer(
            prompt,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=4096 - request.max_tokens,
        )
        
        prompt_tokens = inputs["input_ids"].shape[1]
        
        # Generate
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=request.max_tokens,
                temperature=request.temperature if request.temperature > 0 else None,
                top_p=request.top_p,
                do_sample=request.temperature > 0,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        
        # Decode
        generated_text = tokenizer.decode(
            outputs[0][prompt_tokens:],
            skip_special_tokens=True,
        )
        
        completion_tokens = len(outputs[0]) - prompt_tokens
        generation_time = (time.time() - start_time) * 1000
        
        # Update metrics
        REQUEST_COUNT.labels(endpoint="/v1/chat/completions", status="success").inc()
        REQUEST_LATENCY.labels(endpoint="/v1/chat/completions").observe(generation_time / 1000)
        TOKENS_GENERATED.inc(completion_tokens)
        
        return ChatCompletionResponse(
            id=f"chatcmpl-{int(time.time())}",
            created=int(time.time()),
            model=request.model,
            choices=[{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": generated_text,
                },
                "finish_reason": "stop",
            }],
            usage={
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
        )
        
    except Exception as e:
        REQUEST_COUNT.labels(endpoint="/v1/chat/completions", status="error").inc()
        logger.error(f"Chat completion error: {e}")
        raise HTTPException(status_code=500, detail=str(e))
        
    finally:
        ACTIVE_REQUESTS.dec()


def format_chat_prompt(messages: List[ChatMessage]) -> str:
    """Format chat messages into a prompt string."""
    
    prompt_parts = []
    
    for message in messages:
        if message.role == "system":
            prompt_parts.append(f"[INST] {message.content} [/INST]")
        elif message.role == "user":
            prompt_parts.append(f"[INST] {message.content} [/INST]")
        elif message.role == "assistant":
            prompt_parts.append(message.content)
    
    return "\n".join(prompt_parts)


@app.get("/")
async def root():
    """Root endpoint with API information."""
    return {
        "name": "Mistral 7B Inference API",
        "version": "1.0.0",
        "endpoints": {
            "/health": "Health check",
            "/metrics": "Prometheus metrics",
            "/v1/generate": "Text generation",
            "/v1/chat/completions": "Chat completions (OpenAI-compatible)",
        },
    }


if __name__ == "__main__":
    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", 8000))
    workers = int(os.environ.get("WORKERS", 1))
    
    logger.info(f"Starting server on {host}:{port}")
    
    uvicorn.run(
        "server:app",
        host=host,
        port=port,
        workers=workers,
        log_level="info",
    )

