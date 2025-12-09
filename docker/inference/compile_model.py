#!/usr/bin/env python3
"""
Model compilation script for AWS Inferentia2.

This script compiles a HuggingFace model for optimal inference
on Inferentia2 using the Neuron SDK and Optimum Neuron.
"""

import os
import sys
import argparse
import logging
from pathlib import Path

logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
    level=logging.INFO,
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)


def compile_model(
    model_id: str,
    output_path: str,
    num_cores: int = 2,
    batch_size: int = 1,
    sequence_length: int = 4096,
    auto_cast_type: str = "bf16",
):
    """
    Compile a model for Inferentia2.
    
    Args:
        model_id: HuggingFace model ID or path to local model
        output_path: Path to save the compiled model
        num_cores: Number of NeuronCores to use
        batch_size: Batch size for compilation
        sequence_length: Maximum sequence length
        auto_cast_type: Data type for auto-casting (bf16, fp16, fp32)
    """
    
    from optimum.neuron import NeuronModelForCausalLM
    from transformers import AutoTokenizer
    
    logger.info(f"Compiling model: {model_id}")
    logger.info(f"Configuration:")
    logger.info(f"  - NeuronCores: {num_cores}")
    logger.info(f"  - Batch size: {batch_size}")
    logger.info(f"  - Sequence length: {sequence_length}")
    logger.info(f"  - Data type: {auto_cast_type}")
    
    # Create output directory
    os.makedirs(output_path, exist_ok=True)
    
    # Compiler arguments
    compiler_args = {
        "num_cores": num_cores,
        "auto_cast_type": auto_cast_type,
    }
    
    # Input shapes for compilation
    input_shapes = {
        "batch_size": batch_size,
        "sequence_length": sequence_length,
    }
    
    # Export and compile model
    logger.info("Starting compilation (this may take 30-60 minutes)...")
    
    model = NeuronModelForCausalLM.from_pretrained(
        model_id,
        export=True,
        **compiler_args,
        **input_shapes,
    )
    
    # Save compiled model
    logger.info(f"Saving compiled model to {output_path}")
    model.save_pretrained(output_path)
    
    # Save tokenizer
    logger.info("Saving tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    tokenizer.save_pretrained(output_path)
    
    logger.info("Compilation complete!")
    
    # Verify the compiled model
    logger.info("Verifying compiled model...")
    verify_model(output_path)


def verify_model(model_path: str):
    """Verify the compiled model works correctly."""
    
    from optimum.neuron import NeuronModelForCausalLM
    from transformers import AutoTokenizer
    
    logger.info("Loading compiled model for verification...")
    
    model = NeuronModelForCausalLM.from_pretrained(model_path)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # Test generation
    test_prompt = "Hello, how are you?"
    logger.info(f"Test prompt: {test_prompt}")
    
    inputs = tokenizer(test_prompt, return_tensors="pt")
    
    import torch
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=50,
            do_sample=False,
        )
    
    generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    logger.info(f"Generated text: {generated_text}")
    
    logger.info("Verification complete!")


def main():
    parser = argparse.ArgumentParser(description="Compile model for Inferentia2")
    
    parser.add_argument(
        "--model-id",
        type=str,
        default="mistralai/Mistral-7B-v0.1",
        help="HuggingFace model ID or path to local model",
    )
    parser.add_argument(
        "--output-path",
        type=str,
        default="/models/compiled/mistral-7b-neuron",
        help="Path to save the compiled model",
    )
    parser.add_argument(
        "--num-cores",
        type=int,
        default=2,
        help="Number of NeuronCores to use",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="Batch size for compilation",
    )
    parser.add_argument(
        "--sequence-length",
        type=int,
        default=4096,
        help="Maximum sequence length",
    )
    parser.add_argument(
        "--auto-cast-type",
        type=str,
        default="bf16",
        choices=["bf16", "fp16", "fp32"],
        help="Data type for auto-casting",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Only verify an existing compiled model",
    )
    
    args = parser.parse_args()
    
    if args.verify_only:
        verify_model(args.output_path)
    else:
        compile_model(
            model_id=args.model_id,
            output_path=args.output_path,
            num_cores=args.num_cores,
            batch_size=args.batch_size,
            sequence_length=args.sequence_length,
            auto_cast_type=args.auto_cast_type,
        )


if __name__ == "__main__":
    main()

