#!/usr/bin/env python3
"""
Standalone model compilation script for AWS Inferentia2.

This script can be run locally or as a Kubernetes Job to compile
models for optimal inference on Inferentia2.
"""

import os
import sys
import argparse
import logging
import time
from pathlib import Path

logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(message)s",
    level=logging.INFO,
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)


def check_neuron_sdk():
    """Check if Neuron SDK is available."""
    try:
        import torch_neuronx
        logger.info(f"Neuron SDK version: {torch_neuronx.__version__}")
        return True
    except ImportError:
        logger.warning("Neuron SDK not found. Running in simulation mode.")
        return False


def compile_for_inferentia2(
    model_id: str,
    output_path: str,
    num_cores: int = 2,
    batch_size: int = 1,
    sequence_length: int = 4096,
    auto_cast_type: str = "bf16",
) -> bool:
    """
    Compile a HuggingFace model for Inferentia2.
    
    Args:
        model_id: HuggingFace model ID or path
        output_path: Output directory for compiled model
        num_cores: Number of NeuronCores to use
        batch_size: Batch size for compilation
        sequence_length: Maximum sequence length
        auto_cast_type: Data type (bf16, fp16, fp32)
    
    Returns:
        True if compilation succeeded, False otherwise
    """
    
    logger.info("=" * 60)
    logger.info("  Model Compilation for Inferentia2")
    logger.info("=" * 60)
    logger.info(f"  Model: {model_id}")
    logger.info(f"  Output: {output_path}")
    logger.info(f"  Config:")
    logger.info(f"    - Cores: {num_cores}")
    logger.info(f"    - Batch Size: {batch_size}")
    logger.info(f"    - Sequence Length: {sequence_length}")
    logger.info(f"    - Data Type: {auto_cast_type}")
    logger.info("=" * 60)
    
    # Create output directory
    os.makedirs(output_path, exist_ok=True)
    
    # Check if already compiled
    if os.path.exists(os.path.join(output_path, "config.json")):
        logger.info("Compiled model already exists. Use --force to recompile.")
        return True
    
    try:
        from optimum.neuron import NeuronModelForCausalLM
        from transformers import AutoTokenizer
        
        start_time = time.time()
        
        # Compilation parameters
        compiler_args = {
            "num_cores": num_cores,
            "auto_cast_type": auto_cast_type,
        }
        
        input_shapes = {
            "batch_size": batch_size,
            "sequence_length": sequence_length,
        }
        
        logger.info("Starting compilation (this may take 30-60 minutes)...")
        
        # Compile model
        model = NeuronModelForCausalLM.from_pretrained(
            model_id,
            export=True,
            **compiler_args,
            **input_shapes,
        )
        
        # Save compiled model
        logger.info(f"Saving compiled model to {output_path}...")
        model.save_pretrained(output_path)
        
        # Save tokenizer
        logger.info("Saving tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        tokenizer.save_pretrained(output_path)
        
        elapsed = time.time() - start_time
        logger.info(f"Compilation complete! Time: {elapsed/60:.1f} minutes")
        
        return True
        
    except ImportError as e:
        logger.error(f"Missing dependency: {e}")
        logger.info("Install with: pip install optimum-neuron transformers")
        return False
        
    except Exception as e:
        logger.error(f"Compilation failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def verify_compilation(model_path: str) -> bool:
    """
    Verify that a compiled model works correctly.
    
    Args:
        model_path: Path to the compiled model
    
    Returns:
        True if verification passed, False otherwise
    """
    
    logger.info("\nVerifying compiled model...")
    
    try:
        from optimum.neuron import NeuronModelForCausalLM
        from transformers import AutoTokenizer
        import torch
        
        # Load model
        model = NeuronModelForCausalLM.from_pretrained(model_path)
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        
        # Test generation
        test_prompt = "The capital of France is"
        logger.info(f"Test prompt: {test_prompt}")
        
        inputs = tokenizer(test_prompt, return_tensors="pt")
        
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=20,
                do_sample=False,
            )
        
        generated = tokenizer.decode(outputs[0], skip_special_tokens=True)
        logger.info(f"Generated: {generated}")
        
        logger.info("Verification PASSED!")
        return True
        
    except Exception as e:
        logger.error(f"Verification FAILED: {e}")
        return False


def download_model(model_id: str, output_path: str) -> bool:
    """
    Download model weights without compilation.
    
    Args:
        model_id: HuggingFace model ID
        output_path: Output directory
    
    Returns:
        True if download succeeded, False otherwise
    """
    
    logger.info(f"Downloading model: {model_id}")
    
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        
        os.makedirs(output_path, exist_ok=True)
        
        # Download model
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype="auto",
        )
        model.save_pretrained(output_path)
        
        # Download tokenizer
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        tokenizer.save_pretrained(output_path)
        
        logger.info(f"Model downloaded to {output_path}")
        return True
        
    except Exception as e:
        logger.error(f"Download failed: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(
        description="Compile models for AWS Inferentia2",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Compile Mistral 7B for Inferentia2
  python compile-model.py --model mistralai/Mistral-7B-v0.1 --output /models/mistral-neuron

  # Compile with custom settings
  python compile-model.py --model meta-llama/Llama-2-7b-hf --cores 2 --seq-length 2048

  # Verify an existing compilation
  python compile-model.py --verify-only --output /models/mistral-neuron

  # Download model without compilation
  python compile-model.py --download-only --model mistralai/Mistral-7B-v0.1 --output /models/mistral
        """,
    )
    
    parser.add_argument(
        "--model",
        type=str,
        default="mistralai/Mistral-7B-v0.1",
        help="HuggingFace model ID or path",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="./compiled-model",
        help="Output directory for compiled model",
    )
    parser.add_argument(
        "--cores",
        type=int,
        default=2,
        help="Number of NeuronCores (default: 2)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="Batch size for compilation (default: 1)",
    )
    parser.add_argument(
        "--seq-length",
        type=int,
        default=4096,
        help="Maximum sequence length (default: 4096)",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="bf16",
        choices=["bf16", "fp16", "fp32"],
        help="Data type for inference (default: bf16)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force recompilation even if output exists",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Only verify an existing compiled model",
    )
    parser.add_argument(
        "--download-only",
        action="store_true",
        help="Only download model without compilation",
    )
    parser.add_argument(
        "--skip-verify",
        action="store_true",
        help="Skip verification after compilation",
    )
    
    args = parser.parse_args()
    
    # Check Neuron SDK
    has_neuron = check_neuron_sdk()
    
    # Verify only
    if args.verify_only:
        if not os.path.exists(args.output):
            logger.error(f"Model not found at {args.output}")
            sys.exit(1)
        success = verify_compilation(args.output)
        sys.exit(0 if success else 1)
    
    # Download only
    if args.download_only:
        success = download_model(args.model, args.output)
        sys.exit(0 if success else 1)
    
    # Check for Neuron SDK
    if not has_neuron:
        logger.error("Neuron SDK is required for compilation.")
        logger.info("Please run this script on an Inferentia2 instance.")
        sys.exit(1)
    
    # Force recompilation
    if args.force and os.path.exists(args.output):
        import shutil
        logger.info(f"Removing existing compilation at {args.output}")
        shutil.rmtree(args.output)
    
    # Compile
    success = compile_for_inferentia2(
        model_id=args.model,
        output_path=args.output,
        num_cores=args.cores,
        batch_size=args.batch_size,
        sequence_length=args.seq_length,
        auto_cast_type=args.dtype,
    )
    
    if not success:
        sys.exit(1)
    
    # Verify
    if not args.skip_verify:
        verify_compilation(args.output)
    
    logger.info("\nDone!")


if __name__ == "__main__":
    main()

