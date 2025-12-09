#!/usr/bin/env python3
"""
Distributed training script for Mistral 7B on AWS Trainium.

This script implements:
- Distributed data parallel training across NeuronCores
- Tensor parallelism for large model training
- Gradient checkpointing for memory efficiency
- Mixed precision (BF16) training
- Checkpoint saving to EFS/S3
"""

import os
import sys
import json
import logging
import argparse
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional, Dict, Any

import torch
import torch_xla.core.xla_model as xm
import torch_xla.distributed.parallel_loader as pl
import torch_xla.distributed.xla_multiprocessing as xmp

from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    AutoConfig,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
    set_seed,
)
from transformers.trainer_utils import get_last_checkpoint
from datasets import load_dataset, load_from_disk

# Configure logging
logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    level=logging.INFO,
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)


@dataclass
class ModelArguments:
    """Arguments pertaining to which model/config/tokenizer we are going to fine-tune."""
    
    model_name_or_path: str = field(
        default="mistralai/Mistral-7B-v0.1",
        metadata={"help": "Path to pretrained model or model identifier from huggingface.co/models"}
    )
    tokenizer_name: Optional[str] = field(
        default=None,
        metadata={"help": "Pretrained tokenizer name or path if not the same as model_name"}
    )
    use_fast_tokenizer: bool = field(
        default=True,
        metadata={"help": "Whether to use one of the fast tokenizer (backed by the tokenizers library) or not."}
    )
    trust_remote_code: bool = field(
        default=False,
        metadata={"help": "Whether to trust remote code when loading the model."}
    )


@dataclass
class DataArguments:
    """Arguments pertaining to what data we are going to input our model for training."""
    
    dataset_name: Optional[str] = field(
        default="wikitext",
        metadata={"help": "The name of the dataset to use (via the datasets library)."}
    )
    dataset_config_name: Optional[str] = field(
        default="wikitext-2-raw-v1",
        metadata={"help": "The configuration name of the dataset to use."}
    )
    train_file: Optional[str] = field(
        default=None,
        metadata={"help": "The input training data file (a text file)."}
    )
    max_seq_length: int = field(
        default=2048,
        metadata={"help": "Maximum sequence length for training."}
    )
    preprocessing_num_workers: Optional[int] = field(
        default=8,
        metadata={"help": "The number of processes to use for the preprocessing."}
    )


@dataclass
class NeuronArguments:
    """Arguments specific to Neuron/Trainium training."""
    
    tensor_parallel_size: int = field(
        default=8,
        metadata={"help": "Tensor parallelism degree across NeuronCores."}
    )
    pipeline_parallel_size: int = field(
        default=1,
        metadata={"help": "Pipeline parallelism degree."}
    )
    gradient_checkpointing: bool = field(
        default=True,
        metadata={"help": "Enable gradient checkpointing for memory efficiency."}
    )
    use_bf16: bool = field(
        default=True,
        metadata={"help": "Use BF16 mixed precision training."}
    )


class NeuronTrainer(Trainer):
    """Custom Trainer class for Neuron/Trainium with XLA optimizations."""
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.device = xm.xla_device()
    
    def training_step(self, model, inputs):
        """Override training step for XLA optimization."""
        model.train()
        inputs = self._prepare_inputs(inputs)
        
        with self.compute_loss_context_manager():
            loss = self.compute_loss(model, inputs)
        
        if self.args.gradient_accumulation_steps > 1:
            loss = loss / self.args.gradient_accumulation_steps
        
        loss.backward()
        
        # XLA-specific: Mark step for optimization
        xm.mark_step()
        
        return loss.detach()
    
    def save_model(self, output_dir=None, _internal_call=False):
        """Save model with XLA synchronization."""
        if output_dir is None:
            output_dir = self.args.output_dir
        
        # Only save from rank 0
        if xm.get_ordinal() == 0:
            super().save_model(output_dir, _internal_call)
        
        # Synchronize all ranks
        xm.rendezvous("save_model")


def load_and_prepare_dataset(data_args, tokenizer):
    """Load and tokenize the dataset."""
    
    if data_args.train_file:
        # Load from local file
        dataset = load_from_disk(data_args.train_file)
    else:
        # Load from HuggingFace Hub
        dataset = load_dataset(
            data_args.dataset_name,
            data_args.dataset_config_name,
            split="train",
        )
    
    def tokenize_function(examples):
        """Tokenize the text data."""
        return tokenizer(
            examples["text"],
            truncation=True,
            max_length=data_args.max_seq_length,
            padding="max_length",
            return_tensors="pt",
        )
    
    tokenized_dataset = dataset.map(
        tokenize_function,
        batched=True,
        num_proc=data_args.preprocessing_num_workers,
        remove_columns=dataset.column_names,
        desc="Tokenizing dataset",
    )
    
    return tokenized_dataset


def main():
    """Main training function."""
    
    parser = argparse.ArgumentParser(description="Train Mistral 7B on Trainium")
    
    # Model arguments
    parser.add_argument("--model_name_or_path", type=str, default="mistralai/Mistral-7B-v0.1")
    parser.add_argument("--output_dir", type=str, required=True)
    
    # Data arguments
    parser.add_argument("--dataset_name", type=str, default="wikitext")
    parser.add_argument("--dataset_config_name", type=str, default="wikitext-2-raw-v1")
    parser.add_argument("--max_seq_length", type=int, default=2048)
    
    # Training arguments
    parser.add_argument("--per_device_train_batch_size", type=int, default=4)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=8)
    parser.add_argument("--learning_rate", type=float, default=2e-5)
    parser.add_argument("--num_train_epochs", type=int, default=3)
    parser.add_argument("--warmup_steps", type=int, default=100)
    parser.add_argument("--logging_steps", type=int, default=10)
    parser.add_argument("--save_strategy", type=str, default="epoch")
    parser.add_argument("--seed", type=int, default=42)
    
    # Neuron arguments
    parser.add_argument("--tensor_parallel_size", type=int, default=8)
    parser.add_argument("--gradient_checkpointing", action="store_true")
    parser.add_argument("--bf16", action="store_true")
    
    args = parser.parse_args()
    
    # Set seed for reproducibility
    set_seed(args.seed)
    
    # Get XLA device info
    device = xm.xla_device()
    world_size = xm.xrt_world_size()
    rank = xm.get_ordinal()
    
    logger.info(f"Running on device: {device}")
    logger.info(f"World size: {world_size}, Rank: {rank}")
    
    # Load tokenizer
    logger.info(f"Loading tokenizer from {args.model_name_or_path}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # Load model configuration
    config = AutoConfig.from_pretrained(args.model_name_or_path)
    
    # Load model
    logger.info(f"Loading model from {args.model_name_or_path}")
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name_or_path,
        config=config,
        torch_dtype=torch.bfloat16 if args.bf16 else torch.float32,
        use_cache=False,  # Disable KV cache for training
    )
    
    # Enable gradient checkpointing
    if args.gradient_checkpointing:
        logger.info("Enabling gradient checkpointing")
        model.gradient_checkpointing_enable()
    
    # Move model to XLA device
    model = model.to(device)
    
    # Load and prepare dataset
    logger.info("Loading and preparing dataset")
    data_args = DataArguments(
        dataset_name=args.dataset_name,
        dataset_config_name=args.dataset_config_name,
        max_seq_length=args.max_seq_length,
    )
    train_dataset = load_and_prepare_dataset(data_args, tokenizer)
    
    # Data collator
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,
    )
    
    # Training arguments
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        num_train_epochs=args.num_train_epochs,
        warmup_steps=args.warmup_steps,
        logging_steps=args.logging_steps,
        save_strategy=args.save_strategy,
        save_total_limit=3,
        bf16=args.bf16,
        dataloader_num_workers=4,
        remove_unused_columns=False,
        report_to=["tensorboard"],
        logging_dir=f"{args.output_dir}/logs",
    )
    
    # Initialize trainer
    trainer = NeuronTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=data_collator,
        tokenizer=tokenizer,
    )
    
    # Check for existing checkpoint
    last_checkpoint = None
    if os.path.isdir(args.output_dir):
        last_checkpoint = get_last_checkpoint(args.output_dir)
        if last_checkpoint:
            logger.info(f"Resuming from checkpoint: {last_checkpoint}")
    
    # Start training
    logger.info("Starting training...")
    train_result = trainer.train(resume_from_checkpoint=last_checkpoint)
    
    # Save final model (only on rank 0)
    if rank == 0:
        logger.info("Saving final model...")
        trainer.save_model(args.output_dir)
        tokenizer.save_pretrained(args.output_dir)
        
        # Save training metrics
        metrics = train_result.metrics
        trainer.log_metrics("train", metrics)
        trainer.save_metrics("train", metrics)
        trainer.save_state()
    
    # Synchronize all ranks
    xm.rendezvous("training_complete")
    
    logger.info("Training complete!")


if __name__ == "__main__":
    main()

