"""
Distributed training utilities for Trainium.
"""

import os
import torch
import torch_xla.core.xla_model as xm
import torch_xla.distributed.xla_multiprocessing as xmp


def get_world_size():
    """Get the total number of distributed processes."""
    return xm.xrt_world_size()


def get_rank():
    """Get the rank of the current process."""
    return xm.get_ordinal()


def is_main_process():
    """Check if this is the main process (rank 0)."""
    return get_rank() == 0


def barrier():
    """Synchronize all processes."""
    xm.rendezvous("barrier")


def all_reduce(tensor, reduce_op="sum"):
    """All-reduce a tensor across all processes."""
    if reduce_op == "sum":
        return xm.all_reduce(xm.REDUCE_SUM, tensor)
    elif reduce_op == "mean":
        tensor = xm.all_reduce(xm.REDUCE_SUM, tensor)
        return tensor / get_world_size()
    else:
        raise ValueError(f"Unknown reduce operation: {reduce_op}")


def broadcast(tensor, src=0):
    """Broadcast a tensor from source rank to all processes."""
    return xm.all_reduce(xm.REDUCE_SUM, tensor * (1 if get_rank() == src else 0))


def setup_distributed():
    """Set up distributed training environment."""
    # Set environment variables for distributed training
    os.environ["MASTER_ADDR"] = os.environ.get("MASTER_ADDR", "localhost")
    os.environ["MASTER_PORT"] = os.environ.get("MASTER_PORT", "29500")
    
    # Get device
    device = xm.xla_device()
    
    # Log distributed info
    if is_main_process():
        print(f"Distributed training initialized:")
        print(f"  World size: {get_world_size()}")
        print(f"  Device: {device}")
    
    return device


def cleanup_distributed():
    """Clean up distributed training resources."""
    barrier()

