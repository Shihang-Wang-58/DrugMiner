"""
GPU utilities for automatic device selection and memory management.
"""

import os
import logging
from typing import Optional, Tuple, List, Dict
import torch

logger = logging.getLogger(__name__)


def get_gpu_memory_info() -> List[Dict]:
    """
    Get memory information for all available GPUs.
    
    Returns:
        List of dicts with gpu_id, total, used, free memory in GB
    """
    if not torch.cuda.is_available():
        return []
    
    gpu_info = []
    for i in range(torch.cuda.device_count()):
        try:
            # First try to get device properties without switching device
            props = torch.cuda.get_device_properties(i)
            total = props.total_memory / (1024**3)  # Convert to GB
            
            # Try to get memory info without setting device (safer approach)
            try:
                free, total_bytes = torch.cuda.mem_get_info(i)
                free_gb = free / (1024**3)
                used_gb = (total_bytes - free) / (1024**3)
            except RuntimeError as e:
                # GPU might be busy or in exclusive mode
                if "busy" in str(e).lower() or "unavailable" in str(e).lower():
                    logger.warning(f"GPU {i} ({props.name}) is busy or in exclusive mode, skipping")
                    continue
                # Fallback: estimate based on total memory
                used_gb = 0
                free_gb = total
            
            gpu_info.append({
                "gpu_id": i,
                "name": props.name,
                "total_gb": round(total, 2),
                "used_gb": round(used_gb, 2),
                "free_gb": round(free_gb, 2),
                "utilization_pct": round((used_gb / total) * 100, 1) if total > 0 else 0
            })
        except RuntimeError as e:
            # Handle CUDA errors gracefully
            error_msg = str(e).lower()
            if "busy" in error_msg or "unavailable" in error_msg:
                logger.warning(f"GPU {i} is busy or unavailable, skipping")
            else:
                logger.warning(f"Failed to get info for GPU {i}: {e}")
            continue
        except Exception as e:
            logger.warning(f"Failed to get info for GPU {i}: {e}")
            continue
    
    return gpu_info


def select_best_gpu(min_free_memory_gb: float = 4.0) -> Optional[int]:
    """
    Automatically select the best GPU based on free memory.
    
    Args:
        min_free_memory_gb: Minimum free memory required in GB
        
    Returns:
        GPU device ID, or None if no suitable GPU found
    """
    if not torch.cuda.is_available():
        logger.info("CUDA not available, using CPU")
        return None
    
    gpu_info = get_gpu_memory_info()
    
    if not gpu_info:
        logger.warning("No GPU info available")
        return 0  # Default to first GPU
    
    # Sort by free memory (descending)
    sorted_gpus = sorted(gpu_info, key=lambda x: x["free_gb"], reverse=True)
    
    # Log GPU status
    logger.info("GPU Status:")
    for gpu in sorted_gpus:
        logger.info(f"  GPU {gpu['gpu_id']} ({gpu['name']}): "
                   f"{gpu['free_gb']:.1f}GB free / {gpu['total_gb']:.1f}GB total "
                   f"({gpu['utilization_pct']:.0f}% used)")
    
    # Select GPU with most free memory that meets minimum requirement
    for gpu in sorted_gpus:
        if gpu["free_gb"] >= min_free_memory_gb:
            selected = gpu["gpu_id"]
            logger.info(f"Selected GPU {selected} with {gpu['free_gb']:.1f}GB free memory")
            return selected
    
    # If no GPU meets minimum, use the one with most free memory
    if sorted_gpus:
        best = sorted_gpus[0]
        logger.warning(f"No GPU has {min_free_memory_gb}GB free memory. "
                      f"Using GPU {best['gpu_id']} with {best['free_gb']:.1f}GB free")
        return best["gpu_id"]
    
    return 0


def set_optimal_device(min_free_memory_gb: float = 4.0) -> torch.device:
    """
    Set and return the optimal device for computation.
    
    This function automatically selects the best GPU and sets
    CUDA_VISIBLE_DEVICES accordingly.
    
    Args:
        min_free_memory_gb: Minimum free memory required in GB
        
    Returns:
        torch.device object for the selected device
    """
    if not torch.cuda.is_available():
        logger.info("CUDA not available, using CPU")
        return torch.device("cpu")
    
    # Check if user has explicitly set CUDA_VISIBLE_DEVICES
    if os.environ.get("CUDA_VISIBLE_DEVICES"):
        logger.info(f"Using user-specified CUDA_VISIBLE_DEVICES={os.environ['CUDA_VISIBLE_DEVICES']}")
        return torch.device("cuda:0")
    
    gpu_id = select_best_gpu(min_free_memory_gb)
    
    if gpu_id is not None:
        # Set the device
        torch.cuda.set_device(gpu_id)
        device = torch.device(f"cuda:{gpu_id}")
        logger.info(f"Set device to cuda:{gpu_id}")
        return device
    
    return torch.device("cpu")


def get_device_string(min_free_memory_gb: float = 4.0) -> str:
    """
    Get device string for use in model configuration.
    
    Args:
        min_free_memory_gb: Minimum free memory required
        
    Returns:
        Device string like "cuda:0", "cuda:1", or "cpu"
    """
    if not torch.cuda.is_available():
        return "cpu"
    
    gpu_id = select_best_gpu(min_free_memory_gb)
    
    if gpu_id is not None:
        return f"cuda:{gpu_id}"
    
    return "cpu"


def clear_gpu_memory(device_id: Optional[int] = None):
    """
    Clear GPU memory cache.
    
    Args:
        device_id: Specific GPU to clear, or None for all
    """
    if not torch.cuda.is_available():
        return
    
    if device_id is not None:
        torch.cuda.set_device(device_id)
        torch.cuda.empty_cache()
        logger.info(f"Cleared cache on GPU {device_id}")
    else:
        for i in range(torch.cuda.device_count()):
            torch.cuda.set_device(i)
            torch.cuda.empty_cache()
        logger.info("Cleared cache on all GPUs")


# Global device cache
_cached_device: Optional[torch.device] = None


def get_device(force_reselect: bool = False, min_free_memory_gb: float = 4.0) -> torch.device:
    """
    Get the optimal device, with caching.
    
    Args:
        force_reselect: Force re-evaluation of device selection
        min_free_memory_gb: Minimum free memory required
        
    Returns:
        torch.device object
    """
    global _cached_device
    
    if _cached_device is None or force_reselect:
        _cached_device = set_optimal_device(min_free_memory_gb)
    
    return _cached_device
