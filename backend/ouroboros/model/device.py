"""
Device management for Ouroboros models.
Auto-detects CUDA availability and provides a consistent device reference.

NOTE: GPU selection should be done BEFORE importing this module by setting
CUDA_VISIBLE_DEVICES environment variable. See run_api.py for implementation.
"""

import sys
import os
import torch

# Auto-detect device
# If CUDA_VISIBLE_DEVICES is set (by run_api.py), cuda:0 will be the selected GPU
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Check if torch.compile is supported (not on Windows)
COMPILE_SUPPORTED = sys.platform != 'win32'

def get_device():
    """Return the current device."""
    return DEVICE

def is_cuda_available():
    """Check if CUDA is available."""
    return torch.cuda.is_available()

def to_device(tensor_or_module):
    """Move tensor or module to the current device."""
    return tensor_or_module.to(DEVICE)

def empty_cache():
    """Empty CUDA cache if available, otherwise no-op."""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

def maybe_compile(model):
    """Compile model if supported, otherwise return as-is."""
    if COMPILE_SUPPORTED:
        return torch.compile(model)
    return model

def load_state_dict_compat(model, state_dict_path, strict=True):
    """
    Load state dict with compatibility for compiled models.
    Handles the _orig_mod prefix that torch.compile adds to state dict keys.
    Also handles CPU/GPU compatibility via map_location.
    """
    state_dict = torch.load(state_dict_path, map_location=DEVICE)
    
    # Check if state dict has _orig_mod prefix (from compiled models)
    has_orig_mod = any('_orig_mod' in k for k in state_dict.keys())
    model_has_orig_mod = any('_orig_mod' in k for k in model.state_dict().keys())
    
    if has_orig_mod and not model_has_orig_mod:
        # Remove _orig_mod prefix from state dict keys
        new_state_dict = {}
        for k, v in state_dict.items():
            new_key = k.replace('._orig_mod', '')
            new_state_dict[new_key] = v
        state_dict = new_state_dict
    elif not has_orig_mod and model_has_orig_mod:
        # Add _orig_mod prefix to state dict keys
        new_state_dict = {}
        for k, v in state_dict.items():
            # Find where to insert _orig_mod
            parts = k.split('.')
            for i, part in enumerate(parts):
                if part.isdigit() or part in ['weight', 'bias', 'running_mean', 'running_var', 'num_batches_tracked']:
                    continue
                if i > 0:
                    parts.insert(i, '_orig_mod')
                    break
            new_key = '.'.join(parts)
            new_state_dict[new_key] = v
        state_dict = new_state_dict
    
    model.load_state_dict(state_dict, strict=strict)
    return model


def load_weights(path):
    """
    Load model weights with automatic device mapping.
    
    Args:
        path: Path to the .pt file
        
    Returns:
        State dict loaded on the correct device
    """
    return torch.load(path, map_location=DEVICE)


# Print device info at module load
if DEVICE.type == 'cuda':
    try:
        gpu_name = torch.cuda.get_device_name(0)
        print(f"🚀 Ouroboros using device: {DEVICE} ({gpu_name})")
    except:
        print(f"🚀 Ouroboros using device: {DEVICE}")
else:
    print(f"Ouroboros using device: {DEVICE}")
