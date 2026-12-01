import gc
import torch


def get_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.xpu.is_available():
        return "xpu"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def free_device_memory(device: str):
    """Release cached memory after a model is unloaded."""
    if device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_max_memory_allocated()
    if device == "xpu":
        torch.xpu.empty_cache()
        torch.xpu.reset_accumulated_memory_stats()
        torch.xpu.reset_peak_memory_stats()
    gc.collect()
