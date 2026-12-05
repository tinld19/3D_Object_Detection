import torch


def select_device(requested: str | None = None) -> str:
    """Honour an explicit device, else prefer CUDA, then MPS, then CPU."""
    if requested:
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"
