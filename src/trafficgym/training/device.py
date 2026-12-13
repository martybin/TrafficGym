"""Shared explicit CPU/CUDA selection for optional learners."""

import torch


def select_device(requested: str) -> torch.device:
    if requested not in ("cpu", "cuda", "auto"):
        raise ValueError("device must be cpu, cuda, or auto")
    if requested == "cpu":
        return torch.device("cpu")
    try:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable in this PyTorch installation")
        torch.ones(1, device="cuda").add(1).item()
        return torch.device("cuda")
    except RuntimeError:
        if requested == "cuda":
            raise
        return torch.device("cpu")
