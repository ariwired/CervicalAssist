from __future__ import annotations

import logging

import torch

logger = logging.getLogger("cervicalassist.models")


def resolve_device(preferred: str | None = None) -> torch.device:
    if preferred != "cpu" and torch.cuda.is_available():
        try:
            torch.zeros(1, device="cuda")
            return torch.device("cuda")
        except Exception as exc:
            logger.warning("CUDA reportada como disponível, mas inutilizável (%s). Usando CPU.", exc)
    return torch.device("cpu")


def describe_device(device: torch.device) -> str:
    if device.type == "cuda":
        try:
            return f"NVIDIA GPU ({torch.cuda.get_device_name(0)})"
        except Exception:
            return "NVIDIA GPU"
    return "CPU"
