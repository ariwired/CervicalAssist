"""Modelos-base: registro de arquiteturas, checkpoints, dispositivo e repositório."""

from .checkpoints import load_state_dict
from .device import describe_device, resolve_device
from .factory import available_models, build_model
from .repository import LoadedModel, ModelRepository

__all__ = [
    "LoadedModel",
    "ModelRepository",
    "available_models",
    "build_model",
    "describe_device",
    "load_state_dict",
    "resolve_device",
]
