"""Localização, verificação e carregamento dos checkpoints descritos no manifesto."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import torch

from ..config import resolve_repo_path
from ..config.integrity import verify_sha256
from ..errors import IncompatibleCheckpointError, MissingArtifactError
from .checkpoints import load_state_dict
from .device import resolve_device
from .factory import build_model

logger = logging.getLogger("cervicalassist.models")


@dataclass
class LoadedModel:
    """Rede pronta para inferência, com a origem e o hash do seu checkpoint."""

    key: str
    display_name: str
    arch_key: str
    module: torch.nn.Module
    checkpoint_path: Path
    checkpoint_sha256: str = ""


class ModelRepository:
    """Carrega os modelos-base do manifesto, um a um, com o hash conferido antes da leitura."""

    def __init__(self, manifest: dict, device: torch.device | None = None):
        self.manifest = manifest
        self.device = device or resolve_device()
        self.class_order: list[str] = list(manifest["class_order"])
        self.image_size: int = int(manifest["preprocessing"]["image_size"])

    def checkpoint_status(self) -> dict[str, dict]:
        """Informa, por modelo, o checkpoint encontrado e os caminhos procurados."""
        status = {}
        for key, cfg in self.manifest["base_models"].items():
            candidates = [resolve_repo_path(p) for p in cfg["checkpoint_candidates"]]
            found = next((p for p in candidates if p.is_file()), None)
            status[key] = {"found": found, "candidates": candidates}
        return status

    def missing_checkpoints(self) -> list[str]:
        """Lista os caminhos dos modelos sem checkpoint no disco."""
        return [
            " | ".join(str(c) for c in st["candidates"])
            for st in self.checkpoint_status().values()
            if st["found"] is None
        ]

    def load_all(self) -> dict[str, LoadedModel]:
        """Carrega todos os modelos ou levanta MissingArtifactError com a lista do que falta."""
        missing = self.missing_checkpoints()
        if missing:
            raise MissingArtifactError(missing)
        status = self.checkpoint_status()
        return {
            key: self._load_one(cfg, key, status[key]["found"]) for key, cfg in self.manifest["base_models"].items()
        }

    def _load_one(self, cfg: dict, key: str, path: Path) -> LoadedModel:
        n = len(self.class_order)
        digest = verify_sha256(path, cfg.get("checkpoint_sha256"), cfg["display_name"])
        model = build_model(cfg["arch_key"], num_classes=n, pretrained=False)
        self._apply_checkpoint(model, cfg, path)
        model = model.to(self.device)
        model.eval()
        self._sanity_forward(key, model, cfg["display_name"])
        logger.info("Modelo %s carregado de %s em %s", key, path, self.device)
        return LoadedModel(
            key=key,
            display_name=cfg["display_name"],
            arch_key=cfg["arch_key"],
            module=model,
            checkpoint_path=path,
            checkpoint_sha256=digest,
        )

    def _apply_checkpoint(self, model: torch.nn.Module, cfg: dict, path: Path) -> None:
        n = len(self.class_order)
        state = load_state_dict(path)
        try:
            model.load_state_dict(state, strict=True)
        except RuntimeError as exc:
            raise IncompatibleCheckpointError(
                f"{path} incompatível com {cfg['arch_key']} ({n} classes): {str(exc)[:600]}",
                user_message=(
                    f"O checkpoint {path.name} é incompatível com a arquitetura {cfg['display_name']} ({n} classes)."
                ),
            ) from exc

    def _sanity_forward(self, key: str, model: torch.nn.Module, display: str) -> None:
        """Passa uma imagem vazia pela rede e confere a dimensão da saída."""
        x = torch.zeros(1, 3, self.image_size, self.image_size, device=self.device)
        with torch.no_grad():
            out = model(x)
        if tuple(out.shape) != (1, len(self.class_order)):
            raise IncompatibleCheckpointError(
                f"{key}: saída {tuple(out.shape)} (esperado (1, {len(self.class_order)}))",
                user_message=f"{display} produziu saída com dimensão inesperada.",
            )
