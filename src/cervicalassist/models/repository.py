"""Localização, verificação e carga dos checkpoints dos modelos-base."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import torch

from ..config import resolve_repo_path, verify_sha256
from ..errors import IncompatibleCheckpointError, MissingArtifactError
from .checkpoints import load_state_dict
from .device import resolve_device
from .factory import build_model

logger = logging.getLogger("cervicalassist.models")


@dataclass
class LoadedModel:
    """Modelo-base pronto para inferência.

    Attributes:
        key: Chave em ``manifest["base_models"]`` (por exemplo ``vit_b16``).
        display_name: Nome exibido na interface.
        arch_key: Chave da arquitetura no registro de ``factory``.
        module: Rede em modo ``eval``, já no dispositivo de execução.
        checkpoint_path: Arquivo de onde os pesos foram lidos.
        checkpoint_sha256: SHA-256 calculado do checkpoint.
    """

    key: str
    display_name: str
    arch_key: str
    module: torch.nn.Module
    checkpoint_path: Path
    checkpoint_sha256: str


class ModelRepository:
    """Resolve e carrega os checkpoints declarados no manifest.

    A carga é estrita em quatro pontos: o arquivo precisa existir, o SHA-256
    precisa coincidir com o registrado (quando registrado), o ``state_dict``
    precisa casar exatamente com a arquitetura e um *forward* de sanidade
    precisa produzir ``(1, n_classes)``.

    Args:
        manifest: Manifest carregado por ``load_manifest``.
        device: Dispositivo de execução. Padrão: ``resolve_device()``.
    """

    def __init__(self, manifest: dict, device: torch.device | None = None):
        self.manifest = manifest
        self.device = device or resolve_device()
        self.class_order: list[str] = list(manifest["class_order"])
        self.image_size: int = int(manifest["preprocessing"]["image_size"])

    def checkpoint_status(self) -> dict[str, dict]:
        """Situação de cada checkpoint, sem carregá-lo.

        Returns:
            Para cada modelo: ``found`` (primeiro candidato existente ou
            ``None``), ``candidates`` (todos os caminhos) e
            ``expected_sha256`` (valor registrado ou ``None``).
        """
        status = {}
        for key, cfg in self.manifest["base_models"].items():
            candidates = [resolve_repo_path(p) for p in cfg["checkpoint_candidates"]]
            found = next((p for p in candidates if p.is_file()), None)
            status[key] = {
                "found": found,
                "candidates": candidates,
                "expected_sha256": cfg.get("checkpoint_sha256"),
            }
        return status

    def missing_checkpoints(self) -> list[str]:
        """Descreve os modelos sem nenhum checkpoint candidato existente."""
        return [
            " | ".join(str(c) for c in st["candidates"])
            for st in self.checkpoint_status().values()
            if st["found"] is None
        ]

    def load_all(self) -> dict[str, LoadedModel]:
        """Carrega todos os modelos-base declarados.

        Returns:
            Mapeamento ``key -> LoadedModel`` na ordem do manifest.

        Raises:
            MissingArtifactError: Se algum checkpoint não existir.
            IntegrityError: Se algum SHA-256 divergir do registrado.
            IncompatibleCheckpointError: Se algum checkpoint não casar com a
                arquitetura ou produzir saída de forma inesperada.
        """
        missing = self.missing_checkpoints()
        if missing:
            raise MissingArtifactError(missing)
        status = self.checkpoint_status()
        return {
            key: self._load_one(cfg, key, status[key]["found"])
            for key, cfg in self.manifest["base_models"].items()
        }

    def _load_one(self, cfg: dict, key: str, path: Path) -> LoadedModel:
        digest = verify_sha256(path, cfg.get("checkpoint_sha256"))
        if not cfg.get("checkpoint_sha256"):
            logger.warning("Checkpoint %s sem SHA-256 registrado no manifest; integridade não verificada.", path)
        model = build_model(cfg["arch_key"], num_classes=len(self.class_order), pretrained=False)
        self._apply_checkpoint(model, cfg, path)
        model = model.to(self.device)
        model.eval()
        self._sanity_forward(key, model, cfg["display_name"])
        logger.info("Modelo %s carregado de %s em %s (sha256 %s)", key, path, self.device, digest[:12])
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
                    f"O checkpoint {path.name} é incompatível com a arquitetura "
                    f"{cfg['display_name']} ({n} classes)."
                ),
            ) from exc

    def _sanity_forward(self, key: str, model: torch.nn.Module, display: str) -> None:
        x = torch.zeros(1, 3, self.image_size, self.image_size, device=self.device)
        with torch.no_grad():
            out = model(x)
        if tuple(out.shape) != (1, len(self.class_order)):
            raise IncompatibleCheckpointError(
                f"{key}: saída {tuple(out.shape)} (esperado (1, {len(self.class_order)}))",
                user_message=f"{display} produziu saída com dimensão inesperada.",
            )
