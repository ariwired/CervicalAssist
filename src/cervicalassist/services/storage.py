"""Armazenamento em disco das imagens enviadas e dos mapas gerados."""

from __future__ import annotations

import io
from pathlib import Path

import cv2
import numpy as np
from matplotlib import colormaps
from numpy.typing import NDArray
from PIL import Image

COLORMAP = "viridis"
UInt8Array = NDArray[np.uint8]


class ArtifactStorage:
    """Guarda os envios pelo SHA-256 do conteúdo e os artefatos de cada análise em pasta própria."""

    def __init__(self, root: Path):
        self.root = root
        self.uploads = root / "uploads"
        self.analyses = root / "analyses"
        self.uploads.mkdir(parents=True, exist_ok=True)
        self.analyses.mkdir(parents=True, exist_ok=True)

    def upload_path(self, sha256: str) -> Path:
        """Caminho do envio com o hash dado."""
        return self.uploads / sha256

    def save_upload(self, sha256: str, content: bytes) -> None:
        """Grava o envio se ainda não existir um arquivo com o mesmo conteúdo."""
        path = self.upload_path(sha256)
        if not path.exists():
            path.write_bytes(content)

    def read_upload(self, sha256: str) -> bytes:
        """Lê o conteúdo de um envio."""
        return self.upload_path(sha256).read_bytes()

    def discard_upload(self, sha256: str) -> None:
        """Apaga o envio, se existir."""
        self.upload_path(sha256).unlink(missing_ok=True)

    def analysis_dir(self, analysis_id: str) -> Path:
        """Pasta dos artefatos da análise, criada se necessário."""
        path = self.analyses / analysis_id
        path.mkdir(parents=True, exist_ok=True)
        return path

    def save_rgb(self, analysis_id: str, name: str, pixels: UInt8Array) -> None:
        """Grava uma imagem da análise em PNG."""
        Image.fromarray(pixels).save(self.analysis_dir(analysis_id) / f"{name}.png")

    def save_heatmap(self, analysis_id: str, model: str, heatmap: NDArray[np.float32]) -> None:
        """Grava o mapa em tons de cinza, sem cor, para que a interface ajuste a opacidade."""
        scaled = np.clip(np.asarray(heatmap, dtype=np.float64), 0.0, 1.0)
        Image.fromarray((scaled * 255).round().astype(np.uint8), mode="L").save(
            self.analysis_dir(analysis_id) / f"heatmap_{model}.png"
        )

    def image_file(self, analysis_id: str, name: str) -> Path | None:
        """Caminho da imagem da análise ou None se ela não existir."""
        path = self.analyses / analysis_id / f"{name}.png"
        return path if path.is_file() else None

    def has_heatmap(self, analysis_id: str, model: str) -> bool:
        """Informa se o mapa do modelo foi gravado."""
        return (self.analyses / analysis_id / f"heatmap_{model}.png").is_file()

    def render_map(self, analysis_id: str, model: str, opacity: float, overlay: bool) -> bytes | None:
        """Renderiza o mapa de um modelo como PNG, puro ou sobreposto à entrada.

        O mapa em tons de cinza é colorido com escala perceptualmente uniforme
        e, no modo de sobreposição, misturado à imagem de entrada do modelo na
        opacidade pedida.
        """
        heat_path = self.analyses / analysis_id / f"heatmap_{model}.png"
        base_path = self.analyses / analysis_id / "model_input.png"
        if not heat_path.is_file() or not base_path.is_file():
            return None
        base = np.asarray(Image.open(base_path).convert("RGB"), dtype=np.float64)
        heat = np.asarray(Image.open(heat_path), dtype=np.float64) / 255.0
        if heat.shape != base.shape[:2]:
            heat = np.asarray(
                cv2.resize(heat, (base.shape[1], base.shape[0]), interpolation=cv2.INTER_LINEAR), dtype=np.float64
            )
        colored = colormaps[COLORMAP](heat)[:, :, :3] * 255.0
        alpha = float(np.clip(opacity, 0.0, 1.0))
        out = colored if not overlay else (1.0 - alpha) * base + alpha * colored
        buffer = io.BytesIO()
        Image.fromarray(out.round().astype(np.uint8)).save(buffer, format="PNG")
        return buffer.getvalue()
