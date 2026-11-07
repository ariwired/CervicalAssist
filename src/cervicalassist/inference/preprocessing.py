"""Pré-processamento fixo da IC: CLAHE → PadToSquare → Resize → Normalize."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from ..errors import PreprocessingError
from ..vision import PadToSquare, apply_clahe
from ..vision.clahe import TILE_GRID_SIZE


@dataclass(frozen=True)
class PreprocessingProfile:
    """Parâmetros de CLAHE associados a uma origem de dados.

    Attributes:
        name: Chave do perfil (``sipakmed`` ou ``herlev``).
        label: Nome exibido.
        clahe_clip_limit: Limite de contraste.
        clahe_tile_grid_size: Grade de *tiles* (fixa em 8×8).
        source: Origem do valor no código da IC.
    """

    name: str
    label: str
    clahe_clip_limit: float
    clahe_tile_grid_size: tuple[int, int]
    source: str


@dataclass
class PreprocessedImage:
    """Resultado do pré-processamento de uma imagem.

    Attributes:
        tensor: Entrada normalizada ``(3, H, W)``.
        original_square: Imagem original após padding e resize, sem CLAHE.
        model_input_rgb: Imagem efetivamente vista pelo modelo (com CLAHE),
            em ``uint8``.
        profile: Perfil aplicado.
        original_size: ``(largura, altura)`` da imagem recebida.
    """

    tensor: torch.Tensor
    original_square: np.ndarray
    model_input_rgb: np.ndarray
    profile: str
    original_size: tuple[int, int]


def _build_profiles(profiles_cfg: dict) -> dict[str, PreprocessingProfile]:
    profiles: dict[str, PreprocessingProfile] = {}
    for name, cfg in profiles_cfg.items():
        tile = tuple(cfg["clahe_tile_grid_size"])
        if tile != TILE_GRID_SIZE:
            raise PreprocessingError(
                f"Perfil '{name}': tileGridSize {tile} não suportado (original fixa {TILE_GRID_SIZE})."
            )
        profiles[name] = PreprocessingProfile(
            name=name,
            label=cfg.get("label", name),
            clahe_clip_limit=float(cfg["clahe_clip_limit"]),
            clahe_tile_grid_size=tile,
            source=cfg.get("source", "unknown"),
        )
    return profiles


class Preprocessor:
    """Reproduz o pré-processamento do treino a partir da imagem original.

    Na IC, o CLAHE foi aplicado offline antes do treino; aqui ele é aplicado
    em tempo de inferência, com o perfil informado. A imagem recebida deve
    ser a original: aplicar CLAHE duas vezes altera a entrada.

    Args:
        manifest: Manifest carregado (bloco ``preprocessing``).
    """

    def __init__(self, manifest: dict):
        pp = manifest["preprocessing"]
        self.image_size = int(pp["image_size"])
        self._geometric = transforms.Compose([
            PadToSquare(),
            transforms.Resize((self.image_size, self.image_size), antialias=True),
        ])
        self._to_tensor = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(pp["normalize_mean"], pp["normalize_std"]),
        ])
        self.profiles = _build_profiles(pp["profiles"])

    def get_profile(self, name: str) -> PreprocessingProfile:
        """Obtém o perfil ``name`` (sem distinção de caixa).

        Raises:
            PreprocessingError: Se o perfil não existir.
        """
        key = (name or "").strip().lower()
        if key not in self.profiles:
            raise PreprocessingError(
                f"Perfil desconhecido: {name!r}",
                user_message=f"Origem da imagem inválida. Opções: {', '.join(self.profiles)}.",
            )
        return self.profiles[key]

    def __call__(self, image: Image.Image, profile: str) -> PreprocessedImage:
        """Pré-processa ``image`` com o perfil ``profile``.

        Raises:
            PreprocessingError: Se o perfil for inválido, alguma etapa falhar
                ou o tensor resultante tiver forma ou valores inesperados.
        """
        prof = self.get_profile(profile)
        try:
            original_square = self._geometric(image)
            model_input = self._geometric(apply_clahe(image, clip_limit=prof.clahe_clip_limit))
            tensor = self._to_tensor(model_input)
        except Exception as exc:
            raise PreprocessingError(f"Falha no pré-processamento: {exc}") from exc
        self._validate_tensor(tensor)
        return PreprocessedImage(
            tensor=tensor,
            original_square=np.asarray(original_square, dtype=np.uint8).copy(),
            model_input_rgb=np.asarray(model_input, dtype=np.uint8).copy(),
            profile=prof.name,
            original_size=image.size,
        )

    def _validate_tensor(self, tensor: torch.Tensor) -> None:
        expected = (3, self.image_size, self.image_size)
        if tuple(tensor.shape) != expected or not bool(torch.isfinite(tensor).all()):
            raise PreprocessingError(
                f"Tensor inesperado: shape={tuple(tensor.shape)} (esperado {expected}) ou valores não finitos."
            )
