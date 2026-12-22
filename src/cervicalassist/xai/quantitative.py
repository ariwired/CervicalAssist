"""Medidas de avaliação dos mapas: sanidade, concentração na célula e fidelidade.

RANDOMIZATION_STAGES lista, por arquitetura, os estágios reinicializados do topo para a entrada.
"""

from __future__ import annotations

import copy
from collections.abc import Iterator, Sequence

import cv2
import numpy as np
import torch
from numpy.typing import NDArray
from scipy.stats import spearmanr

FloatMap = NDArray[np.float64]
BoolMask = NDArray[np.bool_]

RANDOMIZATION_STAGES: dict[str, tuple[tuple[str, ...], ...]] = {
    "resnet50": (("fc",), ("layer4",), ("layer3",), ("layer2",), ("layer1",), ("conv1", "bn1")),
    "efficientnet": (
        ("classifier",),
        ("features.8",),
        ("features.6", "features.7"),
        ("features.4", "features.5"),
        ("features.2", "features.3"),
        ("features.0", "features.1"),
    ),
    "vit": (
        ("heads",),
        ("encoder.layers.encoder_layer_9", "encoder.layers.encoder_layer_10", "encoder.layers.encoder_layer_11"),
        ("encoder.layers.encoder_layer_6", "encoder.layers.encoder_layer_7", "encoder.layers.encoder_layer_8"),
        ("encoder.layers.encoder_layer_3", "encoder.layers.encoder_layer_4", "encoder.layers.encoder_layer_5"),
        ("encoder.layers.encoder_layer_0", "encoder.layers.encoder_layer_1", "encoder.layers.encoder_layer_2"),
        ("conv_proj",),
    ),
}


def spearman(a: FloatMap, b: FloatMap) -> float:
    """Correlação de postos entre dois mapas; NaN se um deles for constante."""
    x, y = np.asarray(a).ravel(), np.asarray(b).ravel()
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return float("nan")
    return float(spearmanr(x, y).statistic)


def ssim(a: FloatMap, b: FloatMap, data_range: float = 1.0) -> float:
    """Índice de similaridade estrutural médio entre dois mapas.

    Segue a formulação usual com janela gaussiana 11 por 11 e desvio 1,5, com
    as constantes derivadas da amplitude dos dados.
    """
    x = np.asarray(a, dtype=np.float64)
    y = np.asarray(b, dtype=np.float64)
    c1, c2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2

    def blur(v: FloatMap) -> FloatMap:
        return np.asarray(cv2.GaussianBlur(v, (11, 11), 1.5), dtype=np.float64)

    mu_x, mu_y = blur(x), blur(y)
    var_x = blur(x * x) - mu_x**2
    var_y = blur(y * y) - mu_y**2
    cov = blur(x * y) - mu_x * mu_y
    score = ((2 * mu_x * mu_y + c1) * (2 * cov + c2)) / ((mu_x**2 + mu_y**2 + c1) * (var_x + var_y + c2))
    return float(score.mean())


def polygon_mask(points: NDArray[np.float64], width: int, height: int, size: int = 224) -> BoolMask:
    """Máscara de um contorno no espaço de entrada do modelo.

    Aplica a mesma geometria do pré-processamento: a imagem é centrada em um
    quadrado do lado maior e redimensionada. A faixa preenchida por reflexão
    fica fora da máscara.
    """
    side = max(width, height)
    offset = np.array([(side - width) // 2, (side - height) // 2], dtype=np.float64)
    scaled = (np.asarray(points, dtype=np.float64) + offset) * (size / side)
    mask = np.zeros((size, size), dtype=np.uint8)
    cv2.fillPoly(mask, [np.round(scaled).astype(np.int32)], 1)
    return mask.astype(bool)


def energy_fraction(heatmap: FloatMap, mask: BoolMask) -> float:
    """Fração da energia positiva do mapa dentro da máscara; NaN se o mapa for nulo."""
    h = np.clip(np.asarray(heatmap, dtype=np.float64), 0.0, None)
    total = h.sum()
    return float(h[mask].sum() / total) if total > 0 else float("nan")


def pointing_hit(heatmap: FloatMap, mask: BoolMask) -> float:
    """Vale 1 se o pico do mapa cai dentro da máscara e 0 se não cai."""
    h = np.asarray(heatmap, dtype=np.float64)
    peak = np.unravel_index(int(np.argmax(h)), h.shape)
    return float(mask[peak])


def peak_distance_to_center(heatmap: FloatMap) -> float:
    """Distância do pico do mapa ao centro, como fração do lado da imagem."""
    h = np.asarray(heatmap, dtype=np.float64)
    row, col = np.unravel_index(int(np.argmax(h)), h.shape)
    center = (h.shape[0] - 1) / 2.0
    return float(np.hypot(row - center, col - center) / h.shape[0])


def uniform_map(size: int = 224) -> FloatMap:
    """Mapa de referência sem informação, com o mesmo valor em toda a imagem."""
    return np.ones((size, size), dtype=np.float64)


def centered_gaussian(size: int = 224, sigma_fraction: float = 1 / 6) -> FloatMap:
    """Mapa de referência que só codifica a posição central da célula."""
    axis = np.arange(size, dtype=np.float64) - (size - 1) / 2.0
    yy, xx = np.meshgrid(axis, axis, indexing="ij")
    return np.asarray(np.exp(-(xx**2 + yy**2) / (2 * (size * sigma_fraction) ** 2)), dtype=np.float64)


def block_ranking(heatmap: FloatMap, grid: int = 14) -> NDArray[np.int64]:
    """Ordena os blocos da imagem do mais ao menos importante segundo o mapa."""
    h = np.asarray(heatmap, dtype=np.float64)
    step = h.shape[0] // grid
    blocks = h[: step * grid, : step * grid].reshape(grid, step, grid, step).mean(axis=(1, 3))
    return np.asarray(np.argsort(-blocks.ravel(), kind="stable"), dtype=np.int64)


def trapezoid_area(values: Sequence[float]) -> float:
    """Área sob a curva com passos iguais e domínio normalizado para 1."""
    v = np.asarray(values, dtype=np.float64)
    return float(((v[1:] + v[:-1]) / 2.0).sum() / (v.shape[0] - 1))


def deletion_insertion(
    model: torch.nn.Module,
    image: torch.Tensor,
    baseline: torch.Tensor,
    order: NDArray[np.int64],
    target: int,
    grid: int = 14,
    steps: int = 14,
) -> tuple[float, float]:
    """Áreas sob as curvas de deleção e de inserção para uma ordenação de blocos.

    Na deleção os blocos mais importantes são trocados, em etapas, pela imagem
    de referência; na inserção parte-se da referência e os blocos são
    restaurados. O valor acompanhado é a probabilidade da classe alvo.
    """
    size = image.shape[-1]
    step = size // grid
    per_step = int(np.ceil(order.shape[0] / steps))
    masks = torch.zeros(steps + 1, 1, size, size, device=image.device)
    for s in range(1, steps + 1):
        masks[s] = masks[s - 1]
        for block in order[(s - 1) * per_step : s * per_step]:
            r, c = divmod(int(block), grid)
            masks[s, 0, r * step : (r + 1) * step, c * step : (c + 1) * step] = 1.0
    deleted = image[None] * (1 - masks) + baseline[None] * masks
    inserted = baseline[None] * (1 - masks) + image[None] * masks
    with torch.no_grad():
        p_del = torch.softmax(model(deleted).float(), dim=1)[:, target].cpu().numpy()
        p_ins = torch.softmax(model(inserted).float(), dim=1)[:, target].cpu().numpy()
    return trapezoid_area(p_del.tolist()), trapezoid_area(p_ins.tolist())


def blurred_baseline(image: torch.Tensor, kernel: int = 51, sigma: float = 25.0) -> torch.Tensor:
    """Imagem de referência da deleção e da inserção: a própria imagem muito borrada."""
    import torchvision.transforms.functional as TF

    return TF.gaussian_blur(image, [kernel, kernel], [sigma, sigma])


def randomized_stages(model: torch.nn.Module, arch_key: str, seed: int = 0) -> Iterator[torch.nn.Module]:
    """Uma cópia do modelo com camadas reinicializadas de forma cumulativa.

    Devolve sempre a mesma cópia, alterada a cada passo: primeiro só o topo,
    depois o topo e o estágio abaixo, até a entrada. Cada parâmetro recebe
    ruído gaussiano com o desvio do parâmetro original. O modelo original não
    é alterado e só uma cópia fica em memória.
    """
    generator = torch.Generator().manual_seed(seed)
    current = copy.deepcopy(model).eval()
    modules = dict(current.named_modules())
    for stage in RANDOMIZATION_STAGES[arch_key]:
        for name in stage:
            for parameter in modules[name].parameters():
                std = float(parameter.detach().float().std()) if parameter.numel() > 1 else 1.0
                noise = torch.randn(parameter.shape, generator=generator) * (std if std > 0 else 1.0)
                parameter.data.copy_(noise.to(parameter.device, parameter.dtype))
        yield current
    del current
