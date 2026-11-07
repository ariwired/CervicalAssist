"""Grad-CAM do ViT-B/16 e fidelidade ROAD (IC).

``validar_xai_vit`` gera a figura de Grad-CAM e calcula o ROAD (Rong et al.,
2022) em uma amostra estratificada que prioriza erros de HSIL. Os padrões de
camadas, ``eigen_smooth`` e suavização gaussiana são os mesmos usados pela
interface do CervicalAssist. A suavização afeta apenas a figura; o ROAD usa
o mapa sem suavização.

Nenhuma saída do ROAD foi preservada pela IC, de modo que nenhuma afirmação
quantitativa de fidelidade deve ser feita sem reexecutar estas funções.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.metrics.road import ROADLeastRelevantFirst, ROADMostRelevantFirst
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from scipy.ndimage import gaussian_filter
from torch.utils.data import DataLoader

from cervicalassist.xai.vit_gradcam import reshape_vit_patches

matplotlib.use("Agg")

DIR_FIGURAS_XAI = "results/figures/xai"
_MEAN = np.array([0.485, 0.456, 0.406])
_STD = np.array([0.229, 0.224, 0.225])


@dataclass
class RoadFidelityScores:
    """Escores ROAD por amostra.

    Attributes:
        most_relevant: MoRF (remoção dos pixels mais relevantes primeiro);
            menor é melhor.
        least_relevant: LeRF (remoção dos menos relevantes primeiro); maior é
            melhor.
    """

    most_relevant: list[float] = field(default_factory=list)
    least_relevant: list[float] = field(default_factory=list)

    def summarise(self) -> None:
        """Imprime as médias de MoRF e LeRF."""
        print("\n" + "=" * 50 + "\nROAD Fidelity Evaluation (ViT-B/16 Grad-CAM)\n" + "=" * 50)
        print(f"  MostRelevantFirst : {np.mean(self.most_relevant):.4f}")
        print(f"  LeastRelevantFirst: {np.mean(self.least_relevant):.4f}")
        print("=" * 50)


def _resolver_dataset(dataloader_or_dataset):
    return dataloader_or_dataset.dataset if isinstance(dataloader_or_dataset, DataLoader) else dataloader_or_dataset


def _selecionar_indices_diversos(model, dataset, device, class_names: list, n_amostras: int = 8,
                                 seed: int = 42) -> tuple[list, pd.DataFrame]:
    """Escolhe metade erros (priorizando HSIL verdadeira) e o resto por classe, na confiança mediana.

    Returns:
        ``(índices escolhidos, tabela com verdadeiro, previsto e confiança de todas as amostras)``.
    """
    model.eval()
    registros = []
    with torch.no_grad():
        for imgs, labels in DataLoader(dataset, batch_size=32, shuffle=False):
            probs = F.softmax(model(imgs.to(device)), dim=1).cpu()
            confs, preds = probs.max(dim=1)
            for i in range(imgs.size(0)):
                registros.append({"idx": len(registros), "true": int(labels[i]), "pred": int(preds[i]),
                                  "conf": float(confs[i])})
    df = pd.DataFrame(registros)
    df["erro"] = df["true"] != df["pred"]

    selecionados = []
    erros = df[df["erro"]].sample(frac=1.0, random_state=seed)
    if not erros.empty:
        if "HSIL" in class_names:
            erros = erros.assign(prioridade=(erros["true"] == class_names.index("HSIL")).astype(int))
            erros = erros.sort_values("prioridade", ascending=False, kind="stable")
        selecionados += erros["idx"].head(max(1, n_amostras // 2)).tolist()

    restantes = n_amostras - len(selecionados)
    classes = sorted(df["true"].unique())
    pool = df[~df["idx"].isin(selecionados)].copy()
    rodada = 0
    while restantes > 0 and not pool.empty and rodada < 10 * max(n_amostras, 1):
        candidatos = pool[pool["true"] == classes[rodada % len(classes)]]
        if not candidatos.empty:
            escolhido = (candidatos["conf"] - candidatos["conf"].median()).abs().idxmin()
            selecionados.append(int(pool.loc[escolhido, "idx"]))
            pool = pool.drop(escolhido)
            restantes -= 1
        rodada += 1
    return selecionados, df


def validar_xai_vit(
    model: torch.nn.Module,
    dataloader_or_dataset,
    device: torch.device,
    class_names: list,
    n_amostras: int = 8,
    n_camadas_alvo: int = 3,
    eigen_smooth: bool = True,
    amostragem_estratificada: bool = True,
    suavizar_visual_sigma: float = 6.0,
    seed: int = 42,
    sufixo_arquivo: str = "",
    indices: list | None = None,
    dir_saida: str = DIR_FIGURAS_XAI,
) -> RoadFidelityScores:
    """Gera a figura de Grad-CAM do ViT e calcula o ROAD por amostra.

    Args:
        model: ViT-B/16 treinado.
        dataloader_or_dataset: Fonte das amostras (transformação de validação).
        device: Dispositivo.
        class_names: Classes na ordem dos índices.
        n_amostras: Amostras na figura.
        n_camadas_alvo: Quantas camadas ``ln_1`` finais são agregadas.
        eigen_smooth: Usa a primeira componente principal das ativações.
        amostragem_estratificada: Usa ``_selecionar_indices_diversos``; se
            ``False``, as primeiras ``n_amostras``.
        suavizar_visual_sigma: Sigma da gaussiana aplicada só à figura.
        seed: Semente da seleção.
        sufixo_arquivo: Sufixo do PNG gerado.
        indices: Índices explícitos, que dispensam a seleção.
        dir_saida: Pasta da figura.

    Returns:
        Escores ROAD das amostras.
    """
    model.to(device).eval()
    dataset = _resolver_dataset(dataloader_or_dataset)
    if indices is None:
        indices = (_selecionar_indices_diversos(model, dataset, device, class_names, n_amostras, seed)[0]
                   if amostragem_estratificada else list(range(min(n_amostras, len(dataset)))))

    n_camadas_alvo = max(1, min(n_camadas_alvo, len(model.encoder.layers)))
    vit_gradcam = GradCAM(model=model, target_layers=[model.encoder.layers[-(i + 1)].ln_1 for i in range(n_camadas_alvo)],
                          reshape_transform=reshape_vit_patches)
    road_first, road_least = ROADMostRelevantFirst(percentile=80), ROADLeastRelevantFirst(percentile=80)

    scores_first, scores_least = [], []
    fig, axes = plt.subplots(len(indices), 3, figsize=(9, 3 * len(indices)))
    if len(indices) == 1:
        axes = axes[None, :]

    for linha, idx in enumerate(indices):
        img, label = dataset[idx]
        img_tensor = img.unsqueeze(0).to(device)
        with torch.no_grad():
            conf, pred = F.softmax(model(img_tensor), dim=1).max(dim=1)
        pred_class, conf = pred.item(), conf.item()
        targets = [ClassifierOutputTarget(pred_class)]
        with torch.enable_grad():
            model.zero_grad()
            grayscale_cam = vit_gradcam(input_tensor=img_tensor, targets=targets, eigen_smooth=eigen_smooth)
        scores_first.append(float(road_first(img_tensor, grayscale_cam, targets, model)))
        scores_least.append(float(road_least(img_tensor, grayscale_cam, targets, model)))

        img_np = np.clip(_STD * img.cpu().numpy().transpose(1, 2, 0) + _MEAN, 0, 1)
        cam_display = grayscale_cam[0].copy()
        if suavizar_visual_sigma > 0:
            cam_display = gaussian_filter(cam_display, sigma=suavizar_visual_sigma)
            cam_display = (cam_display - cam_display.min()) / (cam_display.max() - cam_display.min() + 1e-7)

        pred_label, true_label = class_names[pred_class], class_names[int(label)]
        erro = true_label != pred_label
        axes[linha, 0].imshow(img_np)
        axes[linha, 0].set_title(f"T: {true_label} | P: {pred_label} ({conf:.0%}){'  [ERRO]' if erro else ''}",
                                 color="red" if erro else "black", fontsize=9)
        axes[linha, 1].imshow(cam_display, cmap='jet', vmin=0, vmax=1)
        axes[linha, 1].set_title("Heatmap", color="gray")
        axes[linha, 2].imshow(show_cam_on_image(img_np, cam_display, use_rgb=True))
        axes[linha, 2].set_title("Overlay XAI", color="blue")
        for ax in axes[linha]:
            ax.axis("off")

    plt.tight_layout()
    os.makedirs(dir_saida, exist_ok=True)
    caminho = os.path.join(dir_saida, f"vit_gradcam{sufixo_arquivo}.png")
    plt.savefig(caminho, dpi=200, bbox_inches='tight')
    plt.close()

    scores = RoadFidelityScores(most_relevant=scores_first, least_relevant=scores_least)
    scores.summarise()
    print(f"-> figura salva em: {caminho}")
    return scores


def comparar_configuracoes_vit_gradcam(model, dataloader_or_dataset, device, class_names: list,
                                       n_amostras: int = 8, seed: int = 42) -> tuple[RoadFidelityScores, RoadFidelityScores]:
    """Compara, nas mesmas amostras, duas configurações de Grad-CAM do ViT pelo ROAD.

    A: só a última camada, sem ``eigen_smooth`` e sem suavização.
    B: três últimas camadas, ``eigen_smooth`` e suavização (a configuração em uso).

    Returns:
        ``(escores de A, escores de B)``.
    """
    dataset = _resolver_dataset(dataloader_or_dataset)
    indices, _ = _selecionar_indices_diversos(model, dataset, device, class_names, n_amostras, seed)
    print(f"\n>>> {len(indices)} amostras, usadas nas duas configurações")
    scores_a = validar_xai_vit(model, dataset, device, class_names, indices=indices, n_camadas_alvo=1,
                               eigen_smooth=False, suavizar_visual_sigma=0.0, sufixo_arquivo="_A_uma_camada")
    scores_b = validar_xai_vit(model, dataset, device, class_names, indices=indices, n_camadas_alvo=3,
                               eigen_smooth=True, suavizar_visual_sigma=6.0, sufixo_arquivo="_B_em_uso")
    print("\n" + "=" * 60 + "\nCOMPARAÇÃO DE FIDELIDADE ROAD\n" + "=" * 60)
    print(f"{'Métrica':<26}{'A (1 camada)':>15}{'B (em uso)':>15}")
    print(f"{'MoRF (menor é melhor)':<26}{np.mean(scores_a.most_relevant):>15.4f}{np.mean(scores_b.most_relevant):>15.4f}")
    print(f"{'LeRF (maior é melhor)':<26}{np.mean(scores_a.least_relevant):>15.4f}{np.mean(scores_b.least_relevant):>15.4f}")
    return scores_a, scores_b
