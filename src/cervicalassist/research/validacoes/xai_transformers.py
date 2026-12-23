"""Grad-CAM da ViT-B/16 na iniciação científica, com a medida de fidelidade ROAD."""

import os
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter

from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from cervicalassist.xai.vit_gradcam import reshape_vit_patches

from pytorch_grad_cam.metrics.road import ROADMostRelevantFirst, ROADLeastRelevantFirst

os.makedirs("results/figures/xai", exist_ok=True)
from dataclasses import dataclass, field


@dataclass
class RoadFidelityScores:
    """Escores ROAD ao remover primeiro as regiões mais e as menos relevantes."""

    most_relevant: list[float] = field(default_factory=list)
    least_relevant: list[float] = field(default_factory=list)

    def summarise(self) -> None:
        """Imprime a média dos dois escores."""
        print("\n" + "=" * 50)
        print("ROAD Fidelity Evaluation (ViT-B/16 Grad-CAM)")
        print("=" * 50)
        print(f"  MostRelevantFirst : {np.mean(self.most_relevant):.4f}")
        print(f"  LeastRelevantFirst : {np.mean(self.least_relevant):.4f}")
        print("=" * 50)


def _resolver_dataset(dataloader_or_dataset):
    """Devolve o conjunto de dados de um DataLoader ou o próprio conjunto."""
    if isinstance(dataloader_or_dataset, DataLoader):
        return dataloader_or_dataset.dataset
    return dataloader_or_dataset


def _selecionar_indices_diversos(model: torch.nn.Module, dataset, device: torch.device, class_names: list, n_amostras: int = 8, seed: int = 42) -> tuple[list, pd.DataFrame]:
    """Seleciona erros, com prioridade para HSIL, e completa com acertos típicos de cada classe."""
    model.eval()
    loader = DataLoader(dataset, batch_size=32, shuffle=False)

    registros = []
    idx_global = 0
    with torch.no_grad():
        for imgs, labels in loader:
            imgs = imgs.to(device)
            probs = F.softmax(model(imgs), dim=1).cpu()
            confs, preds = probs.max(dim=1)
            for i in range(imgs.size(0)):
                registros.append({
                    "idx": idx_global,
                    "true": int(labels[i].item()),
                    "pred": int(preds[i].item()),
                    "conf": float(confs[i].item()),
                })
                idx_global += 1

    df = pd.DataFrame(registros)
    df["erro"] = df["true"] != df["pred"]

    selecionados = []

    erros = df[df["erro"]].copy()
    if not erros.empty:
        if "HSIL" in class_names:
            hsil_idx = class_names.index("HSIL")
            erros["prioridade"] = (erros["true"] == hsil_idx).astype(int)
            erros = erros.sort_values("prioridade", ascending=False)
        erros = erros.sample(frac=1.0, random_state=seed)
        erros = erros.sort_values("prioridade", ascending=False) if "prioridade" in erros.columns else erros
        vagas_erro = max(1, n_amostras // 2)
        selecionados += erros["idx"].head(vagas_erro).tolist()

    restantes = n_amostras - len(selecionados)
    classes_unicas = sorted(df["true"].unique())
    pool = df[~df["idx"].isin(selecionados)].copy()
    rodada = 0
    while restantes > 0 and not pool.empty and rodada < 10 * max(n_amostras, 1):
        classe = classes_unicas[rodada % len(classes_unicas)]
        candidatos = pool[pool["true"] == classe]
        if not candidatos.empty:
            mediana = candidatos["conf"].median()
            escolhido = (candidatos["conf"] - mediana).abs().idxmin()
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
) -> RoadFidelityScores:
    """Gera a figura dos mapas das células escolhidas e calcula os escores ROAD."""
    print("\n[XAI - VIT] Gerando mapas de atenção")
    model.to(device)
    model.eval()

    dataset = _resolver_dataset(dataloader_or_dataset)

    if indices is None:
        if amostragem_estratificada:
            indices, _ = _selecionar_indices_diversos(model, dataset, device, class_names, n_amostras, seed)
        else:
            indices = list(range(min(n_amostras, len(dataset))))

    n_camadas_alvo = max(1, min(n_camadas_alvo, len(model.encoder.layers)))
    target_layers = [model.encoder.layers[-(i + 1)].ln_1 for i in range(n_camadas_alvo)]
    vit_gradcam = GradCAM(model=model, target_layers=target_layers, reshape_transform=reshape_vit_patches)

    road_first = ROADMostRelevantFirst(percentile=80)
    road_least = ROADLeastRelevantFirst(percentile=80)

    scores_first, scores_least = [], []
    n_total = len(indices)
    fig, axes = plt.subplots(n_total, 3, figsize=(9, 3 * n_total))
    if n_total == 1:
        axes = axes[None, :]

    for count, idx in enumerate(indices):
        img, label = dataset[idx]
        img_tensor = img.unsqueeze(0).to(device)

        with torch.no_grad():
            probs = F.softmax(model(img_tensor), dim=1)
            conf, pred_class = probs.max(dim=1)
            pred_class = pred_class.item()
            conf = conf.item()

        targets = [ClassifierOutputTarget(pred_class)]

        with torch.enable_grad():
            model.zero_grad()
            grayscale_cam = vit_gradcam(input_tensor=img_tensor, targets=targets, eigen_smooth=eigen_smooth)

        score_m = road_first(img_tensor, grayscale_cam, targets, model)
        scores_first.append(float(score_m))
        score_l = road_least(img_tensor, grayscale_cam, targets, model)
        scores_least.append(float(score_l))

        pred_label = class_names[pred_class]
        true_label = class_names[int(label)]

        img_np = img.cpu().numpy().transpose(1, 2, 0)
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        img_np = np.clip(std * img_np + mean, 0, 1)

        cam_display = grayscale_cam[0].copy()
        if suavizar_visual_sigma > 0:
            cam_display = gaussian_filter(cam_display, sigma=suavizar_visual_sigma)
            faixa = cam_display.max() - cam_display.min()
            cam_display = (cam_display - cam_display.min()) / (faixa + 1e-7)

        visualization = show_cam_on_image(img_np, cam_display, use_rgb=True)

        erro = true_label != pred_label
        cor = "red" if erro else "black"
        tag_erro = "  [ERRO]" if erro else ""

        axes[count, 0].imshow(img_np)
        axes[count, 0].set_title(f"T: {true_label} | P: {pred_label} ({conf:.0%}){tag_erro}", color=cor, fontsize=9)
        axes[count, 0].axis("off")

        axes[count, 1].imshow(cam_display, cmap='jet', vmin=0, vmax=1)
        axes[count, 1].set_title("Heatmap", color="gray")
        axes[count, 1].axis("off")

        axes[count, 2].imshow(visualization)
        axes[count, 2].set_title("Overlay XAI", color="blue")
        axes[count, 2].axis("off")

    plt.tight_layout()
    caminho = f"results/figures/xai/vit_gradcam{sufixo_arquivo}.png"
    plt.savefig(caminho, dpi=200, bbox_inches='tight')
    plt.close()

    fidelity_scores = RoadFidelityScores(most_relevant=scores_first, least_relevant=scores_least)
    fidelity_scores.summarise()
    print(f"-> comparacao salva em: {caminho}")

    return fidelity_scores


def comparar_configuracoes_vit_gradcam(
    model: torch.nn.Module,
    dataloader_or_dataset,
    device: torch.device,
    class_names: list,
    n_amostras: int = 8,
    seed: int = 42,
) -> tuple[RoadFidelityScores, RoadFidelityScores]:
    """Compara, nas mesmas células, uma camada sem suavização e três camadas com suavização."""
    dataset = _resolver_dataset(dataloader_or_dataset)
    indices, _ = _selecionar_indices_diversos(model, dataset, device, class_names, n_amostras, seed)

    print(f"\n>>> {len(indices)} amostras selecionadas (estratificadas, com erros quando existem) -- usadas nas DUAS configs abaixo")

    print("\n>>> Config A (ATUAL): 1 camada (ln_1 do último bloco), sem eigen_smooth, sem suavização")
    scores_a = validar_xai_vit(
        model, dataset, device, class_names, indices=indices,
        n_camadas_alvo=1, eigen_smooth=False, suavizar_visual_sigma=0.0,
        sufixo_arquivo="_A_atual",
    )

    print("\n>>> Config B (PROPOSTA): últimas 3 camadas agregadas + eigen_smooth + suavização cosmética")
    scores_b = validar_xai_vit(
        model, dataset, device, class_names, indices=indices,
        n_camadas_alvo=3, eigen_smooth=True, suavizar_visual_sigma=6.0,
        sufixo_arquivo="_B_proposta",
    )

    print("\n" + "=" * 60)
    print("COMPARAÇÃO DE FIDELIDADE ROAD -- mesmas imagens, duas configs")
    print("=" * 60)
    print(f"{'Métrica':<26}{'A (atual)':>15}{'B (proposta)':>15}")
    print(f"{'MoRF (quanto < melhor)':<26}{np.mean(scores_a.most_relevant):>15.4f}{np.mean(scores_b.most_relevant):>15.4f}")
    print(f"{'LeRF (quanto > melhor)':<26}{np.mean(scores_a.least_relevant):>15.4f}{np.mean(scores_b.least_relevant):>15.4f}")
    print("=" * 60)
    print("Compare visualmente: results/figures/xai/vit_gradcam_A_atual.png  vs  vit_gradcam_B_proposta.png")

    return scores_a, scores_b


if __name__ == "__main__":
    print("Modulo executado!")