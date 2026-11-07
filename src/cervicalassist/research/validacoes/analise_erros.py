"""Análise de erros da IC: falsos negativos de HSIL, bootstrap, McNemar e Grad-CAM dos erros.

Funções históricas, mantidas para documentar como os números da IC foram
obtidos. O bootstrap aqui reamostra células de forma independente (i.i.d.);
para os relatórios do TCC use ``cervicalassist.evaluation``, que reamostra
por imagem de origem e aplica correção de Holm.

Os diretórios de saída são argumentos explícitos; importar o módulo não cria
pastas.
"""

from __future__ import annotations

import json
import os

import cv2
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import chi2
from sklearn.metrics import confusion_matrix, f1_score
from torchvision import transforms

from cervicalassist.vision.transforms import PadToSquare
from cervicalassist.xai.gradcam_manual import GradCAMManual

matplotlib.use("Agg")

DIR_PREDICOES = "results/predictions"
DIR_FIGURAS_ERROS = "results/figures/erros"
DIR_PREDICOES_ERROS = "results/predictions/erros"
IMG_SIZE = 224
_MEAN = (0.485, 0.456, 0.406)
_STD = (0.229, 0.224, 0.225)

_GEOMETRIA = transforms.Compose([PadToSquare(), transforms.Resize((IMG_SIZE, IMG_SIZE), antialias=True)])
_PARA_TENSOR = transforms.Compose([transforms.ToTensor(), transforms.Normalize(_MEAN, _STD)])


def bootstrap_ci(calcular_metrica, n_amostras: int, n_iteracoes: int = 2000, seed: int = 42) -> tuple[float, float]:
    """IC95% por bootstrap percentil com reamostragem i.i.d. de índices.

    Args:
        calcular_metrica: Função que recebe índices (com reposição) e devolve
            a métrica, ou ``None`` para descartar a réplica.
        n_amostras: Tamanho da amostra.
        n_iteracoes: Número de réplicas.
        seed: Semente.

    Returns:
        ``(percentil 2,5, percentil 97,5)``.
    """
    rng = np.random.default_rng(seed)
    distribuicao = []
    for _ in range(n_iteracoes):
        valor = calcular_metrica(rng.integers(0, n_amostras, size=n_amostras))
        if valor is not None:
            distribuicao.append(valor)
    return float(np.percentile(distribuicao, 2.5)), float(np.percentile(distribuicao, 97.5))


def sobrepor_heatmap(img_np, heatmap, colormap="jet"):
    """Mistura 50/50 um mapa colorido à imagem; ambos em ``[0, 1]``."""
    heatmap_colored = (plt.get_cmap(colormap)(heatmap)[:, :, :3] * 255).astype(np.uint8)
    img_uint8 = (img_np * 255).astype(np.uint8)
    heatmap_colored = cv2.resize(heatmap_colored, (img_uint8.shape[1], img_uint8.shape[0]))
    return cv2.addWeighted(img_uint8, 0.5, heatmap_colored, 0.5, 0) / 255.0


def extrair_falsos_negativos(nome_modelo: str, split: str = "test", classe_positiva: str = "HSIL",
                             salvar_csv: bool = True, dir_predicoes: str = DIR_PREDICOES,
                             dir_saida: str = DIR_PREDICOES_ERROS) -> pd.DataFrame:
    """Lista as amostras de ``classe_positiva`` que o modelo não reconheceu.

    Returns:
        DataFrame com caminho, rótulos, confiança, probabilidades e entropia.
    """
    with open(os.path.join(dir_predicoes, f"{nome_modelo}_previsoes_{split}.json")) as f:
        predicoes = json.load(f)
    fn_list = []
    for reg in predicoes:
        if reg["true_label"] == classe_positiva and reg["predicted_label"] != classe_positiva:
            probs = np.array(reg["all_probs"])
            fn_list.append({
                "filepath": reg.get("filepath", "N/A"),
                "true_label": reg["true_label"],
                "predicted_label": reg["predicted_label"],
                "confidence": reg["confidence"],
                "all_probs": reg["all_probs"],
                "entropia": float(-np.sum(probs * np.log(probs + 1e-9))),
            })
    df_fn = pd.DataFrame(fn_list)
    total = sum(1 for r in predicoes if r['true_label'] == classe_positiva)
    print(f"[{nome_modelo.upper()}] Falsos negativos de '{classe_positiva}': {len(df_fn)} / {total}")
    if salvar_csv and not df_fn.empty:
        os.makedirs(dir_saida, exist_ok=True)
        df_fn.to_csv(os.path.join(dir_saida, f"fn_{classe_positiva}_{nome_modelo}_{split}.csv"), index=False)
    return df_fn


def analisar_padroes_fn(df_fn: pd.DataFrame, nome_modelo: str, classe_positiva: str = "HSIL",
                        dir_saida: str = DIR_FIGURAS_ERROS) -> None:
    """Histograma de confiança, de entropia e destino dos falsos negativos."""
    if df_fn.empty:
        return
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.suptitle(f"Padrões nos Falsos Negativos de {classe_positiva} — {nome_modelo.upper()}",
                 fontsize=13, fontweight="bold")
    axes[0].hist(df_fn["confidence"], bins=20, color="steelblue", edgecolor="white", linewidth=0.5)
    axes[0].set_title("Confiança do Modelo (na classe errada)")
    axes[0].axvline(df_fn["confidence"].median(), color="red", linestyle="--",
                    label=f"Mediana: {df_fn['confidence'].median():.2f}")
    axes[0].legend(fontsize=8)
    axes[1].hist(df_fn["entropia"], bins=20, color="darkorange", edgecolor="white", linewidth=0.5)
    axes[1].set_title("Entropia das Predições")
    axes[1].axvline(df_fn["entropia"].mean(), color="red", linestyle="--",
                    label=f"Média: {df_fn['entropia'].mean():.3f}")
    axes[1].legend(fontsize=8)
    contagem = df_fn["predicted_label"].value_counts()
    axes[2].bar(contagem.index, contagem.values, color=["#F39C12", "#2ECC71"][:len(contagem)])
    axes[2].set_title(f"FNs de {classe_positiva} classificados como…")
    plt.tight_layout()
    os.makedirs(dir_saida, exist_ok=True)
    plt.savefig(os.path.join(dir_saida, f"padroes_fn_{classe_positiva}_{nome_modelo}.png"), dpi=200,
                bbox_inches="tight")
    plt.close()


def teste_mcnemar(y_true, pred_a, pred_b, nome_a, nome_b):
    """McNemar com correção de continuidade (versão da IC, sem correção múltipla)."""
    y_true, pred_a, pred_b = np.array(y_true), np.array(pred_a), np.array(pred_b)
    acerto_a, acerto_b = pred_a == y_true, pred_b == y_true
    n01 = int(np.sum(acerto_a & ~acerto_b))
    n10 = int(np.sum(~acerto_a & acerto_b))
    if n01 + n10 == 0:
        p_valor = 1.0
    else:
        p_valor = 1 - chi2.cdf((abs(n01 - n10) - 1) ** 2 / (n01 + n10), df=1)
    print(f"McNemar ({nome_a} vs {nome_b}): p-valor = {p_valor:.4f}")
    return {"par": f"{nome_a} vs {nome_b}", "p_valor": float(p_valor), "n01_A_melhor": n01, "n10_B_melhor": n10}


def comparar_todos_modelos_mcnemar(split="test", modelos=("resnet50", "efficientnet", "vit"),
                                   dir_predicoes: str = DIR_PREDICOES, dir_saida: str = DIR_PREDICOES_ERROS):
    """McNemar entre todos os pares de modelos-base; grava ``mcnemar.csv``."""
    preds, y_true = {}, None
    for m in modelos:
        with open(os.path.join(dir_predicoes, f"{m}_previsoes_{split}.json")) as f:
            data = json.load(f)
        preds[m] = [d["predicted_label"] for d in data]
        if y_true is None:
            y_true = [d["true_label"] for d in data]
    nomes = list(preds)
    res = [teste_mcnemar(y_true, preds[nomes[i]], preds[nomes[j]], nomes[i], nomes[j])
           for i in range(len(nomes)) for j in range(i + 1, len(nomes))]
    df = pd.DataFrame(res)
    os.makedirs(dir_saida, exist_ok=True)
    df.to_csv(os.path.join(dir_saida, "mcnemar.csv"), index=False)
    return df


def bootstrap_intervalo_confianca(y_true, y_pred, n_iteracoes=2000, seed=42):
    """IC95% i.i.d. do F1 macro e do *recall screening* de HSIL (HSIL→HSIL ou LSIL)."""
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    n = len(y_true)
    hsil, lsil = ('HSIL', 'LSIL') if y_true.dtype.kind in ('U', 'O') else (0, 1)

    def _f1_macro(idx):
        return f1_score(y_true[idx], y_pred[idx], average="macro", zero_division=0)

    def _screening(idx):
        yt, yp = y_true[idx], y_pred[idx]
        mask = yt == hsil
        if not np.any(mask):
            return None
        return float(np.sum((yp[mask] == hsil) | (yp[mask] == lsil)) / np.sum(mask))

    f1_li, f1_ls = bootstrap_ci(_f1_macro, n, n_iteracoes, seed)
    scr_li, scr_ls = bootstrap_ci(_screening, n, n_iteracoes, seed)
    mask = y_true == hsil
    scr = np.sum((y_pred[mask] == hsil) | (y_pred[mask] == lsil)) / np.sum(mask) if mask.any() else 0.0
    return {
        "f1_macro": {"estimativa": float(_f1_macro(np.arange(n))), "li": f1_li, "ls": f1_ls},
        "hsil_screening": {"estimativa": float(scr), "li": scr_li, "ls": scr_ls},
    }


def calcular_metricas_clinicas(y_true, y_pred, class_names):
    """Recall estrito e de rastreamento de HSIL e contagem de HSIL→LSIL/NILM."""
    cm = confusion_matrix(np.array(y_true), np.array(y_pred))
    h, lsil, nilm = (class_names.index(c) for c in ('HSIL', 'LSIL', 'NILM'))
    total = cm[h].sum()
    recall_strict = cm[h, h] / total if total > 0 else 0.0
    recall_screening = (cm[h, h] + cm[h, lsil]) / total if total > 0 else 0.0
    print("\n[RASTREAMENTO HSIL]")
    print(f"  Recall Estrito (HSIL→HSIL): {recall_strict:.4f}")
    print(f"  Recall Screening (HSIL→HSIL ou LSIL): {recall_screening:.4f}")
    print(f"  HSIL→LSIL: {cm[h, lsil]}")
    print(f"  HSIL→NILM (falso negativo): {cm[h, nilm]}")
    return {'recall_strict': float(recall_strict), 'recall_screening': float(recall_screening),
            'hsil_lsil': int(cm[h, lsil]), 'hsil_nilm': int(cm[h, nilm])}


def bootstrap_auc_ci(y_true, y_probs, class_names, n_bootstrap=2000, seed=42):
    """IC95% da AUC macro (um-contra-todos) por bootstrap i.i.d.

    Não é o método de DeLong: o intervalo é obtido por reamostragem.
    Réplicas sem todas as classes são descartadas.
    """
    from sklearn.metrics import roc_auc_score

    y_true_np, y_probs_np = np.array(y_true), np.array(y_probs)

    def _auc_macro(idx):
        if len(np.unique(y_true_np[idx])) < len(class_names):
            return None
        return roc_auc_score(y_true_np[idx], y_probs_np[idx], multi_class='ovr', average='macro')

    li, ls = bootstrap_ci(_auc_macro, len(y_true_np), n_bootstrap, seed)
    return {'estimativa': float(roc_auc_score(y_true, y_probs, multi_class='ovr', average='macro')), 'li': li, 'ls': ls}


def gerar_grad_cam_fn(df_fn, model, nome_modelo, device, class_names, n=8, dir_saida: str = DIR_FIGURAS_ERROS):
    """Grad-CAM dos ``n`` falsos negativos de maior confiança (apenas CNNs).

    O mapa é sobreposto à mesma imagem que entrou no modelo (com padding por
    reflexão e redimensionada), o que mantém o alinhamento em imagens não
    quadradas.
    """
    if df_fn.empty or nome_modelo == "vit":
        return
    print(f"\n[XAI - {nome_modelo.upper()}] Grad-CAM dos {n} falsos negativos de maior confiança.")
    os.makedirs(dir_saida, exist_ok=True)
    gcam = GradCAMManual(model.to(device), nome_modelo)
    try:
        for i, row in df_fn.nlargest(n, "confidence").iterrows():
            entrada = _GEOMETRIA(Image.open(row["filepath"]).convert("RGB"))
            tensor = _PARA_TENSOR(entrada).unsqueeze(0).to(device)
            mapa = gcam.gerar_mapa(tensor, class_names.index(row["predicted_label"]))
            plt.imshow(sobrepor_heatmap(np.asarray(entrada) / 255.0, mapa))
            plt.title(f"True: {row['true_label']} | Pred: {row['predicted_label']}\nConf: {row['confidence']:.2f}")
            plt.axis("off")
            plt.savefig(os.path.join(dir_saida, f"fn_{nome_modelo}_{i}.png"), bbox_inches='tight')
            plt.close()
    finally:
        gcam.remover_hooks()


def main():
    """Falsos negativos e padrões por modelo, seguidos do McNemar entre modelos-base."""
    for m in ("resnet50", "efficientnet", "vit"):
        try:
            analisar_padroes_fn(extrair_falsos_negativos(m), m)
        except FileNotFoundError as exc:
            print(f"[{m}] predições ausentes: {exc}")
    comparar_todos_modelos_mcnemar()
    print(f"Análise concluída. Verifique {DIR_FIGURAS_ERROS}/")


if __name__ == "__main__":
    main()
