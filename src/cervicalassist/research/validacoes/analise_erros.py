"""Análise dos falsos negativos e estatística usadas na iniciação científica.

As funções reamostram células, sem agrupar por imagem. Os resultados da monografia
usam cervicalassist.evaluation.
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib

from cervicalassist.vision.transforms import PadToSquare
from cervicalassist.xai.gradcam_manual import GradCAMManual
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from scipy.stats import chi2
from sklearn.metrics import f1_score, recall_score, classification_report, confusion_matrix
import cv2

os.makedirs("results/figures/erros", exist_ok=True)
os.makedirs("results/predictions/erros", exist_ok=True)

def bootstrap_ci(calcular_metrica, n_amostras: int, n_iteracoes: int = 2000, seed: int = 42) -> tuple[float, float]:
    """Intervalo percentil de 95% por reamostragem de células."""
    rng = np.random.default_rng(seed)
    distribuicao = []

    for i in range(n_iteracoes):
        idx = rng.integers(0, n_amostras, size=n_amostras)
        valor = calcular_metrica(idx)
        if valor is not None:
            distribuicao.append(valor)

    return float(np.percentile(distribuicao, 2.5)), float(np.percentile(distribuicao, 97.5))

_MEAN = np.array([0.485, 0.456, 0.406])
_STD  = np.array([0.229, 0.224, 0.225])

IMG_SIZE = 224

_VAL_TRANSFORM = transforms.Compose([
    PadToSquare(),
    transforms.Resize((IMG_SIZE, IMG_SIZE), antialias=True),
    transforms.ToTensor(),
    transforms.Normalize(_MEAN.tolist(), _STD.tolist())
])

def sobrepor_heatmap(img_np, heatmap, colormap="jet"):
    """Mistura o mapa colorido à imagem em partes iguais."""
    cmap = plt.get_cmap(colormap)
    heatmap_colored = cmap(heatmap)[:, :, :3]
    heatmap_colored = (heatmap_colored * 255).astype(np.uint8)
    img_uint8 = (img_np * 255).astype(np.uint8)
    heatmap_colored = cv2.resize(heatmap_colored, (img_uint8.shape[1], img_uint8.shape[0]))
    overlay = cv2.addWeighted(img_uint8, 0.5, heatmap_colored, 0.5, 0)
    return overlay / 255.0

def extrair_falsos_negativos(nome_modelo: str, split: str = "test", classe_positiva: str = "HSIL", salvar_csv: bool = True) -> pd.DataFrame:
    """Lista as células da classe positiva que o modelo classificou como outra."""
    path_json = f"results/predictions/{nome_modelo}_previsoes_{split}.json"

    with open(path_json) as f:
        predicoes = json.load(f)

    fn_list = []
    for reg in predicoes:
        if (reg["true_label"] == classe_positiva and
                reg["predicted_label"] != classe_positiva):
            probs = np.array(reg["all_probs"])
            entropia = -np.sum(probs * np.log(probs + 1e-9))
            fn_list.append({
                "filepath": reg.get("filepath", "N/A"),
                "true_label": reg["true_label"],
                "predicted_label": reg["predicted_label"],
                "confidence": reg["confidence"],
                "all_probs": reg["all_probs"],
                "entropia": float(entropia)
            })

    df_fn = pd.DataFrame(fn_list)
    total_positivos = sum(1 for r in predicoes if r['true_label']==classe_positiva)
    print(f"[{nome_modelo.upper()}] Falsos negativos de '{classe_positiva}': {len(df_fn)} / {total_positivos}")

    if salvar_csv and not df_fn.empty:
        csv_path = f"results/predictions/erros/fn_{classe_positiva}_{nome_modelo}_{split}.csv"
        df_fn.to_csv(csv_path, index=False)
    return df_fn

def analisar_padroes_fn(df_fn: pd.DataFrame, nome_modelo: str, classe_positiva: str = "HSIL") -> None:
    """Figura com a confiança, a entropia e a classe prevista dos falsos negativos."""
    if df_fn.empty:
        return

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.suptitle(f"Padrões nos Falsos Negativos de {classe_positiva} — {nome_modelo.upper()}", fontsize=13, fontweight="bold")

    axes[0].hist(df_fn["confidence"], bins=20, color="steelblue", edgecolor="white", linewidth=0.5)
    axes[0].set_title("Confiança do Modelo (na classe errada)")
    axes[0].axvline(df_fn["confidence"].median(), color="red", linestyle="--", label=f"Mediana: {df_fn['confidence'].median():.2f}")
    axes[0].legend(fontsize=8)

    axes[1].hist(df_fn["entropia"], bins=20, color="darkorange", edgecolor="white", linewidth=0.5)
    axes[1].set_title("Entropia das Predições")
    axes[1].axvline(df_fn["entropia"].mean(), color="red", linestyle="--", label=f"Média: {df_fn['entropia'].mean():.3f}")
    axes[1].legend(fontsize=8)

    contagem_pred = df_fn["predicted_label"].value_counts()
    axes[2].bar(contagem_pred.index, contagem_pred.values, color=["#F39C12", "#2ECC71"][:len(contagem_pred)])
    axes[2].set_title(f"FNs de {classe_positiva} classificados como…")
    
    plt.tight_layout()
    plt.savefig(f"results/figures/erros/padroes_fn_{classe_positiva}_{nome_modelo}.png", dpi=200, bbox_inches="tight")
    plt.close()

def teste_mcnemar(y_true, pred_a, pred_b, nome_a, nome_b):
    """McNemar com correção de continuidade entre dois modelos."""
    y_true, pred_a, pred_b = np.array(y_true), np.array(pred_a), np.array(pred_b)
    acerto_a, acerto_b = (pred_a == y_true), (pred_b == y_true)

    n01 = int(np.sum( acerto_a & ~acerto_b))
    n10 = int(np.sum(~acerto_a &  acerto_b))

    if (n01 + n10) == 0:
        p_valor = 1.0
    else:
        estatistica = (abs(n01 - n10) - 1) ** 2 / (n01 + n10)
        p_valor = 1 - chi2.cdf(estatistica, df=1)

    print(f"McNemar ({nome_a} vs {nome_b}): p-valor = {p_valor:.4f}")
    return {"par": f"{nome_a} vs {nome_b}", "p_valor": float(p_valor), "n01_A_melhor": n01, "n10_B_melhor": n10}

def comparar_todos_modelos_mcnemar(split="test", modelos=["resnet50", "efficientnet", "vit"]):
    """McNemar para todos os pares de modelos, sem ajuste de comparações múltiplas."""
    preds = {}
    y_true = None
    for m in modelos:
        with open(f"results/predictions/{m}_previsoes_{split}.json") as f:
            data = json.load(f)
            preds[m] = [d["predicted_label"] for d in data]

        if y_true is None: y_true = [d["true_label"] for d in data]

    disp = list(preds.keys())
    res = []
    for i in range(len(disp)):
        for j in range(i + 1, len(disp)):
            res.append(teste_mcnemar(y_true, preds[disp[i]], preds[disp[j]], disp[i], disp[j]))
    
    df = pd.DataFrame(res)
    df.to_csv("results/predictions/erros/mcnemar.csv", index=False)
    return df

def bootstrap_intervalo_confianca(y_true, y_pred, n_iteracoes=2000, seed=42):
    """Intervalos do F1 macro e da detecção de HSIL como anormal."""
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    n = len(y_true)

    unique_labels = sorted(set(y_true))
    if y_true.dtype.kind in ('U', 'O'):   
        hsil_label, lsil_label = 'HSIL', 'LSIL'
    else:
        hsil_label, lsil_label = 0, 1

    def _f1_macro(idx):
        return f1_score(y_true[idx], y_pred[idx], average="macro", zero_division=0)

    def _hsil_recall_screening(idx):
        yt, yp = y_true[idx], y_pred[idx]
        mask_hsil = (yt == hsil_label)
        if not np.any(mask_hsil):
            return None
        
        corretos = np.sum((yp[mask_hsil] == hsil_label) | (yp[mask_hsil] == lsil_label))
        return float(corretos / np.sum(mask_hsil))

    f1_li, f1_ls = bootstrap_ci(_f1_macro, n, n_iteracoes, seed)
    scr_li, scr_ls = bootstrap_ci(_hsil_recall_screening, n, n_iteracoes, seed)

    f1_estimativa = f1_score(y_true, y_pred, average="macro", zero_division=0)
    
    mask_hsil_full = (y_true == hsil_label)
    corretos_full = np.sum((y_pred[mask_hsil_full] == hsil_label) | (y_pred[mask_hsil_full] == lsil_label))
    scr_estimativa = corretos_full / np.sum(mask_hsil_full) if np.sum(mask_hsil_full) > 0 else 0.0

    return {
        "f1_macro": {
            "estimativa": float(f1_estimativa), "li": f1_li, "ls": f1_ls
        },
        "hsil_screening": {
            "estimativa": float(scr_estimativa), "li": scr_li, "ls": scr_ls
        }
    }

def calcular_metricas_clinicas(y_true, y_pred, class_names):
    """Sensibilidade para HSIL, estrita e como anormal, e contagem dos erros."""
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    
    hsil_idx = class_names.index('HSIL')
    lsil_idx = class_names.index('LSIL')
    nilm_idx = class_names.index('NILM')

    cm = confusion_matrix(y_true, y_pred)
    
    hsil_correto = cm[hsil_idx, hsil_idx]
    hsil_lsil = cm[hsil_idx, lsil_idx]
    hsil_nilm = cm[hsil_idx, nilm_idx]
    total_hsil = cm[hsil_idx].sum()

    recall_strict = hsil_correto / total_hsil if total_hsil > 0 else 0.0
    recall_screening = (hsil_correto + hsil_lsil) / total_hsil if total_hsil > 0 else 0.0

    print(f"\n[CLÍNICO — RASTREAMENTO HSIL]")
    print(f"  Recall Estrito (HSIL→HSIL): {recall_strict:.4f}")
    print(f"  Recall Screening (Anomalia detectada): {recall_screening:.4f}")
    print(f"  Erros Graves (HSIL→LSIL - Acompanhamento): {hsil_lsil}")
    print(f"  Erros Fatais (HSIL→NILM - Falso Negativo): {hsil_nilm}")

    return {
        'recall_strict': float(recall_strict),
        'recall_screening': float(recall_screening),
        'hsil_lsil': int(hsil_lsil),
        'hsil_nilm': int(hsil_nilm)
    }

def delong_auc_ci(y_true, y_probs, class_names, n_bootstrap=2000, seed=42):
    """AUC macro com intervalo por bootstrap; apesar do nome, não usa o método de DeLong."""
    from sklearn.metrics import roc_auc_score

    y_true_np = np.array(y_true)
    y_probs_np = np.array(y_probs)
    n = len(y_true)

    def _auc_macro(idx):
        if len(np.unique(y_true_np[idx])) < len(class_names):
            return None
        
        return roc_auc_score(y_true_np[idx], y_probs_np[idx], multi_class='ovr', average='macro')

    auc_li, auc_ls = bootstrap_ci(_auc_macro, n, n_bootstrap, seed)
    auc_macro = roc_auc_score(y_true, y_probs, multi_class='ovr', average='macro')

    return {
        'estimativa': float(auc_macro),
        'li': auc_li,
        'ls': auc_ls
    }


def gerar_grad_cam_fn(df_fn, model, nome_modelo, device, class_names, n=8):
    """Grava os mapas dos falsos negativos de maior confiança das redes convolucionais."""
    if df_fn.empty or nome_modelo == "vit": return
    print(f"\n[XAI - {nome_modelo.upper()}] Extraindo mapas de atenção para os {n} Falsos Negativos de maior confiança.")
    df_amostra = df_fn.nlargest(n, "confidence")
    gcam = GradCAMManual(model.to(device), nome_modelo)

    for i, row in df_amostra.iterrows():
        img = Image.open(row["filepath"]).convert("RGB")
        tensor = _VAL_TRANSFORM(img).unsqueeze(0).to(device)
        mapa = gcam.gerar_mapa(tensor, class_names.index(row["predicted_label"]))
            
        overlay = sobrepor_heatmap(np.array(img.resize((IMG_SIZE, IMG_SIZE)))/255.0, mapa)
        plt.imshow(overlay)
        plt.title(f"True: {row['true_label']} | Pred: {row['predicted_label']}\nConf: {row['confidence']:.2f}")
        plt.axis("off")
        plt.savefig(f"results/figures/erros/fn_{nome_modelo}_{i}.png", bbox_inches='tight')
        plt.close()

    gcam.remover_hooks()

if __name__ == "__main__":
    modelos = ["resnet50", "efficientnet", "vit"]
    for m in modelos:
        try:
            df_fn = extrair_falsos_negativos(m)
            analisar_padroes_fn(df_fn, m)
        except Exception as e:
            pass
            
    comparar_todos_modelos_mcnemar()
    print("Análise concluída. Verifique a pasta results/figures/erros/")