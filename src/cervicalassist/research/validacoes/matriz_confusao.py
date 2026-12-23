"""Figuras de matriz de confusão, curva ROC e curva de precisão e revocação."""

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, auc, precision_recall_curve, average_precision_score
from sklearn.preprocessing import label_binarize

def plotar_e_salvar_matriz(y_true, y_pred, nomes_classes, nome_modelo):
    """Grava a figura da matriz de confusão."""
    cm = confusion_matrix(y_true, y_pred)

    fig, ax = plt.subplots(figsize=(5, 4), dpi=300)
    sns.set_theme(style="white")

    sns.heatmap(
        cm,
        annot=cm,
        fmt='d',
        cmap='Blues',
        xticklabels=nomes_classes,
        yticklabels=nomes_classes,
        linewidths=0.5,
        linecolor='white',
        square=True,
        cbar=True,
        annot_kws={"size": 14, "fontweight": "bold"},
        ax=ax,
    )

    ax.set_title(f'Matriz de Confusão - {nome_modelo.upper()}', fontsize=11, fontweight='bold', pad=8)
    ax.set_ylabel('Classe Verdadeira Especialista', fontsize=10, fontweight='bold', labelpad=8)
    ax.set_xlabel('Classe Prevista Modelo', fontsize=10, fontweight='bold', labelpad=8)
    ax.tick_params(axis='both', labelsize=10, width=2)

    for spine in ax.spines.values():
        spine.set_linewidth(1.5)

    plt.tight_layout()
    caminho = os.path.join('results', 'figures', f'matriz_confusao_{nome_modelo}.png')
    plt.savefig(caminho, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"-> Matriz salva em: {caminho}")

def plotar_pr_curve(y_true, y_probs, class_names, nome_modelo):
    """Grava a curva de precisão e revocação de cada classe."""
    os.makedirs('results/plots', exist_ok=True)
    plt.figure(figsize=(8, 6))

    for i, cls in enumerate(class_names):
        y_true_bin = (np.array(y_true) == i).astype(int)
        y_probs_bin = np.array(y_probs)[:, i]
        
        precision, recall, _ = precision_recall_curve(y_true_bin, y_probs_bin)
        ap = average_precision_score(y_true_bin, y_probs_bin)
        
        plt.plot(recall, precision, lw=2, label=f'{cls} (AP={ap:.4f})')

    plt.xlabel('Recall (Sensibilidade)')
    plt.ylabel('Precision (VPP)')
    plt.title(f'Precision-Recall Curve — {nome_modelo}')
    plt.legend(loc='lower left')
    plt.grid(True, linestyle='--', alpha=0.7)
    
    caminho_salvar = f'results/plots/pr_curve_{nome_modelo}.png'
    plt.savefig(caminho_salvar, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"-> Curva PR salva em: {caminho_salvar}")

def plotar_e_salvar_roc(y_true, y_probs, nomes_classes, nome_modelo):
    """Grava a curva ROC de cada classe e a macro, e devolve as áreas."""
    if isinstance(y_true[0], str):
        y_true = [nomes_classes.index(label) for label in y_true]

    y_true_bin = label_binarize(y_true, classes=range(len(nomes_classes)))
    n_classes = len(nomes_classes)

    fpr, tpr, roc_auc = {}, {}, {}
    for i in range(n_classes):
        fpr[i], tpr[i], _ = roc_curve(y_true_bin[:, i], y_probs[:, i])
        roc_auc[i] = auc(fpr[i], tpr[i])

    all_fpr = np.unique(np.concatenate([fpr[i] for i in range(n_classes)]))
    mean_tpr = np.zeros_like(all_fpr)

    for i in range(n_classes):
        mean_tpr += np.interp(all_fpr, fpr[i], tpr[i])

    mean_tpr /= n_classes
    fpr["macro"] = all_fpr
    tpr["macro"] = mean_tpr
    roc_auc["macro"] = auc(fpr["macro"], tpr["macro"])

    fig, ax = plt.subplots(figsize=(5, 4), dpi=300)
    ax.set_facecolor('white')
    ax.grid(True, alpha=0.35, linewidth=0.8)

    ax.plot([0, 1], [0, 1], 'k--', linewidth=1.5)

    ax.plot(fpr["macro"], tpr["macro"], label=f'Macro-average ROC curve (AUC = {roc_auc["macro"]:.4f})', color='navy', linestyle=':', linewidth=2.5)

    cores = ['cyan', 'darkorange', 'cornflowerblue', 'green', 'red']
    for i, cor in zip(range(n_classes), cores[:n_classes]):
        ax.plot(fpr[i], tpr[i], color=cor, lw=2.5, label=f'ROC {nomes_classes[i]} (AUC = {roc_auc[i]:.4f})')

    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('Taxa de Falsos Positivos (FPR)', fontsize=10, fontweight='bold', labelpad=8)
    ax.set_ylabel('Taxa de Verdadeiros Positivos (TPR)', fontsize=10, fontweight='bold', labelpad=8)
    ax.set_title(f'Curva ROC Multiclasse - {nome_modelo.upper()}', fontsize=11, fontweight='bold', pad=8)

    ax.tick_params(axis='both', labelsize=9, width=2)

    ax.legend(loc='lower right', fontsize=7.5, framealpha=0.9, handlelength=2, borderpad=0.6)

    for spine in ax.spines.values():
        spine.set_linewidth(1.5)

    plt.tight_layout()
    caminho = os.path.join('results', 'figures', f'roc_curve_{nome_modelo}.png')
    plt.savefig(caminho, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"-> ROC salva em: {caminho}")

    return {"macro_auc": roc_auc["macro"], **{nomes_classes[i]: roc_auc[i] for i in range(n_classes)}}