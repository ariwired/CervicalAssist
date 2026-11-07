"""Componentes de treino da IC: perda focal, *dataset*, transformações e laços de época.

Este módulo documenta como os checkpoints foram produzidos. O TCC não
retreina os modelos; alterar estes componentes não muda os artefatos
versionados, mas os afastaria do que gerou os resultados.
"""

from __future__ import annotations

import os
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import classification_report, f1_score
from torch import autocast
from torch.utils.data import Dataset
from torchvision import transforms

from cervicalassist.vision.transforms import PadToSquare

_DEVICE_TYPE = 'cuda' if torch.cuda.is_available() else 'cpu'

MODELS_DIR = "results/models"
IMAGENET_STATS = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))


class FocalLoss(nn.Module):
    """Perda focal de Lin et al. (2017) sobre a entropia cruzada.

    Args:
        gamma: Fator de foco; ``0`` equivale à entropia cruzada.
        alpha: Peso por classe (lista, array ou tensor) ou escalar global.
        reduction: ``'mean'`` ou ``'none'``.
    """

    def __init__(self, gamma=2.0, alpha=None, reduction='mean'):
        super().__init__()
        self.gamma = gamma
        self.reduction = reduction
        if alpha is None:
            self.alpha = None
        elif isinstance(alpha, (list, np.ndarray)):
            self.alpha = torch.tensor(alpha, dtype=torch.float32)
        elif isinstance(alpha, torch.Tensor):
            self.alpha = alpha.float()
        else:
            self.alpha = float(alpha)

    def forward(self, inputs, targets):
        """Calcula a perda para *logits* ``inputs`` e índices de classe ``targets``."""
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_weight = (1.0 - pt) ** self.gamma
        if self.alpha is not None:
            alpha_t = self.alpha.to(inputs.device)[targets] if isinstance(self.alpha, torch.Tensor) else self.alpha
            focal_weight = alpha_t * focal_weight
        f_loss = focal_weight * ce_loss
        return torch.mean(f_loss) if self.reduction == 'mean' else f_loss


class CervicalCellDataset(Dataset):
    """*Dataset* a partir de um DataFrame com ``filepath`` e ``label``.

    Args:
        dataframe: Partição (CSV de ``data/splits``).
        transform: Transformação aplicada a cada imagem.
    """

    def __init__(self, dataframe, transform=None):
        self.dataframe = dataframe.reset_index(drop=True)
        self.transform = transform
        self.filepaths = dataframe['filepath'].tolist()
        self.labels = dataframe['label'].tolist()

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, idx):
        image = Image.open(self.filepaths[idx]).convert('RGB')
        if self.transform:
            image = self.transform(image)
        return image, self.labels[idx]


def build_transforms(params: dict, img_size: int = 224, stats: tuple = IMAGENET_STATS) -> tuple:
    """Transformações de treino (com aumento de dados) e de validação.

    As imagens de entrada já passaram por CLAHE offline. Saturação e matiz do
    ``ColorJitter`` não fizeram parte do HPO e usam os valores padrão (0,3 e
    0,1); como o matiz altera a cor da coloração, essa escolha deve ser
    citada como limitação.

    Args:
        params: Hiperparâmetros (``aug_*`` e ``jitter_*``).
        img_size: Lado da imagem de entrada.
        stats: Média e desvio de normalização.

    Returns:
        ``(transformação de treino, transformação de validação)``.
    """
    translate = float(params.get('aug_translate', 0.1))
    flip = float(params.get('aug_flip_prob', 0.5))
    train_transform = transforms.Compose([
        PadToSquare(),
        transforms.Resize((img_size, img_size), antialias=True),
        transforms.RandomAffine(
            degrees=int(params.get('aug_rotate_deg', 45)),
            translate=(translate, translate),
            scale=(float(params.get('aug_scale_min', 0.6)), 1.0),
        ),
        transforms.RandomHorizontalFlip(p=flip),
        transforms.RandomVerticalFlip(p=flip),
        transforms.ColorJitter(
            brightness=float(params.get('jitter_brightness', 0.3)),
            contrast=float(params.get('jitter_contrast', 0.3)),
            saturation=float(params.get('jitter_saturation', 0.3)),
            hue=float(params.get('jitter_hue', 0.1)),
        ),
        transforms.ToTensor(),
        transforms.Normalize(*stats),
    ])
    val_transform = transforms.Compose([
        PadToSquare(),
        transforms.Resize((img_size, img_size), antialias=True),
        transforms.ToTensor(),
        transforms.Normalize(*stats),
    ])
    return train_transform, val_transform


def set_seed(seed=42):
    """Fixa as sementes de ``random``, NumPy e PyTorch e ativa cuDNN determinístico.

    Não garante reprodução bit a bit com AMP e múltiplos *workers*.
    """
    random.seed(seed)
    np.random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def seed_worker(worker_id):
    """``worker_init_fn`` que deriva sementes por *worker* da semente do PyTorch."""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def train_one_epoch(model, loader, criterion, optimizer, device, scaler):
    """Uma época de treino com precisão mista (AMP) quando há GPU.

    Returns:
        Perda média por amostra.
    """
    model.train()
    running_loss = 0.0
    for inputs, labels in loader:
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()
        with autocast(device_type=_DEVICE_TYPE, enabled=(_DEVICE_TYPE == 'cuda')):
            outputs = model(inputs)
            loss = criterion(outputs, labels)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        running_loss += loss.item() * inputs.size(0)
    return running_loss / len(loader.dataset)


def evaluate(model, loader, criterion, device, class_names, full_report=False):
    """Avalia o modelo em um *loader*.

    Args:
        model: Rede a avaliar.
        loader: *DataLoader* sem embaralhamento.
        criterion: Perda; ``None`` dispensa o cálculo.
        device: Dispositivo.
        class_names: Nomes das classes na ordem dos índices.
        full_report: Se ``True``, devolve também perda, F1 de HSIL e relatório.

    Returns:
        F1 macro, ou ``(perda, F1 macro, F1 HSIL, relatório)`` com
        ``full_report=True``.
    """
    model.eval()
    running_loss = 0.0
    all_preds, all_labels = [], []
    with torch.no_grad():
        for inputs, labels in loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            if criterion is not None:
                running_loss += criterion(outputs, labels).item() * inputs.size(0)
            all_preds.extend(outputs.argmax(1).cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    f1 = f1_score(all_labels, all_preds, average='macro', zero_division=0)
    if not full_report:
        return f1
    f1_hsil = 0.0
    if 'HSIL' in class_names:
        f1_per_class = f1_score(all_labels, all_preds, average=None, zero_division=0)
        f1_hsil = float(f1_per_class[class_names.index('HSIL')])
    report = classification_report(all_labels, all_preds, target_names=class_names, output_dict=True, zero_division=0)
    return running_loss / len(loader.dataset), f1, f1_hsil, report
