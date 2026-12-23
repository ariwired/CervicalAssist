"""Perda, dados e laço de treino das redes da iniciação científica."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms
from sklearn.model_selection import StratifiedKFold
from PIL import Image
import numpy as np
from sklearn.metrics import f1_score, classification_report
from cervicalassist.vision.transforms import PadToSquare
from torch import autocast
import random
import os

_DEVICE_TYPE = 'cuda' if torch.cuda.is_available() else 'cpu'

MODELS_DIR = "results/models"

class FocalLoss(nn.Module):
    """Perda focal com peso opcional por classe."""

    def __init__(self, gamma=2.0, alpha=None, reduction='mean'):
        super(FocalLoss, self).__init__()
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
        """Perda do lote; a média, ou o valor por célula se reduction não for "mean"."""
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_weight = (1.0 - pt) ** self.gamma

        if self.alpha is not None:
            alpha_t = self.alpha.to(inputs.device)[targets] if isinstance(self.alpha, torch.Tensor) else self.alpha
            focal_weight = alpha_t * focal_weight

        f_loss = focal_weight * ce_loss

        if self.reduction == 'mean':
            return torch.mean(f_loss)
        return f_loss

class CervicalCellDataset(Dataset):
    """Imagens e rótulos listados num DataFrame com as colunas filepath e label."""

    def __init__(self, dataframe, transform=None):
        self.dataframe = dataframe.reset_index(drop=True)
        self.transform = transform
        self.filepaths = dataframe['filepath'].tolist()
        self.labels = dataframe['label'].tolist()

    def __len__(self):
        """Número de imagens."""
        return len(self.dataframe)

    def __getitem__(self, idx):
        """Imagem transformada e rótulo."""
        caminho_img = self.filepaths[idx]
        label = self.labels[idx]
        
        image = Image.open(caminho_img).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
                
        return image, label

    
def build_transforms(params: dict, img_size: int = 224, stats: tuple = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))) -> tuple:
    """Transformações de treino, com aumento de dados, e de validação."""
    scale_min = float(params.get('aug_scale_min', 0.6))

    brightness = float(params.get('jitter_brightness', 0.3))
    contrast = float(params.get('jitter_contrast', 0.3))
    saturation = float(params.get('jitter_saturation', 0.3))
    hue = float(params.get('jitter_hue', 0.1))

    train_transform = transforms.Compose([
        PadToSquare(),
        transforms.Resize((img_size, img_size), antialias=True),
        transforms.RandomAffine(
            degrees=int(params.get('aug_rotate_deg', 45)), 
            translate=(float(params.get('aug_translate', 0.1)), float(params.get('aug_translate', 0.1))),
            scale=(scale_min, 1.0),
        ),
        transforms.RandomHorizontalFlip(p=float(params.get('aug_flip_prob', 0.5))),
        transforms.RandomVerticalFlip(p=float(params.get('aug_flip_prob', 0.5))),

        transforms.ColorJitter(
            brightness=brightness,
            contrast=contrast,
            saturation=saturation,
            hue=hue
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
    """Fixa as sementes e desliga as otimizações não determinísticas da GPU."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed) 
    
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def seed_worker(worker_id):
    """Semente de cada processo do DataLoader."""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def train_one_epoch(model, loader, criterion, optimizer, device, scaler):
    """Treina uma época e devolve a perda média."""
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
    """F1 macro do modelo ou, com full_report, também perda, F1 de HSIL e relatório por classe."""
    model.eval()
    running_loss = 0.0
    all_preds, all_labels = [], []

    with torch.no_grad():
        for inputs, labels in loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)

            if criterion is not None:
                loss = criterion(outputs, labels)
                running_loss += loss.item() * inputs.size(0)

            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    f1 = f1_score(all_labels, all_preds, average='macro', zero_division=0)

    if not full_report:
        return f1

    f1_hsil = 0.0
    if 'HSIL' in class_names:
        hsil_idx = class_names.index('HSIL')
        f1_per_class = f1_score(all_labels, all_preds, average=None, zero_division=0)
        f1_hsil = float(f1_per_class[hsil_idx])

    epoch_loss = running_loss / len(loader.dataset)
    report = classification_report(
        all_labels, all_preds,
        target_names=class_names,
        output_dict=True,
        zero_division=0
    )
    return epoch_loss, f1, f1_hsil, report