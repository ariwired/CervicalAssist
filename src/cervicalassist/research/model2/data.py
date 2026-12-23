"""Partições do modelo 2: SIPaKMeD e Herlev como no modelo 1 e CRIC dividido por imagem.

Os caminhos gravados são relativos a uma raiz, para que o mesmo CSV sirva em outra
máquina: "datasets:" é a pasta das bases (CERVICALASSIST_DATASETS) e "repo:" é a
raiz do repositório.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from ...config.paths import REPO_ROOT

CLASS_NAMES = ("HSIL", "LSIL", "NILM")
LABEL_OF = {name: i for i, name in enumerate(CLASS_NAMES)}
SPLITS = ("train", "val", "test")
ORIGINS = ("sipakmed", "herlev", "cric")

CRIC_MAPPING: dict[str, str | None] = {
    "NILM": "NILM",
    "LSIL": "LSIL",
    "HSIL": "HSIL",
    "SCC": "HSIL",
    "ASC-US": None,
    "ASC-H": None,
}
SEVERITY = {"NILM": 0, "LSIL": 1, "HSIL": 2}

DATASETS_PREFIX = "datasets:"
REPO_PREFIX = "repo:"
CRIC_PREFIX = "repo:outputs/cric"

COLUMNS = ["cell_id", "path", "origin", "native_class", "target_class", "label", "group", "split"]


def map_cric_label(bethesda: str) -> str | None:
    """Converte a classe do CRIC; devolve None para ASC-US e ASC-H."""
    try:
        return CRIC_MAPPING[bethesda]
    except KeyError as exc:
        raise KeyError(f"Classe do CRIC desconhecida: {bethesda!r}") from exc


def cric_cells(manifest: pd.DataFrame, crops_prefix: str = CRIC_PREFIX) -> pd.DataFrame:
    """Células do CRIC com rótulo harmonizado; ASC-US e ASC-H ficam de fora."""
    df = manifest.copy()
    df["target_class"] = df["bethesda"].map(map_cric_label)
    df = df[df["target_class"].notna()].copy()
    return pd.DataFrame(
        {
            "cell_id": df["cell_key"].astype(str),
            "path": [f"{crops_prefix}/{p}" for p in df["crop_path"]],
            "origin": "cric",
            "native_class": df["bethesda"].astype(str),
            "target_class": df["target_class"].astype(str),
            "label": df["target_class"].map(LABEL_OF).astype(int),
            "group": [f"cric:{i}" for i in df["image_id"]],
            "image_id": df["image_id"].astype(int),
        }
    ).reset_index(drop=True)


def image_strata(cells: pd.DataFrame) -> pd.Series:
    """Pior classe incluída em cada imagem (HSIL > LSIL > NILM)."""
    worst = cells.groupby("image_id")["target_class"].agg(lambda s: max(s, key=SEVERITY.__getitem__))
    return worst.sort_index()


def split_cric_by_image(cells: pd.DataFrame, fractions: tuple[float, float, float], seed: int) -> dict[int, str]:
    """Atribui cada imagem a uma partição, estratificando pela pior classe da imagem."""
    if not np.isclose(sum(fractions), 1.0):
        raise ValueError("as frações precisam somar 1")
    strata = image_strata(cells)
    images = strata.index.to_numpy()
    train_frac, val_frac, test_frac = fractions
    rest, test = train_test_split(images, test_size=test_frac, stratify=strata.loc[images], random_state=seed)
    train, val = train_test_split(
        rest, test_size=val_frac / (train_frac + val_frac), stratify=strata.loc[rest], random_state=seed
    )
    assignment = {int(i): "train" for i in train}
    assignment.update({int(i): "val" for i in val})
    assignment.update({int(i): "test" for i in test})
    return assignment


def canonical_cells(split_csv: Path, split: str) -> pd.DataFrame:
    """Células de uma partição do modelo 1 no formato comum."""
    df = pd.read_csv(split_csv)
    return pd.DataFrame(
        {
            "cell_id": df["cell_id"].astype(str),
            "path": [f"{DATASETS_PREFIX}{p}" for p in df["relative_path"]],
            "origin": df["origin"].astype(str),
            "native_class": df["native_class"].astype(str),
            "target_class": df["target_class"].astype(str),
            "label": df["label"].astype(int),
            "group": df["group"].astype(str),
            "split": split,
        }
    )


def build_splits(
    canonical_dir: Path,
    cric_manifest: Path,
    fractions: tuple[float, float, float],
    seed: int,
) -> pd.DataFrame:
    """Une os splits canônicos (SIPaKMeD e Herlev) ao CRIC separado por imagem."""
    parts = [canonical_cells(canonical_dir / f"{s}_split.csv", s) for s in SPLITS]
    cric = cric_cells(pd.read_csv(cric_manifest))
    assignment = split_cric_by_image(cric, fractions, seed)
    cric["split"] = cric["image_id"].map(assignment)
    parts.append(cric.drop(columns="image_id"))
    out = pd.concat(parts, ignore_index=True)[COLUMNS]
    check_splits(out)
    return out


def check_splits(df: pd.DataFrame) -> None:
    """Falha se houver célula repetida, rótulo incoerente ou grupo em mais de uma partição.

    O Herlev canônico tem um grupo compartilhado entre treino e teste, já
    registrado na auditoria (audit_groups.json); ele é tolerado e nenhum outro.
    """
    if df["cell_id"].duplicated().any():
        raise ValueError("célula repetida entre partições")
    if not (df["label"] == df["target_class"].map(LABEL_OF)).all():
        raise ValueError("rótulo numérico incoerente com a classe")
    if not set(df["split"]).issubset(SPLITS):
        raise ValueError("partição desconhecida")
    per_group = df.groupby("group")["split"].nunique()
    shared = per_group[per_group > 1]
    unexpected = [g for g in shared.index if not str(g).startswith("herlev:")]
    if unexpected:
        raise ValueError(f"grupos em mais de uma partição: {unexpected[:5]}")
    if len(shared) > 1:
        raise ValueError(f"mais grupos do Herlev compartilhados que o registrado na auditoria: {list(shared.index)}")


def summary(df: pd.DataFrame) -> pd.DataFrame:
    """Contagem de células e de grupos por partição, base e classe."""
    counts = df.groupby(["split", "origin", "target_class"]).size().unstack(fill_value=0)
    counts["groups"] = df.groupby(["split", "origin"])["group"].nunique()
    return counts


def resolve(path: str, datasets_root: Path, repo_root: Path = REPO_ROOT) -> Path:
    """Converte um caminho gravado na partição em caminho do disco."""
    if path.startswith(DATASETS_PREFIX):
        return datasets_root / path[len(DATASETS_PREFIX) :]
    if path.startswith(REPO_PREFIX):
        return repo_root / path[len(REPO_PREFIX) :]
    raise ValueError(f"caminho sem raiz conhecida: {path!r}")
