"""Avaliação externa na base CRIC sob protocolo congelado.

O fluxo tem três etapas e a última só roda se as anteriores foram cumpridas:

1. ``check_protocol``: valida o protocolo e descreve a base (contagens por
   rótulo, células próximas da borda), **sem inferência**.
2. ``freeze_protocol``: grava o *hash* do protocolo, dos artefatos e a
   revisão do código. Nenhum campo de decisão pode estar vazio.
3. ``run_cric_evaluation``: exige protocolo congelado e inalterado,
   artefatos idênticos aos do congelamento e confirmação do enquadramento
   ético. Qualquer mudança posterior deve virar nova versão do protocolo,
   registrada como desvio.

As decisões metodológicas (perfil de CLAHE, tamanho do recorte, política de
borda) ficam no arquivo de protocolo e são da autora e do orientador; o
código não escolhe valores por elas.
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from ..config import git_revision, load_manifest, resolve_repo_path, sha256_file
from ..errors import CervicalAssistError
from .compare import PRED_PREFIX, bootstrap_table, descriptive_metrics, disagreement_summary, pairwise_mcnemar
from .records import new_run_dir, write_json, write_run_record

logger = logging.getLogger("cervicalassist.evaluation")

BORDER_POLICIES = ("shift_inside", "pad_reflect", "exclude")
REQUIRED_DECISIONS = (
    ("dataset", "annotations_csv"),
    ("dataset", "images_dir"),
    ("crop", "size_px"),
    ("crop", "border_policy"),
    ("preprocessing_profile",),
)
ENSEMBLE = "stacking"


class ProtocolError(CervicalAssistError):
    """Protocolo incompleto, alterado após o congelamento ou sem pré-requisitos."""

    default_user_message = "Protocolo de avaliação externa inválido."


@dataclass(frozen=True)
class Cell:
    """Célula anotada na base CRIC.

    Attributes:
        image_id: Identificador da imagem, usado como grupo do bootstrap.
        image_file: Arquivo da imagem de campo.
        cell_id: Identificador da célula.
        native_label: Rótulo Bethesda original da base.
        label: ``NILM``, ``LSIL`` ou ``HSIL`` para as métricas principais;
            ``None`` para categorias sem saída correspondente.
        x: Coordenada horizontal do núcleo, em pixels.
        y: Coordenada vertical do núcleo, em pixels.
    """

    image_id: str
    image_file: str
    cell_id: str
    native_label: str
    label: str | None
    x: float
    y: float


def _get(d: dict, path: tuple[str, ...]):
    for key in path:
        d = d.get(key) if isinstance(d, dict) else None
    return d


def canonical_hash(protocol: dict) -> str:
    """SHA-256 do protocolo serializado de forma canônica (chaves ordenadas)."""
    payload = json.dumps(protocol, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def load_protocol(path: Path) -> dict:
    """Lê o protocolo JSON.

    Raises:
        ProtocolError: Se o arquivo não existir ou não for JSON válido.
    """
    path = resolve_repo_path(path)
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ProtocolError(f"Protocolo ilegível: {path}: {exc}") from exc


def validate_protocol(protocol: dict, manifest: dict) -> list[str]:
    """Lista os problemas que impedem congelar o protocolo.

    Args:
        protocol: Protocolo carregado.
        manifest: Manifest, para conferir o perfil de pré-processamento.

    Returns:
        Lista de problemas; vazia se o protocolo puder ser congelado.
    """
    problems = [f"campo de decisão vazio: {'.'.join(p)}" for p in REQUIRED_DECISIONS if _get(protocol, p) in (None, "")]
    profile = protocol.get("preprocessing_profile")
    if profile and profile not in manifest["preprocessing"]["profiles"]:
        problems.append(f"preprocessing_profile {profile!r} não existe no manifest")
    policy = _get(protocol, ("crop", "border_policy"))
    if policy and policy not in BORDER_POLICIES:
        problems.append(f"crop.border_policy deve ser um de {BORDER_POLICIES}")
    size = _get(protocol, ("crop", "size_px"))
    if size is not None and (not isinstance(size, int) or size < 16):
        problems.append("crop.size_px deve ser inteiro ≥ 16")
    targets = set((protocol.get("label_mapping") or {}).values())
    if not targets or not targets <= set(manifest["class_order"]):
        problems.append("label_mapping deve mapear rótulos nativos para classes do manifest")
    return problems


def load_cells(protocol: dict) -> list[Cell]:
    """Lê as anotações e converte cada linha em ``Cell``.

    Rótulos em ``label_mapping`` recebem a classe correspondente; rótulos em
    ``secondary_labels`` recebem ``label=None``; qualquer outro rótulo é erro,
    para que nada seja descartado silenciosamente.

    Raises:
        ProtocolError: Se o CSV não existir, faltar alguma coluna ou houver
            rótulo não previsto no protocolo.
    """
    csv_path = resolve_repo_path(protocol["dataset"]["annotations_csv"])
    if not csv_path.is_file():
        raise ProtocolError(f"Anotações não encontradas: {csv_path}")
    cols = protocol["columns"]
    df = pd.read_csv(csv_path, dtype=str)
    missing = [c for c in cols.values() if c not in df.columns]
    if missing:
        raise ProtocolError(f"Colunas ausentes em {csv_path.name}: {missing}. Presentes: {list(df.columns)}")
    mapping = protocol["label_mapping"]
    secondary = set(protocol.get("secondary_labels", []))
    unknown = sorted(set(df[cols["label"]]) - set(mapping) - secondary)
    if unknown:
        raise ProtocolError(f"Rótulos não previstos no protocolo: {unknown}")
    return [
        Cell(
            image_id=str(r[cols["image_id"]]),
            image_file=str(r[cols["image"]]),
            cell_id=str(r[cols["cell_id"]]),
            native_label=str(r[cols["label"]]),
            label=mapping.get(r[cols["label"]]),
            x=float(r[cols["x"]]),
            y=float(r[cols["y"]]),
        )
        for _, r in df.iterrows()
    ]


def crop_cell(image: Image.Image, x: float, y: float, size: int, policy: str) -> Image.Image | None:
    """Recorta uma janela quadrada centrada no núcleo.

    Args:
        image: Imagem de campo RGB.
        x: Coordenada horizontal do núcleo.
        y: Coordenada vertical do núcleo.
        size: Lado da janela, em pixels.
        policy: ``shift_inside`` desloca a janela para dentro da imagem;
            ``pad_reflect`` completa por reflexão o que exceder a borda;
            ``exclude`` devolve ``None`` se a janela exceder a borda.

    Returns:
        O recorte ``size × size`` ou ``None`` (política ``exclude``).
    """
    w, h = image.size
    left, top = int(round(x - size / 2)), int(round(y - size / 2))
    right, bottom = left + size, top + size
    inside = left >= 0 and top >= 0 and right <= w and bottom <= h
    if inside:
        return image.crop((left, top, right, bottom))
    if policy == "exclude":
        return None
    if policy == "shift_inside" and size <= w and size <= h:
        left, top = min(max(left, 0), w - size), min(max(top, 0), h - size)
        return image.crop((left, top, left + size, top + size))
    arr = np.asarray(image)
    pad = ((max(0, -top), max(0, bottom - h)), (max(0, -left), max(0, right - w)), (0, 0))
    padded = np.pad(arr, pad, mode="reflect")
    ox, oy = left + pad[1][0], top + pad[0][0]
    return Image.fromarray(padded[oy:oy + size, ox:ox + size])


def _artifact_fingerprint(manifest: dict) -> dict:
    out = {key: cfg.get("checkpoint_sha256") for key, cfg in manifest["base_models"].items()}
    out["stacking"] = manifest["stacking"].get("artifact_sha256")
    out["preprocessing"] = canonical_hash(manifest["preprocessing"])
    return out


def freeze_path(protocol_path: Path) -> Path:
    """Arquivo de congelamento associado ao protocolo (``<nome>.freeze.json``)."""
    protocol_path = resolve_repo_path(protocol_path)
    return protocol_path.with_name(protocol_path.stem + ".freeze.json")


def check_protocol(protocol_path: Path) -> dict:
    """Valida o protocolo e descreve a base, sem executar nenhum modelo.

    Returns:
        ``problems`` (impedimentos para congelar) e, se as anotações puderem
        ser lidas, contagens por rótulo nativo, de imagens e de células cuja
        janela excede a borda.
    """
    manifest = load_manifest()
    protocol = load_protocol(protocol_path)
    report = {"problems": validate_protocol(protocol, manifest)}
    if _get(protocol, ("dataset", "annotations_csv")):
        try:
            cells = load_cells(protocol)
        except ProtocolError as exc:
            report["problems"].append(exc.user_message)
            return report
        report["n_cells"] = len(cells)
        report["n_images"] = len({c.image_id for c in cells})
        report["native_label_counts"] = pd.Series([c.native_label for c in cells]).value_counts().to_dict()
        report["main_label_counts"] = pd.Series([c.label for c in cells if c.label]).value_counts().to_dict()
    return report


def freeze_protocol(protocol_path: Path) -> Path:
    """Congela o protocolo, registrando *hashes* e versão do código.

    Raises:
        ProtocolError: Se houver problemas de validação ou se já existir um
            congelamento (alterações exigem nova versão do protocolo).
    """
    manifest = load_manifest()
    protocol = load_protocol(protocol_path)
    problems = validate_protocol(protocol, manifest)
    if problems:
        raise ProtocolError("Protocolo incompleto:\n- " + "\n- ".join(problems))
    target = freeze_path(protocol_path)
    if target.exists():
        raise ProtocolError(
            f"{target.name} já existe. Para mudar o protocolo, crie uma nova versão e registre o desvio."
        )
    record = {
        "frozen_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "protocol_file": str(resolve_repo_path(protocol_path)),
        "protocol_sha256": canonical_hash(protocol),
        "annotations_sha256": sha256_file(resolve_repo_path(protocol["dataset"]["annotations_csv"])),
        "artifacts": _artifact_fingerprint(manifest),
        "code_revision": git_revision(),
    }
    write_json(target, record)
    return target


def _assert_runnable(protocol_path: Path, protocol: dict, manifest: dict) -> dict:
    target = freeze_path(protocol_path)
    if not target.is_file():
        raise ProtocolError("Protocolo não congelado. Execute o comando freeze antes da primeira inferência.")
    frozen = json.loads(target.read_text(encoding="utf-8"))
    if canonical_hash(protocol) != frozen["protocol_sha256"]:
        raise ProtocolError("O protocolo foi alterado após o congelamento. Crie nova versão e registre o desvio.")
    if _artifact_fingerprint(manifest) != frozen["artifacts"]:
        raise ProtocolError("Modelos, meta-modelo ou pré-processamento diferem dos registrados no congelamento.")
    annotations = resolve_repo_path(protocol["dataset"]["annotations_csv"])
    if sha256_file(annotations) != frozen["annotations_sha256"]:
        raise ProtocolError("O arquivo de anotações mudou desde o congelamento.")
    ethics = protocol.get("ethics_clearance") or {}
    if not ethics.get("confirmed") or not ethics.get("reference"):
        raise ProtocolError(
            "Enquadramento ético não confirmado. Preencha ethics_clearance.confirmed e .reference "
            "após a verificação com a orientação e o CEP."
        )
    return frozen


def run_cric_evaluation(protocol_path: Path, out_dir: Path | None = None, engine=None) -> Path:
    """Executa a avaliação externa sob o protocolo congelado.

    Arquivos gravados: ``predictions_cells.csv`` (todas as células
    processadas, inclusive categorias secundárias), ``exclusions.csv``,
    ``metrics.json``, ``bootstrap_ci.csv``, ``mcnemar.csv``,
    ``secondary_crosstab.csv``, ``disagreement.json`` e ``run.json``.

    Args:
        protocol_path: Arquivo de protocolo.
        out_dir: Diretório de saída; padrão: novo em ``results/evaluation``.
        engine: ``InferenceEngine`` já carregado (para testes); padrão: um
            novo, com verificação de integridade.

    Returns:
        O diretório da execução.

    Raises:
        ProtocolError: Se algum pré-requisito do protocolo não for cumprido.
    """
    from ..inference import InferenceEngine

    manifest = load_manifest()
    protocol = load_protocol(protocol_path)
    frozen = _assert_runnable(protocol_path, protocol, manifest)
    cells = load_cells(protocol)
    engine = engine or InferenceEngine()
    out_dir = out_dir or new_run_dir("cric")
    images_dir = resolve_repo_path(protocol["dataset"]["images_dir"])
    size, policy = protocol["crop"]["size_px"], protocol["crop"]["border_policy"]
    profile = protocol["preprocessing_profile"]
    base_keys = list(manifest["base_models"])
    prefixes = {k: manifest["base_models"][k]["feature_prefix"] for k in base_keys}

    rows, exclusions, cache = [], [], {}
    for cell in cells:
        reason = None
        try:
            if cell.image_file not in cache:
                cache.clear()
                cache[cell.image_file] = Image.open(images_dir / cell.image_file).convert("RGB")
            crop = crop_cell(cache[cell.image_file], cell.x, cell.y, size, policy)
            if crop is None:
                reason = "janela excede a borda (política exclude)"
            else:
                result = engine.predict(crop, profile, generate_xai=False, explain_stacking=False)
        except CervicalAssistError as exc:
            reason = exc.user_message
        except OSError as exc:
            reason = f"falha ao ler imagem: {exc}"
        if reason:
            exclusions.append({"image_id": cell.image_id, "cell_id": cell.cell_id,
                               "native_label": cell.native_label, "reason": reason})
            continue
        row = {"image_id": cell.image_id, "cell_id": cell.cell_id, "native_label": cell.native_label,
               "y_true": cell.label, "group": cell.image_id}
        for key in base_keys:
            info = result["base_models"][key]
            row[PRED_PREFIX + prefixes[key]] = info["predicted_class"]
            for c, p in info["probabilities"].items():
                row[f"prob_{prefixes[key]}_{c}"] = p
        row[PRED_PREFIX + ENSEMBLE] = result["predicted_class"]
        for c, p in result["ensemble"]["probabilities"].items():
            row[f"prob_{ENSEMBLE}_{c}"] = p
        rows.append(row)

    all_rows = pd.DataFrame(rows)
    all_rows.to_csv(out_dir / "predictions_cells.csv", index=False)
    pd.DataFrame(exclusions, columns=["image_id", "cell_id", "native_label", "reason"]).to_csv(
        out_dir / "exclusions.csv", index=False
    )
    classes = list(manifest["class_order"])
    boot = protocol.get("bootstrap", {})
    if not all_rows.empty:
        main = all_rows[all_rows["y_true"].notna()].reset_index(drop=True)
        secondary = all_rows[all_rows["y_true"].isna()]
        write_json(out_dir / "metrics.json", descriptive_metrics(main, classes))
        bootstrap_table(main, classes, boot.get("iterations", 2000), boot.get("seed", 42)).to_csv(
            out_dir / "bootstrap_ci.csv", index=False
        )
        pairwise_mcnemar(main, protocol.get("mcnemar", {}).get("variant", "p_chi2_cc")).to_csv(
            out_dir / "mcnemar.csv", index=False
        )
        write_json(out_dir / "disagreement.json", disagreement_summary(main, list(prefixes.values()), ENSEMBLE))
        crosstabs = [
            pd.crosstab(secondary["native_label"], secondary[PRED_PREFIX + clf]).assign(classifier=clf)
            for clf in [*prefixes.values(), ENSEMBLE]
        ] if not secondary.empty else []
        if crosstabs:
            pd.concat(crosstabs).to_csv(out_dir / "secondary_crosstab.csv")

    inputs = [resolve_repo_path(protocol_path), freeze_path(protocol_path),
              resolve_repo_path(protocol["dataset"]["annotations_csv"])]
    write_run_record(
        out_dir, "cric", inputs,
        {"protocol": protocol, "protocol_sha256": frozen["protocol_sha256"]},
        {"freeze_record": frozen, "n_cells_annotated": len(cells), "n_cells_processed": len(rows),
         "n_cells_excluded": len(exclusions), "artifacts_loaded_sha256": {
             **{k: m.checkpoint_sha256 for k, m in engine.models.items()}, "stacking": engine.meta.sha256}},
    )
    logger.info("Avaliação CRIC gravada em %s (%d células, %d exclusões).", out_dir, len(rows), len(exclusions))
    return out_dir
