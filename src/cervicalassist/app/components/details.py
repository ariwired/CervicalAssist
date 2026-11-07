"""Detalhes técnicos da análise: tempos, versões, features e exportação."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from ..constants import ORIGINS
from ..export import record_to_json, result_to_record


def _timing_rows(result: dict) -> list[dict]:
    t = result["metadata"]["timings_ms"]
    models = result["base_models"]
    rows = [{"Etapa": "Pré-processamento", "ms": t["preprocessing"]}]
    rows += [{"Etapa": models[k]["display_name"], "ms": v} for k, v in t["models"].items()]
    rows += [{"Etapa": "Stacking", "ms": t["stacking"]}]
    rows += [{"Etapa": f"Grad-CAM {models[k]['display_name']}", "ms": v} for k, v in t["gradcam"].items()]
    return rows


def _revision_text(meta: dict) -> str:
    rev = meta.get("code_revision") or {}
    commit = (rev.get("commit") or "desconhecido")[:10]
    return f"{commit}{' (com alterações locais)' if rev.get('dirty') else ''}"


def render_details(result: dict, input_sha256: str | None = None, input_name: str | None = None,
                   ground_truth: dict | None = None) -> None:
    """Painel expansível com os detalhes e o botão de exportação em JSON."""
    record = result_to_record(result, input_sha256, input_name, ground_truth)
    st.download_button(
        "Baixar registro da análise (JSON)",
        data=record_to_json(record),
        file_name=f"cervicalassist_{(input_sha256 or 'analise')[:12]}.json",
        mime="application/json",
    )
    with st.expander("Detalhes técnicos"):
        m = result["metadata"]
        st.write(
            f"Device: {m['device_name']} · Origem: {ORIGINS.get(m['dataset_profile'])} "
            f"(CLAHE clipLimit {m['clahe_clip_limit']}) · Modelos: {m['model_version']} · "
            f"Código: {_revision_text(m)}"
        )
        st.write(f"Tempo total de processamento: {m['timings_ms']['total'] / 1000:.2f} s (por célula)")
        st.dataframe(pd.DataFrame(_timing_rows(result)).assign(ms=lambda d: d["ms"].round(1)), hide_index=True)
        st.markdown("**SHA-256 dos artefatos usados**")
        st.dataframe(
            pd.DataFrame([{"Artefato": k, "SHA-256": v} for k, v in (m.get("artifact_sha256") or {}).items()]),
            hide_index=True,
            width="stretch",
        )
        st.markdown("**Features de entrada do stacking**")
        st.json({k: round(v, 4) for k, v in result["stacking_features"].items()}, expanded=False)
