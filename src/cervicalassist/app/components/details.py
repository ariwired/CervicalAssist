import pandas as pd
import streamlit as st

from ..constants import ORIGINS


def _timing_rows(result: dict) -> list[dict]:
    t = result["metadata"]["timings_ms"]
    models = result["base_models"]
    rows = [{"Etapa": "Preprocessing", "ms": t["preprocessing"]}]
    rows += [{"Etapa": models[k]["display_name"], "ms": v} for k, v in t["models"].items()]
    rows += [{"Etapa": "Stacking", "ms": t["stacking"]}]
    rows += [{"Etapa": f"Grad-CAM {models[k]['display_name']}", "ms": v} for k, v in t["gradcam"].items()]
    return rows


def render_details(result: dict) -> None:
    with st.expander("Detalhes técnicos"):
        m = result["metadata"]
        st.write(
            f"Device: {m['device_name']} · Origem: {ORIGINS.get(m['dataset_profile'])} "
            f"(CLAHE clipLimit {m['clahe_clip_limit']}) · Versão: {m['model_version']}"
        )
        st.write(f"Tempo total de processamento: {m['timings_ms']['total'] / 1000:.2f} s")
        st.dataframe(pd.DataFrame(_timing_rows(result)).assign(ms=lambda d: d["ms"].round(1)), hide_index=True)
        st.json({k: round(v, 4) for k, v in result["stacking_features"].items()}, expanded=False)
