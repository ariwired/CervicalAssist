"""Conversão das classes nativas do SIPaKMeD e do Herlev para NILM, LSIL e HSIL."""

from __future__ import annotations

NATIVE_CLASSES = frozenset(
    {
        "Superficial-Intermediate",
        "Parabasal",
        "Metaplastic",
        "normal_columnar",
        "normal_intermediate",
        "normal_superficiel",
        "Koilocytotic",
        "Dyskeratotic",
        "light_dysplastic",
        "moderate_dysplastic",
        "severe_dysplastic",
        "carcinoma_in_situ",
    }
)

BETHESDA_MAPPING = {
    "normal_superficiel": "NILM",
    "normal_intermediate": "NILM",
    "normal_columnar": "NILM",
    "Superficial-Intermediate": "NILM",
    "Parabasal": "NILM",
    "Metaplastic": "NILM",
    "light_dysplastic": "LSIL",
    "Koilocytotic": "LSIL",
    "Dyskeratotic": "LSIL",
    "moderate_dysplastic": "HSIL",
    "severe_dysplastic": "HSIL",
    "carcinoma_in_situ": "HSIL",
}

BETHESDA_CLASSES = ("HSIL", "LSIL", "NILM")


def map_to_bethesda(native_class: str) -> str:
    """Converte uma classe nativa para a classe Bethesda; levanta KeyError se ela for desconhecida."""
    try:
        return BETHESDA_MAPPING[native_class]
    except KeyError as exc:
        raise KeyError(f"Classe nativa desconhecida: {native_class!r}") from exc
