"""Harmonização das classes nativas do SIPaKMeD e do Herlev para o Sistema Bethesda.

O mapeamento é uma decisão de projeto herdada da IC, não uma equivalência
estabelecida pelos conjuntos de dados. Em particular:

- Koilocítica e disceratótica (SIPaKMeD) foram atribuídas a LSIL.
- Parabasal e metaplásica (SIPaKMeD) foram atribuídas a NILM.
- Nenhuma classe do SIPaKMeD corresponde a HSIL; toda HSIL vem do Herlev.

Os nomes nativos preservam a grafia original das pastas, inclusive
``normal_superficiel``.
"""

from __future__ import annotations

NATIVE_CLASSES = frozenset({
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
})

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
    """Converte uma classe nativa em NILM, LSIL ou HSIL.

    Args:
        native_class: Nome da classe tal como aparece na pasta do conjunto.

    Returns:
        A categoria Bethesda correspondente.

    Raises:
        KeyError: Se a classe não fizer parte de ``NATIVE_CLASSES``.
    """
    try:
        return BETHESDA_MAPPING[native_class]
    except KeyError as exc:
        raise KeyError(f"Classe nativa desconhecida: {native_class!r}") from exc
