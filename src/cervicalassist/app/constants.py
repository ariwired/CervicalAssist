"""Textos e parâmetros fixos da interface."""

DISCLAIMER = "Resultado experimental de pesquisa. Não constitui diagnóstico médico e requer interpretação profissional."
NO_VALIDATION = "O sistema não possui validação clínica para uso assistencial."
ORIGINS = {"sipakmed": "SIPaKMeD", "herlev": "Herlev"}
SUPPORTED_UPLOAD_TYPES = ["png", "jpg", "jpeg", "bmp", "tif", "tiff"]
PAGE_TITLE = "CervicalAssist"
PAGE_ICON = "🔬"
CLASS_COLORS = {"HSIL": "#c0392b", "LSIL": "#d68910", "NILM": "#1e8449"}
DIVERGENCE_WARNING = (
    "Os modelos-base não concordam entre si nesta imagem. Casos de divergência merecem revisão "
    "cuidadosa: no teste interno da IC, o stacking errou com mais frequência nesse subconjunto."
)
