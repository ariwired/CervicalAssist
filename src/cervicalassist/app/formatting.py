"""Formatação de valores para exibição."""


def pct(x: float) -> str:
    """Formata uma proporção em ``[0, 1]`` como porcentagem com vírgula decimal (``0.644`` → ``64,4%``)."""
    return f"{x * 100:.1f}%".replace(".", ",")
