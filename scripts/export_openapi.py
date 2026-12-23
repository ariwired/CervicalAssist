"""Gera docs/api.md a partir do esquema OpenAPI do serviço."""

from __future__ import annotations

import json
import sys
from typing import Any

from cervicalassist.api.main import create_app
from cervicalassist.config.paths import REPO_ROOT

TARGET = REPO_ROOT / "docs" / "api.md"


def schema_name(ref: dict[str, Any]) -> str:
    """Nome legível de um esquema, com listas por extenso."""
    if "$ref" in ref:
        return ref["$ref"].rsplit("/", 1)[-1]
    if ref.get("type") == "array":
        return f"lista de {schema_name(ref.get('items', {}))}"
    return ref.get("type", "objeto")


def main() -> int:
    """Grava a tabela de rotas e os esquemas."""
    spec = create_app().openapi()
    lines = [
        "# API do CervicalAssist",
        "",
        "Documento gerado a partir do esquema OpenAPI do serviço (`python scripts/export_openapi.py`). "
        "Com o serviço em execução, a documentação interativa fica em `/docs`.",
        "",
        'Erros seguem o formato `{"error": {"code": "...", "message": "..."}}`, com mensagem em português e sem '
        "detalhes internos.",
        "",
        "| Método | Rota | Descrição | Parâmetros | Resposta |",
        "|---|---|---|---|---|",
    ]
    for path, operations in spec["paths"].items():
        for method, op in operations.items():
            params = [p["name"] for p in op.get("parameters", [])]
            body = op.get("requestBody", {}).get("content", {})
            for content in body.values():
                params.append(f"corpo: {schema_name(content.get('schema', {}))}")
            responses = []
            for status, response in op.get("responses", {}).items():
                if status.startswith("2"):
                    content = response.get("content", {}).get("application/json", {})
                    responses.append(f"{status} {schema_name(content.get('schema', {})) if content else ''}".strip())
            summary = (op.get("summary") or "").strip()
            lines.append(
                f"| {method.upper()} | `{path}` | {summary} | {', '.join(params) or '—'} | {', '.join(responses)} |"
            )
    lines += ["", "## Esquemas", ""]
    for name, schema in spec.get("components", {}).get("schemas", {}).items():
        if name.startswith(("Body_", "HTTPValidation", "ValidationError")):
            continue
        lines += [
            f"### {name}",
            "",
            "```json",
            json.dumps(schema.get("properties", {}), ensure_ascii=False, indent=2),
            "```",
            "",
        ]
    with open(TARGET, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines))
    print("gerado:", TARGET)
    return 0


if __name__ == "__main__":
    sys.exit(main())
