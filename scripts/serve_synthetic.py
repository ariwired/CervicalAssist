"""Sobe a API com um motor sintético e banco temporário, para os testes da interface."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import torch
import uvicorn

from cervicalassist.api.main import create_app
from cervicalassist.config import load_manifest
from cervicalassist.config.integrity import sha256_file
from cervicalassist.models import build_model
from cervicalassist.services.settings import Settings

SEEDS = {"resnet50": 1, "efficientnet_b0": 2, "vit_b16": 3}


def synthetic_manifest(directory: Path) -> Path:
    """Gera pesos aleatórios e um manifesto que aponta para eles.

    Serve para testes de interface e de integração sem os pesos reais; as
    sugestões produzidas não têm significado.
    """
    manifest = json.loads(json.dumps(load_manifest()))
    for key, cfg in manifest["base_models"].items():
        torch.manual_seed(SEEDS.get(key, 0))
        model = build_model(cfg["arch_key"], num_classes=len(manifest["class_order"]), pretrained=False)
        path = directory / f"{key}.pth"
        torch.save(model.state_dict(), path)
        cfg["checkpoint_candidates"] = [str(path)]
        cfg["checkpoint_sha256"] = sha256_file(path)
    target = directory / "model_manifest.json"
    target.write_text(json.dumps(manifest), encoding="utf-8")
    return target


def main() -> int:
    """Inicia o servidor e apaga os dados ao encerrar."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--cors", default="http://127.0.0.1:4173,http://localhost:4173,http://localhost:5173")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        settings = Settings(
            data_dir=root / "var",
            cors_origins=tuple(args.cors.split(",")),
            device="cpu",
            manifest_path=synthetic_manifest(root),
            code_version="sintetico",
        )
        uvicorn.run(create_app(settings), host=args.host, port=args.port, log_level="warning")
    return 0


if __name__ == "__main__":
    sys.exit(main())
