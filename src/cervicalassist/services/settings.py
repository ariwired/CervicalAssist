"""Configuração do serviço, lida das variáveis de ambiente CERVICALASSIST_*."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from ..config.paths import REPO_ROOT

MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_IMAGES_PER_CASE = 200
MIN_SIDE_PX = 32
MAX_SIDE_PX = 4096


def _flag(name: str, default: bool) -> bool:
    """Lê uma variável booleana; aceita 1, true, sim e yes como verdadeiro."""
    value = os.environ.get(name)
    return default if value is None else value.strip().lower() in {"1", "true", "sim", "yes"}


@dataclass(frozen=True)
class Settings:
    """Pastas, limites de envio, origens permitidas e dispositivo usados pela API."""

    data_dir: Path = field(default_factory=lambda: REPO_ROOT / "var")
    database_url: str | None = None
    cors_origins: tuple[str, ...] = ("http://localhost:5173",)
    device: str | None = None
    manifest_path: Path | None = None
    policy_path: Path | None = None
    metrics_dir: Path = field(default_factory=lambda: REPO_ROOT / "outputs" / "metrics")
    store_uploads: bool = True
    code_version: str | None = None
    max_upload_bytes: int = MAX_UPLOAD_BYTES
    max_images_per_case: int = MAX_IMAGES_PER_CASE

    @classmethod
    def from_env(cls) -> Settings:
        """Lê a configuração do ambiente, com os valores padrão para o que faltar."""
        env = os.environ
        data_dir = Path(env.get("CERVICALASSIST_DATA_DIR") or REPO_ROOT / "var")
        origins = tuple(o.strip() for o in env.get("CERVICALASSIST_CORS_ORIGINS", "http://localhost:5173").split(","))
        return cls(
            data_dir=data_dir,
            database_url=env.get("CERVICALASSIST_DATABASE_URL"),
            cors_origins=tuple(o for o in origins if o),
            device=env.get("CERVICALASSIST_DEVICE"),
            manifest_path=Path(env["CERVICALASSIST_MANIFEST"]) if env.get("CERVICALASSIST_MANIFEST") else None,
            policy_path=Path(env["CERVICALASSIST_POLICY"]) if env.get("CERVICALASSIST_POLICY") else None,
            metrics_dir=Path(env.get("CERVICALASSIST_METRICS_DIR") or REPO_ROOT / "outputs" / "metrics"),
            store_uploads=_flag("CERVICALASSIST_STORE_UPLOADS", True),
            code_version=env.get("CERVICALASSIST_CODE_VERSION"),
        )

    @property
    def resolved_database_url(self) -> str:
        """Endereço do banco; por padrão, um arquivo SQLite na pasta de dados."""
        return self.database_url or f"sqlite:///{(self.data_dir / 'cervicalassist.sqlite3').as_posix()}"
