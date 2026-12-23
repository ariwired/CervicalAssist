"""Conexão com o SQLite, sessões e migrações."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from alembic import command
from alembic.config import Config
from sqlalchemy import Engine, create_engine, event
from sqlalchemy.orm import Session, sessionmaker

MIGRATIONS_DIR = Path(__file__).resolve().parent / "migrations"


def sqlite_url(path: Path) -> str:
    """Endereço do SQLAlchemy para um arquivo SQLite."""
    return f"sqlite:///{path.as_posix()}"


def build_engine(url: str) -> Engine:
    """Cria o engine com as chaves estrangeiras ativadas em cada conexão."""
    engine = create_engine(url, connect_args={"check_same_thread": False})

    @event.listens_for(engine, "connect")
    def _enable_foreign_keys(dbapi_connection, _record) -> None:  # type: ignore[no-untyped-def]
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    return engine


def run_migrations(url: str) -> None:
    """Leva o banco até a última migração."""
    config = Config()
    config.set_main_option("script_location", str(MIGRATIONS_DIR))
    config.set_main_option("sqlalchemy.url", url)
    command.upgrade(config, "head")


class Database:
    """Acesso ao banco com sessões transacionais."""

    def __init__(self, url: str):
        self.url = url
        self.engine = build_engine(url)
        self._factory = sessionmaker(self.engine, expire_on_commit=False)

    def migrate(self) -> None:
        """Aplica as migrações pendentes."""
        run_migrations(self.url)

    @contextmanager
    def session(self) -> Iterator[Session]:
        """Abre uma sessão que confirma ao sair do bloco e desfaz tudo em caso de erro."""
        session = self._factory()
        try:
            yield session
            session.commit()
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    def dispose(self) -> None:
        """Fecha as conexões do pool."""
        self.engine.dispose()
