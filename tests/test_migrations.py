"""Teste de ida e volta das migrações do banco."""

from __future__ import annotations

from alembic import command
from alembic.config import Config
from sqlalchemy import inspect

from cervicalassist.persistence.database import MIGRATIONS_DIR, Database, sqlite_url


def test_migration_upgrade_and_downgrade(tmp_path):
    url = sqlite_url(tmp_path / "db.sqlite3")
    database = Database(url)
    database.migrate()
    tables = set(inspect(database.engine).get_table_names())
    assert {"cases", "analyses", "reviews", "audit_events"} <= tables
    config = Config()
    config.set_main_option("script_location", str(MIGRATIONS_DIR))
    config.set_main_option("sqlalchemy.url", url)
    command.downgrade(config, "base")
    assert not ({"cases", "analyses"} & set(inspect(database.engine).get_table_names()))
    command.upgrade(config, "head", sql=True)
    database.dispose()
