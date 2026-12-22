"""Cria as quatro tabelas e os gatilhos que impedem alterar ou excluir revisões e auditoria."""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Cria tabelas, índices e gatilhos."""
    op.create_table(
        "cases",
        sa.Column("id", sa.String(32), primary_key=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("profile", sa.String(32), nullable=False),
        sa.Column("total_images", sa.Integer, nullable=False, server_default="0"),
    )
    op.create_index("ix_cases_created_at", "cases", ["created_at"])
    op.create_table(
        "analyses",
        sa.Column("id", sa.String(32), primary_key=True),
        sa.Column("case_id", sa.String(32), sa.ForeignKey("cases.id"), nullable=False),
        sa.Column("position", sa.Integer, nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("status", sa.String(16), nullable=False),
        sa.Column("error", sa.Text, nullable=True),
        sa.Column("image_sha256", sa.String(64), nullable=False),
        sa.Column("image_width", sa.Integer, nullable=False),
        sa.Column("image_height", sa.Integer, nullable=False),
        sa.Column("image_format", sa.String(16), nullable=False),
        sa.Column("profile", sa.String(32), nullable=False),
        sa.Column("predicted_class", sa.String(8), nullable=True),
        sa.Column("confidence", sa.Float, nullable=True),
        sa.Column("hsil_probability", sa.Float, nullable=True),
        sa.Column("priority", sa.String(16), nullable=True),
        sa.Column("triage_rule", sa.String(32), nullable=True),
        sa.Column("result", sa.JSON, nullable=True),
        sa.Column("model_version", sa.String(64), nullable=True),
        sa.Column("artifact_hashes", sa.JSON, nullable=True),
        sa.Column("code_version", sa.String(64), nullable=True),
        sa.Column("policy_version", sa.String(16), nullable=True),
        sa.Column("policy_sha256", sa.String(64), nullable=True),
    )
    for column in ("case_id", "status", "image_sha256", "hsil_probability", "priority"):
        op.create_index(f"ix_analyses_{column}", "analyses", [column])
    op.create_table(
        "reviews",
        sa.Column("id", sa.Integer, primary_key=True, autoincrement=True),
        sa.Column("analysis_id", sa.String(32), sa.ForeignKey("analyses.id"), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("agrees", sa.Boolean, nullable=False),
        sa.Column("suggested_class", sa.String(8), nullable=False),
        sa.Column("final_class", sa.String(8), nullable=False),
        sa.Column("justification", sa.Text, nullable=True),
    )
    op.create_index("ix_reviews_analysis_id", "reviews", ["analysis_id"])
    op.create_table(
        "audit_events",
        sa.Column("id", sa.Integer, primary_key=True, autoincrement=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("event_type", sa.String(32), nullable=False),
        sa.Column("entity_type", sa.String(16), nullable=False),
        sa.Column("entity_id", sa.String(32), nullable=False),
        sa.Column("summary", sa.Text, nullable=False),
    )
    for column in ("created_at", "event_type", "entity_id"):
        op.create_index(f"ix_audit_events_{column}", "audit_events", [column])
    for operation in ("UPDATE", "DELETE"):
        for table in ("audit_events", "reviews"):
            op.execute(
                f"CREATE TRIGGER {table}_no_{operation.lower()} BEFORE {operation} ON {table} "
                f"BEGIN SELECT RAISE(ABORT, '{table} is append-only'); END"
            )


def downgrade() -> None:
    """Remove gatilhos e tabelas."""
    for table in ("audit_events", "reviews"):
        for operation in ("update", "delete"):
            op.execute(f"DROP TRIGGER IF EXISTS {table}_no_{operation}")
    op.drop_table("audit_events")
    op.drop_table("reviews")
    op.drop_table("analyses")
    op.drop_table("cases")
