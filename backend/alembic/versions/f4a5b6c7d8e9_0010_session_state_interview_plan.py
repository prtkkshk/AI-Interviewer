"""Add interview_plan JSON column to session_state table

Revision ID: f4a5b6c7d8e9
Revises: e3f4a5b6c7d8
Create Date: 2026-08-21 16:30:00.000000
"""

from __future__ import annotations

import sqlalchemy as sa

from alembic import op

revision = "f4a5b6c7d8e9"
down_revision = "e3f4a5b6c7d8"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "session_state",
        sa.Column("interview_plan", sa.JSON(), nullable=True),
    )


def downgrade() -> None:
    op.drop_column("session_state", "interview_plan")
