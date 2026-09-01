"""Add FeedbackSubmission

Revision ID: c1d2e3f4a5b6
Revises: b0e760ca9024
Create Date: 2026-08-20 23:45:00.000000
"""

from __future__ import annotations

import sqlalchemy as sa

from alembic import op

revision = "c1d2e3f4a5b6"
down_revision = "b0e760ca9024"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "feedback_submissions",
        sa.Column("id", sa.String(length=32), nullable=False),
        sa.Column("user_id", sa.String(length=32), nullable=False),
        sa.Column("session_id", sa.String(length=32), nullable=False),
        sa.Column("rating", sa.Integer(), nullable=False),
        sa.Column("harder_than_chatgpt", sa.Boolean(), nullable=True),
        sa.Column("free_text", sa.Text(), nullable=False, server_default=""),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.ForeignKeyConstraint(["session_id"], ["interview_sessions.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["user_id"], ["users.id"]),
        sa.PrimaryKeyConstraint("id"),
    )
    with op.batch_alter_table("feedback_submissions", schema=None) as batch_op:
        batch_op.create_index(
            batch_op.f("ix_feedback_submissions_session_id"), ["session_id"], unique=False
        )
        batch_op.create_index(
            batch_op.f("ix_feedback_submissions_user_id"), ["user_id"], unique=False
        )


def downgrade() -> None:
    with op.batch_alter_table("feedback_submissions", schema=None) as batch_op:
        batch_op.drop_index(batch_op.f("ix_feedback_submissions_user_id"))
        batch_op.drop_index(batch_op.f("ix_feedback_submissions_session_id"))

    op.drop_table("feedback_submissions")
