"""initial schema: users, question_bank, interview_sessions, session_turns, session_state

Every user-owned table carries user_id from the first migration. Auth arrives in Phase 8, but
retro-fitting isolation into live tables is how data leaks happen (design.md s4.3).

Revision ID: 0001
Revises:
"""

from __future__ import annotations

import sqlalchemy as sa

from alembic import op

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "users",
        sa.Column("id", sa.String(32), primary_key=True),
        sa.Column("email", sa.String(320), nullable=False),
        sa.Column("display_name", sa.String(120), nullable=False, server_default=""),
        sa.Column("password_hash", sa.String(255), nullable=True),
        sa.Column("target_roles", sa.JSON(), nullable=True),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.Column("deleted_at", sa.DateTime(), nullable=True),
    )
    op.create_index("ix_users_email", "users", ["email"], unique=True)

    op.create_table(
        "question_bank",
        sa.Column("id", sa.String(64), primary_key=True),
        sa.Column("role", sa.String(16), nullable=False),
        sa.Column("mode", sa.String(24), nullable=False),
        sa.Column("competency", sa.String(64), nullable=False),
        sa.Column("text", sa.Text(), nullable=False),
        sa.Column("source_type", sa.String(16), nullable=False, server_default="curated"),
        sa.Column(
            "parent_question_id", sa.String(64), sa.ForeignKey("question_bank.id"), nullable=True
        ),
        sa.Column("difficulty", sa.String(16), nullable=False, server_default="fresher"),
        sa.Column("active", sa.Boolean(), nullable=False, server_default=sa.true()),
    )
    op.create_index("ix_question_bank_role", "question_bank", ["role"])
    op.create_index("ix_question_bank_mode", "question_bank", ["mode"])
    op.create_index("ix_question_bank_competency", "question_bank", ["competency"])

    op.create_table(
        "interview_sessions",
        sa.Column("id", sa.String(32), primary_key=True),
        sa.Column("user_id", sa.String(32), sa.ForeignKey("users.id"), nullable=False),
        sa.Column("role", sa.String(16), nullable=False),
        sa.Column("mode", sa.String(24), nullable=False),
        sa.Column("status", sa.String(16), nullable=False, server_default="created"),
        sa.Column("profile_snapshot", sa.JSON(), nullable=True),
        sa.Column("target_turns", sa.Integer(), nullable=False, server_default="6"),
        sa.Column("model_profile", sa.String(16), nullable=False, server_default="fast"),
        sa.Column("model_name", sa.String(120), nullable=False, server_default=""),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.Column("started_at", sa.DateTime(), nullable=True),
        sa.Column("ended_at", sa.DateTime(), nullable=True),
    )
    op.create_index("ix_interview_sessions_user_id", "interview_sessions", ["user_id"])

    op.create_table(
        "session_turns",
        sa.Column("id", sa.String(32), primary_key=True),
        sa.Column(
            "session_id",
            sa.String(32),
            sa.ForeignKey("interview_sessions.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("user_id", sa.String(32), sa.ForeignKey("users.id"), nullable=False),
        sa.Column("index", sa.Integer(), nullable=False),
        sa.Column("turn_type", sa.String(16), nullable=False),
        sa.Column("question_id", sa.String(64), nullable=True),
        sa.Column("scenario_id", sa.String(64), nullable=True),
        sa.Column("question_text", sa.Text(), nullable=False),
        sa.Column("answer_text", sa.Text(), nullable=True),
        sa.Column("asked_at", sa.DateTime(), nullable=False),
        sa.Column("answered_at", sa.DateTime(), nullable=True),
        sa.Column("latency_ms", sa.Integer(), nullable=True),
    )
    op.create_index("ix_session_turns_session_id", "session_turns", ["session_id"])
    op.create_index("ix_session_turns_user_id", "session_turns", ["user_id"])

    op.create_table(
        "session_state",
        sa.Column(
            "session_id",
            sa.String(32),
            sa.ForeignKey("interview_sessions.id", ondelete="CASCADE"),
            primary_key=True,
        ),
        sa.Column("pushback_state", sa.JSON(), nullable=True),
        sa.Column("scenario_state", sa.JSON(), nullable=True),
        sa.Column("follow_up_queue", sa.JSON(), nullable=True),
        sa.Column("guardrail_counters", sa.JSON(), nullable=True),
        sa.Column("follow_up_used", sa.Boolean(), nullable=False, server_default=sa.false()),
    )


def downgrade() -> None:
    op.drop_table("session_state")
    op.drop_index("ix_session_turns_user_id", table_name="session_turns")
    op.drop_index("ix_session_turns_session_id", table_name="session_turns")
    op.drop_table("session_turns")
    op.drop_index("ix_interview_sessions_user_id", table_name="interview_sessions")
    op.drop_table("interview_sessions")
    op.drop_index("ix_question_bank_competency", table_name="question_bank")
    op.drop_index("ix_question_bank_mode", table_name="question_bank")
    op.drop_index("ix_question_bank_role", table_name="question_bank")
    op.drop_table("question_bank")
    op.drop_index("ix_users_email", table_name="users")
    op.drop_table("users")
