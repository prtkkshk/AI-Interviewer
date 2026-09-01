"""Phase 1.2: Add V2 persistence models (interview_blueprints, turn_analysis, audio_turns) and V2 fields to sessions, turns, state

Revision ID: 8a44792ba006
Revises: f4a5b6c7d8e9
Create Date: 2026-08-24 19:01:06.927650
"""
from __future__ import annotations

import sqlalchemy as sa

from alembic import op

revision = '8a44792ba006'
down_revision = 'f4a5b6c7d8e9'
branch_labels = None
depends_on = None


def upgrade() -> None:
    # --- 1. Create interview_blueprints table ---
    op.create_table(
        "interview_blueprints",
        sa.Column("id", sa.String(32), primary_key=True),
        sa.Column(
            "session_id",
            sa.String(32),
            sa.ForeignKey("interview_sessions.id", ondelete="CASCADE"),
            unique=True,
            nullable=False,
            index=True,
        ),
        sa.Column("user_id", sa.String(32), sa.ForeignKey("users.id"), nullable=False, index=True),
        sa.Column("role", sa.String(16), nullable=False),
        sa.Column("mode", sa.String(24), nullable=False),
        sa.Column("profile_revision_id", sa.String(32), nullable=True),
        sa.Column("profile_version", sa.Integer(), nullable=False, server_default="1"),
        sa.Column("jd_version", sa.Integer(), nullable=False, server_default="1"),
        sa.Column("jd_requirements", sa.JSON(), nullable=False, server_default="{}"),
        sa.Column("must_have_competencies", sa.JSON(), nullable=False, server_default="[]"),
        sa.Column("nice_to_have_competencies", sa.JSON(), nullable=False, server_default="[]"),
        sa.Column("candidate_evidence", sa.JSON(), nullable=False, server_default="{}"),
        sa.Column("candidate_gaps", sa.JSON(), nullable=False, server_default="[]"),
        sa.Column("competency_priorities", sa.JSON(), nullable=False, server_default="[]"),
        sa.Column("difficulty_floor", sa.Integer(), nullable=False, server_default="1"),
        sa.Column("recommended_depth", sa.String(16), nullable=False, server_default="medium"),
        sa.Column("estimated_duration_minutes", sa.Integer(), nullable=False, server_default="30"),
        sa.Column("mode_specific_notes", sa.JSON(), nullable=False, server_default="{}"),
        sa.Column("source_model", sa.String(120), nullable=False, server_default=""),
        sa.Column("source_prompt_version", sa.Integer(), nullable=False, server_default="1"),
        sa.Column("is_fallback", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("fallback_reason", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(), nullable=False),
    )

    # --- 2. Create turn_analysis table ---
    op.create_table(
        "turn_analysis",
        sa.Column("id", sa.String(32), primary_key=True),
        sa.Column(
            "session_id",
            sa.String(32),
            sa.ForeignKey("interview_sessions.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        ),
        sa.Column("user_id", sa.String(32), sa.ForeignKey("users.id"), nullable=False, index=True),
        sa.Column(
            "turn_id",
            sa.String(32),
            sa.ForeignKey("session_turns.id", ondelete="CASCADE"),
            unique=True,
            nullable=False,
            index=True,
        ),
        sa.Column("turn_index", sa.Integer(), nullable=False),
        sa.Column("coverage_classifications", sa.JSON(), nullable=False, server_default="[]"),
        sa.Column("overall_turn_quality", sa.String(16), nullable=False, server_default="adequate"),
        sa.Column("strength_signals", sa.JSON(), nullable=False, server_default="[]"),
        sa.Column("weakness_signals", sa.JSON(), nullable=False, server_default="[]"),
        sa.Column("uncertainty_signals", sa.JSON(), nullable=False, server_default="[]"),
        sa.Column("contradiction_flags", sa.JSON(), nullable=False, server_default="[]"),
        sa.Column("emergent_targets", sa.JSON(), nullable=False, server_default="[]"),
        sa.Column("mode_specific_signals", sa.JSON(), nullable=False, server_default="{}"),
        sa.Column("difficulty_snapshot", sa.JSON(), nullable=False, server_default="{}"),
        sa.Column("analyzer_model", sa.String(120), nullable=False, server_default=""),
        sa.Column("analyzer_prompt_version", sa.Integer(), nullable=False, server_default="1"),
        sa.Column("latency_ms", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("analyzed_at", sa.DateTime(), nullable=False),
    )

    # --- 3. Create audio_turns table ---
    op.create_table(
        "audio_turns",
        sa.Column("id", sa.String(32), primary_key=True),
        sa.Column(
            "session_id",
            sa.String(32),
            sa.ForeignKey("interview_sessions.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        ),
        sa.Column("user_id", sa.String(32), sa.ForeignKey("users.id"), nullable=False, index=True),
        sa.Column(
            "turn_id",
            sa.String(32),
            sa.ForeignKey("session_turns.id", ondelete="CASCADE"),
            unique=True,
            nullable=False,
            index=True,
        ),
        sa.Column("turn_index", sa.Integer(), nullable=False),
        sa.Column("modality", sa.String(16), nullable=False, server_default="text"),
        sa.Column("stt_provider", sa.String(32), nullable=True),
        sa.Column("stt_model", sa.String(64), nullable=True),
        sa.Column("stt_latency_ms", sa.Integer(), nullable=True),
        sa.Column("stt_confidence", sa.Float(), nullable=True),
        sa.Column("tts_provider", sa.String(32), nullable=True),
        sa.Column("tts_model", sa.String(64), nullable=True),
        sa.Column("tts_first_audio_latency_ms", sa.Integer(), nullable=True),
        sa.Column("tts_total_latency_ms", sa.Integer(), nullable=True),
        sa.Column("audio_duration_ms", sa.Integer(), nullable=True),
        sa.Column("audio_mime_type", sa.String(64), nullable=True),
        sa.Column("created_at", sa.DateTime(), nullable=False),
    )

    # --- 4. Add V2 fields to interview_sessions (additive, nullable) ---
    with op.batch_alter_table("interview_sessions", schema=None) as batch_op:
        batch_op.add_column(sa.Column("depth", sa.String(16), nullable=True))
        batch_op.add_column(sa.Column("modality", sa.String(16), nullable=True))
        batch_op.add_column(sa.Column("difficulty_label", sa.String(16), nullable=True))
        batch_op.add_column(sa.Column("difficulty_vector", sa.JSON(), nullable=True))
        batch_op.add_column(sa.Column("blueprint_id", sa.String(32), nullable=True))
        batch_op.add_column(sa.Column("target_duration_min", sa.Integer(), nullable=True))
        batch_op.add_column(sa.Column("hard_max_duration_min", sa.Integer(), nullable=True))
        batch_op.add_column(sa.Column("safety_max_turns", sa.Integer(), nullable=True))
        batch_op.add_column(sa.Column("termination_reason", sa.String(32), nullable=True))
        batch_op.add_column(sa.Column("paused_seconds", sa.Integer(), nullable=False, server_default="0"))

    # --- 5. Add V2 fields to session_turns (additive, nullable) ---
    with op.batch_alter_table("session_turns", schema=None) as batch_op:
        batch_op.add_column(sa.Column("modality", sa.String(16), nullable=True))
        batch_op.add_column(sa.Column("target_dimension", sa.String(64), nullable=True))
        batch_op.add_column(sa.Column("move_type", sa.String(32), nullable=True))
        batch_op.add_column(sa.Column("objective", sa.Text(), nullable=True))
        batch_op.add_column(sa.Column("difficulty_snapshot", sa.JSON(), nullable=True))
        batch_op.add_column(sa.Column("turn_status", sa.String(16), nullable=True))
        batch_op.add_column(sa.Column("total_latency_ms", sa.Integer(), nullable=True))
        batch_op.add_column(sa.Column("first_token_latency_ms", sa.Integer(), nullable=True))
        batch_op.add_column(sa.Column("first_audio_latency_ms", sa.Integer(), nullable=True))
        batch_op.add_column(sa.Column("client_turn_id", sa.String(64), nullable=True))

    # --- 6. No new columns for session_state — V2 state fields stored in existing interview_plan JSON ---
    # Per task requirements: "Where the repository already uses a JSON plan/state object,
    # add V2 state fields there rather than creating parallel persistence systems."
    # The V2 fields (interview_objective, weakness_focus, strength_evidence, emergent_targets,
    # active_follow_up_chain, budget_state, recent_dimension, planner_last_decision,
    # termination_advisor_status) are stored within the existing interview_plan JSON column.

    # --- 7. Indexes for new tables ---
    # interview_blueprints: session_id has unique index, user_id has index from column definition

    # turn_analysis: session_id, user_id, turn_id already have index from column definition

    # audio_turns: session_id, user_id, turn_id already have index from column definition


def downgrade() -> None:
    # Drop indexes first (only explicitly created ones)
    # Note: user_id indexes on new tables were created implicitly by column definition,
    # so they are dropped automatically when the table is dropped.

    # Drop V2 columns from session_turns
    with op.batch_alter_table("session_turns", schema=None) as batch_op:
        batch_op.drop_column("client_turn_id")
        batch_op.drop_column("first_audio_latency_ms")
        batch_op.drop_column("first_token_latency_ms")
        batch_op.drop_column("total_latency_ms")
        batch_op.drop_column("turn_status")
        batch_op.drop_column("difficulty_snapshot")
        batch_op.drop_column("objective")
        batch_op.drop_column("move_type")
        batch_op.drop_column("target_dimension")
        batch_op.drop_column("modality")

    # Drop V2 columns from interview_sessions
    with op.batch_alter_table("interview_sessions", schema=None) as batch_op:
        batch_op.drop_column("paused_seconds")
        batch_op.drop_column("termination_reason")
        batch_op.drop_column("safety_max_turns")
        batch_op.drop_column("hard_max_duration_min")
        batch_op.drop_column("target_duration_min")
        batch_op.drop_column("blueprint_id")
        batch_op.drop_column("difficulty_vector")
        batch_op.drop_column("difficulty_label")
        batch_op.drop_column("modality")
        batch_op.drop_column("depth")

    # Drop tables
    op.drop_table("audio_turns")
    op.drop_table("turn_analysis")
    op.drop_table("interview_blueprints")