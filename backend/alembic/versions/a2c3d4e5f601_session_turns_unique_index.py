"""add unique constraint to session_turns (session_id, index)

Revision ID: a2c3d4e5f601
Revises: fbf23aacaea5
Create Date: 2026-08-27 21:00:00.000000
"""
from __future__ import annotations

import sqlalchemy as sa

from alembic import op

revision = 'a2c3d4e5f601'
down_revision = '1bebd0d2f3a7'
branch_labels = None
depends_on = None


def upgrade() -> None:
    bind = op.get_bind()
    # Safely fix any duplicate index values per session before applying the unique constraint
    rows = bind.execute(sa.text(
        "SELECT session_id FROM session_turns GROUP BY session_id, [index] HAVING count(*) > 1"
    )).fetchall()
    duplicate_session_ids = {r[0] for r in rows}
    for sess_id in duplicate_session_ids:
        turns = bind.execute(sa.text(
            "SELECT id, asked_at FROM session_turns WHERE session_id = :sess_id ORDER BY asked_at ASC, id ASC"
        ), {"sess_id": sess_id}).fetchall()
        for new_idx, turn_row in enumerate(turns):
            bind.execute(sa.text(
                "UPDATE session_turns SET [index] = :new_idx WHERE id = :turn_id"
            ), {"new_idx": new_idx, "turn_id": turn_row[0]})

    with op.batch_alter_table('session_turns', schema=None) as batch_op:
        batch_op.create_unique_constraint('uq_session_turns_session_id_index', ['session_id', 'index'])


def downgrade() -> None:
    with op.batch_alter_table('session_turns', schema=None) as batch_op:
        batch_op.drop_constraint('uq_session_turns_session_id_index', type_='unique')
