"""Store the loan amount each approval covers.

Revision ID: 20261205_0005
Revises: 20261124_0004
Create Date: 2026-12-05

The adaptive chatbot can approve without asking the loan amount, so each
approval records the amount it covers: ``approved_loan_basis`` is
``requested`` (the applicant's loan amount) or ``maximum`` (the largest amount
the model approves for the answers given). Both are null for declines and for
older rows.
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "20261205_0005"
down_revision: str | None = "20261124_0004"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    with op.batch_alter_table("decisions") as batch:
        batch.add_column(sa.Column("approved_loan_limit", sa.Integer(), nullable=True))
        batch.add_column(sa.Column("approved_loan_basis", sa.String(16), nullable=True))


def downgrade() -> None:
    with op.batch_alter_table("decisions") as batch:
        batch.drop_column("approved_loan_basis")
        batch.drop_column("approved_loan_limit")
