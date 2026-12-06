"""The loan amount an approval covers.

An adaptive chatbot can approve without asking the loan amount (and sometimes
without the vehicle price), so "approved" needs an amount attached:

* loan amount answered: the approval is for that amount (``requested``);
* otherwise the model is asked directly: the largest amount, in steps of
  ₹1,000, for which every smaller amount is also approved (``maximum``).
  Without a vehicle price the search stops at the size of almost all past
  loans (99th percentile of the reference pool), because beyond that the
  model has no evidence and would extrapolate.

Lending rule on top of the model: at most ``ABC_MAX_LOAN_TO_PRICE`` (default
90%) of the on-road price when the price is known. In the bank's history 90%
of loans were at or below 90% of the price, and declines rise sharply above
it (14% of loans at 90–95%, against 8.6% at 85–90%). A requested loan above
the rule is approved only up to it (``maximum``).
"""

import logging
import os
from collections.abc import Mapping
from typing import Literal

import numpy as np
import pandas as pd

from abc_credit.schemas.questionnaire import AnswerValue, QuestionId
from abc_credit.services.adaptive_questioning import partial_model_payload
from abc_credit.services.reference_data import ReferenceData

LIMIT_STEP = 1_000
MAXIMUM_LOAN = 1_000_000  # the questionnaire's upper bound
MAX_LOAN_TO_PRICE_ENV = "ABC_MAX_LOAN_TO_PRICE"
DEFAULT_MAX_LOAN_TO_PRICE = 0.90
LimitBasis = Literal["requested", "maximum"]
logger = logging.getLogger(__name__)


def max_loan_to_price() -> float:
    """Largest share of the on-road price the bank lends (0–1)."""

    raw = os.getenv(MAX_LOAN_TO_PRICE_ENV)
    if not raw:
        return DEFAULT_MAX_LOAN_TO_PRICE
    value = float(raw)
    if not 0 < value <= 1:
        raise ValueError(f"{MAX_LOAN_TO_PRICE_ENV} must be in (0, 1], got {raw}")
    return value


def price_cap(price: int) -> int:
    """Most the lending rule allows for this price, rounded down to ₹1,000."""

    return max(LIMIT_STEP, int(price * max_loan_to_price()) // LIMIT_STEP * LIMIT_STEP)


def typical_loan_cap(pool: pd.DataFrame) -> int:
    """99th percentile of past loans, rounded down to ₹5,000."""

    loans = pd.to_numeric(pool.get("Loan_Amount"), errors="coerce").dropna()
    if loans.empty:
        return MAXIMUM_LOAN
    return max(LIMIT_STEP, int(np.quantile(loans, 0.99)) // 5_000 * 5_000)


def approved_loan_limit(
    model: object,
    answers: Mapping[QuestionId, AnswerValue],
    reference: ReferenceData,
) -> tuple[int, LimitBasis] | None:
    """Amount an approval covers, or None when it cannot be worked out."""

    loan = answers.get(QuestionId.LOAN_AMOUNT)
    price = answers.get(QuestionId.VEHICLE_PRICE)
    rule = price_cap(price) if isinstance(price, int) else None
    if isinstance(loan, int):
        if rule is not None and loan > rule:
            return rule, "maximum"  # approved, but only up to the lending rule
        return loan, "requested"
    policy = getattr(model, "adaptive_policy", None)
    if policy is None:
        return None

    cap = rule if rule is not None else typical_loan_cap(policy.pool)
    cap = min(cap, MAXIMUM_LOAN)
    amounts = list(range(LIMIT_STEP, cap + 1, LIMIT_STEP))
    if not amounts or amounts[-1] != cap:
        amounts.append(cap)

    known = partial_model_payload(answers, reference)
    frame = pd.DataFrame([known] * len(amounts))
    frame["Loan_Amount"] = [float(a) for a in amounts]
    approved = policy.score(frame) < policy.threshold
    if not approved[0]:
        return None
    # Largest amount with every smaller amount approved too (no gaps).
    last = len(approved) if approved.all() else int(np.argmin(approved))
    return amounts[last - 1], "maximum"


def safe_approved_loan_limit(model, answers, reference) -> tuple[int, LimitBasis] | None:
    """Never let the amount calculation block a decision."""

    try:
        return approved_loan_limit(model, answers, reference)
    except Exception as error:  # noqa: BLE001
        logger.warning("approved_loan_limit_failed error_type=%s", type(error).__name__)
        return None
