"""Choose the next question, or stop, from the answers given so far.

At every step the policy asks one question: *if we stopped now, how likely is
it that the remaining answers would have changed the decision?*

1. Draw ``samples`` plausible completions of the application from a pool of
   training applications, preferring pool rows that resemble the answers
   already given (same pincode area, similar age, same vehicle type, ...).
2. Score the application as it stands (missing questions left missing) and
   each completion (all questions filled in).
3. **Flip risk** = share of completions whose full-information decision
   differs from the current decision. If it is at most ``max_flip_risk`` (and
   the minimum/mandatory questions are answered) the chatbot stops.
4. Otherwise, for each unanswered question, pretend we ask it: take its value
   from each completion and re-score. The **residual risk** of a question is
   the share of completions whose decision would still differ after asking
   it. Pairs of questions are scored the same way (two-step lookahead), since
   some answers only matter together: loan amount says little until the
   vehicle price is known. The next question minimises its own residual risk
   plus that of its best follow-up; ties go to the question whose answer moves
   the score most.

So the next question depends on the earlier answers: an applicant whose
score is already near the cutoff gets the question that best resolves their
case, and a clear-cut applicant may finish after two or three questions.
"""

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from itertools import combinations

import numpy as np
import pandas as pd

from abc_credit.modeling.adaptive_model import ADAPTIVE_FIELDS, QUESTION_FIELDS, QUESTIONS

Scorer = Callable[[pd.DataFrame], np.ndarray]


@dataclass(frozen=True)
class PolicyConfig:
    max_flip_risk: float = 0.05
    min_questions: int = 2
    samples: int = 96
    lookahead_pairs: bool = True
    # Asked before any decision whatever the model says (age is an eligibility rule).
    always_ask: tuple[str, ...] = ("age",)
    # Relative effort of answering; residual risk is compared after adding
    # ``cost_weight * cost`` so cheap questions win close calls.
    costs: Mapping[str, float] = field(default_factory=dict)
    cost_weight: float = 0.0

    def to_dict(self) -> dict:
        return {
            "max_flip_risk": self.max_flip_risk,
            "min_questions": self.min_questions,
            "samples": self.samples,
            "lookahead_pairs": self.lookahead_pairs,
            "always_ask": list(self.always_ask),
            "costs": dict(self.costs),
            "cost_weight": self.cost_weight,
        }

    @classmethod
    def from_dict(cls, values: Mapping | None) -> "PolicyConfig":
        values = dict(values or {})
        if "always_ask" in values:
            values["always_ask"] = tuple(values["always_ask"])
        return cls(**values)


@dataclass(frozen=True)
class PolicyStep:
    """Outcome of one policy evaluation."""

    next_question: str | None
    probability_declined: float
    decision: str
    flip_risk: float
    answered: tuple[str, ...]
    reason: str  # "ask", "confident", "all_answered"
    residual_risk: dict[str, float] = field(default_factory=dict)
    # Mean full-information score over the sampled completions (None if all answered).
    expected_full_probability: float | None = None

    @property
    def complete(self) -> bool:
        return self.next_question is None


def _blank_row() -> dict[str, object]:
    return {column: None for column in ADAPTIVE_FIELDS}


def _text(value) -> str:
    """Comparable text for a known answer; "-" never matches a pool gap ("")."""

    return "-" if value is None or (isinstance(value, float) and np.isnan(value)) else str(value)


def _pincode_prefix(value, length):
    text = "" if value is None else str(value).strip()
    return text[:length] if len(text) == 6 and text.isdigit() else None


class AdaptivePolicy:
    """Stateless policy around a scorer, a decision cutoff and a reference pool."""

    def __init__(
        self,
        scorer: Scorer,
        threshold: float,
        pool: pd.DataFrame,
        config: PolicyConfig | None = None,
    ) -> None:
        if not 0 < threshold < 1:
            raise ValueError("threshold must be between 0 and 1")
        if pool.empty:
            raise ValueError("reference pool must not be empty")
        self.score = scorer
        self.threshold = float(threshold)
        self.config = config or PolicyConfig()
        self.pool = pool.reindex(columns=ADAPTIVE_FIELDS).reset_index(drop=True)
        self._pool_numeric = {
            column: pd.to_numeric(self.pool[column], errors="coerce").to_numpy(float)
            for column in ("Age", "Loan_Amount", "Vehicle_Price")
        }
        # Plain strings ("" for gaps): comparing pandas NA to a value raises TypeError.
        pincode = self.pool["Pincode"].astype("string").fillna("")
        self._pool_pin = {n: pincode.str[:n].to_numpy(dtype=object) for n in (2, 3)}
        self._pool_cat = {
            column: self.pool[column].astype("string").fillna("").to_numpy(dtype=object)
            for column in ("Model_Description", "Product_Code", "Make_Code", "PAST_LOANS_ACTIVE")
        }

    # ------------------------------------------------------------------ sampling
    def _weights(self, known: Mapping[str, object], answered: Iterable[str]) -> np.ndarray:
        """Similarity of each pool row to the answers given so far."""

        weights = np.ones(len(self.pool))
        for question in answered:
            if _text(known.get(QUESTION_FIELDS[question][0])) == "-":
                continue  # answered but unusable (e.g. a blank value): no evidence either way
            if question == "age":
                age = float(known["Age"])
                weights *= np.exp(-np.abs(np.nan_to_num(self._pool_numeric["Age"], nan=age + 30) - age) / 8)
            elif question in {"loan_amount", "vehicle_price"}:
                column = "Loan_Amount" if question == "loan_amount" else "Vehicle_Price"
                value = float(known[column])
                pool_values = self._pool_numeric[column]
                ratio = np.abs(np.log(np.where(pool_values > 0, pool_values, np.nan) / value))
                weights *= np.exp(-np.nan_to_num(ratio, nan=3.0) / 0.35)
            elif question == "pincode":
                pin3 = _pincode_prefix(known.get("Pincode"), 3)
                pin2 = _pincode_prefix(known.get("Pincode"), 2)
                same3 = self._pool_pin[3] == (pin3 or "-")
                same2 = self._pool_pin[2] == (pin2 or "-")
                weights *= np.where(same3, 1.0, np.where(same2, 0.4, 0.1))
            elif question == "vehicle":
                same_model = self._pool_cat["Model_Description"] == _text(known.get("Model_Description"))
                same_make = self._pool_cat["Make_Code"] == _text(known.get("Make_Code"))
                same_type = self._pool_cat["Product_Code"] == _text(known.get("Product_Code"))
                weights *= np.where(same_model, 1.0, np.where(same_make, 0.5, np.where(same_type, 0.25, 0.08)))
            elif question == "past_loans_active":
                weights *= np.where(
                    self._pool_cat["PAST_LOANS_ACTIVE"] == _text(known.get("PAST_LOANS_ACTIVE")), 1.0, 0.2
                )
        weights = np.nan_to_num(weights, nan=0.0)
        if weights.sum() <= 0:
            weights = np.ones(len(self.pool))
        return weights / weights.sum()

    def _completions(self, known, answered, rng) -> pd.DataFrame:
        rows = rng.choice(len(self.pool), size=self.config.samples, replace=True,
                          p=self._weights(known, answered))
        completions = self.pool.iloc[rows].reset_index(drop=True).copy()
        for question in answered:
            for column in QUESTION_FIELDS[question]:
                completions[column] = known.get(column)
        return completions

    # ---------------------------------------------------------------- decision
    def step(
        self,
        known: Mapping[str, object],
        answered: Iterable[str],
        *,
        seed: int = 0,
    ) -> PolicyStep:
        """Decide whether to stop and, if not, which question to ask next.

        ``known`` holds model fields (see ``ADAPTIVE_FIELDS``) for the answered
        questions; ``answered`` names those questions. ``seed`` makes repeated
        calls for the same application return the same question.
        """

        answered = tuple(q for q in QUESTIONS if q in set(answered))
        remaining = [q for q in QUESTIONS if q not in answered]
        current = _blank_row()
        for question in answered:
            for column in QUESTION_FIELDS[question]:
                current[column] = known.get(column)

        if not remaining:
            probability = float(self.score(pd.DataFrame([current]))[0])
            return PolicyStep(None, probability, self._label(probability), 0.0, answered,
                              "all_answered")

        rng = np.random.default_rng(seed)
        completions = self._completions(known, answered, rng)
        k = len(completions)

        # One batch: current partial row, k full completions, then k rows per
        # candidate question and per candidate pair (two-step lookahead: some
        # answers, like loan amount and vehicle price, only matter together).
        candidates_sets = [(q,) for q in remaining]
        if self.config.lookahead_pairs and len(remaining) > 2:
            candidates_sets += list(combinations(remaining, 2))
        batch = [pd.DataFrame([current]), completions]
        for questions in candidates_sets:
            candidate = pd.DataFrame([current] * k)
            for question in questions:
                for column in QUESTION_FIELDS[question]:
                    candidate[column] = completions[column].to_numpy()
            batch.append(candidate)
        scores = self.score(pd.concat(batch, ignore_index=True))

        probability = float(scores[0])
        decision_now = probability >= self.threshold
        full_decisions = scores[1:1 + k] >= self.threshold
        flip_risk = float(np.mean(full_decisions != decision_now))
        expected_full = float(np.mean(scores[1:1 + k]))

        residual_of, spread = {}, {}
        for index, questions in enumerate(candidates_sets):
            start = 1 + k + index * k
            after = scores[start:start + k]
            residual_of[questions] = float(np.mean((after >= self.threshold) != full_decisions))
            if len(questions) == 1:
                # How much the answer moves the score: zero for an irrelevant question.
                spread[questions[0]] = float(np.std(_logit(after)))
        residual = {q: residual_of[(q,)] for q in remaining}
        best_pair = {
            q: min((r for qs, r in residual_of.items() if len(qs) == 2 and q in qs),
                   default=residual[q])
            for q in remaining
        }

        mandatory = [q for q in self.config.always_ask if q in remaining]
        enough = len(answered) >= self.config.min_questions
        if not mandatory and enough and flip_risk <= self.config.max_flip_risk:
            return PolicyStep(None, probability, self._label(probability), flip_risk, answered,
                              "confident", residual, expected_full)

        candidates = mandatory if (mandatory and flip_risk <= self.config.max_flip_risk) else remaining

        def priority(question):
            cost = self.config.costs.get(question, 1.0) * self.config.cost_weight
            # Expected disagreement left after this question, and after the best
            # follow-up; ties go to the question whose answer moves the score most.
            value = residual[question] + best_pair[question] + cost
            return (round(value, 6), -round(spread[question], 6), QUESTIONS.index(question))

        next_question = min(candidates, key=priority)
        return PolicyStep(next_question, probability, self._label(probability), flip_risk,
                          answered, "ask", residual, expected_full)

    def _label(self, probability: float) -> str:
        return "DECLINED" if probability >= self.threshold else "APPROVED"


def _logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def simulate(policy: AdaptivePolicy, frame: pd.DataFrame, *, seed: int = 0) -> pd.DataFrame:
    """Run the policy on complete applications, answering from each row's own values.

    Returns one row per application: questions asked, the order, the adaptive
    probability/decision and the full-information probability/decision.
    """

    records = []
    full_scores = policy.score(frame.reindex(columns=ADAPTIVE_FIELDS))
    for position, (_, row) in enumerate(frame.reindex(columns=ADAPTIVE_FIELDS).iterrows()):
        known = row.where(row.notna(), None).to_dict()
        answered: list[str] = []
        while True:
            step = policy.step(known, answered, seed=seed + position * 7 + len(answered))
            if step.complete:
                break
            answered.append(step.next_question)
        records.append({
            "questions_asked": len(step.answered),
            # What the applicant sees: choosing the vehicle also asks its type first.
            "screens_shown": len(step.answered) + int("vehicle" in step.answered),
            "order": ",".join(answered),
            "stop_reason": step.reason,
            "probability_adaptive": step.probability_declined,
            "probability_expected": (step.expected_full_probability
                                     if step.expected_full_probability is not None
                                     else step.probability_declined),
            "decision_adaptive": step.decision,
            "probability_full": float(full_scores[position]),
            "decision_full": policy._label(float(full_scores[position])),
        })
    return pd.DataFrame(records, index=frame.index)
