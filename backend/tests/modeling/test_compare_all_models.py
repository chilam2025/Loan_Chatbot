"""Model-comparison summary and charts, on synthetic scores only."""

import json

import numpy as np
import pandas as pd
import pytest

from abc_credit.modeling.compare_all_models import (
    BASELINE,
    DEPLOYED,
    cutoff_for_recall,
    engineered,
    make_charts,
    summarise,
    write_markdown,
)


@pytest.fixture(scope="module")
def scored():
    rng = np.random.default_rng(3)
    y = (rng.random(2000) < 0.08).astype(int)
    scores = {
        DEPLOYED: np.clip(0.08 + 0.25 * y + rng.normal(0, 0.1, len(y)), 0, 1),
        "Random forest": np.clip(0.08 + 0.10 * y + rng.normal(0, 0.1, len(y)), 0, 1),
        BASELINE: np.full(len(y), y.mean()),
    }
    folds = np.arange(len(y)) % 5 + 1
    return y, scores, folds


def test_cutoff_reaches_the_target_recall(scored):
    y, scores, _ = scored
    cutoff = cutoff_for_recall(y, scores[DEPLOYED], 0.4)

    caught = (scores[DEPLOYED][y == 1] >= cutoff).mean()
    assert caught >= 0.4
    # The next higher score would fall short: it is the highest such cutoff.
    higher = np.min(scores[DEPLOYED][scores[DEPLOYED] > cutoff])
    assert (scores[DEPLOYED][y == 1] >= higher).mean() < 0.4


def test_summary_ranks_by_average_precision_and_baseline_flags_nobody(scored):
    y, scores, folds = scored
    summary, per_fold = summarise(y, scores, folds, {})

    assert summary["model"].tolist() == [DEPLOYED, "Random forest", BASELINE]
    baseline = summary.set_index("model").loc[BASELINE]
    assert baseline["accuracy"] == pytest.approx(1 - y.mean())
    assert baseline["declined_recall"] == 0
    assert baseline["roc_auc"] == 0.5
    deployed = summary.set_index("model").loc[DEPLOYED]
    assert deployed["declined_recall"] >= 0.4
    (tn, fp), (fn, tp) = json.loads(deployed["confusion_matrix"])
    assert tn + fp + fn + tp == len(y)
    assert len(per_fold) == 3 * 5


def test_charts_and_tables_are_written(tmp_path, scored):
    y, scores, folds = scored
    summary, _ = summarise(y, scores, folds, {})

    make_charts(y, scores, summary, tmp_path)
    write_markdown(summary, tmp_path, len(y), int(y.sum()))

    for name in ("pr_curves", "roc_curves", "average_precision", "metrics_at_equal_recall",
                 "confusion_matrix", "cutoff_tradeoff"):
        assert (tmp_path / f"{name}.png").stat().st_size > 10_000
    assert DEPLOYED in (tmp_path / "summary.md").read_text(encoding="utf-8")


def test_engineered_features_handle_bad_and_missing_values():
    frame = pd.DataFrame({
        "Age": ["30", None], "Loan_Amount": ["80000", "50000"], "LTV": ["80", "0"],
        "Pincode": ["560001", "12AB"], "Final_Tier": ["01 A", None],
        "PAST_LOANS_ACTIVE": ["NO_PAST_LOANS", "PAST_LOANS_ACTIVE"],
        "Make_Code": ["X", "Y"], "Model_Variant": ["V", "W"], "Product_Code": ["MC", "SC"],
        "Model_Description": ["M1", None],
    })
    out = engineered(frame)

    assert out.loc[0, "Vehicle_Price"] == pytest.approx(100_000)
    assert np.isnan(out.loc[1, "Vehicle_Price"])  # zero LTV gives no price
    assert out.loc[0, "pin3"] == "560"
    assert out.loc[1, "Pincode"] == out.loc[1, "pin3"] == "__MISSING__"
    assert out.loc[1, "Model_Description"] == "__MISSING__"


def test_fairness_table_uses_each_models_cutoff(scored):
    from abc_credit.modeling.compare_all_models import fairness_by_group

    y, scores, folds = scored
    summary, _ = summarise(y, scores, folds, {})
    gender = np.where(np.arange(len(y)) % 3 == 0, "Female", "Male")

    table = fairness_by_group(y, scores, summary, gender).set_index(["model", "group"])

    assert table.loc[(BASELINE, "Female"), "share_flagged"] == 0
    cutoff = summary.set_index("model").loc[DEPLOYED, "cutoff"]
    women = gender == "Female"
    assert table.loc[(DEPLOYED, "Female"), "share_flagged"] == pytest.approx(
        (scores[DEPLOYED][women] >= cutoff).mean())
    assert table.loc[(DEPLOYED, "Male"), "applications"] == int((~women).sum())
