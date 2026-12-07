"""Autoencoder candidates and the precision analysis, on synthetic data only."""

import numpy as np
import pandas as pd
import pytest

from abc_credit.modeling.autoencoder import AutoencoderAnomaly, AutoencoderFeatures
from abc_credit.modeling.precision_claims import precision_by_recall


@pytest.fixture(scope="module")
def applications():
    rng = np.random.default_rng(1)
    size = 1500
    frame = pd.DataFrame({
        "Age": rng.integers(21, 60, size).astype(str),
        "Loan_Amount": rng.integers(40_000, 150_000, size).astype(str),
        "LTV": rng.uniform(55, 98, size).round(2).astype(str),
        "Pincode": rng.choice(["110001", "560001", "400001", "bad"], size),
        "Final_Tier": rng.choice(["01 A", "05 B"], size),
        "PAST_LOANS_ACTIVE": rng.choice(["PAST_LOANS_ACTIVE", "NO_PAST_LOANS"], size),
        "Make_Code": rng.choice(["X", "Y"], size),
        "Model_Variant": rng.choice(["V1", "V2"], size),
        "Product_Code": rng.choice(["MC", "SC"], size),
        "Model_Description": rng.choice(["M1", "M2", None], size),
    })
    y = (frame["LTV"].astype(float) + rng.normal(0, 6, size) > 90).astype(int)
    return frame, y


@pytest.mark.parametrize("model", [AutoencoderAnomaly, AutoencoderFeatures])
def test_autoencoders_return_probabilities_for_every_row(applications, model):
    frame, y = applications
    fitted = model().fit(frame.iloc[:1200], y.iloc[:1200])

    probability = fitted.predict_proba(frame.iloc[1200:])

    assert probability.shape == (300, 2)
    assert np.allclose(probability.sum(axis=1), 1)
    assert np.isfinite(probability).all()


def test_precision_by_recall_is_the_best_reachable_precision():
    y = np.array([1, 0, 1, 0, 0, 0, 0, 0, 0, 1])
    perfect = y.astype(float)
    table = precision_by_recall(y, {"perfect": perfect, "Approve everyone": np.zeros(10)})

    assert table["model"].tolist() == ["perfect"]
    assert table.loc[0, "recall_50%"] == 1.0
