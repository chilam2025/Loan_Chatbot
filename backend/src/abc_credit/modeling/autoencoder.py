"""Autoencoder candidates for the model comparison (scikit-learn only).

Two common ways to use an autoencoder for approve/decline:

- ``AutoencoderAnomaly``: an autoencoder learns to rebuild *approved*
  applications only. An application it rebuilds badly is unlike past
  approvals, so its reconstruction error is the decline score. A logistic
  regression on the training rows turns the error into a probability (a
  monotonic mapping, so rankings and average precision are the error's own).
- ``AutoencoderFeatures``: an autoencoder trained on all training applications
  (no labels) compresses each one to a few numbers. Those numbers and the
  reconstruction error are added to the inputs of a gradient-boosting
  classifier.

The autoencoder is ``MLPRegressor`` fitted to reproduce its own input through a
narrow middle layer. Inputs are label-free encodings of the contract fields:
scaled numbers, one-hot codes for few-valued fields, and how common each
pincode, area and vehicle model is.
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

MISSING = "__MISSING__"
NUMERIC = ["Age", "log_loan", "LTV", "log_price"]
ONE_HOT = ["Final_Tier", "PAST_LOANS_ACTIVE", "Product_Code", "Make_Code", "Model_Variant", "pin2"]
COUNTED = ["Pincode", "pin3", "pin5", "Model_Description"]


def _frame(X):
    """Label-free working columns from the raw contract fields."""

    X = pd.DataFrame(X)
    out = pd.DataFrame(index=X.index)
    age = pd.to_numeric(X["Age"], errors="coerce")
    loan = pd.to_numeric(X["Loan_Amount"], errors="coerce")
    ltv = pd.to_numeric(X["LTV"], errors="coerce")
    price = loan / (ltv.where(ltv.between(0, 100, inclusive="right")) / 100)
    out["Age"] = age
    out["log_loan"] = np.log1p(loan)
    out["LTV"] = ltv
    out["log_price"] = np.log1p(price)

    pincode = X["Pincode"].astype("string").str.strip()
    valid = pincode.str.fullmatch(r"[1-9][0-9]{5}", na=False)
    out["Pincode"] = pincode.where(valid).fillna(MISSING)
    for length in (2, 3, 5):
        out[f"pin{length}"] = pincode.where(valid).str[:length].fillna(MISSING)
    for column in ("Final_Tier", "PAST_LOANS_ACTIVE", "Product_Code", "Make_Code",
                   "Model_Variant", "Model_Description"):
        out[column] = X[column].astype("string").str.strip().fillna(MISSING)
    return out.astype({c: object for c in [*ONE_HOT, *COUNTED]})


class _Encoder:
    """Fitted, label-free numeric matrix for the autoencoder."""

    def fit(self, frame):
        self.counts_ = {c: frame[c].value_counts() for c in COUNTED}
        self.columns_ = ColumnTransformer([
            ("numeric", make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                                      StandardScaler()), NUMERIC),
            ("one_hot", OneHotEncoder(handle_unknown="ignore", min_frequency=50,
                                      sparse_output=False), ONE_HOT),
        ]).fit(frame)
        counted = self._counted(frame)
        self.count_scaler_ = StandardScaler().fit(counted)
        return self

    def _counted(self, frame):
        return np.column_stack([
            np.log1p(frame[c].map(self.counts_[c]).fillna(0).to_numpy(dtype=float))
            for c in COUNTED
        ])

    def transform(self, frame):
        return np.hstack([self.columns_.transform(frame),
                          self.count_scaler_.transform(self._counted(frame))])


def _autoencoder(seed, bottleneck):
    return MLPRegressor(hidden_layer_sizes=(48, bottleneck, 48), activation="relu",
                        alpha=1e-4, batch_size=512, learning_rate_init=1e-3, max_iter=40,
                        early_stopping=True, n_iter_no_change=5, random_state=seed)


def _reconstruction_error(autoencoder, matrix):
    return np.mean((autoencoder.predict(matrix) - matrix) ** 2, axis=1)


def _bottleneck(autoencoder, matrix):
    """Activations of the narrow middle layer."""

    activation = matrix
    middle = len(autoencoder.coefs_) // 2
    for weights, bias in zip(autoencoder.coefs_[:middle], autoencoder.intercepts_[:middle],
                             strict=True):
        activation = np.maximum(activation @ weights + bias, 0)
    return activation


class AutoencoderAnomaly(BaseEstimator, ClassifierMixin):
    """Decline score = how badly an autoencoder of approved applications rebuilds it."""

    def __init__(self, bottleneck=8, random_state=42):
        self.bottleneck = bottleneck
        self.random_state = random_state

    def fit(self, X, y):
        y = np.asarray(y).astype(int)
        frame = _frame(X)
        approved = frame[y == 0]
        self.encoder_ = _Encoder().fit(approved)
        matrix = self.encoder_.transform(approved)
        self.autoencoder_ = _autoencoder(self.random_state, self.bottleneck).fit(matrix, matrix)
        errors = _reconstruction_error(self.autoencoder_, self.encoder_.transform(frame))
        self.calibration_ = LogisticRegression().fit(np.log(errors + 1e-9).reshape(-1, 1), y)
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        matrix = self.encoder_.transform(_frame(X))
        error = np.log(_reconstruction_error(self.autoencoder_, matrix) + 1e-9)
        return self.calibration_.predict_proba(error.reshape(-1, 1))


class AutoencoderFeatures(BaseEstimator, ClassifierMixin):
    """Gradient boosting on the encoded inputs plus autoencoder features."""

    def __init__(self, bottleneck=8, random_state=42):
        self.bottleneck = bottleneck
        self.random_state = random_state

    def _features(self, X):
        matrix = self.encoder_.transform(_frame(X))
        return np.hstack([
            matrix,
            _bottleneck(self.autoencoder_, matrix),
            _reconstruction_error(self.autoencoder_, matrix).reshape(-1, 1),
        ])

    def fit(self, X, y):
        frame = _frame(X)
        self.encoder_ = _Encoder().fit(frame)
        matrix = self.encoder_.transform(frame)
        self.autoencoder_ = _autoencoder(self.random_state, self.bottleneck).fit(matrix, matrix)
        self.classifier_ = HistGradientBoostingClassifier(
            max_iter=400, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=80,
            l2_regularization=1.0, random_state=self.random_state,
        ).fit(self._features(X), np.asarray(y).astype(int))
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        return self.classifier_.predict_proba(self._features(X))
