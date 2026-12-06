"""Gradient boosting without CatBoost: target-encoded HistGradientBoosting.

A drop-in classifier for ``build_adaptive_pipeline`` when CatBoost is not
available. High-cardinality fields (pincode and its prefixes, vehicle model)
are replaced by smoothed out-of-fold decline rates; low-cardinality fields use
HistGradientBoosting's native categorical splits.

With ``hierarchical=True`` a rare pincode's rate is shrunk toward its 5-digit
area's rate, that toward the 4-digit area's, and so on (and a vehicle model
toward its make), instead of all the way to the national average: a pincode
seen twice says little alone but its neighbourhood says a lot. ``counts``
adds how common each pincode, area and model is. ``n_bags`` averages several
boosted models trained on random feature subsets.

Answer masking duplicates every application, so out-of-fold encodings are
grouped by the original application (``groups``) and category statistics are
computed from one copy per application: an application's own label can never
leak into its encoding through its masked copies.
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold

MISSING = "__MISSING__"
PINCODE_CHAIN = ["pin2", "pin3", "pin4", "pin5", "Pincode"]  # parent before child
VEHICLE_CHAIN = ["Make_Code", "Model_Description"]
HIGH_CARDINALITY = ["Pincode", "pin5", "pin4", "pin3", "pin2", "Model_Description"]
LOW_CARDINALITY = ["Final_Tier", "PAST_LOANS_ACTIVE", "Make_Code", "Model_Variant", "Product_Code"]
COUNT_COLUMNS = ["Pincode", "pin3", "Model_Description"]


def _stats(values: pd.Series, y: np.ndarray) -> tuple[pd.Series, pd.Series]:
    present = values.ne(MISSING).to_numpy()
    grouped = pd.DataFrame({"v": values[present].to_numpy(), "y": y[present]}).groupby("v")["y"]
    return grouped.sum(), grouped.count()


def _fit_tables(X: pd.DataFrame, y: np.ndarray, prior: float, smoothing: float,
                hierarchical: bool) -> dict:
    """Decline-rate tables per encoded column, from one copy per application."""

    tables: dict = {}
    if not hierarchical:
        for column in HIGH_CARDINALITY:
            total, count = _stats(X[column], y)
            tables[column] = (total + smoothing * prior) / (count + smoothing)
        return tables
    for chain in (PINCODE_CHAIN, VEHICLE_CHAIN):
        parent_column = None
        for column in chain:
            total, count = _stats(X[column], y)
            if parent_column is None:
                parent_rate = pd.Series(prior, index=total.index)
            else:
                present = X[column].ne(MISSING)
                parents = (X.loc[present, [column, parent_column]]
                           .drop_duplicates(column).set_index(column)[parent_column])
                parent_rate = parents.reindex(total.index).map(tables[parent_column]).fillna(prior)
            tables[column] = (total + smoothing * parent_rate) / (count + smoothing)
            parent_column = column
    return tables


def _apply_tables(tables: dict, X: pd.DataFrame, prior: float, hierarchical: bool) -> dict:
    """Encoded columns: a category unseen at one level falls back to its parent level."""

    encoded = {}
    chains = (PINCODE_CHAIN, VEHICLE_CHAIN) if hierarchical else [[c] for c in HIGH_CARDINALITY]
    for chain in chains:
        fallback = pd.Series(prior, index=X.index)
        for column in chain:
            values = X[column]
            rate = values.map(tables[column]).fillna(fallback)
            fallback = rate
            if column in HIGH_CARDINALITY:
                encoded[column] = rate.where(values.ne(MISSING), np.nan).to_numpy()
    return encoded


class TargetEncodedHGB(BaseEstimator, ClassifierMixin):
    def __init__(self, smoothing=30.0, folds=5, max_iter=800, learning_rate=0.05,
                 max_leaf_nodes=15, min_samples_leaf=80, l2_regularization=1.0,
                 hierarchical=False, counts=False, n_bags=1, max_features=1.0,
                 random_state=42):
        self.smoothing = smoothing
        self.folds = folds
        self.max_iter = max_iter
        self.learning_rate = learning_rate
        self.max_leaf_nodes = max_leaf_nodes
        self.min_samples_leaf = min_samples_leaf
        self.l2_regularization = l2_regularization
        self.hierarchical = hierarchical
        self.counts = counts
        self.n_bags = n_bags
        self.max_features = max_features
        self.random_state = random_state

    # ----------------------------------------------------------------- encoding
    def _base(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.drop(columns=HIGH_CARDINALITY + LOW_CARDINALITY).astype("float64")
        for column in LOW_CARDINALITY:
            codes = X[column].map(self.codes_[column])
            out[column] = codes.astype(float).to_numpy()
        if self.counts:
            for column in COUNT_COLUMNS:
                frequency = X[column].map(self.frequency_[column]).fillna(0.0)
                out[f"count_{column}"] = np.log1p(frequency).where(
                    X[column].ne(MISSING), np.nan).to_numpy()
        return out

    @staticmethod
    def _strings(X) -> pd.DataFrame:
        X = pd.DataFrame(X).reset_index(drop=True).copy()
        for column in HIGH_CARDINALITY + LOW_CARDINALITY:
            X[column] = X[column].astype(str)
        return X

    def fit(self, X, y, groups=None):
        X = self._strings(X)
        y = np.asarray(y).astype(int)
        groups = np.arange(len(X)) if groups is None else np.asarray(groups)
        self.classes_ = np.array([0, 1])
        # One copy per application for category statistics.
        first = ~pd.Series(groups).duplicated().to_numpy()
        self.prior_ = float(y[first].mean())
        self.codes_ = {
            column: {value: i for i, value in enumerate(sorted(set(X[column]) - {MISSING}))}
            for column in LOW_CARDINALITY
        }
        self.frequency_ = {
            column: X.loc[first & X[column].ne(MISSING).to_numpy(), column].value_counts()
            for column in COUNT_COLUMNS
        }
        self.tables_ = _fit_tables(X[first], y[first], self.prior_, self.smoothing,
                                   self.hierarchical)

        encoded = self._base(X)
        for column in HIGH_CARDINALITY:
            encoded[column] = np.nan
        folds = GroupKFold(n_splits=self.folds, shuffle=True, random_state=self.random_state)
        for fit_rows, held_rows in folds.split(X, y, groups):
            fit_first = np.zeros(len(X), dtype=bool)
            fit_first[fit_rows] = True
            fit_first &= first
            tables = _fit_tables(X[fit_first], y[fit_first], self.prior_, self.smoothing,
                                 self.hierarchical)
            held = _apply_tables(tables, X.iloc[held_rows], self.prior_, self.hierarchical)
            for column, values in held.items():
                encoded.loc[held_rows, column] = values

        self.columns_ = list(encoded.columns)
        categorical = [c in LOW_CARDINALITY for c in self.columns_]
        self.models_ = [
            HistGradientBoostingClassifier(
                max_iter=self.max_iter,
                learning_rate=self.learning_rate,
                max_leaf_nodes=self.max_leaf_nodes,
                min_samples_leaf=self.min_samples_leaf,
                l2_regularization=self.l2_regularization,
                max_features=self.max_features,
                categorical_features=categorical,
                early_stopping=False,
                random_state=self.random_state + bag,
            ).fit(encoded[self.columns_], y)
            for bag in range(self.n_bags)
        ]
        return self

    def _encode(self, X) -> pd.DataFrame:
        X = self._strings(X)
        encoded = self._base(X)
        for column, values in _apply_tables(self.tables_, X, self.prior_,
                                            self.hierarchical).items():
            encoded[column] = values
        return encoded[self.columns_]

    def predict_proba(self, X):
        encoded = self._encode(X)
        return np.mean([model.predict_proba(encoded) for model in self.models_], axis=0)

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)
