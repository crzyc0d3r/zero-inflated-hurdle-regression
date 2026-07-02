"""A scikit-learn-style hurdle regressor for zero-inflated targets.

Zero-inflated targets (insurance claims, rainfall, purchase amounts) break
plain regression: a fitted line with non-zero slope predicts *exactly* zero
at a single point, so it can never reproduce a large mass of zeros and ends
up underfitting both regimes.

The hurdle fix trains two models:

1. A binary classifier on `y != 0` — "does anything happen at all?"
2. A regressor fitted **only on the non-zero rows** — "given that something
   happens, how much?"

Prediction: classifier says 0 -> output 0; classifier says 1 -> output the
regressor's value.
"""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.linear_model import LinearRegression, LogisticRegression


class HurdleRegressor(BaseEstimator, RegressorMixin):
    """Two-stage (classifier + regressor) model for zero-inflated targets."""

    def __init__(self, classifier=None, regressor=None):
        self.classifier = classifier
        self.regressor = regressor

    def fit(self, X, y):
        X = np.asarray(X)
        y = np.asarray(y, dtype=float)
        self.classifier_ = clone(self.classifier) if self.classifier is not None \
            else LogisticRegression(max_iter=1000)
        self.regressor_ = clone(self.regressor) if self.regressor is not None \
            else LinearRegression()

        nonzero = y != 0
        if nonzero.all() or not nonzero.any():
            raise ValueError("Target must contain both zero and non-zero values.")

        self.classifier_.fit(X, nonzero.astype(int))
        self.regressor_.fit(X[nonzero], y[nonzero])
        return self

    def predict(self, X):
        X = np.asarray(X)
        gate = self.classifier_.predict(X).astype(bool)
        out = np.zeros(len(X))
        if gate.any():
            out[gate] = self.regressor_.predict(X[gate])
        return out

    def predict_expected(self, X):
        """Probability-weighted expectation: P(y != 0 | x) * E[y | y != 0, x]."""
        X = np.asarray(X)
        p = self.classifier_.predict_proba(X)[:, 1]
        return p * self.regressor_.predict(X)
