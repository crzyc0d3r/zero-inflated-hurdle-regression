"""Head-to-head: plain linear regression vs. the hurdle model on zero-inflated data.

Usage:
    python compare.py
Prints metrics and saves fit_comparison.png.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split

from hurdle import HurdleRegressor


def make_zero_inflated(n: int = 1200, zero_rate_scale: float = 4.0, seed: int = 0):
    """1D feature; probability of a non-zero outcome rises with x, then y ~ linear."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, 10, n)
    p_nonzero = 1 / (1 + np.exp(-(x - 5.0) / (10.0 / zero_rate_scale)))
    active = rng.random(n) < p_nonzero
    y = np.where(active, 2.0 * x + 3.0 + rng.normal(0, 2.0, n), 0.0)
    return x.reshape(-1, 1), y


def main() -> None:
    X, y = make_zero_inflated()
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=42)
    print(f"zeros in target: {(y == 0).mean():.1%}")

    plain = LinearRegression().fit(X_tr, y_tr)
    hurdle = HurdleRegressor().fit(X_tr, y_tr)

    rows = []
    for name, pred in [
        ("plain linear regression", plain.predict(X_te)),
        ("hurdle (clf + reg)", hurdle.predict(X_te)),
        ("hurdle expectation", hurdle.predict_expected(X_te)),
    ]:
        mae = mean_absolute_error(y_te, pred)
        rmse = np.sqrt(mean_squared_error(y_te, pred))
        exact_zero = (pred == 0).mean()
        rows.append((name, mae, rmse, exact_zero))
        print(f"{name:<26} MAE={mae:6.3f}  RMSE={rmse:6.3f}  "
              f"exact-zero predictions={exact_zero:6.1%}")

    true_zero = (y_te == 0).mean()
    print(f"\nActual zero fraction in test set: {true_zero:.1%}")
    print("The plain model predicts zero (at most) at a single x; the hurdle model "
          "reproduces the zero mass and fits the active regime separately.")

    # Plot
    xs = np.linspace(0, 10, 400).reshape(-1, 1)
    plt.figure(figsize=(8, 5))
    plt.scatter(X_te, y_te, s=10, alpha=0.35, label="test data")
    plt.plot(xs, plain.predict(xs), "r-", lw=2, label="plain linear regression")
    plt.plot(xs, hurdle.predict(xs), "g-", lw=2, label="hurdle prediction")
    plt.plot(xs, hurdle.predict_expected(xs), "b--", lw=1.5, label="hurdle expectation")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.title("Zero-inflated target: plain regression vs. hurdle model")
    plt.legend()
    plt.tight_layout()
    plt.savefig("fit_comparison.png", dpi=130)
    print("Saved fit_comparison.png")


if __name__ == "__main__":
    main()
