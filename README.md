# Hurdle regression for zero-inflated data

A minimal, scikit-learn-compatible **hurdle model** for regression targets
that are inflated with zeros — plus a head-to-head against plain linear
regression that shows exactly where the plain model fails.

## Why

Targets like insurance claims, daily rainfall, or per-user purchase amounts
often contain a large mass at exactly zero. A single regression model cannot
reproduce that mass: a line with non-zero slope passes through zero at *one*
point, so it smears the zero cluster and underfits the active regime at the
same time.

The hurdle fix decomposes the problem:

1. **Gate (classifier):** predict whether the outcome is non-zero at all
   (`y != 0` as a binary label).
2. **Amount (regressor):** fit **only the non-zero rows**.

A negative gate prediction returns zero. A positive prediction returns the
regressor's estimate. For a smooth prediction, `predict_expected` multiplies
the two models' estimates to approximate the conditional mean.

```math
\mathbb{E}[Y\mid X=x] = P(Y\ne 0\mid X=x)\,\mathbb{E}[Y\mid Y\ne 0,X=x]
```

## Code map

| File | What it does |
|------|--------------|
| `hurdle.py` | `HurdleRegressor` — a `BaseEstimator`/`RegressorMixin` implementation with pluggable classifier and regressor (defaults: `LogisticRegression` + `LinearRegression`), `predict`, and `predict_expected`. |
| `compare.py` | Generates a synthetic zero-inflated dataset (~half zeros), fits plain linear regression vs. the hurdle model, prints MAE / RMSE / exact-zero-prediction rates, and saves `fit_comparison.png`. |
| `requirements.txt` | numpy, scikit-learn, matplotlib. |

## How the pieces fit

![Hurdle regression for zero-inflated data workflow from Zero-inflated data to Metrics + fit_comparison.png](docs/architecture.svg)

## Run it

```bash
pip install -r requirements.txt
python compare.py
```

Expected outcome: plain regression predicts exactly zero for ~0% of test
points despite ~50% true zeros, and its line cuts uselessly between the two
regimes. The hurdle model matches the zero fraction closely and tracks the
active regime, with visibly lower MAE.

Because the two stages are pluggable, you can swap in any scikit-learn
classifier/regressor pair (e.g. gradient boosting for both) without touching
the wrapper. See scikit-learn's
[developer API docs](https://scikit-learn.org/stable/developers/develop.html)
for the estimator conventions followed here.
