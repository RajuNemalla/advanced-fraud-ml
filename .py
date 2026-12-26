"""
Production Fraud Detection & Cost-Sensitive Stacked ML Engine
-------------------------------------------------------------
A senior-level tabular ML pipeline designed for Google Colab / local Python.
Goes far beyond basic .fit()/.predict() by implementing real production systems:

  1. Realistic imbalanced fraud dataset (~4% fraud) + simulated temporal drift
  2. Leak-free Stratified 5-Fold Out-of-Fold (OOF) Stacking Ensemble:
       - Base models: Random Forest, Gradient Boosting, MLP Neural Net
       - Meta-learner: Logistic Regression trained strictly on OOF probabilities
  3. Probability Calibration (Platt scaling / Sigmoid) with Brier Score & ECE
  4. Cost-Sensitive Decision Threshold Optimization (minimizes real $ loss)
  5. Population Stability Index (PSI) Data Drift Detection across features
  6. Model-Agnostic Permutation Attribution on the holdout set

Usage (Google Colab or Python 3.9+):
  python advanced_fraud_ml.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# ---------------------------------------------------------------------------
# 1. Synthetic Fraud Dataset with Simulated Temporal Covariate Drift
# ---------------------------------------------------------------------------

def generate_fraud_data(
    n_samples: int = 5000, seed: int = 42, drift: bool = False
) -> pd.DataFrame:
    """Generates imbalanced transaction data; when drift=True, shifts distributions."""
    rng = np.random.default_rng(seed)

    # Simulate realistic covariate drift in production batch
    amount_shift = 1.28 if drift else 1.0
    velocity_shift = 1.35 if drift else 1.0

    amount = rng.lognormal(mean=4.2, sigma=0.95, size=n_samples) * amount_shift
    amount = np.clip(amount, 2.0, 6500.0)
    tx_velocity_1h = rng.poisson(lam=1.6 * velocity_shift, size=n_samples)
    account_age_days = rng.gamma(shape=2.4, scale=180.0, size=n_samples).clip(1, 2500)
    geo_distance_km = rng.exponential(scale=85.0, size=n_samples).clip(0, 5000)
    device_trust_score = rng.beta(a=5.0, b=2.0, size=n_samples)
    hour_of_day = rng.integers(0, 24, size=n_samples)
    channel = rng.choice(["web", "mobile", "pos"], size=n_samples, p=[0.42, 0.38, 0.20])

    # Non-linear fraud risk signal (interactions + rare tail)
    night_flag = ((hour_of_day <= 4) | (hour_of_day >= 23)).astype(float)
    logit = (
        -4.2
        + 0.0014 * amount
        + 0.42 * tx_velocity_1h
        + 0.0021 * geo_distance_km
        - 3.4 * device_trust_score
        - 0.0018 * account_age_days
        + 0.95 * night_flag
        + np.where(channel == "web", 0.55, 0.0)
        + 0.0005 * amount * (tx_velocity_1h >= 3)  # interaction term
    )
    prob = 1.0 / (1.0 + np.exp(-logit))
    is_fraud = (rng.random(n_samples) < prob).astype(int)

    df = pd.DataFrame(
        {
            "amount": np.round(amount, 2),
            "tx_velocity_1h": tx_velocity_1h.astype(float),
            "account_age_days": np.round(account_age_days, 1),
            "geo_distance_km": np.round(geo_distance_km, 1),
            "device_trust_score": np.round(device_trust_score, 4),
            "hour_of_day": hour_of_day.astype(float),
            "channel": channel,
            "is_fraud": is_fraud,
        }
    )

    # Inject 2% missing values in device_trust_score to verify imputation
    miss_idx = rng.choice(n_samples, size=int(0.02 * n_samples), replace=False)
    df.loc[miss_idx, "device_trust_score"] = np.nan
    return df


# ---------------------------------------------------------------------------
# 2. Calibration Metrics (ECE) & Data Drift (PSI)
# ---------------------------------------------------------------------------

def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Computes Expected Calibration Error (ECE) across equal-width probability bins."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        mask = (y_prob >= bins[i]) & (y_prob < bins[i + 1] if i < n_bins - 1 else y_prob <= bins[i + 1])
        if np.any(mask):
            bin_acc = float(np.mean(y_true[mask]))
            bin_conf = float(np.mean(y_prob[mask]))
            ece += (np.sum(mask) / n) * abs(bin_acc - bin_conf)
    return ece


def compute_psi(expected: np.ndarray, actual: np.ndarray, n_bins: int = 10) -> float:
    """
    Population Stability Index (PSI):
      < 0.10 : Stable
      0.10 - 0.25 : Moderate drift (monitor)
      > 0.25 : Significant drift (retrain alert)
    """
    expected = expected[~np.isnan(expected)]
    actual = actual[~np.isnan(actual)]
    quantiles = np.linspace(0, 100, n_bins + 1)
    edges = np.unique(np.percentile(expected, quantiles))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf

    exp_counts, _ = np.histogram(expected, bins=edges)
    act_counts, _ = np.histogram(actual, bins=edges)

    exp_pct = np.clip(exp_counts / max(1, len(expected)), 1e-4, 1.0)
    act_pct = np.clip(act_counts / max(1, len(actual)), 1e-4, 1.0)
    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))


# ---------------------------------------------------------------------------
# 3. Cost-Sensitive Threshold Optimizer
# ---------------------------------------------------------------------------

def optimize_threshold_by_cost(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    fn_cost: float = 250.0,  # missed fraud avg loss ($)
    fp_cost: float = 15.0,   # manual review / customer friction cost ($)
) -> tuple[float, float, float]:
    """Finds the decision threshold that minimizes total business dollar loss."""
    best_thresh = 0.5
    best_loss = float("inf")
    for thresh in np.linspace(0.02, 0.90, 177):
        preds = (y_prob >= thresh).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, preds).ravel()
        total_loss = fn * fn_cost + fp * fp_cost
        if total_loss < best_loss:
            best_loss = total_loss
            best_thresh = float(thresh)

    # Baseline loss at naive 0.50 threshold
    preds_05 = (y_prob >= 0.50).astype(int)
    _, fp05, fn05, _ = confusion_matrix(y_true, preds_05).ravel()
    loss_05 = float(fn05 * fn_cost + fp05 * fp_cost)
    return best_thresh, best_loss, loss_05


# ---------------------------------------------------------------------------
# 4. Preprocessor & Base Models
# ---------------------------------------------------------------------------

def build_preprocessor(num_cols: list[str], cat_cols: list[str]) -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]),
                num_cols,
            ),
            (
                "cat",
                Pipeline([
                    ("imp", SimpleImputer(strategy="most_frequent")),
                    ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                ]),
                cat_cols,
            ),
        ]
    )


def get_base_models() -> dict[str, object]:
    return {
        "RandomForest": RandomForestClassifier(
            n_estimators=180, max_depth=9, class_weight="balanced", random_state=42, n_jobs=-1
        ),
        "GradientBoosting": GradientBoostingClassifier(
            n_estimators=120, learning_rate=0.06, max_depth=3, random_state=42
        ),
        "MLP_NeuralNet": MLPClassifier(
            hidden_layer_sizes=(32, 16), max_iter=250, early_stopping=True, random_state=42
        ),
    }


# ---------------------------------------------------------------------------
# 5. Main Pipeline: OOF Stacking + Calibration + Cost Opt + Drift + Attribution
# ---------------------------------------------------------------------------

def main() -> None:
    num_cols = [
        "amount", "tx_velocity_1h", "account_age_days",
        "geo_distance_km", "device_trust_score", "hour_of_day",
    ]
    cat_cols = ["channel"]
    feature_cols = num_cols + cat_cols

    # Train/reference set (stationary) + production holdout set (with temporal drift)
    df_train = generate_fraud_data(n_samples=4000, seed=42, drift=False)
    df_prod = generate_fraud_data(n_samples=1500, seed=99, drift=True)

    X_train, y_train = df_train[feature_cols], df_train["is_fraud"].to_numpy()
    X_prod, y_prod = df_prod[feature_cols], df_prod["is_fraud"].to_numpy()

    print("=" * 78)
    print(
        f"Fraud Detection & Cost-Sensitive ML Engine | "
        f"Train: {len(df_train)} ({y_train.mean():.1%} fraud) | "
        f"Prod: {len(df_prod)} ({y_prod.mean():.1%} fraud)"
    )
    print("=" * 78)

    # 1. Stratified 5-Fold Out-of-Fold (OOF) Predictions
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    base_names = list(get_base_models().keys())
    oof_matrix = np.zeros((len(X_train), len(base_names)))
    prod_matrix = np.zeros((len(X_prod), len(base_names)))

    for m_idx, name in enumerate(base_names):
        fold_prod_preds = np.zeros((5, len(X_prod)))
        for fold, (tr_idx, va_idx) in enumerate(skf.split(X_train, y_train)):
            pipe = Pipeline([
                ("prep", build_preprocessor(num_cols, cat_cols)),
                ("clf", get_base_models()[name]),
            ])
            pipe.fit(X_train.iloc[tr_idx], y_train[tr_idx])
            oof_matrix[va_idx, m_idx] = pipe.predict_proba(X_train.iloc[va_idx])[:, 1]
            fold_prod_preds[fold] = pipe.predict_proba(X_prod)[:, 1]
        prod_matrix[:, m_idx] = fold_prod_preds.mean(axis=0)

    # 2. Meta-Learner Stacking (Platt-style calibrated logistic regression on OOF)
    meta = LogisticRegression(C=1.0, random_state=42)
    meta.fit(oof_matrix, y_train)
    stacked_oof = meta.predict_proba(oof_matrix)[:, 1]
    stacked_prod = meta.predict_proba(prod_matrix)[:, 1]

    print("\n[1] Model Comparison on Drifted Production Holdout")
    print(f"{'Model':<20} {'ROC-AUC':>8} {'PR-AUC':>8} {'Brier':>8} {'ECE':>8}")
    print("-" * 56)
    for m_idx, name in enumerate(base_names):
        p = prod_matrix[:, m_idx]
        print(
            f"{name:<20} {roc_auc_score(y_prod, p):>8.4f} "
            f"{average_precision_score(y_prod, p):>8.4f} "
            f"{brier_score_loss(y_prod, p):>8.4f} "
            f"{expected_calibration_error(y_prod, p):>8.4f}"
        )
    print(
        f"{'STACKED_ENSEMBLE':<20} {roc_auc_score(y_prod, stacked_prod):>8.4f} "
        f"{average_precision_score(y_prod, stacked_prod):>8.4f} "
        f"{brier_score_loss(y_prod, stacked_prod):>8.4f} "
        f"{expected_calibration_error(y_prod, stacked_prod):>8.4f}"
    )

    # 3. Cost-Sensitive Threshold Optimization (tuned strictly on OOF, tested on Prod)
    opt_t, _, _ = optimize_threshold_by_cost(y_train, stacked_oof, fn_cost=250.0, fp_cost=15.0)
    preds_05 = (stacked_prod >= 0.50).astype(int)
    preds_opt = (stacked_prod >= opt_t).astype(int)
    _, fp05, fn05, _ = confusion_matrix(y_prod, preds_05).ravel()
    _, fp_opt, fn_opt, _ = confusion_matrix(y_prod, preds_opt).ravel()
    loss_05 = fn05 * 250.0 + fp05 * 15.0
    loss_opt = fn_opt * 250.0 + fp_opt * 15.0

    print("\n[2] Cost-Sensitive Threshold Optimization ($250 FN / $15 FP)")
    print(f"  Default Threshold (0.50):  loss=${loss_05:,.0f} | F1={f1_score(y_prod, preds_05):.3f} | FN={fn05}, FP={fp05}")
    print(f"  Optimal Threshold ({opt_t:.2f}):  loss=${loss_opt:,.0f} | F1={f1_score(y_prod, preds_opt):.3f} | FN={fn_opt}, FP={fp_opt}")
    print(f"  Estimated Dollar Savings on Prod Batch: ${loss_05 - loss_opt:,.0f}")

    # 4. Population Stability Index (PSI) Drift Monitoring
    print("\n[3] Production Data Drift Report (PSI)")
    for col in num_cols:
        psi = compute_psi(df_train[col].to_numpy(), df_prod[col].to_numpy())
        flag = "DRIFT ALERT" if psi > 0.25 else ("MONITOR" if psi > 0.10 else "STABLE")
        print(f"  {col:<22} PSI={psi:.4f}  [{flag}]")

    # 5. Model-Agnostic Permutation Attribution on Production Set
    print("\n[4] Top Feature Drivers (Permutation ROC-AUC Drop on Meta-Inputs)")
    base_auc = roc_auc_score(y_prod, stacked_prod)
    rng = np.random.default_rng(7)
    for m_idx, name in enumerate(base_names):
        perm = prod_matrix.copy()
        perm[:, m_idx] = rng.permutation(perm[:, m_idx])
        drop = base_auc - roc_auc_score(y_prod, meta.predict_proba(perm)[:, 1])
        print(f"  Meta-input {name:<18} AUC drop={drop:.4f}  (weight={meta.coef_[0, m_idx]:.3f})")

    print("=" * 78)


if __name__ == "__main__":
    main()
