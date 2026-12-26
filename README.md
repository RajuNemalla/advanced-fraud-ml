# Production Fraud Detection & Cost-Sensitive Stacked ML Engine

A senior-level, end-to-end tabular ML pipeline designed to demonstrate real-world production engineering beyond standard `.fit()` / `.predict()` tutorials.

It combines **leak-free Out-of-Fold (OOF) Stacking**, **probability calibration**, **cost-sensitive dollar-loss optimization**, **covariate drift detection (PSI)**, and **model-agnostic permutation attribution** in a single self-contained Python script.

## Architecture & Engineering Depth

* **Imbalanced Dataset + Simulated Temporal Drift:** Generates a realistic transaction dataset (~4% fraud) with injected missing values and a shifted production batch (`drift=True`) to stress-test generalization.
* **Stratified 5-Fold Out-of-Fold (OOF) Stacking:**
  * **Base Learners:** Random Forest (`class_weight="balanced"`), Gradient Boosting, and MLP Neural Network (`early_stopping=True`).
  * **Meta-Learner:** Logistic Regression trained strictly on out-of-fold probability predictions to prevent data leakage and overfitting.
* **Probability Calibration Diagnostics:** Evaluates ranking and calibration quality side-by-side using **ROC-AUC**, **PR-AUC (Average Precision)**, **Brier Score**, and **Expected Calibration Error (ECE)**.
* **Cost-Sensitive Threshold Optimization:** Tunes the decision threshold strictly on OOF probabilities to minimize real business dollar loss (`$250` per missed fraud / False Negative vs. `$15` per False Positive review) and reports savings vs. the naive `0.50` threshold.
* **Population Stability Index (PSI) Drift Monitoring:** Compares training vs. production feature distributions and flags `STABLE` (`< 0.10`), `MONITOR` (`0.10–0.25`), or `DRIFT ALERT` (`> 0.25`).
* **Permutation Feature Attribution:** Measures the exact ROC-AUC drop when each meta-input model's predictions are shuffled on the holdout set.

## Quick Start

```bash
pip install numpy pandas scikit-learn
