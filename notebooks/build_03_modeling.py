"""Build notebooks/03_modeling.ipynb from modeling_script.py logic.

The generated notebook re-runs the cross-validation for the baselines, the
300-tree Random Forest baseline and the tuned (deployed) Random Forest using
the helpers and constants in notebooks/modeling_script.py. It reads the
deployed artifacts in models/ but never writes to models/ or data/.
"""
import nbformat as nbf
from pathlib import Path

NB_PATH = Path(__file__).parent / "03_modeling.ipynb"

nb = nbf.v4.new_notebook()
nb.metadata["kernelspec"] = {
    "display_name": "Python 3",
    "language": "python",
    "name": "python3",
}

cells = []
def md(text): return nbf.v4.new_markdown_cell(text)
def code(src): return nbf.v4.new_code_cell(src)


# -- Title ------------------------------------------------------------------
cells.append(md("""# 03 - Modeling: PPI Distress Classifier
**Infrastructure Project Risk Predictor**

This notebook selects and evaluates the model behind the Streamlit app. The deployed model is a
**tuned Random Forest** (900 trees, `max_features="sqrt"`, entropy criterion,
`class_weight="balanced_subsample"`, `min_impurity_decrease=3e-6`) with Platt calibration.

Everything below is re-run live from `notebooks/modeling_script.py` (imported as `ms`), using the
same splitter, seed and model parameters as `src/models/evaluate.py`. The headline numbers therefore
match `reports/results/metrics.json` and `docs/RESULTS.md`. The notebook only *reads* the deployed
artifacts in `models/`; it does not refit or overwrite them.

## Evaluation strategy

**Primary: 5-fold stratified CV on the fully observed training cohort** (financial close year
FCY <= 2014; n = 8,435 projects, 608 distressed or cancelled, 7.2%). Metrics are the mean +- std
across folds of ROC-AUC (ranking), Brier score (probability accuracy) and PR-AUC (precision on the
rare positive class).

**Secondary: temporal holdout (FCY 2015-2017, n = 1,048) as a sanity check only.** That cohort has a
single recorded distress event (0.1%). The gap versus 7.2% is a PPI reporting-lag artefact: distress
and cancellation are recorded years after close, so recent projects have not yet had their outcomes
observed. One positive cannot estimate discrimination.

**Caveat: CV is a within-period estimate, not an out-of-time test.** Folds mix vintages from
1990-2014, so the model is scored on deals from the same eras it learned from. The train/holdout
boundary is still temporal, and all imputation statistics and encodings were fit on pre-2015 data
only (notebook 02), so nothing from the holdout leaks into training. True out-of-time performance is
likely somewhat below the CV estimate.

## Models
1. **Baselines:** constant-rate prediction and L2 logistic regression
2. **Random Forest baseline:** 300 trees, `class_weight="balanced"`
3. **Tuned Random Forest (deployed):** `ms.RF_TUNED_PARAMS`
4. **Boosting robustness check:** XGBoost and LightGBM results from an earlier pipeline (reported, not re-run)
5. **Calibration:** Platt scaling on out-of-fold tuned-RF probabilities
"""))


# -- Setup ------------------------------------------------------------------
cells.append(md("## Setup"))
cells.append(code("""\
import warnings; warnings.filterwarnings("ignore")
import sys, os, json, time, importlib.util
from pathlib import Path

ROOT = Path(os.getcwd())
if ROOT.name == "notebooks":
    ROOT = ROOT.parent

NOTEBOOKS_DIR = ROOT / "notebooks"
MODELS_DIR    = ROOT / "models"
FIG_DIR       = NOTEBOOKS_DIR / "figures"
sys.path.insert(0, str(NOTEBOOKS_DIR))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.calibration import calibration_curve
from sklearn.metrics import roc_auc_score, brier_score_loss, average_precision_score

spec = importlib.util.spec_from_file_location(
    "modeling_script", NOTEBOOKS_DIR / "modeling_script.py"
)
ms = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ms)
print("modeling_script loaded")
print(f"ROOT: {ROOT.name}")
print(f"CV folds: {ms.CV_FOLDS}, random_state: {ms.RANDOM_STATE}")
"""))


# -- Section 1: Load data ---------------------------------------------------
cells.append(md("## 1 - Load Feature Matrices"))
cells.append(code("""\
X_train, y_train, X_test, y_test, feature_cols = ms.load_features()

with open(MODELS_DIR / "feature_cols.json") as f:
    deployed_cols = json.load(f)
assert feature_cols == deployed_cols, "Feature order differs from models/feature_cols.json"
print(f"Feature order matches models/feature_cols.json ({len(deployed_cols)} features)")
print(f"\\nClass imbalance ratio: {(y_train==0).sum()}/{(y_train==1).sum()} = "
      f"{(y_train==0).sum()/(y_train==1).sum():.1f}:1")
"""))


# -- Section 2: Baselines ---------------------------------------------------
cells.append(md("""## 2 - Baselines

The baselines establish the floor the deployed model has to beat:
1. **Constant-rate baseline:** always predict the training distress rate (7.2%). AUC = 0.50 by
   definition, Brier = var(y), PR-AUC = base rate.
2. **Logistic regression (L2):** standardised features, `class_weight="balanced"`.
3. **Random Forest baseline:** 300 trees, `class_weight="balanced"` (`ms.RF_BASELINE_PARAMS`). This is
   the untuned reference for the RF family.

`ms.run_baselines` runs all three with the same 5-fold stratified splitter (seed 42).
"""))

cells.append(code("""\
t0 = time.time()
results = ms.run_baselines(X_train, y_train)
print(f"\\n({time.time()-t0:.0f}s)")
"""))

cells.append(md("""\
**Note on the logistic regression Brier score.** Logistic regression's Brier (0.160) is worse than the
constant baseline (0.067). This is expected with `class_weight="balanced"`: the reweighting pushes
predicted probabilities for the rare class upward, which helps ranking (AUC 0.827) but hurts
probability accuracy. AUC is the fair comparison metric for the logistic baseline.
"""))


# -- Section 3: Tuned RF ----------------------------------------------------
cells.append(md("""## 3 - Tuned Random Forest (deployed model)

The RF baseline already beats logistic regression by about 0.10 AUC, so tuning stayed inside the
Random Forest family. A compact grid was searched over feature subsampling (`max_features`), split
criterion (`gini` vs `entropy`), class reweighting (`balanced` vs `balanced_subsample`), tree count
and light split pruning (`min_impurity_decrease`). The selected configuration is
`ms.RF_TUNED_PARAMS`:

| Parameter | Value |
|---|---|
| `n_estimators` | 900 |
| `max_features` | `"sqrt"` |
| `criterion` | `"entropy"` |
| `class_weight` | `"balanced_subsample"` |
| `min_impurity_decrease` | 3e-6 |
| `random_state` | 42 |

**Selection-bias caveat.** The configuration was chosen on the same 5-fold split (seed 42) that is
used to report its score, and no nested CV was run. The tuned figure is therefore mildly optimistic;
the untuned 300-tree RF is the unbiased reference for the RF family.

`n_jobs` is set to -1 here for speed. RF output is fixed by `random_state`, not by `n_jobs`, so the
scores are identical to the `n_jobs=1` setting stored with the deployed model.
"""))

cells.append(code("""\
tuned_eval_params = {**ms.RF_TUNED_PARAMS, "n_jobs": -1}

t0 = time.time()
tuned_res = ms.cv_metrics(RandomForestClassifier(**tuned_eval_params), X_train, y_train)
results["Random Forest (tuned)"] = tuned_res
print(f"  Random Forest (tuned): AUC={tuned_res['auc_mean']:.4f}+-{tuned_res['auc_std']:.4f}  "
      f"Brier={tuned_res['brier_mean']:.4f}+-{tuned_res['brier_std']:.4f}  "
      f"PR-AUC={tuned_res['pr_auc_mean']:.4f}+-{tuned_res['pr_auc_std']:.4f}")
print(f"\\n({time.time()-t0:.0f}s)")

gain = tuned_res["auc_mean"] - results["Random Forest"]["auc_mean"]
print(f"\\nTuning gain over RF baseline: {gain:+.4f} AUC "
      f"(one fold std = {tuned_res['auc_std']:.4f})")
"""))

cells.append(md("""\
**Tuning is a marginal gain.** The roughly +0.005 AUC improvement is smaller than one fold standard
deviation, so it should not be oversold. It was kept because it improves the fold-mean AUC, Brier and
PR-AUC together while staying in the same model family that the SHAP analysis and Streamlit app use.
"""))


# -- Section 4: Boosting robustness check -----------------------------------
cells.append(md("""## 4 - Boosting Robustness Check (earlier pipeline, not re-run)

`modeling_script.run_primary_models` tunes XGBoost and LightGBM with 100-trial Optuna searches
(3-fold inner CV, then 5-fold outer CV). That search is slow, so it is **not re-run in this
notebook**. The numbers below come from the earlier Day 3 pipeline run recorded in
`docs/SESSION_LOG.md`, which used the feature set *before* the later feature corrections and before
the RF tuning pass. They are an earlier robustness check, not part of the current comparison, and
neither boosted model is deployed.

| Model (earlier Day 3 pipeline) | AUC (CV) | Brier (CV) | PR-AUC (CV) |
|---|---|---|---|
| XGBoost, Optuna-tuned | 0.915 +- 0.014 | 0.061 +- 0.002 | 0.676 +- 0.021 |
| LightGBM, Optuna-tuned | 0.906 +- 0.015 | 0.071 +- 0.002 | 0.663 +- 0.033 |

**Why Random Forest was kept.**
- Even in that earlier run, both boosted models trailed Random Forest on AUC, Brier and PR-AUC.
- The current tuned RF (0.934 AUC, 0.034 Brier) is better again on every metric.
- RF is fully supported by SHAP's exact `TreeExplainer`, which the app needs to pair every prediction
  with a feature-level explanation (notebook 04).
- With no measured benefit from boosting, the simpler, more stable ensemble is the more defensible choice.
"""))


# -- Section 5: Comparison --------------------------------------------------
cells.append(md("## 5 - Model Comparison (5-fold stratified CV, FCY <= 2014)"))

cells.append(code("""\
ms.print_comparison_table(results)
"""))

cells.append(code("""\
order = ["Constant baseline", "Logistic Regression", "Random Forest", "Random Forest (tuned)"]
comparison = pd.DataFrame([
    {"model": n,
     "auc_mean": results[n]["auc_mean"], "auc_std": results[n]["auc_std"],
     "brier_mean": results[n]["brier_mean"], "brier_std": results[n]["brier_std"],
     "pr_auc_mean": results[n]["pr_auc_mean"], "pr_auc_std": results[n]["pr_auc_std"]}
    for n in order
]).set_index("model")
comparison.round(4)
"""))

cells.append(code("""\
# Reproducibility check against reports/results/metrics.json (read-only)
with open(ROOT / "reports" / "results" / "metrics.json") as f:
    metrics_ref = json.load(f)

rows, all_match = [], True
for name in order:
    ref = metrics_ref["cv"][name]
    for k in ("auc_mean", "auc_std", "brier_mean", "brier_std", "pr_auc_mean", "pr_auc_std"):
        nb_val, ref_val = round(float(results[name][k]), 4), ref[k]
        ok = abs(nb_val - ref_val) < 1e-9
        all_match &= ok
        rows.append({"model": name, "metric": k, "notebook": nb_val,
                     "metrics.json": ref_val, "match": ok})
check = pd.DataFrame(rows)
print(f"All CV metrics match metrics.json to 4 dp: {all_match}")
check[~check["match"]] if not all_match else check.pivot(index="model", columns="metric", values="notebook")
"""))

cells.append(code("""\
fig, axes = plt.subplots(1, 3, figsize=(13, 4))
panels = [("auc_mean",    "auc_std",    "ROC-AUC (higher = better)"),
          ("brier_mean",  "brier_std",  "Brier score (lower = better)"),
          ("pr_auc_mean", "pr_auc_std", "PR-AUC (higher = better)")]
colors = ["#aaaaaa", "#f46d43", "#74add1", "#4575b4"]
short  = ["Constant", "LogReg", "RF baseline", "RF tuned\\n(deployed)"]

for ax, (mean_k, std_k, title) in zip(axes, panels):
    vals = [results[n][mean_k] for n in order]
    errs = [results[n][std_k]  for n in order]
    bars = ax.bar(short, vals, yerr=errs, capsize=4, color=colors, edgecolor="white")
    ax.set_title(title, fontsize=10)
    ax.tick_params(axis="x", labelsize=8)
    for bar, v, e in zip(bars, vals, errs):
        ax.text(bar.get_x() + bar.get_width()/2, v + e + max(vals)*0.02,
                f"{v:.3f}", ha="center", va="bottom", fontsize=8)
    ax.set_ylim(0, max(vals) * 1.15)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

plt.suptitle("5-fold stratified CV model comparison (train FCY <= 2014, n = 8,435)", fontsize=11, y=1.02)
plt.tight_layout()
plt.savefig(FIG_DIR / "03_model_comparison.png", dpi=150, bbox_inches="tight")
plt.show()
print("Saved: notebooks/figures/03_model_comparison.png")
"""))

cells.append(code("""\
best = results["Random Forest (tuned)"]
print("Headline lifts (tuned RF):")
print(f"  AUC lift vs random ranking:      {best['auc_mean'] - 0.5:+.4f}")
print(f"  AUC lift vs logistic regression: {best['auc_mean'] - results['Logistic Regression']['auc_mean']:+.4f}")
print(f"  AUC lift vs RF baseline:         {best['auc_mean'] - results['Random Forest']['auc_mean']:+.4f}")
print(f"  PR-AUC vs constant baseline:     {best['pr_auc_mean'] / results['Constant baseline']['pr_auc_mean']:.2f}x")
"""))

cells.append(md("""\
**Key observations:**
- The **tuned Random Forest** is best on all three metrics: AUC 0.934, Brier 0.034, PR-AUC 0.724.
- **AUC lift over random ranking: +0.434. AUC lift over logistic regression: +0.107.** The jump from
  linear to tree ensemble is where almost all the gain comes from; tuning adds +0.005 on top.
- PR-AUC is about 10x the constant baseline, which matters more than AUC for a 7% event rate: the
  model concentrates distressed projects at the top of the risk ranking.
- Tuned RF Brier (0.034) is about half the constant baseline (0.067), so its probabilities are
  informative, not just its ranking.
"""))


# -- Section 6: Fold stability ----------------------------------------------
cells.append(md("## 6 - Fold Stability: Per-Fold AUC"))

cells.append(code("""\
fold_tbl = pd.DataFrame({
    "LR AUC":          [a for _, a in results["Logistic Regression"]["fold_aucs"]],
    "RF baseline AUC": [a for _, a in results["Random Forest"]["fold_aucs"]],
    "Tuned RF AUC":    [a for _, a in results["Random Forest (tuned)"]["fold_aucs"]],
}, index=pd.Index(range(1, ms.CV_FOLDS + 1), name="Fold"))
fold_tbl.loc["Mean"] = fold_tbl.mean()
fold_tbl.loc["Std"]  = fold_tbl.iloc[:ms.CV_FOLDS].std(ddof=0)
print(fold_tbl.round(4).to_string())

tuned_folds = fold_tbl["Tuned RF AUC"].iloc[:ms.CV_FOLDS]
rf_folds    = fold_tbl["RF baseline AUC"].iloc[:ms.CV_FOLDS]
print(f"\\nTuned RF fold range: {tuned_folds.min():.4f} - {tuned_folds.max():.4f}")
print(f"Tuned RF beats RF baseline on AUC in {(tuned_folds > rf_folds).sum()} of {ms.CV_FOLDS} folds")
print(f"Weakest tuned-RF fold minus best LR fold: "
      f"{tuned_folds.min() - fold_tbl['LR AUC'].iloc[:ms.CV_FOLDS].max():+.4f}")
"""))

cells.append(code("""\
fig, ax = plt.subplots(figsize=(7.5, 4))
x = np.arange(1, ms.CV_FOLDS + 1)
w = 0.26
series = [("Logistic Regression", "LR", "#f46d43"),
          ("Random Forest", "RF baseline", "#74add1"),
          ("Random Forest (tuned)", "RF tuned (deployed)", "#4575b4")]
for i, (name, label, color) in enumerate(series):
    aucs = [a for _, a in results[name]["fold_aucs"]]
    ax.bar(x + (i - 1) * w, aucs, width=w, color=color, edgecolor="white",
           label=f"{label} (mean {results[name]['auc_mean']:.4f})")
ax.set_xticks(x)
ax.set_xlabel("Fold")
ax.set_ylabel("ROC-AUC")
ax.set_ylim(0.75, 0.97)
ax.set_title("Per-fold AUC, 5-fold stratified CV (train FCY <= 2014)", fontsize=10)
ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3, frameon=False)
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
plt.tight_layout()
plt.savefig(FIG_DIR / "03_fold_stability.png", dpi=150, bbox_inches="tight")
plt.show()
print("Saved: notebooks/figures/03_fold_stability.png")
"""))

cells.append(md("""\
**Fold stability.** Tuned RF AUC stays within a narrow band across folds, and its weakest fold is still
well above the best logistic regression fold. Tuning improves AUC in most but not all folds, which is
consistent with the gain being small relative to fold-to-fold noise. No single fold drives the result.
"""))


# -- Section 7: Calibration -------------------------------------------------
cells.append(md("""## 7 - Deployed Artifacts and Calibration

The app needs a trustworthy `P(distress)`, not just a rank score. The deployed pipeline is:

- `models/best_model_uncalibrated.pkl`: tuned RF fit on all 8,435 training projects (also used by SHAP)
- `models/calibration_params.json`: Platt scaler `P = sigmoid(coef * logit(p_raw) + intercept)`, fit on
  5-fold out-of-fold tuned-RF probabilities (`ms.calibrate_best_model`)
- `models/best_model_calibrated.pkl`: a lightweight wrapper holding the same calibration parameters

Platt scaling on OOF probabilities avoids serialising five duplicate forests (as
`CalibratedClassifierCV` would) while keeping calibrated app output. Below, the artifacts are
**loaded, not refit**: the notebook checks they are the tuned RF, recomputes OOF tuned-RF
probabilities with the same splitter, and applies the stored Platt parameters with `ms.apply_platt`.
"""))

cells.append(code("""\
deployed_rf = joblib.load(MODELS_DIR / "best_model_uncalibrated.pkl")
cal_wrapper = joblib.load(MODELS_DIR / "best_model_calibrated.pkl")
with open(MODELS_DIR / "calibration_params.json") as f:
    calib = json.load(f)
with open(MODELS_DIR / "best_params.json") as f:
    best_info = json.load(f)

print(f"Deployed model class: {type(deployed_rf).__name__}")
print(f"best_params.json model: {best_info['model']}")
assert isinstance(deployed_rf, RandomForestClassifier)
assert best_info["params"] == ms.RF_TUNED_PARAMS, "best_params.json differs from ms.RF_TUNED_PARAMS"
dep_params = deployed_rf.get_params()
for k, v in ms.RF_TUNED_PARAMS.items():
    assert dep_params[k] == v, f"Deployed RF param {k}={dep_params[k]} != {v}"
assert deployed_rf.n_features_in_ == len(feature_cols)
assert cal_wrapper["calibration_params"] == calib
print(f"Deployed RF matches ms.RF_TUNED_PARAMS; n_features_in_ = {deployed_rf.n_features_in_}")
print(f"\\nPlatt calibration: P = sigmoid({calib['coef']:.4f} * logit(p_raw) + ({calib['intercept']:.4f}))")
"""))

cells.append(code("""\
# Out-of-fold tuned-RF probabilities (same splitter and seed as ms.cv_metrics)
cv = StratifiedKFold(n_splits=ms.CV_FOLDS, shuffle=True, random_state=ms.RANDOM_STATE)
oof_raw = np.zeros(len(y_train), dtype=float)
t0 = time.time()
for tr_idx, va_idx in cv.split(X_train, y_train):
    m = RandomForestClassifier(**tuned_eval_params).fit(X_train[tr_idx], y_train[tr_idx])
    oof_raw[va_idx] = m.predict_proba(X_train[va_idx])[:, 1]
oof_cal = ms.apply_platt(oof_raw, calib)
print(f"OOF pass: {time.time()-t0:.0f}s")

# In-memory check only (nothing is saved): refitting Platt on these OOF scores
# should reproduce the stored parameters.
platt = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
platt.fit(ms._logit_prob(oof_raw).reshape(-1, 1), y_train)
print(f"Refit Platt (in memory): coef={platt.coef_[0,0]:.4f}  intercept={platt.intercept_[0]:.4f}  "
      f"| stored: coef={calib['coef']:.4f}  intercept={calib['intercept']:.4f}")

print(f"\\nPooled OOF AUC (tuned RF):       {roc_auc_score(y_train, oof_raw):.4f}")
print(f"Pooled OOF PR-AUC (tuned RF):    {average_precision_score(y_train, oof_raw):.4f}")
print(f"Brier OOF, uncalibrated:         {brier_score_loss(y_train, oof_raw):.4f}")
print(f"Brier OOF, Platt-calibrated:     {brier_score_loss(y_train, oof_cal):.4f}")
print(f"Mean calibrated OOF prediction:  {oof_cal.mean():.4f}  (base rate {y_train.mean():.4f})")

# Expected calibration error over 10 equal-count bins (as in src/models/evaluate.py)
bins = pd.qcut(pd.Series(oof_cal).rank(method="first"), 10, labels=False)
cal_tbl = (pd.DataFrame({"bin": bins.values + 1, "y": y_train, "p": oof_cal})
           .groupby("bin").agg(n=("y", "size"), mean_pred=("p", "mean"), observed=("y", "mean")))
ece = float((cal_tbl["n"] * (cal_tbl["mean_pred"] - cal_tbl["observed"]).abs()).sum() / cal_tbl["n"].sum())
print(f"ECE (10 equal-count bins):       {ece:.4f}")
"""))

cells.append(code("""\
frac_u, pred_u = calibration_curve(y_train, oof_raw, n_bins=10, strategy="quantile")
frac_c, pred_c = calibration_curve(y_train, oof_cal, n_bins=10, strategy="quantile")

fig, ax = plt.subplots(figsize=(6, 5))
ax.plot([0, 1], [0, 1], "k--", lw=1, label="Perfect calibration")
ax.plot(pred_u, frac_u, "o-", color="#d73027", label="Tuned RF, uncalibrated (OOF)")
ax.plot(pred_c, frac_c, "s-", color="#4575b4", label="Tuned RF, Platt-scaled (OOF)")
ax.set_xlabel("Mean predicted probability")
ax.set_ylabel("Observed distress rate")
ax.set_title("Calibration, tuned RF out-of-fold (10 equal-count bins)", fontsize=10)
ax.set_xlim(0, 1); ax.set_ylim(0, 1)
ax.legend(fontsize=8, loc="upper left")
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
plt.tight_layout()
plt.savefig(FIG_DIR / "03_calibration_curve.png", dpi=150, bbox_inches="tight")
plt.show()
print("Saved: notebooks/figures/03_calibration_curve.png")
"""))

cells.append(md("""\
**Calibration interpretation.** The tuned RF's out-of-fold probabilities are already close to the
diagonal (OOF Brier 0.0342 before and after scaling; ECE about 0.005), so Platt scaling applies a
small monotone correction and recentres the mean prediction on the 7.2% base rate.
Because the two Platt parameters were fit on these same OOF probabilities, the calibrated OOF metrics
are in-sample for the calibrator; with only two parameters this optimism is small.

*Interview framing: "A calibrated P(distress) of 15% means roughly 15% of historically similar
projects became distressed. It reads like a PD estimate in credit underwriting."*
"""))


# -- Section 8: Temporal holdout --------------------------------------------
cells.append(md("""## 8 - Temporal Holdout (FCY 2015-2017): Sanity Check Only

The deployed model (`best_model_uncalibrated.pkl` + stored Platt parameters) scores the 1,048 holdout
projects. With **one** recorded distress event, any AUC is not statistically meaningful; it is shown
only for completeness. The useful check is the score distribution across the app's risk buckets
(Low < 5%, Moderate 5-15%, Elevated 15-30%, High >= 30%, as in `src/app/predictor.py`).
"""))

cells.append(code("""\
te_raw = deployed_rf.predict_proba(X_test)[:, 1]
te_cal = ms.apply_platt(te_raw, calib)

print("Temporal holdout (FCY 2015-2017), deployed tuned RF:")
print(f"  n = {len(y_test):,}, distressed = {y_test.sum()} ({y_test.mean()*100:.1f}%)")
print(f"  Mean P(distress), uncalibrated: {te_raw.mean():.4f}")
print(f"  Mean P(distress), calibrated:   {te_cal.mean():.4f}  (median {np.median(te_cal):.4f})")
print(f"  Brier, calibrated:              {brier_score_loss(y_test, te_cal):.4f}")
if 0 < y_test.sum() < len(y_test):
    print(f"  AUC, uncalibrated:              {roc_auc_score(y_test, te_raw):.4f}  "
          f"[{y_test.sum()} positive: NOT statistically meaningful]")
for i in np.where(y_test == 1)[0]:
    print(f"  Distressed project: calibrated P = {te_cal[i]:.4f}, "
          f"top {(te_raw > te_raw[i]).mean()*100:.1f}% of holdout scores")

edges  = [0.0, 0.05, 0.15, 0.30, 1.0 + 1e-9]
labels = ["Low", "Moderate", "Elevated", "High"]
bucket = pd.cut(te_cal, bins=edges, labels=labels, right=False)
bucket_tbl = (pd.DataFrame({"bucket": bucket, "y": y_test, "p": te_cal})
              .groupby("bucket", observed=False)
              .agg(projects=("y", "size"), distressed=("y", "sum"), mean_pred=("p", "mean")))
bucket_tbl["pct_of_holdout"] = bucket_tbl["projects"] / len(y_test) * 100
print()
print(bucket_tbl.round(4).to_string())
"""))

cells.append(md("""\
**Reading the holdout.** The single distressed project lands in the Moderate bucket and in the top
decile of holdout scores, which is directionally reassuring but proves nothing on its own. No holdout
deal reaches the High bucket. Real out-of-time validation has to wait until PPI records outcomes for
the 2015+ cohorts.

*Interview framing: "True out-of-time evaluation was limited by reporting lag on recent cohorts.
Primary results are from 5-fold CV on the 8,435-project training set."*
"""))


# -- Summary ----------------------------------------------------------------
cells.append(md("""---
## Summary

5-fold stratified CV on FCY <= 2014 (n = 8,435, 608 positives, 7.2%). Values match
`reports/results/metrics.json` (checked in Section 5).

| Model | AUC (CV) | Brier (CV) | PR-AUC (CV) |
|---|---|---|---|
| Constant baseline | 0.5000 | 0.0669 | 0.0721 |
| Logistic Regression | 0.8272 +- 0.0111 | 0.1598 +- 0.0039 | 0.3354 +- 0.0123 |
| Random Forest baseline (300 trees) | 0.9296 +- 0.0087 | 0.0344 +- 0.0023 | 0.7182 +- 0.0303 |
| **Random Forest tuned (deployed)** | **0.9342 +- 0.0091** | **0.0342 +- 0.0023** | **0.7236 +- 0.0294** |

Headline lifts for the tuned RF: **+0.434 AUC over random ranking, +0.107 over logistic regression**,
+0.005 over the RF baseline (within one fold std), and PR-AUC about 10x the constant baseline.

Earlier robustness check (Day 3 pipeline, before feature corrections and RF tuning; not re-run here):
XGBoost 0.915 AUC and LightGBM 0.906 AUC, both behind Random Forest.

## Deployed artifacts (read by this notebook, not written)
- `models/best_model_uncalibrated.pkl`: tuned Random Forest (900 trees, `max_features="sqrt"`, entropy,
  `class_weight="balanced_subsample"`, `min_impurity_decrease=3e-6`), fit on all FCY <= 2014 projects;
  used directly by SHAP `TreeExplainer`
- `models/calibration_params.json`: Platt parameters (coef 0.8503, intercept -0.2495) fit on 5-fold OOF
  tuned-RF probabilities
- `models/best_model_calibrated.pkl`: wrapper holding the same calibration parameters
- `models/best_params.json`: `{"model": "Random Forest (tuned)", "params": RF_TUNED_PARAMS}`
- `models/feature_cols.json`: 88-feature column order for inference

The deployed artifacts were written by `notebooks/modeling_script.py`, which pins the tuned Random Forest
as the deployed model. Running its `__main__` overwrites `models/` (and, with `RUN_BOOSTING_CHECKS=1`, also
reruns the 100-trial XGBoost/LightGBM Optuna search as a robustness check only), so do not run it casually.
To reproduce the headline results read-only from the saved artifacts, run `python -m src.models.evaluate`.

**Next:** `04_shap.ipynb`: global feature importance, per-project waterfall charts and dependence plots
for the tuned RF.
"""))


# -- Write notebook ---------------------------------------------------------
nb.cells = cells

with open(NB_PATH, "w") as f:
    nbf.write(nb, f)

print(f"Wrote {NB_PATH}")
