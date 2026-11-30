"""
Reproducible results script for the PPI distress classifier.

Regenerates the project's headline results from the saved artifacts and the
processed feature tables, and writes them to reports/results/ (JSON + CSVs)
and reports/figures/ (PNG).

Run from the project root:
    python -m src.models.evaluate

Sections
  1. 5-fold stratified CV on the FCY <= 2014 train set, replicating
     notebooks/modeling_script.py (same splitter, seed, model params):
     constant baseline, logistic regression, RF baseline, tuned RF.
  2. Underwriter tables from tuned-RF out-of-fold (OOF) probabilities:
     decile lift, top-k capture, threshold precision/recall/F1 (using the
     Streamlit app's risk-bucket cut-offs on calibrated probability),
     calibration table, AUC by sector and by region.
  3. Temporal holdout (FCY 2015-2017) scored with the deployed model.
  4. SHAP category shares and top-10 features from the cached SHAP values.

Nothing in models/ or data/ is modified.
"""

from __future__ import annotations

import json
import platform
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

warnings.filterwarnings("ignore")

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
NB_DIR = ROOT / "notebooks"
if str(NB_DIR) not in sys.path:
    sys.path.insert(0, str(NB_DIR))

# Reuse constants and helpers from the training / SHAP pipelines so the
# evaluation cannot drift from how the deployed model was built.
import modeling_script as ms  # noqa: E402
import shap_script as ss  # noqa: E402
from src.app.predictor import risk_bucket  # noqa: E402

PROC_DIR = ROOT / "data" / "processed"
MDL_DIR = ROOT / "models"
RES_DIR = ROOT / "reports" / "results"
FIG_DIR = ROOT / "reports" / "figures"

# Thresholds used by src/app/predictor.py::risk_bucket on calibrated P(distress)
APP_BUCKET_THRESHOLDS = {"Low": (0.0, 0.05), "Moderate": (0.05, 0.15),
                         "Elevated": (0.15, 0.30), "High": (0.30, 1.0)}
EVAL_THRESHOLDS = [0.05, 0.10, 0.15, 0.20, 0.30, 0.50]
TOP_K_PCTS = [5, 10, 20]
N_DECILES = 10
N_CAL_BINS = 10
MIN_POS_SUBGROUP = 10

BUCKET_ORDER = ["Low", "Moderate", "Elevated", "High"]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def r4(x):
    """Round floats to 4 dp for JSON output; pass other types through."""
    if isinstance(x, (float, np.floating)):
        return None if np.isnan(x) else round(float(x), 4)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, dict):
        return {k: r4(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [r4(v) for v in x]
    return x


def df_records(df: pd.DataFrame) -> list[dict]:
    return r4(df.to_dict(orient="records"))


def load_data():
    with open(MDL_DIR / "feature_cols.json") as f:
        feature_cols = json.load(f)
    train = pd.read_parquet(PROC_DIR / "features_train.parquet")
    test = pd.read_parquet(PROC_DIR / "features_test.parquet")
    # Same derivation as modeling_script.load_features; assert it matches
    # the deployed feature order.
    derived = [c for c in train.columns if c not in ("FCY", "target")]
    assert derived == feature_cols, "Train columns differ from models/feature_cols.json"
    return train, test, feature_cols


def cv_with_oof(model, X, y) -> dict:
    """
    Same splitter, seed and per-fold metrics as modeling_script.cv_metrics,
    but also returns per-fold metric lists and out-of-fold probabilities.
    """
    cv = StratifiedKFold(n_splits=ms.CV_FOLDS, shuffle=True,
                         random_state=ms.RANDOM_STATE)
    oof = np.zeros(len(y), dtype=float)
    aucs, briers, prs = [], [], []
    for tr_idx, va_idx in cv.split(X, y):
        m = clone(model)
        m.fit(X[tr_idx], y[tr_idx])
        p = m.predict_proba(X[va_idx])[:, 1]
        oof[va_idx] = p
        aucs.append(roc_auc_score(y[va_idx], p))
        briers.append(brier_score_loss(y[va_idx], p))
        prs.append(average_precision_score(y[va_idx], p))
    return {
        "auc_mean": np.mean(aucs), "auc_std": np.std(aucs),
        "brier_mean": np.mean(briers), "brier_std": np.std(briers),
        "pr_auc_mean": np.mean(prs), "pr_auc_std": np.std(prs),
        "fold_auc": aucs, "fold_brier": briers, "fold_pr_auc": prs,
        "pooled_oof_auc": roc_auc_score(y, oof),
        "pooled_oof_brier": brier_score_loss(y, oof),
        "pooled_oof_pr_auc": average_precision_score(y, oof),
        "_oof": oof,
    }


def constant_baseline(y) -> dict:
    """
    Headline values replicate modeling_script.run_baselines (full-train base
    rate, AUC 0.5, PR-AUC = base rate). Per-fold values use the training-fold
    base rate scored on each validation fold, as a CV-consistent check.
    """
    base_rate = y.mean()
    headline_brier = brier_score_loss(y, np.full(len(y), base_rate))
    cv = StratifiedKFold(n_splits=ms.CV_FOLDS, shuffle=True,
                         random_state=ms.RANDOM_STATE)
    fb, fp = [], []
    for tr_idx, va_idx in cv.split(np.zeros(len(y)), y):
        rate = y[tr_idx].mean()
        fb.append(brier_score_loss(y[va_idx], np.full(len(va_idx), rate)))
        fp.append(y[va_idx].mean())
    return {
        "auc_mean": 0.5, "auc_std": 0.0,
        "brier_mean": headline_brier, "brier_std": 0.0,
        "pr_auc_mean": base_rate, "pr_auc_std": 0.0,
        "fold_auc": [0.5] * ms.CV_FOLDS, "fold_brier": fb, "fold_pr_auc": fp,
        "note": "Headline values computed as in modeling_script.run_baselines; "
                "per-fold Brier uses the training-fold base rate.",
    }


def lr_pipeline() -> Pipeline:
    # Identical to modeling_script.run_baselines
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(C=1.0, max_iter=1000,
                                   random_state=ms.RANDOM_STATE,
                                   class_weight="balanced")),
    ])


def eval_params(params: dict) -> dict:
    """RF output is independent of n_jobs given random_state; parallelise."""
    p = dict(params)
    p["n_jobs"] = -1
    return p


# ---------------------------------------------------------------------------
# Underwriter tables
# ---------------------------------------------------------------------------

def decile_table(y, p_raw, p_cal) -> pd.DataFrame:
    base = y.mean()
    order = np.argsort(-p_raw, kind="mergesort")
    n = len(y)
    decile = np.empty(n, dtype=int)
    decile[order] = np.arange(n) * N_DECILES // n + 1  # 1 = riskiest
    df = pd.DataFrame({"decile": decile, "y": y, "p_cal": p_cal, "p_raw": p_raw})
    g = df.groupby("decile").agg(
        n=("y", "size"), distress_count=("y", "sum"),
        mean_pred_calibrated=("p_cal", "mean"),
        min_pred_calibrated=("p_cal", "min"),
        max_pred_calibrated=("p_cal", "max"),
    ).reset_index()
    g["distress_rate"] = g["distress_count"] / g["n"]
    g["lift_vs_base_rate"] = g["distress_rate"] / base
    g["cum_distress_captured_pct"] = g["distress_count"].cumsum() / y.sum() * 100
    g["cum_projects_pct"] = g["n"].cumsum() / n * 100
    return g[["decile", "n", "distress_count", "distress_rate", "lift_vs_base_rate",
              "cum_distress_captured_pct", "cum_projects_pct",
              "mean_pred_calibrated", "min_pred_calibrated", "max_pred_calibrated"]]


def topk_table(y, p) -> pd.DataFrame:
    order = np.argsort(-p, kind="mergesort")
    rows = []
    for k in TOP_K_PCTS:
        m = int(round(len(y) * k / 100))
        caught = int(y[order[:m]].sum())
        rows.append({
            "top_pct": k, "n_flagged": m, "distress_caught": caught,
            "total_distress": int(y.sum()),
            "share_of_distress_caught_pct": caught / y.sum() * 100,
            "precision_in_top": caught / m,
            "lift_vs_base_rate": (caught / m) / y.mean(),
        })
    return pd.DataFrame(rows)


def threshold_table(y, p_cal) -> pd.DataFrame:
    rows = []
    thresholds = sorted(set(EVAL_THRESHOLDS + [round(float(y.mean()), 4)]))
    for t in thresholds:
        pred = p_cal >= t
        tp = int((pred & (y == 1)).sum())
        fp = int((pred & (y == 0)).sum())
        fn = int((~pred & (y == 1)).sum())
        prec = tp / (tp + fp) if (tp + fp) else np.nan
        rec = tp / (tp + fn) if (tp + fn) else np.nan
        f1 = 2 * prec * rec / (prec + rec) if (tp and prec + rec) else 0.0
        label = []
        if t == 0.05: label.append("app Moderate cut-off")
        if t == 0.15: label.append("app Elevated cut-off")
        if t == 0.30: label.append("app High cut-off")
        if abs(t - y.mean()) < 1e-3: label.append("train base rate")
        rows.append({
            "threshold_calibrated": t, "note": "; ".join(label),
            "n_flagged": int(pred.sum()), "flagged_pct": pred.mean() * 100,
            "tp": tp, "fp": fp, "fn": fn,
            "precision": prec, "recall": rec, "f1": f1,
        })
    return pd.DataFrame(rows)


def bucket_table(y, p_cal) -> pd.DataFrame:
    labels = np.array([risk_bucket(float(v))[0] for v in p_cal])
    rows = []
    for b in BUCKET_ORDER:
        m = labels == b
        lo, hi = APP_BUCKET_THRESHOLDS[b]
        rows.append({
            "bucket": b, "calibrated_range": f"[{lo:.2f}, {hi:.2f})",
            "n": int(m.sum()), "pct_of_projects": m.mean() * 100,
            "distress_count": int(y[m].sum()) if y is not None else None,
            "distress_rate": (y[m].mean() if m.any() else np.nan) if y is not None else None,
            "share_of_all_distress_pct": (y[m].sum() / y.sum() * 100
                                          if y is not None and y.sum() else np.nan),
            "mean_pred_calibrated": p_cal[m].mean() if m.any() else np.nan,
        })
    return pd.DataFrame(rows)


def calibration_table(y, p_cal) -> pd.DataFrame:
    bins = pd.qcut(pd.Series(p_cal).rank(method="first"), N_CAL_BINS,
                   labels=False) + 1
    df = pd.DataFrame({"bin": bins.values, "y": y, "p": p_cal})
    g = df.groupby("bin").agg(n=("y", "size"), mean_pred_calibrated=("p", "mean"),
                              observed_rate=("y", "mean"),
                              distress_count=("y", "sum"),
                              min_pred=("p", "min"), max_pred=("p", "max")).reset_index()
    g["abs_gap"] = (g["mean_pred_calibrated"] - g["observed_rate"]).abs()
    return g


def subgroup_auc(df: pd.DataFrame, y, p, prefix: str, label: str) -> pd.DataFrame:
    cols = [c for c in df.columns if c.startswith(prefix)]
    rows = []
    for c in cols:
        m = df[c].values == 1
        n_pos = int(y[m].sum())
        n_neg = int(m.sum() - n_pos)
        reportable = n_pos >= MIN_POS_SUBGROUP and n_neg > 0
        rows.append({
            label: c[len(prefix):], "n": int(m.sum()), "n_pos": n_pos,
            "distress_rate": y[m].mean() if m.any() else np.nan,
            "auc": roc_auc_score(y[m], p[m]) if reportable else np.nan,
            "reported": reportable,
        })
    return pd.DataFrame(rows).sort_values("n", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def fig_decile(dec: pd.DataFrame, base_rate: float, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.6))
    bars = ax.bar(dec["decile"], dec["distress_rate"] * 100, color="#4575b4",
                  width=0.7, label="Distress rate in decile")
    ax.axhline(base_rate * 100, color="#777777", ls="--", lw=1,
               label=f"Base rate ({base_rate*100:.1f}%)")
    for b, lift in zip(bars, dec["lift_vs_base_rate"]):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.6,
                f"{lift:.1f}x", ha="center", va="bottom", fontsize=8)
    ax.set_xlabel("Risk decile (1 = highest predicted risk)")
    ax.set_ylabel("Observed distress rate (%)")
    ax.set_xticks(dec["decile"])
    ax2 = ax.twinx()
    ax2.plot(dec["decile"], dec["cum_distress_captured_pct"], "o-",
             color="#d73027", lw=1.8, ms=4, label="Cumulative % of distress captured")
    ax2.set_ylabel("Cumulative % of distressed projects captured")
    ax2.set_ylim(0, 105)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="center right", fontsize=8, frameon=False)
    ax.set_title("Tuned RF out-of-fold lift by risk decile (train FCY <= 2014, 5-fold CV)",
                 fontsize=10)
    for a in (ax, ax2):
        a.spines["top"].set_visible(False)
    plt.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_pr(y, curves: dict, path: Path) -> None:
    colors = {"Random Forest (tuned)": "#4575b4", "Random Forest": "#74add1",
              "Logistic Regression": "#f46d43"}
    fig, ax = plt.subplots(figsize=(6.4, 5))
    for name, p in curves.items():
        prec, rec, _ = precision_recall_curve(y, p)
        ap = average_precision_score(y, p)
        ax.plot(rec, prec, color=colors.get(name, "#333333"), lw=1.8,
                label=f"{name} (pooled OOF AP = {ap:.3f})")
    ax.axhline(y.mean(), color="#777777", ls="--", lw=1,
               label=f"Constant baseline (AP = {y.mean():.3f})")
    ax.set_xlabel("Recall (share of distressed projects flagged)")
    ax.set_ylabel("Precision")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.legend(fontsize=8, frameon=True, framealpha=0.9, edgecolor="none",
              loc="lower left", bbox_to_anchor=(0.0, 0.12))
    ax.set_title("Precision-recall, 5-fold out-of-fold (train FCY <= 2014)", fontsize=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> dict:
    t0 = time.time()
    RES_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    written: list[str] = []

    train, test, feature_cols = load_data()
    X = train[feature_cols].values.astype(np.float32)
    y = train["target"].values.astype(np.int32)
    X_te = test[feature_cols].values.astype(np.float32)
    y_te = test["target"].values.astype(np.int32)
    base_rate = float(y.mean())
    print(f"Train {X.shape} positives={y.sum()} ({base_rate*100:.2f}%)")
    print(f"Test  {X_te.shape} positives={y_te.sum()}")

    with open(MDL_DIR / "best_params.json") as f:
        best = json.load(f)
    with open(MDL_DIR / "calibration_params.json") as f:
        calib = json.load(f)
    assert best["params"] == {k: v for k, v in ms.RF_TUNED_PARAMS.items()}, \
        "models/best_params.json differs from modeling_script.RF_TUNED_PARAMS"

    # 1. Cross-validation -----------------------------------------------------
    cv_res = {"Constant baseline": constant_baseline(y)}
    specs = {
        "Logistic Regression": lr_pipeline(),
        "Random Forest": RandomForestClassifier(**eval_params(ms.RF_BASELINE_PARAMS)),
        "Random Forest (tuned)": RandomForestClassifier(**eval_params(best["params"])),
    }
    for name, model in specs.items():
        ts = time.time()
        cv_res[name] = cv_with_oof(model, X, y)
        r = cv_res[name]
        print(f"  {name:24s} AUC={r['auc_mean']:.4f}+-{r['auc_std']:.4f}  "
              f"Brier={r['brier_mean']:.4f}+-{r['brier_std']:.4f}  "
              f"PR-AUC={r['pr_auc_mean']:.4f}+-{r['pr_auc_std']:.4f}  "
              f"({time.time()-ts:.0f}s)")

    oof_raw = cv_res["Random Forest (tuned)"]["_oof"]
    oof_cal = ms.apply_platt(oof_raw, calib)

    cv_rows = []
    for name, r in cv_res.items():
        row = {"model": name}
        for k in ("auc", "brier", "pr_auc"):
            row[f"{k}_mean"] = r[f"{k}_mean"]
            row[f"{k}_std"] = r[f"{k}_std"]
        for i in range(ms.CV_FOLDS):
            row[f"fold{i+1}_auc"] = r["fold_auc"][i]
            row[f"fold{i+1}_brier"] = r["fold_brier"][i]
            row[f"fold{i+1}_pr_auc"] = r["fold_pr_auc"][i]
        cv_rows.append(row)
    cv_df = pd.DataFrame(cv_rows)

    # 2. Underwriter tables ---------------------------------------------------
    dec = decile_table(y, oof_raw, oof_cal)
    topk = topk_table(y, oof_raw)
    thr = threshold_table(y, oof_cal)
    buckets_oof = bucket_table(y, oof_cal)
    cal = calibration_table(y, oof_cal)
    sector_auc = subgroup_auc(train, y, oof_raw, "sector_", "sector")
    region_auc = subgroup_auc(train, y, oof_raw, "Region_", "region")
    ece = float((cal["n"] * cal["abs_gap"]).sum() / cal["n"].sum())

    # 3. Temporal holdout -----------------------------------------------------
    rf = joblib.load(MDL_DIR / "best_model_uncalibrated.pkl")
    te_raw = rf.predict_proba(X_te)[:, 1]
    te_cal = ms.apply_platt(te_raw, calib)
    n_pos_te = int(y_te.sum())
    holdout = {
        "fcy_range": [int(test["FCY"].min()), int(test["FCY"].max())],
        "n": int(len(y_te)), "n_pos": n_pos_te,
        "observed_rate": float(y_te.mean()),
        "mean_pred_uncalibrated": float(te_raw.mean()),
        "mean_pred_calibrated": float(te_cal.mean()),
        "median_pred_calibrated": float(np.median(te_cal)),
        "brier_calibrated": float(brier_score_loss(y_te, te_cal)),
        "auc_uncalibrated": None, "auc_note": None,
    }
    if n_pos_te >= 1 and n_pos_te < len(y_te):
        holdout["auc_uncalibrated"] = float(roc_auc_score(y_te, te_raw))
        holdout["auc_note"] = (
            f"Computed on only {n_pos_te} positive(s); NOT statistically "
            "meaningful. The 2015-2017 cohort shows ~0.1% distress because of "
            "PPI reporting lag (distress has not yet been observed/recorded), "
            "so this holdout is a sanity check on score distribution, not a "
            "performance estimate.")
    else:
        holdout["auc_note"] = "No positives (or no negatives) in holdout; AUC undefined."
    if n_pos_te >= 1:
        holdout["positive_cases"] = [
            {"FCY": int(test["FCY"].values[i]),
             "pred_calibrated": float(te_cal[i]),
             "risk_bucket": risk_bucket(float(te_cal[i]))[0],
             "rank_pct_from_top": float((te_raw > te_raw[i]).mean() * 100)}
            for i in np.where(y_te == 1)[0]]
    buckets_te = bucket_table(y_te, te_cal)

    # 4. SHAP -----------------------------------------------------------------
    shap_vals = np.load(MDL_DIR / "shap_values_train.npy")
    assert shap_vals.shape[1] == len(feature_cols)
    mean_abs = np.abs(shap_vals).mean(axis=0)
    shap_feat = (pd.DataFrame({"feature": feature_cols, "mean_abs_shap": mean_abs,
                               "category": [ss.assign_category(f) for f in feature_cols]})
                 .sort_values("mean_abs_shap", ascending=False).reset_index(drop=True))
    shap_feat["pct_of_total"] = shap_feat["mean_abs_shap"] / mean_abs.sum() * 100
    shap_feat.insert(0, "rank", np.arange(1, len(shap_feat) + 1))
    shap_cat = (shap_feat.groupby("category")["mean_abs_shap"].sum()
                .sort_values(ascending=False).reset_index())
    shap_cat["pct_of_total"] = shap_cat["mean_abs_shap"] / shap_cat["mean_abs_shap"].sum() * 100
    shap_cat["n_features"] = shap_cat["category"].map(shap_feat["category"].value_counts())
    top10 = shap_feat.head(10)

    # Figures -----------------------------------------------------------------
    p1 = FIG_DIR / "05_decile_lift.png"
    fig_decile(dec, base_rate, p1)
    p2 = FIG_DIR / "05_precision_recall.png"
    fig_pr(y, {"Random Forest (tuned)": oof_raw,
               "Random Forest": cv_res["Random Forest"]["_oof"],
               "Logistic Regression": cv_res["Logistic Regression"]["_oof"]}, p2)
    written += [str(p1.relative_to(ROOT)), str(p2.relative_to(ROOT))]

    # CSVs --------------------------------------------------------------------
    tables = {
        "cv_metrics.csv": cv_df, "decile_lift.csv": dec, "topk_capture.csv": topk,
        "threshold_metrics.csv": thr, "risk_buckets_oof.csv": buckets_oof,
        "calibration_table.csv": cal, "auc_by_sector.csv": sector_auc,
        "auc_by_region.csv": region_auc, "holdout_risk_buckets.csv": buckets_te,
        "shap_categories.csv": shap_cat, "shap_features.csv": shap_feat,
    }
    for fname, df in tables.items():
        df.round(6).to_csv(RES_DIR / fname, index=False)
        written.append(str((RES_DIR / fname).relative_to(ROOT)))

    # metrics.json ------------------------------------------------------------
    cv_json = {}
    for name, r in cv_res.items():
        cv_json[name] = {k: v for k, v in r.items() if not k.startswith("_")}
    tuned = cv_res["Random Forest (tuned)"]
    runtime = time.time() - t0
    metrics = {
        "metadata": {
            "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "python": platform.python_version(),
            "sklearn": sklearn.__version__, "numpy": np.__version__,
            "pandas": pd.__version__,
            "n_features": len(feature_cols),
            "n_train": int(len(y)), "n_train_pos": int(y.sum()),
            "train_base_rate": base_rate,
            "train_fcy_range": [int(train["FCY"].min()), int(train["FCY"].max())],
            "cv": f"StratifiedKFold(n_splits={ms.CV_FOLDS}, shuffle=True, "
                  f"random_state={ms.RANDOM_STATE})",
            "random_state": ms.RANDOM_STATE,
            "rf_baseline_params": ms.RF_BASELINE_PARAMS,
            "rf_tuned_params": best["params"],
            "n_jobs_note": "RF n_jobs overridden to -1 for evaluation; RF output "
                           "is determined by random_state, not n_jobs.",
            "calibration_params": calib,
            "deployed_model": "models/best_model_uncalibrated.pkl + "
                              "models/calibration_params.json",
            "runtime_seconds": runtime,
        },
        "cv": cv_json,
        "headline": {
            "tuned_rf_auc": tuned["auc_mean"],
            "auc_lift_vs_random": tuned["auc_mean"] - 0.5,
            "auc_lift_vs_logistic": tuned["auc_mean"] - cv_res["Logistic Regression"]["auc_mean"],
            "auc_lift_vs_rf_baseline": tuned["auc_mean"] - cv_res["Random Forest"]["auc_mean"],
            "pr_auc_lift_vs_constant": tuned["pr_auc_mean"] / base_rate,
        },
        "oof_tuned_rf": {
            "pooled_auc": tuned["pooled_oof_auc"],
            "brier_uncalibrated": brier_score_loss(y, oof_raw),
            "brier_calibrated": brier_score_loss(y, oof_cal),
            "mean_pred_calibrated": float(oof_cal.mean()),
            "ece_10_quantile_bins": ece,
            "calibration_note": "Platt parameters were fit on these same OOF "
                                "probabilities, so calibrated OOF metrics are "
                                "in-sample for the 2-parameter calibrator.",
            "decile_lift": df_records(dec),
            "topk_capture": df_records(topk),
            "thresholds": df_records(thr),
            "threshold_note": "Thresholds applied to calibrated P(distress). "
                              "App buckets (src/app/predictor.py::risk_bucket, "
                              "applied to calibrated_prob in streamlit_app.py): "
                              "Low <0.05, Moderate 0.05-0.15, Elevated 0.15-0.30, "
                              "High >=0.30.",
            "risk_buckets": df_records(buckets_oof),
            "calibration_table": df_records(cal),
            "auc_by_sector": df_records(sector_auc),
            "auc_by_region": df_records(region_auc),
            "subgroup_note": f"AUC reported only where n_pos >= {MIN_POS_SUBGROUP}.",
        },
        "holdout": {**holdout, "risk_buckets": df_records(buckets_te)},
        "shap": {
            "source": "models/shap_values_train.npy (stratified 600-row train "
                      "sample, TreeExplainer on deployed RF); categories from "
                      "notebooks/shap_script.assign_category",
            "n_rows": int(shap_vals.shape[0]),
            "category_shares": df_records(shap_cat),
            "top10_features": df_records(top10),
        },
        "files_written": written + ["reports/results/metrics.json"],
    }
    out = r4(metrics)
    # Keep model / calibration parameters at full precision (e.g. 3e-06).
    for k in ("rf_baseline_params", "rf_tuned_params", "calibration_params"):
        out["metadata"][k] = metrics["metadata"][k]
    with open(RES_DIR / "metrics.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"Wrote {len(written) + 1} files to reports/ in {runtime:.0f}s")
    return metrics


if __name__ == "__main__":
    main()
