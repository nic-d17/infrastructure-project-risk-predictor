"""Build notebooks/04_shap.ipynb."""
import nbformat as nbf
from pathlib import Path

NB_PATH = Path(__file__).parent / "04_shap.ipynb"
nb = nbf.v4.new_notebook()
nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}

cells = []
def md(t): return nbf.v4.new_markdown_cell(t)
def code(s): return nbf.v4.new_code_cell(s)

# ── Title ─────────────────────────────────────────────────────────────────
cells.append(md("""# 04 — SHAP Explainability: PPI Distress Classifier
**Infrastructure Project Risk Predictor — Random Forest**

This notebook produces all SHAP outputs for the deployed tuned Random Forest model
(900 trees, 88 features), using TreeExplainer on a stratified 600-row sample of the training set.

Figures quoted in the markdown match the deployed artifacts and `reports/results/metrics.json`
(produced by `src/models/evaluate.py`). This notebook only reads `models/`; it never rewrites
the deployed artifacts.

Sections:
- **A** — Leakage audit (hard gate: stops if any forbidden feature appears in top 20)
- **B** — Global importance: bar plot and beeswarm (top 20)
- **C** — Category-level signal: where does predictive power actually come from?
- **D** — Hypothesis validation (H1 sector, H2 CAM-complexity, H3 WGI governance)
- **E** — Three waterfall plots (high-risk / low-risk / boundary)
- **F** — Dependence plots for top 3 features

All figures saved to `notebooks/figures/04_*.png`.
SHAP values cached at `models/shap_values_train.npy`.
"""))

# ── Setup ──────────────────────────────────────────────────────────────────
cells.append(md("## Setup"))
cells.append(code("""\
import warnings; warnings.filterwarnings("ignore")
import sys, os, json, importlib.util
from pathlib import Path
from IPython.display import Image, display

ROOT = Path(os.getcwd())
if ROOT.name == "notebooks":
    ROOT = ROOT.parent
NOTEBOOKS_DIR = ROOT / "notebooks"
sys.path.insert(0, str(NOTEBOOKS_DIR))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
import joblib

spec = importlib.util.spec_from_file_location("shap_script", NOTEBOOKS_DIR / "shap_script.py")
ss = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ss)

# Load data + model
train = pd.read_parquet(ROOT / "data" / "processed" / "features_train.parquet")
with open(ROOT / "models" / "feature_cols.json") as f:
    feature_cols = json.load(f)
rf = joblib.load(ROOT / "models" / "best_model_uncalibrated.pkl")

X_train = train[feature_cols].values.astype("float32")
y_train = train["target"].values.astype("int32")
print(f"Train: {X_train.shape}, positives: {y_train.sum()} ({y_train.mean()*100:.1f}%)")

# Rebuild the same stratified 600-row sample used to compute the cached SHAP values
rng = np.random.default_rng(ss.RANDOM_STATE)
pos_idx = np.where(y_train == 1)[0]
neg_idx = np.where(y_train == 0)[0]
n_pos = min(len(pos_idx), ss.SHAP_SAMPLE_SIZE // 2)
n_neg = max(0, min(len(neg_idx), ss.SHAP_SAMPLE_SIZE - n_pos))
sampled_pos_idx = rng.choice(pos_idx, size=n_pos, replace=False)
sampled_neg_idx = rng.choice(neg_idx, size=n_neg, replace=False)
sample_idx = np.sort(np.concatenate([sampled_pos_idx, sampled_neg_idx]))
X_shap = X_train[sample_idx]
y_shap = y_train[sample_idx]
proba  = rf.predict_proba(X_shap)[:, 1]
print(f"SHAP sample: {X_shap.shape}, positives: {y_shap.sum()} (stratified)")
"""))

cells.append(code("""\
# Load cached SHAP values for the deployed tuned RF (read-only)
shap_cache = ROOT / "models" / "shap_values_train.npy"
explainer  = shap.TreeExplainer(rf)

if not shap_cache.exists():
    raise FileNotFoundError(
        "models/shap_values_train.npy is missing; run notebooks/shap_script.py to compute it.")
shap_vals = np.load(shap_cache)
assert shap_vals.shape == X_shap.shape, (shap_vals.shape, X_shap.shape)
print(f"Loaded cached SHAP values: {shap_vals.shape}")

base_val = ss._get_base_value(explainer)
print(f"SHAP base value (expected model output): {base_val:.4f}")
"""))

# ── Section A: Leakage audit ──────────────────────────────────────────────
cells.append(md("""## A — Leakage Audit

Every feature in the top 20 by mean |SHAP| is verified against the information-at-FCY audit
from notebook 02. The pipeline stops if any post-FCY outcome field appears.

Cohort dummies (`fcy_cohort_*`) carry a flag — they are legitimate FCY-observable features
but their signal partly reflects the PPI reporting lag. Documented but not excluded.
"""))

cells.append(code("""\
top20 = ss.leakage_audit(shap_vals, feature_cols)
top20[["feature", "mean_abs_shap", "category", "flag"]]
"""))

cells.append(md("""\
**Audit result:** PASSED — no forbidden features in top 20.

Key observations from the ranking:
1. **Macro environment (ranks 1, 3, 5)**: `treasury_10y` is the single strongest feature, with `energy_idx` and `metals_idx` close behind. The interest rate and commodity environment at financial close is highly predictive.
2. **WGI governance (ranks 2, 6, 8, 9, 10, 13)** — all six governance indicators sit in the top thirteen. Regulatory quality (rank 2) is the strongest governance signal.
3. **`log_investment` (rank 4)** — project size is the strongest non-macro, non-governance feature.
4. **`fcy_cohort_pre-2000` (rank 7)** — the pre-2000 cohort has 13.4% observed distress vs 0.1% for 2015–2017. This is a real signal (early PPI projects were riskier experiments) but it also partly encodes exposure time and the reporting-lag caveat.
5. **No sector dummy in top 20** — the highest raw sector dummy ranks 30th; the model captures sector risk through interactions (`int_sect_x_type`, rank 12; `int_cam_x_sector`, rank 15) rather than raw sector dummies.
"""))

# ── Section B: Global importance ──────────────────────────────────────────
cells.append(md("## B — Global Feature Importance"))

cells.append(code("""\
ss.global_importance_plots(explainer, shap_vals, X_shap, feature_cols)
print()
print("Bar plot (mean |SHAP|):")
display(Image(ROOT / "notebooks" / "figures" / "04_shap_bar.png"))
"""))

cells.append(code("""\
print("Beeswarm (value direction + distribution):")
display(Image(ROOT / "notebooks" / "figures" / "04_shap_beeswarm.png"))
"""))

cells.append(md("""\
**Beeswarm reading guide:**
- Each dot is one project. Horizontal position = SHAP value (left = reduces distress risk, right = increases it).
- Colour = feature value (blue = low, red = high).
- For `treasury_10y`: high values (high rates, red) push risk rightward — projects closed at high interest rates face greater debt burden.
- For `log_investment`: high values (large projects, red) push risk rightward — larger projects score as riskier.
- For `energy_idx` and `metals_idx`: high index values at close push risk leftward on this sample. Commodity levels move with closing-year cohorts, so read these alongside the cohort features rather than as a standalone causal effect.
- For WGI features: the direction is not a simple "better governance = lower risk" line on this sample (for `wgi_regulatory_quality`, higher scores lean toward higher SHAP values). The governance block matters most through its interactions with region, cohort and project structure; check the dependence plot before quoting a direction.
"""))

# ── Section C: Category buckets ───────────────────────────────────────────
cells.append(md("""## C — Category-Level Signal

The "interview money chart" — where does the model's predictive power actually come from?
"""))

cells.append(code("""\
bucket_df = ss.category_bucket_chart(shap_vals, feature_cols)
print()
display(Image(ROOT / "notebooks" / "figures" / "04_shap_categories.png"))
"""))

cells.append(md("""\
**Category breakdown (% of total mean |SHAP|):**

| Category | % |
|---|---|
| Governance (WGI) | 24.4% |
| Project Type / Structure | 17.9% |
| Macro (rates + commodities) | 15.8% |
| Contract / Procurement | 12.4% |
| Size / Investment | 8.2% |
| Sector | 7.6% |
| Cohort (temporal) | 7.0% |
| Geography | 6.8% |

**Interview talking point:** *"The model's strongest signal is governance risk — country-level WGI scores account for nearly a quarter of predictive power. This is directly aligned with how infra debt underwriters think: sovereign governance quality is the first filter on country risk. The second-largest bucket is project structure (greenfield vs brownfield, concession period), which captures construction-phase risk. Macro environment at financial close — interest rates and commodity prices — is the third bucket, relevant for debt-service capacity."*
"""))

# ── Section D: Hypothesis validation ─────────────────────────────────────
cells.append(md("## D — Hypothesis Validation"))

cells.append(code("""\
ss.hypothesis_validation(shap_vals, feature_cols, bucket_df)
"""))

cells.append(md("""\
**Summary:**

| Hypothesis | EDA Prediction | SHAP Verdict | Notes |
|---|---|---|---|
| H1: Sector dominance | ICT highest distress (9.9%) | **WEAK** | Sector bucket = 7.6%; sector dummies rank #30+. Sector risk is captured via interactions, not raw sector dummies. |
| H2: CAM = complexity proxy | Competitive bidding 7% vs 2.2% direct negotiation | **SUPPORTED** | `int_cam_x_sector` at rank 15; procurement bucket 12.4%. The EDA finding holds. |
| H3: WGI sharpens geography | Governance should outrank region dummies | **STRONGLY SUPPORTED** | WGI bucket = 24.4%, largest single category. `wgi_regulatory_quality` at rank 2. |

**H1 revision:** Sector does not dominate the model individually, but its signal is distributed across interaction terms (`int_sect_x_type` at rank 12, `int_cam_x_sector` at rank 15). The model has learned sector-conditional risk patterns rather than a simple sector hierarchy. ICT risk is real but expressed through its interactions with project type and procurement method, not a standalone sector dummy.

**H3 implication for Streamlit app:** The governance panel (WGI sliders) should be prominently featured in the interface — it's the most actionable and IC-defensible input.
"""))

# ── Section E: Waterfall plots ────────────────────────────────────────────
cells.append(md("""## E — Three Example Waterfall Plots

Waterfall plots for direct use in the Streamlit app and interview demonstrations.
Each shows which features pushed a specific project's risk above or below the base rate.
"""))

cells.append(code("""\
selected = ss.waterfall_plots(explainer, shap_vals, X_shap, y_shap,
                               feature_cols, proba)
"""))

cells.append(md("### E1 — High-Risk Project"))
cells.append(code("""\
display(Image(ROOT / "notebooks" / "figures" / "04_waterfall_high-risk.png"))
"""))
cells.append(md("""\
**Interpretation:** This project scored the highest P(distress) in the 600-row stratified SHAP sample.
The waterfall decomposes exactly which factors drove the IC-level red flag — this is the format an analyst would use to defend a "high risk" rating to an investment committee.
"""))

cells.append(md("### E2 — Low-Risk Project"))
cells.append(code("""\
display(Image(ROOT / "notebooks" / "figures" / "04_waterfall_low-risk.png"))
"""))
cells.append(md("""\
**Interpretation:** This project sits at near-zero distress probability.
The waterfall shows which features suppress its risk well below the 7.2% training base rate.
"""))

cells.append(md("### E3 — Decision Boundary Project"))
cells.append(code("""\
display(Image(ROOT / "notebooks" / "figures" / "04_waterfall_decision_boundary.png"))
"""))
cells.append(md("""\
**Interpretation:** This project sits near P(distress) = 0.5 — the model is genuinely uncertain.
Opposing signals (e.g. high-risk sector or unfavorable macro, offset by strong governance) cancel out.
In a real underwriting context, this is exactly the project that warrants deeper due diligence
rather than a binary pass/fail screen — the waterfall tells the analyst where to focus.
"""))

# ── Section F: Dependence plots ───────────────────────────────────────────
cells.append(md("""## F — Dependence Plots: Top 3 Features

Reveal nonlinearities and the most important interaction partner for each feature.
"""))

cells.append(code("""\
top3 = top20["feature"].head(3).tolist()
ss.dependence_plots(shap_vals, X_shap, feature_cols, top3)
"""))

cells.append(code("""\
for feat in top3:
    fname = f"04_dependence_{feat.replace('/', '_').replace(' ', '_')[:40]}.png"
    fpath = ROOT / "notebooks" / "figures" / fname
    if fpath.exists():
        print(f"--- {feat} ---")
        display(Image(fpath))
"""))

cells.append(md("""\
**Dependence plot observations:**

- **`treasury_10y`:** Positive slope — projects closed at high interest rates (early 1990s, ~8%) have much higher distress risk than those closed in the low-rate environment of 2010–2015. The macro timing of financial close is a genuine underwriting input.
- **`wgi_regulatory_quality`:** Higher scores lean toward higher SHAP values on this sample, the opposite of the naive governance story. Governance scores are correlated with closing-year cohort and region, so treat this as a conditional effect inside the ensemble, not evidence that better regulation causes distress.
- **`energy_idx`:** Higher index values at close lean toward lower SHAP values on this sample. Commodity levels track the closing-year cohort, so part of this effect is timing rather than a pure commodity-cost mechanism.
"""))

# ── Summary ────────────────────────────────────────────────────────────────
cells.append(md("""---
## Summary

**Leakage audit:** PASSED — all top-20 features are observable at financial close year.

**Top features by mean |SHAP|:**
1. `treasury_10y` (Macro) — interest rate environment at financial close
2. `wgi_regulatory_quality` (WGI) — strongest governance signal
3. `energy_idx` (Macro) — commodity price environment at close
4. `log_investment` (Size) — project scale
5. `metals_idx` (Macro) — construction cost environment

**Category signal:**
Governance (WGI) = 24.4% → Project Structure = 17.9% → Macro = 15.8% → Procurement = 12.4%

**Hypothesis outcomes:**
- H1 (Sector dominance): Weak — sector risk is distributed across interactions
- H2 (CAM as complexity proxy): Supported — procurement bucket = 12.4%
- H3 (WGI sharpens geography): Strongly supported — WGI = largest single category

**Artifacts:**
- `models/shap_values_train.npy` — SHAP values (600 × 88, stratified training sample)
- `notebooks/figures/04_shap_bar.png`, `04_shap_beeswarm.png`
- `notebooks/figures/04_shap_categories.png` — category bucket chart
- `notebooks/figures/04_waterfall_*.png` — three waterfall plots
- `notebooks/figures/04_dependence_*.png` — three dependence plots

**Next:** Day 4 — Streamlit app (`src/app/streamlit_app.py`) with the calibrated tuned RF + SHAP waterfall per input.
"""))

# ── Write ──────────────────────────────────────────────────────────────────
nb.cells = cells
with open(NB_PATH, "w") as f:
    nbf.write(nb, f)
print(f"Wrote {NB_PATH}")
