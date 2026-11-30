# Results: Infrastructure Project Distress Predictor

**The question:** what is the probability that a private infrastructure project enters financial distress or is cancelled after financial close? That is the question a credit committee is actually answering when it underwrites infrastructure debt.

All model-evaluation numbers below are produced by `src/models/evaluate.py` and stored in `reports/results/metrics.json` (with CSV copies of each table in `reports/results/`). The exceptions are the dataset description, the earlier boosting results and the EDA rates quoted in the hypothesis outcomes, which come from `docs/SESSION_LOG.md` and are marked as such.

---

## TL;DR

- **Ranking power.** The deployed tuned Random Forest reaches a **0.934 ROC-AUC** (0.9342 +- 0.0091, 5-fold stratified CV on 8,435 projects closed in 1990-2014). Folds mix vintages, so this is a within-period estimate. Out-of-time performance has not been measured yet because of PPI reporting lag (Section 9). That is +0.434 over random ranking and **+0.107 over a logistic regression baseline**.
- **Screening value.** Ranking deals by model score and reviewing the **riskiest 10% catches 71.2% of eventual distress**. Half of the projects in that top decile became distressed (51.3%), which is **7.1x the 7.2% base rate**. The riskiest 20% catches 86.2%.
- **Rare-event precision.** PR-AUC is 0.724, **10.0x the constant baseline** of 0.072. That matters more than AUC when only about 1 deal in 14 fails.
- **Calibrated and explainable.** After Platt scaling, predicted probabilities track observed distress rates (expected calibration error of 0.0048 across 10 quantile bins, measured in-sample for the two-parameter calibrator). Every app prediction comes with a SHAP explanation. Country governance (WGI) is the largest driver group at 24.4% of signal.

---

## 1. Evaluation design

| Item | Choice |
|---|---|
| Universe | World Bank PPI database: 11,640 private infrastructure projects in 133 low and middle-income countries, 1990-2024 (counts from `data/raw/ppi_2024_decoded.csv`) |
| Target | `target = 1` if `status_n` is Distressed or Cancelled in the 2024 PPI snapshot, otherwise 0 |
| Exposure window | Projects with financial close year (FCY) after 2017 are dropped before any split. Every remaining project therefore has at least 7 years of post-close exposure by the 2024 snapshot (`src/data/preprocess_ppi.py`). A project that closed in 2021 and is "Active" has had too little time to fail, so counting it as a negative would be misleading. |
| Training set | FCY <= 2014: 8,435 projects, 608 distressed or cancelled (7.2% base rate) |
| Temporal holdout | FCY 2015-2017: 1,048 projects, 1 distressed (0.1%) |
| Features | 88 features, all observable at financial close: deal structure, contract and procurement terms, sector, geography, WGI governance scores by country and FCY, and macro conditions at FCY (US 10Y Treasury, World Bank energy and metals indices) |
| Imputation | Train-only. All medians, regional means and label maps are computed on FCY <= 2014 and then applied to both splits, so nothing from the holdout leaks into training. |
| Primary metric | 5-fold stratified CV on the training set: `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` |
| Deployed model | Tuned Random Forest (900 trees, `max_features="sqrt"`, entropy criterion, `class_weight="balanced_subsample"`, `min_impurity_decrease=3e-6`) with Platt calibration (`sigmoid(0.8503 * logit(p) - 0.2495)`) |

**Why CV on the training set is the headline metric rather than the holdout.** The 2015-2017 cohort shows 0.1% distress, compared with 7.2% in the training years. This gap is a PPI reporting-lag artefact: distress and cancellation are recorded with a delay, so recent projects have not yet had their outcomes recorded. A holdout with one positive case cannot estimate discrimination. We therefore report 5-fold stratified CV on the fully observed 1990-2014 cohort as the primary performance estimate. The temporal holdout serves as a sanity check on how the model scores new deals (Section 7). The train/holdout boundary is still temporal, so all imputation statistics and encodings are fit only on pre-2015 data.

---

## 2. Model comparison (5-fold stratified CV, FCY <= 2014)

| Model | ROC-AUC | Brier | PR-AUC |
|---|---|---|---|
| Constant baseline (predict base rate) | 0.5000 | 0.0669 | 0.0721 |
| Logistic Regression | 0.8272 +- 0.0111 | 0.1598 +- 0.0039 | 0.3354 +- 0.0123 |
| Random Forest baseline (300 trees) | 0.9296 +- 0.0087 | 0.0344 +- 0.0023 | 0.7182 +- 0.0303 |
| **Random Forest tuned (deployed)** | **0.9342 +- 0.0091** | **0.0342 +- 0.0023** | **0.7236 +- 0.0294** |

Values are fold mean +- standard deviation. Brier scores use uncalibrated model probabilities.

**Lift over baseline (headline):**

| Comparison | AUC lift |
|---|---|
| Tuned RF vs random ranking | +0.4342 |
| Tuned RF vs logistic regression | +0.1071 |
| Tuned RF vs RF baseline | +0.0046 |
| PR-AUC, tuned RF vs constant | 10.04x |

Pooled out-of-fold scores, computed over all 8,435 predictions at once, agree with the fold means. The tuned RF scores AUC 0.9343, Brier 0.0342 and PR-AUC 0.7232. Logistic regression scores AUC 0.8275, Brier 0.1598 and PR-AUC 0.3302.

How to read this:
- **The jump from linear to tree-based models is the real result.** RF adds about 0.10 AUC and more than doubles PR-AUC (0.34 to 0.72). Distress risk is driven by interactions, for example the same sector carrying different risk in a weak governance regime, and a linear score cannot represent them.
- **Tuning is a marginal gain.** The +0.0046 AUC from tuning is smaller than one fold standard deviation (0.0091), so tuning should not be oversold. It was kept because it improves the fold-mean AUC, Brier and PR-AUC (Section 3). The tuned configuration was also selected on these same folds (see Limitations).
- **The logistic regression Brier of 0.1598 is worse than the constant baseline.** LR is trained with `class_weight="balanced"`, which inflates its raw probabilities. Its ranking (AUC) is meaningful, but its raw probabilities are not.
- **Boosted models (from `docs/SESSION_LOG.md`, not from `evaluate.py`).** An earlier pipeline run tested tuned XGBoost (0.915 +- 0.014 AUC) and LightGBM (0.906 +- 0.015 AUC), and both trailed RF. These runs come from the Day 3 feature pipeline, before the RF tuning pass (`docs/SESSION_LOG.md`), and have not been rerun against the current artifacts. Treat them as a robustness check, not as part of the current comparison.

![Model comparison](../notebooks/figures/03_model_comparison.png)

![Precision-recall, out-of-fold](../reports/figures/05_precision_recall.png)

---

## 3. Fold stability

| Fold | LR AUC | RF baseline AUC | Tuned RF AUC | Tuned RF Brier | Tuned RF PR-AUC |
|---|---|---|---|---|---|
| 1 | 0.8123 | 0.9225 | 0.9267 | 0.0369 | 0.6845 |
| 2 | 0.8367 | 0.9323 | 0.9402 | 0.0314 | 0.7564 |
| 3 | 0.8422 | 0.9453 | 0.9492 | 0.0315 | 0.7592 |
| 4 | 0.8184 | 0.9265 | 0.9258 | 0.0353 | 0.7126 |
| 5 | 0.8263 | 0.9215 | 0.9293 | 0.0360 | 0.7053 |

- Tuned RF AUC stays between 0.9258 and 0.9492 across folds. The weakest RF fold is still about 0.08 AUC above the best logistic regression fold (0.8422).
- Tuned RF beats the RF baseline on AUC in 4 of 5 folds (fold 4: 0.9258 vs 0.9265) and on PR-AUC in all 5. Its Brier score is lower in 4 of 5 folds; in fold 5 it is 0.00002 higher (0.036026 vs 0.036007).

![Fold stability](../notebooks/figures/03_fold_stability.png)

---

## 4. Underwriting usefulness

The tables below use the tuned RF's 5-fold **out-of-fold (OOF)** predictions. Each of the 8,435 training projects is scored by a model that never saw it. The 608 distressed or cancelled projects are the events we are trying to catch.

### 4a. Screening the riskiest deals first

| Screen | Deals flagged | Distressed caught | Share of all distress caught | Hit rate in flagged set | Lift vs base rate |
|---|---|---|---|---|---|
| Riskiest 5% | 422 | 328 | 53.9% | 77.7% | 10.8x |
| Riskiest 10% | 844 | 433 | 71.2% | 51.3% | 7.1x |
| Riskiest 20% | 1,687 | 524 | 86.2% | 31.1% | 4.3x |

In plain English:
- Reviewing **the riskiest 5% of deals catches more than half (53.9%) of eventual distress.** About 3 in 4 of those flagged deals (77.7%) did become distressed.
- Reviewing **the riskiest 10% catches 71.2%**, with a hit rate of 51.3% against a 7.2% base rate.
- Reviewing **the riskiest 20% catches 86.2%**.

### 4b. Decile lift

| Decile (1 = riskiest) | Projects | Distressed | Distress rate | Lift | Cumulative % of distress caught |
|---|---|---|---|---|---|
| 1 | 844 | 433 | 51.3% | 7.12x | 71.2% |
| 2 | 843 | 91 | 10.8% | 1.50x | 86.2% |
| 3 | 844 | 36 | 4.3% | 0.59x | 92.1% |
| 4 | 843 | 21 | 2.5% | 0.35x | 95.6% |
| 5 | 844 | 10 | 1.2% | 0.16x | 97.2% |
| 6 | 843 | 8 | 0.9% | 0.13x | 98.5% |
| 7 | 844 | 4 | 0.5% | 0.07x | 99.2% |
| 8 | 843 | 0 | 0.0% | 0.00x | 99.2% |
| 9 | 844 | 3 | 0.4% | 0.05x | 99.7% |
| 10 | 843 | 2 | 0.2% | 0.03x | 100.0% |

- **Risk is concentrated in the top deciles.** Only the top two deciles are above the base rate. The bottom half of the book (deciles 6-10, 4,217 projects) contains 17 of the 608 distress events (2.8%).
- **The model is useful on the downside as well as the upside.** It identifies a large population that can go through a lighter diligence track. This is as valuable to a lender as flagging the problem deals.
- Deciles 9 and 10 (and part of decile 8) all receive the model's floor score, which Platt scaling maps to about 0.000006. That understates risk: these deciles still show an observed distress rate of 0.2-0.4% (5 events). Low-end calibrated probabilities should be read as "well below 1%", not literally. Within that tied group the decile boundary is arbitrary.

![Decile lift](../reports/figures/05_decile_lift.png)

### 4c. Thresholds and the app's risk buckets

The Streamlit app maps calibrated P(distress) to four buckets: **Low** < 5%, **Moderate** 5-15%, **Elevated** 15-30%, **High** >= 30% (`src/app/predictor.py::risk_bucket`). Bucket and threshold results use calibrated probabilities, and the calibrator was fit on these same OOF scores. Ranking results in 4a and 4b are unaffected.

| Bucket | Projects | % of book | Distressed | Observed distress rate | Share of all distress | Mean predicted |
|---|---|---|---|---|---|---|
| Low | 6,198 | 73.5% | 57 | 0.9% | 9.4% | 0.9% |
| Moderate | 1,286 | 15.2% | 96 | 7.5% | 15.8% | 8.7% |
| Elevated | 456 | 5.4% | 104 | 22.8% | 17.1% | 20.6% |
| High | 495 | 5.9% | 351 | 70.9% | 57.7% | 69.5% |

- **High bucket.** 5.9% of deals land in High, and 70.9% of them became distressed. That bucket alone holds 57.7% of all distress.
- **Low bucket.** Nearly three quarters of deals (73.5%) land in Low, where the observed distress rate is 0.9%, about one eighth of the base rate.
- **Bucket labels mean what they say.** In every bucket, observed and mean predicted distress rates are within 2.3 percentage points (in-sample for the two-parameter Platt calibrator, which was fit on these same OOF scores; see Section 5).

Operating points on calibrated probability:

| Flag if P(distress) >= | % of deals flagged | Distressed caught (recall) | Precision | F1 | Missed (FN) | False alarms (FP) |
|---|---|---|---|---|---|---|
| 0.05 (Moderate cut-off) | 26.5% | 90.6% | 24.6% | 0.387 | 57 | 1,686 |
| 0.0721 (base rate) | 20.5% | 86.3% | 30.3% | 0.449 | 83 | 1,208 |
| 0.10 | 16.1% | 82.1% | 36.9% | 0.509 | 109 | 855 |
| 0.15 (Elevated cut-off) | 11.3% | 74.8% | 47.8% | 0.584 | 153 | 496 |
| 0.20 | 8.3% | 67.1% | 58.0% | 0.622 | 200 | 295 |
| 0.30 (High cut-off) | 5.9% | 57.7% | 70.9% | 0.636 | 257 | 144 |
| 0.50 | 4.0% | 48.4% | 87.2% | 0.622 | 314 | 43 |

**Choosing a cut-off is a business decision, not a modelling one.** A lender who wants to miss as little as possible would escalate anything at or above 5%. That reviews about a quarter of deals and catches 90.6% of distress. A fund that only wants a short list of red flags would use the 30% High cut-off, which reviews 5.9% of deals with a 70.9% hit rate.

---

## 5. Calibration

The RF's raw probabilities are passed through a two-parameter Platt calibrator, fit on the 5-fold OOF probabilities, so that the app's "P(distress)" can be read literally.

| Metric | Value |
|---|---|
| Brier, uncalibrated OOF | 0.0342 |
| Brier, calibrated OOF | 0.0342 |
| Mean calibrated prediction vs base rate | 0.0721 vs 0.0721 |
| Expected calibration error (10 quantile bins) | 0.0048 |

| Bin (quantile of calibrated P) | Projects | Mean predicted | Observed rate | Distressed |
|---|---|---|---|---|
| 1 | 844 | 0.0000 | 0.0000 | 0 |
| 2 | 843 | 0.0000 | 0.0047 | 4 |
| 3 | 844 | 0.0004 | 0.0012 | 1 |
| 4 | 843 | 0.0030 | 0.0047 | 4 |
| 5 | 844 | 0.0068 | 0.0095 | 8 |
| 6 | 843 | 0.0145 | 0.0119 | 10 |
| 7 | 843 | 0.0289 | 0.0249 | 21 |
| 8 | 844 | 0.0553 | 0.0427 | 36 |
| 9 | 843 | 0.1127 | 0.1079 | 91 |
| 10 | 844 | 0.4987 | 0.5130 | 433 |

No bin's gap between predicted and observed rate exceeds 1.5 percentage points (the largest is 0.0144, in the top bin).

**Caveat.** The Platt parameters were fit on these same OOF probabilities, so these calibration metrics are in-sample for the two-parameter calibrator. With only two parameters, little overfitting is possible, but this is not an independent calibration test.

![Calibration curve](../notebooks/figures/03_calibration_curve.png)

---

## 6. Segment performance (OOF, tuned RF)

AUC is reported only for segments with at least 10 distress events.

**By sector**

| Sector | Projects | Distressed | Distress rate | AUC |
|---|---|---|---|---|
| Energy | 4,883 | 345 | 7.1% | 0.962 |
| Water and sewerage | 974 | 79 | 8.1% | 0.895 |
| Transport | 1,950 | 132 | 6.8% | 0.877 |
| ICT | 508 | 52 | 10.2% | 0.814 |
| Municipal Solid Waste | 120 | 0 | 0.0% | not reported |

**By region**

| Region | Projects | Distressed | Distress rate | AUC |
|---|---|---|---|---|
| Latin America and Caribbean (LAC) | 3,338 | 366 | 11.0% | 0.963 |
| Europe and Central Asia (ECA) | 1,061 | 39 | 3.7% | 0.918 |
| East Asia and Pacific (EAP) | 2,138 | 101 | 4.7% | 0.917 |
| Sub-Saharan Africa (AFR) | 482 | 54 | 11.2% | 0.825 |
| South Asia (SAR) | 1,265 | 41 | 3.2% | 0.807 |
| Middle East and North Africa (MENA) | 151 | 7 | 4.6% | not reported |

What this shows:
- **Energy and LAC are the strongest segments**, each with AUC above 0.96. Together they account for the bulk of training events (345 and 366 of 608).
- **ICT, AFR and SAR are the weakest segments**, with AUCs between 0.81 and 0.83. They also have few training events (52, 54 and 41). Scores in these segments should carry more diligence weight.
- **No segment falls to a near-random AUC**, but the performance range (0.81-0.96) is wide enough that the model should not be treated as equally reliable everywhere.

---

## 7. Temporal holdout sanity check (FCY 2015-2017)

| Metric | Value |
|---|---|
| Projects | 1,048 |
| Observed distressed or cancelled | 1 (0.1%) |
| Mean predicted P(distress), calibrated | 4.65% (median 4.14%) |
| Mean predicted P(distress), uncalibrated | 3.80% |
| Brier, calibrated | 0.0036 |
| ROC-AUC, uncalibrated | 0.928 (**1 positive, not statistically meaningful**) |

| Bucket | Projects | % of holdout | Distressed | Mean predicted |
|---|---|---|---|---|
| Low | 656 | 62.6% | 0 | 3.2% |
| Moderate | 386 | 36.8% | 1 | 6.9% |
| Elevated | 6 | 0.6% | 0 | 18.3% |
| High | 0 | 0.0% | 0 | n/a |

How to read this:
- **This is not a performance test.** With one recorded positive, the 0.928 AUC could easily be a coin-flip outcome for a different single project. It is reported only for completeness.
- **The single distressed project scored in the Moderate bucket.** It closed in 2017, received a calibrated P(distress) of 8.2%, and ranked in the top 7.2% of holdout scores.
- **Recent deals have a thinner high-risk tail, not lower scores overall.** The mean holdout prediction (4.65%) is below the 7.2% historical base rate and no holdout deal reaches the High bucket. However, the median holdout score (4.14%) is well above the training median (about 1.0%), and more holdout deals land in Moderate or above (37.4% vs 26.5% of the training book). The drivers of this shift have not been analysed.
- **The gap between 4.65% predicted and 0.1% observed cannot yet be interpreted.** It is consistent with PPI reporting lag, but it is also consistent with the model being miscalibrated on a newer cohort. With one recorded positive the two cannot be distinguished. Re-scoring this cohort against a future PPI release is the natural out-of-time test (see Limitations).

---

## 8. Drivers (SHAP)

SHAP values come from `shap.TreeExplainer` on the deployed RF, computed on a stratified 600-row sample of the training set (`models/shap_values_train.npy`). The table shows each category's share of total mean |SHAP|.

| Category | Share of predictive signal | Features |
|---|---|---|
| Governance (WGI) | 24.4% | 12 |
| Project Type / Structure | 17.9% | 13 |
| Macro at financial close | 15.8% | 3 |
| Contract / Procurement | 12.4% | 22 |
| Size / Investment | 8.2% | 4 |
| Sector | 7.6% | 19 |
| Cohort (temporal) | 7.0% | 3 |
| Geography | 6.8% | 12 |

**Top 10 features**

| Rank | Feature | Category | Share of signal |
|---|---|---|---|
| 1 | `treasury_10y` | Macro | 5.9% |
| 2 | `wgi_regulatory_quality` | Governance (WGI) | 5.7% |
| 3 | `energy_idx` | Macro | 5.4% |
| 4 | `log_investment` | Size / Investment | 5.4% |
| 5 | `metals_idx` | Macro | 4.5% |
| 6 | `wgi_gov_effectiveness` | Governance (WGI) | 4.2% |
| 7 | `fcy_cohort_pre-2000` | Cohort (temporal) | 4.1% |
| 8 | `wgi_political_stability` | Governance (WGI) | 3.7% |
| 9 | `wgi_rule_of_law` | Governance (WGI) | 3.7% |
| 10 | `wgi_voice_accountability` | Governance (WGI) | 3.1% |

**Hypothesis outcomes** (logged after EDA, before modelling; see `README.md` and `docs/SESSION_LOG.md`):
- **H1, sector dominance: weak.** Raw sector dummies carry 7.6% of signal. Sector risk is spread across interaction terms (sector x type, CAM x sector) rather than captured by the sector label itself.
- **H2, contract award method (CAM) as a complexity proxy: partially supported (descriptive).** In EDA (`docs/SESSION_LOG.md`), competitive-bidding projects showed 7% distress compared with 2.2% for direct negotiation. This is more likely a sign that larger, more complex projects go to tender than evidence that tendering causes failure. Contract and procurement features carry 12.4% of signal. The SHAP share for CAM-specific features has not been isolated from the 22-feature contract and procurement category.
- **H3, governance sharpens geography: strongly supported.** WGI is the largest category (24.4%), five of the top 10 features are WGI indicators, and `wgi_regulatory_quality` ranks second overall. Raw geography dummies carry only 6.8% of mean |SHAP| alongside governance. The model leans on the WGI scores more than on region labels. Because WGI is collinear with country and region, this shows where the model puts its weight, not that governance is the causal channel.

**Underwriting read-through.** Three of the top five features describe conditions at close: rates, energy prices and metals prices. Because these vary only by year, their importance mostly reflects vintage: deals from some closing years failed far more often than others, for example the pre-2000 cohort. This is an association, not evidence that high rates or commodity spikes cause distress. Governance scores rank alongside deal size as first-order inputs.

**Leakage audit.** `notebooks/shap_script.py::leakage_audit` checks the top 20 features by mean |SHAP| against a list of forbidden post-close fields. It stops the pipeline if any appear. The audit passed: all top-20 features are observable at the financial close year. This complements the information-at-FCY audit of every raw PPI column in `notebooks/features_script.py`, which excluded post-hoc fields. Cohort dummies such as `fcy_cohort_pre-2000` pass the audit, with a caveat: they carry real signal but also partly encode exposure time (see Limitations).

![SHAP categories](../notebooks/figures/04_shap_categories.png)

![SHAP beeswarm](../notebooks/figures/04_shap_beeswarm.png)

---

## 9. Limitations

- **Universe.** PPI covers private participation in infrastructure in low and middle-income countries only. The model says nothing about OECD, fully public or utility-balance-sheet projects. A developed-market model would be separate, because the data-generating process differs (see the README's future-work section).
- **The label is project status, not cost overrun.** The target is PPI's recorded status (Distressed or Cancelled) at the 2024 snapshot. It is the downstream consequence of cost overruns, schedule slippage and revenue shortfalls, but it does not measure any of them directly. The model cannot say why a project failed or by how much.
- **Unequal exposure.** The exposure filter guarantees at least 7 years of exposure, not exactly 7. A 1995 deal has had almost 30 years to fail, while a 2014 deal has had about 10. Cohort features partly absorb this, but the target is best read as "distressed or cancelled by 2024, given at least 7 years of exposure", not as a fixed-horizon probability.
- **CV is not an out-of-time test.** The primary metric comes from stratified CV across 1990-2014. Folds mix vintages, so the model is tested on deals from the same eras it learned from. It is not tested on a later regime it has never seen. The temporal holdout that would answer that question (2015-2017) is not yet usable because of reporting lag. True out-of-time performance is likely somewhat below the CV estimate.
- **Reporting lag and reporting bias.** Distress is recorded with a delay and possibly unevenly across countries and sectors. Some recent "Active" projects are already in trouble but not yet flagged. Where monitoring is weaker, distress may be under-recorded, which biases both labels and governance effects.
- **Survivorship and selection.** PPI records projects that reached financial close. Deals that failed before close never enter the data, so the model estimates post-close distress conditional on a deal having closed.
- **Macro features are global, not local.** US 10Y, energy and metals indices vary only by year. Their SHAP importance partly reflects vintage effects (for example the high distress rate of the pre-2000 cohort) rather than a project-specific sensitivity.
- **Tuning selection bias.** The tuned RF hyperparameters were picked from a small grid evaluated on the same 5-fold split (seed 42) used to report its score. No nested CV was run, so the tuned RF figure (0.9342) is mildly optimistic. The untuned RF baseline (0.9296) is the unbiased reference for the RF family.
- **In-sample calibration.** As noted in Section 5, the calibrator was fit on the same OOF scores it is evaluated on.
- **Segment thinness.** MENA (7 events) and Municipal Solid Waste (0 events) are too small to evaluate. ICT, AFR and SAR have AUCs in the 0.81-0.83 range.

---

## 10. Reproduce

From the project root, with the project virtual environment active:

```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# Regenerate every number and figure in this report from the saved artifacts.
# Requires data/processed/features_{train,test}.parquet, which are not committed (data/ is gitignored).
# On a fresh clone, first download the World Bank PPI database to data/raw/ppi_2024_full.csv and run the full pipeline below.
# Read-only with respect to models/ and data/; writes reports/results/ and reports/figures/.
python -m src.models.evaluate
```

`src/models/evaluate.py` reuses the CV constants, model parameters and Platt helper from `notebooks/modeling_script.py`, the SHAP category map from `notebooks/shap_script.py`, and the risk buckets from `src/app/predictor.py`. It asserts that `models/best_params.json` and `models/feature_cols.json` match the code before it runs. The run takes about 35 seconds on a 10-core laptop and is deterministic (`random_state=42`).

Full pipeline rebuild (this **overwrites** `data/processed/` and `models/`):

```bash
# Prerequisite: World Bank PPI download saved as data/raw/ppi_2024_full.csv (not committed)
python src/data/preprocess_ppi.py     # exposure filter + target
python notebooks/features_script.py   # 88-feature tables, train-only imputation
python notebooks/modeling_script.py   # CV, tuned RF (pinned), Platt calibration, artifacts; RUN_BOOSTING_CHECKS=1 adds Optuna boosting checks (slow)
python notebooks/shap_script.py       # SHAP values, leakage audit, figures
python -m src.models.evaluate         # results tables in reports/
```

Outputs:
- `reports/results/metrics.json` holds every number in this report, plus run metadata (library versions, parameters, runtime).
- `reports/results/*.csv` holds one CSV per table: `cv_metrics`, `decile_lift`, `topk_capture`, `threshold_metrics`, `risk_buckets_oof`, `calibration_table`, `auc_by_sector`, `auc_by_region`, `holdout_risk_buckets`, `shap_categories`, `shap_features`.
- `reports/figures/05_decile_lift.png` and `reports/figures/05_precision_recall.png`.
