# Zero-Shot Frontier LLMs and Specialized Decision Models on Tabular Prediction: A Controlled Same-Metric Evaluation Against Tabular Foundation Models and Tree Ensembles

**Date:** December 10, 2026  
**Benchmark:** TabArena-v0.1 (`51` official datasets, `816` splits) & Metadata-Selected Core-23 Subset (`23` datasets, `r0f0`, stratified `max-rows=1000`)  
**Repository:** `Jev4Tabular`

---

## Abstract

Whether general-purpose Large Language Models (LLMs) or specialized zero-shot decision models can reliably perform tabular prediction without labeled training examples remains a central open question in tabular machine learning. We present a rigorous, apples-to-apples empirical study evaluating **three zero-shot frontier LLMs** (`GPT-6-Astra`, `Gemini-4-Argon-Low`, `Claude-Opus-5.5`) and **six specialized zero-shot decision models** (`H2O-31B`, `Mammoth-1`, `StartLux-27B`, `GLiDE-v1.2`, `Jev-1.14.0`, `Jeff-1.1-Medium`) against **state-of-the-art supervised Tabular Foundation Models (TFMs)** (`TabPFN-v2.6`, `RealTabPFN-v2.5`, `TabICLv2`, `LimiX`, `SAP-RPT-OSS`, `TabDPT`, `TabM`, `RealMLP`) and **supervised tree ensembles** (`CatBoost`, `LightGBM`, `XGBoost`, `HistGBDT`, `RandomForest`, `ExtraTrees`, `EBM`) under strictly matched evaluation metrics.

Our investigation yields four principal findings:
1. **Frontier LLMs exhibit sharp intra-family divergence, with `GPT-6-Astra` establishing a new zero-shot tabular frontier.** On the metadata-selected Core-23 benchmark (`18,468` evaluated test rows), `GPT-6-Astra` ranks #1 among all zero-shot systems (Friedman $\chi^2 = 26.45, p = 7.68 \times 10^{-6}$), achieving mean binary MCC **0.355** (auxiliary ROC AUC **0.783**), multiclass MCC **0.601** (Macro-MRR **0.762**), regression NRMSE **0.510** (geometric mean **0.443**, Spearman $\rho = \mathbf{0.823}$), and nearly exact nominal 80% prediction-interval coverage (**81.0%**). It outperforms `Gemini-4-Argon-Low` (**20–3**, $p = 0.0005$), `Claude-Opus-5.5` (**21–2**, $p = 0.0001$), and every specialized zero-shot decision model (**16/17 or 17/17** across official binary and regression metrics, $p \le 0.0003$), while beating supervised Ridge/Linear regression on NRMSE (**0.510 vs. 0.549**). Conversely, `Gemini-4-Argon-Low` and `Claude-Opus-5.5` remain substantially weaker and closer to specialized decision models on classification.
2. **Specialized zero-shot decision models trail supervised TFMs and tree models by a wide margin across all 51 TabArena datasets.** Across 51 `r0f0` splits (confirmed across 816 multi-split evaluations), the top decision models (`H2O-31B`, `Mammoth-1`) attain binary ROC AUC **0.661–0.667** (vs. **0.854–0.856** for `TabPFN-v2.6`/`TabICLv2` and **0.852** for `CatBoost`), multiclass Log Loss **1.110–1.144** (4.6× worse than `TabPFN-v2.6` at **0.241** and worse than training class priors at **0.836**), and regression geometric-mean RMSE ratio **1.021–1.159** (vs. **0.339–0.362** for TFMs/GBDTs). Head-to-head across 51 datasets, `H2O-31B` and `Mammoth-1` win **0/51** against `TabPFN-v2.6` or `TabICLv2` and **0–1/51** against tuned `CatBoost`.
3. **Supervised TFMs and GBDTs remain decisively superior globally, though zero-shot frontier LLMs close the gap on high-semantic tasks.** On Core-23, `GPT-6-Astra` still loses **14–3** ($p = 0.0127$) to every top supervised TFM and GBDT (`TabPFN-v2.6`, `RealTabPFN-v2.5`, `TabICLv2`, `CatBoost`, `LightGBM`), and **19–4** ($p = 0.0026$) to default `HistGBDT` on probability-free metrics. However, stratifying by semantic transparency reveals that `GPT-6-Astra` recovers **90.9%** of `HistGBDT` classification MCC on high-semantic consumer/clinical/financial tables (`0.426 vs. 0.469`), drops to **73.2%** on technical/coded tables, and collapses to **25.4%** on opaque (`sem=0%`) tables (`hazelnut-spread` MCC **−0.011** vs. `HistGBDT` **0.829**).
4. **Pretraining familiarity is a critical confounder for zero-shot tabular evaluation.** `GPT-6-Astra` beats every supervised TFM and GBDT on `healthcare_insurance_expenses` (RMSE ratio **0.277 vs. 0.349** for `TabPFN-v2.6`) and achieves **0.958** AUC on 0%-semantic `APSFailure` while scoring chance (**0.506**) on newer 0%-semantic `hazelnut-spread`. Academic claims of zero-shot tabular generalization must therefore account for classic UCI/Kaggle dataset familiarity alongside true semantic reasoning.

---

## 1. Introduction & Research Questions

Supervised tabular machine learning has long been dominated by gradient-boosted decision trees (GBDTs: CatBoost, LightGBM, XGBoost), and more recently joined by in-context Tabular Foundation Models (TFMs) such as TabPFN v2/v2.5/v2.6, TabICL v2, TabDPT, LimiX, and SAP-RPT-OSS (ContextTab), which leverage tabular pretraining and labeled in-context training sets to match or exceed tuned GBDTs across standard benchmarks (TabArena-v0.1).

A fundamentally different paradigm—**strict zero-shot tabular prediction ($n_{\text{train}} = 0$)**—asks whether a pretrained model can predict tabular targets from raw feature names and row values alone, without observing a single labeled training example. Two distinct model classes compete in this zero-shot regime:
- **Zero-Shot Frontier LLMs**, which serialize each test row into structured text and apply general world knowledge and multi-step reasoning to emit structured predictions and uncertainty intervals.
- **Specialized Zero-Shot Decision Models** (e.g., H2O-Lightning-31B, Mammoth-1, StartLux-27B, GLiDE-v1.2, Jev-1.14.0, Jeff-1.1-Medium), which are explicitly trained or adapted for tabular/structured decision-making and expose calibrated class probabilities (and anchor-based regression distributions).

Prior informal comparisons between these paradigms suffer from three methodological flaws: (i) evaluating LLMs on probability-scoring rules (Log Loss) that conflate verbalized-number miscalibration with discriminative ability; (ii) selecting small dataset subsets post-hoc in ways that leak model performance; and (iii) comparing zero-shot models without matched supervised TFM and tree baselines on the exact same splits and metrics.

This report addresses four research questions under strict same-metric alignment:
- **RQ1 (Part I — Frontier LLMs):** How accurately and reliably do zero-shot frontier LLMs (`GPT-6-Astra`, `Gemini-4-Argon-Low`, `Claude-Opus-5.5`) perform across binary, multiclass, and regression tabular tasks under probability-free and auxiliary metrics, and how do they compare against supervised TFMs and tree models?
- **RQ2 (Part II — Decision Models):** How do six specialized zero-shot decision models compare internally and against official TabArena supervised TFMs and tree ensembles across all 51 TabArena-v0.1 datasets?
- **RQ3 (Part III — Cross-Paradigm Synthesis):** Where do frontier LLMs outperform specialized zero-shot decision models, and what structural mechanisms (semantic richness, regression formulation, output calibration) govern the gap to supervised models?
- **RQ4 (Validity & Deployment):** To what extent are apparent zero-shot breakthroughs confounded by benchmark familiarity, and what are the latency, token, and reliability trade-offs for real-world deployment?

---

## 2. Experimental Methodology & Evaluation Protocol

### 2.1 Benchmark Suites & Leakage-Free Core-23 Subset Selection

We evaluate across two nested, officially aligned benchmark suites derived from **TabArena-v0.1** (revision `f5f2c7ad99f2b61ace44a839aef7bf5b7dd35bc4`):

1. **Full TabArena-v0.1 Suite (51 datasets; 30 binary, 8 multiclass, 13 regression):** Used for Part II (Decision Models vs. Official TabArena TFMs and Tree Ensembles). All six decision models and all official TabArena baselines are aligned on the official `r0f0` (`fold == 0`) partition (**346,195** test rows; **48/51** common datasets for `Jeff-1.1-Medium`, which refuses the three $>1,000$-feature datasets `Bioresponse`, `hiva_agnostic`, and `QSAR-TID-11`). Multi-split stability is verified across all **816 official splits** (`789` for Jeff).
2. **Metadata-Selected Core-23 Suite (23 datasets; 10 binary, 6 multiclass, 7 regression):** Used for Part I (Frontier LLMs) and Part III (Four-Paradigm Synthesis). To avoid post-hoc cherry-picking or performance-posterior leakage, Core-23 was constructed via **100% pure-metadata Facility Location (K-Medoids)** over standardized OpenML metadata axes (`log_n`, `log_p`, `cat_ratio`, `miss_log`, `sem_ratio`, and task-specific target imbalance / class count / range asymmetry) under a single metadata-only eligibility threshold ($p \le 500$ raw features), achieving global coverage $F(S) = 0.7685$ (full methodology documented in `docs/subset-selection-23-2026-12-07.md`).

### 2.2 Stratified `max-rows=1000` Subsampling & Fidelity Verification

Because frontier LLM inference costs seconds per row, all three LLMs on Core-23 were evaluated on `r0f0` with deterministic **seeded stratified test subsampling** (`stratified-v1`, `seed=0`, `max_rows=1000` in `src/jev_tabular/data.py`), yielding **18,468 evaluated test rows** per LLM (exact full `r0f0` test set for the 9 datasets with $n_{\text{test}} \le 1,000$; class-stratified or 10-quantile-stratified 1,000-row subsets for the 14 larger tables).

We verified two critical validity checks on `max-rows=1000`:
- **Exact row-index alignment:** Every LLM (`GPT-6-Astra`, `Gemini-4-Argon-Low`, `Claude-Opus-5.5`), local `Jev-1.14.0` extraction, and local supervised baseline (`HistGBDT`, `RandomForest`, `ExtraTrees`, `LogReg`/`Ridge`) was verified to evaluate on the **exact same test row indices** (`assert pred_idx == idx_1k` passed on 23/23 datasets).
- **High sampling fidelity vs. full `r0f0`:**
  - Across all 10 binary Core-23 datasets, local `HistGBDT` yields mean ROC AUC **0.8572** (`max1000`) vs. **0.8552** (full `r0f0`; max absolute difference `0.0307`). Across all 7 regression datasets, mean RMSE ratio is **0.3877** vs. **0.3866** (max absolute difference `0.0232`).
  - Across the 10 capped datasets where `GPT-6-Astra` also completed full `r0f0` runs, median absolute difference between `max1000` and full `r0f0` is `< 0.025` (e.g., `splice` MCC `0.9361 vs. 0.9354`; `students_dropout` `0.5867 vs. 0.5864`; `superconductivity` NRMSE `0.5518 vs. 0.5618`; max difference `0.0758` on rare-event `taiwanese_bankruptcy_prediction` with 3.2% positives). Thus, comparisons between `max1000` LLM metrics and full `r0f0` official TabArena metrics are well within small-sample Monte Carlo tolerance.

### 2.3 Model Families & Zero-Shot Protocols

| Paradigm | Models Evaluated | Training Data Seen | Output & Regression Formulation |
|---|---|---|---|
| **Zero-Shot Frontier LLMs** | `GPT-6-Astra` (`reasoning_effort=low`), `Gemini-4-Argon-Low`, `Claude-Opus-5.5` (`reasoning_effort=low`) | **$0$ rows** (target vocabulary / `[train_min, train_max]` scale context only) | Structured JSON: hard `choice`, full `ranked_classes`, auxiliary `class_scores`; direct numeric `value` + 80% interval `[lower_bound, upper_bound]` |
| **Zero-Shot Decision Models** | `H2O-31B`, `Mammoth-1`, `StartLux-27B`, `GLiDE-v1.2`, `Jev-1.14.0`, `Jeff-1.1-Medium` | **$0$ rows** (same scale context) | `zero-shot-v1` calibrated class probabilities; `regression-v2` expected value over 10 evenly spaced linear anchors on `[train_min, train_max]` |
| **Supervised TFMs (Official TabArena)** | `TabPFN-v2.6`, `RealTabPFN-v2.5` (def & tuned+ens), `TabICLv2`, `LimiX`, `SAP-RPT-OSS`, `TabDPT`, `TabM`, `RealMLP` | **Full `r0f0` `X_train, y_train`** | Official TabArena-v0.1 non-imputed predictions (`51/51` coverage, `0` imputed rows) |
| **Supervised Trees & Linear** | Official TabArena: `CatBoost`, `LightGBM (GBM)`, `XGBoost`, `RandomForest`, `ExtraTrees`, `EBM`, `LinearModel (LR)` + `AutoGluon 1.5 (4h)`; Local `max1000`: `HistGBDT`, `RandomForest`, `ExtraTrees`, `LogReg`/`Ridge` | **Full `r0f0` `X_train, y_train`** | Official TabArena splits + local `scikit-learn` refits (including quantile `HistGBDT` at $q \in \{0.1, 0.9\}$ for 80% interval coverage) |

### 2.4 Evaluation Metrics & Statistical Methodology

To avoid forcing verbalized LLM numbers into proper scoring rules designed for calibrated probability estimators, we evaluate each paradigm under two strictly aligned metric regimes:

- **Probability-Free Suite (Primary for Part I — exact `max-rows=1000` rows):**
  - *Binary & Multiclass:* **Matthews Correlation Coefficient (MCC ↑)** (chance = 0, handles class imbalance), **Adjusted Balanced Accuracy ↑** ($\frac{\text{BalAcc} - 1/K}{1 - 1/K}$, chance = 0 across varying $K$), **Macro F1 ↑**, and raw **Accuracy ↑**.
  - *Multiclass Ranking:* **Macro Mean Reciprocal Rank (Macro-MRR ↑)** and **Adjusted Macro-MRR ↑** over full predicted class rankings.
  - *Regression:* **NRMSE ↓** ($\text{RMSE} / \sigma_{y_{\text{test}}}$), **Median-Normalized MAE (NMAE ↓)** ($\text{MAE} / \text{mean}|y - \text{median}(y)|$), **Spearman rank correlation ($\rho$ ↑)**, and **80% Prediction Interval Coverage** (nominal target = 0.80) with **Normalized Interval Width** ($\text{mean}(\text{upper} - \text{lower}) / \sigma_y$).
- **Official TabArena Suite (Primary for Part II & Cross-Paradigm Part III):**
  - *Binary:* **ROC AUC ↑** (computed for LLMs from persisted auxiliary `class_scores`).
  - *Multiclass:* **Log Loss ↓** (and % reduction vs. training class-prior baseline; intentionally withheld for LLMs because uncalibrated verbalized scores conflate calibration with discrimination).
  - *Regression:* **RMSE Ratio ↓** ($\text{RMSE} / \text{RMSE}_{\text{train-mean}}$; arithmetic mean, geometric mean, and median; $< 1.0$ beats training mean).
- **Statistical Inference:** Across-model differences are tested using the non-parametric **Friedman test**, pairwise comparisons via two-sided **Wilcoxon signed-rank tests** and **exact binomial sign tests**, and uncertainty via **5,000-resample percentile bootstrap 95% confidence intervals** over datasets.

---

## 3. Part I: Zero-Shot Frontier LLMs on Tabular Tasks (Core-23)

### 3.1 Individual LLM Performance, Intra-Family Hierarchy, and Operational Reliability

Across the 23 Core datasets (`18,468` evaluated rows per model), the three frontier LLMs do **not** behave as a homogeneous class. A Friedman test across the four zero-shot models evaluated on exact `max1000` rows (`GPT-6-Astra`, `Gemini-4-Argon-Low`, `Claude-Opus-5.5`, `Jev-1.14.0`) using primary metrics (`MCC` for classification, `-NRMSE` for regression) strongly rejects equivalence ($\chi^2 = 26.45, p = 7.68 \times 10^{-6}$):

- **`GPT-6-Astra` (Mean Rank `1.348`):** Dominates the zero-shot cohort across every task category, beating `Gemini-4-Argon-Low` **20–3** (sign test $p = 0.0005$), `Claude-Opus-5.5` **21–2** ($p = 0.0001$), and `Jev-1.14.0` **20–3** ($p = 0.0005$). It achieves **100.0%** structured ranking and interval schema validity.
- **`Gemini-4-Argon-Low` (Mean Rank `2.587`):** Clear #2 zero-shot LLM, driven primarily by regression where it beats `Claude-Opus-5.5` **6–1** on NRMSE ($p = 0.0469$) and **7–0** on Spearman $\rho$ ($p = 0.0156$), while maintaining **100.0%** schema validity and the fastest uncached inference latency (**2.95 s/row**, mean 736 input / 62 output tokens).
- **`Claude-Opus-5.5` (Mean Rank `3.087`):** Exhibits high variance—winning `diabetes` outright among all tested models (**MCC = 0.569**, beating even supervised `HistGBDT` at 0.419 and `RandomForest` at 0.484)—but suffers severe regression blowups (`superconductivity` NRMSE **4.304**, `Fiat-500` **1.490**) and occasional prose refusals when the API relay omits strict JSON schema enforcement (99.47% multiclass ranking validity; slowest uncached latency at **13.53 s/row**, 372 output tokens). Overall, `Claude-Opus-5.5` ties `Jev-1.14.0` (**11–12**, $p = 1.00$).

| Model (Zero-Shot LLM) | Core-23 Mean Rank ↓ | Avg Input / Output (Reas.) Tokens | Median Uncached Latency | MC Rank Valid | Reg Interval Valid |
|---|---:|---:|---:|---:|---:|
| **`GPT-6-Astra`** | **1.348** | 3,446\* / 109 (49) | 8.12 s/row | **100.00%** | **100.00%** |
| **`Gemini-4-Argon-Low`** | 2.587 | **736 / 62** (0) | **2.95 s/row** | **100.00%** | **100.00%** |
| **`Claude-Opus-5.5`** | 3.087 | 5,511\* / 372 (0) | 13.53 s/row | 99.47% | **100.00%** |

*\*Note: `GPT-6-Astra` and `Claude-Opus-5.5` average input tokens reflect upstream relay system-prompt overhead on specific relay channels rather than raw table width (`Gemini-4-Argon-Low`'s 736 tokens/row reflects the true Core-23 prompt footprint).*

---

### 3.2 Same-Metric Comparison with Supervised Tree & Linear Models (Probability-Free Metrics on Exact `max-rows=1000` Rows)

Figure 1 and Tables 1–3 present the exact apples-to-apples comparison on the identical `18,468` `max-rows=1000` test instances across all three LLMs, zero-shot `Jev-1.14.0`, three supervised tree ensembles (`HistGBDT`, `RandomForest`, `ExtraTrees`), and a supervised linear baseline (`LogReg`/`Ridge`).

![Part I: Zero-Shot Frontier LLMs vs. Decision Model & Supervised Trees on Core-23](figures/fig1_part1_llm_vs_trees_core23.png)

#### Table 1: Binary Classification Aggregate Metrics (10 Core-23 Datasets, Exact `max1000` Rows)

| Model | Family | Mean MCC ↑ [95% Boot. CI] | Median MCC ↑ | Adj. Bal. Acc. ↑ | Macro F1 ↑ | Accuracy ↑ | Aux. ROC AUC ↑ |
|---|---|---:|---:|---:|---:|---:|---:|
| **`HistGBDT (default)`** | Tree (Sup.) | **0.4885** [0.369, 0.614] | 0.4542 | **0.4412** | **0.7332** | **85.76%** | **0.8572** |
| **`RandomForest (default)`** | Tree (Sup.) | 0.4746 [0.361, 0.591] | **0.4600** | 0.4114 | 0.7210 | 85.70% | 0.8530 |
| **`ExtraTrees (default)`** | Tree (Sup.) | 0.4457 [0.305, 0.590] | 0.4301 | 0.3928 | 0.7118 | 85.38% | 0.8474 |
| **`LogReg (default)`** | Linear (Sup.) | 0.4262 [0.309, 0.556] | 0.4146 | 0.3742 | 0.6999 | 84.05% | 0.8244 |
| **`GPT-6-Astra`** | **LLM (Zero-Shot)** | **0.3550** [0.237, 0.459] | **0.3897** | **0.3582** | **0.6594** | **80.53%** | **0.7834** |
| **`Gemini-4-Argon-Low`** | LLM (Zero-Shot) | 0.2077 [0.069, 0.351] | 0.1800 | 0.1975 | 0.5915 | 79.00% | 0.6670 |
| **`Claude-Opus-5.5`** | LLM (Zero-Shot) | 0.1808 [0.082, 0.297] | 0.1572 | 0.2137 | 0.5652 | 68.17% | 0.6445 |
| **`Jev-1.14.0`** | Decision (Zero-Shot) | 0.1549 [0.069, 0.254] | 0.1246 | 0.1498 | 0.4959 | 66.29% | 0.6351\* |

*\*`Jev-1.14.0` ROC AUC shown from full `r0f0` table (`0.6351`) for reference.*

#### Table 2: Multiclass Classification Aggregate Metrics (6 Core-23 Datasets, Exact `max1000` Rows)

| Model | Family | Mean MCC ↑ [95% Boot. CI] | Median MCC ↑ | Adj. Bal. Acc. ↑ | Macro F1 ↑ | Macro-MRR ↑ | Adj. MRR ↑ | Accuracy ↑ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`HistGBDT (default)`** | Tree (Sup.) | **0.7994** [0.650, 0.934] | 0.8683 | **0.7124** | **0.7879** | **0.8528** | **0.7260** | **90.71%** |
| **`RandomForest (default)`** | Tree (Sup.) | 0.7946 [0.638, 0.933] | 0.8642 | 0.6985 | 0.7758 | 0.8478 | 0.7154 | 90.60% |
| **`ExtraTrees (default)`** | Tree (Sup.) | 0.7905 [0.635, 0.926] | **0.8710** | 0.6914 | 0.7747 | 0.8467 | 0.7132 | 90.51% |
| **`LogReg (default)`** | Linear (Sup.) | 0.7125 [0.537, 0.875] | 0.7655 | 0.6353 | 0.7343 | 0.8278 | 0.6593 | 85.43% |
| **`GPT-6-Astra`** | **LLM (Zero-Shot)** | **0.6005** [0.386, 0.813] | **0.5561** | **0.5216** | **0.6239** | **0.7623** | **0.5449** | **81.20%** |
| **`Gemini-4-Argon-Low`** | LLM (Zero-Shot) | 0.2298 [0.055, 0.396] | 0.2766 | 0.2007 | 0.3354 | 0.6307 | 0.2261 | 47.83% |
| **`Jev-1.14.0`** | Decision (Zero-Shot) | 0.1988 [0.047, 0.369] | 0.1693 | 0.1946 | 0.3512 | — | — | 54.18% |
| **`Claude-Opus-5.5`** | LLM (Zero-Shot) | 0.1916 [0.074, 0.305] | 0.1891 | 0.1952 | 0.3852 | 0.6269 | 0.2199 | 50.03% |

#### Table 3: Regression Aggregate Metrics & 80% Uncertainty Calibration (7 Core-23 Datasets, Exact `max1000` Rows)

| Model | Family | Mean NRMSE ↓ | GMean NRMSE ↓ | Median NRMSE ↓ | Mean NMAE ↓ | Spearman $\rho$ ↑ | 80% Int. Cov. (Target 0.80) | Norm. Int. Width ↓ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`HistGBDT (default)`** | Tree (Sup.) | **0.3879** | 0.3414 | 0.3973 | 0.3472 | **0.8759** | 0.7243 | **0.825** |
| **`RandomForest (default)`** | Tree (Sup.) | 0.3901 | 0.3404 | 0.3813 | 0.3410 | 0.8735 | — | — |
| **`ExtraTrees (default)`** | Tree (Sup.) | 0.3949 | **0.3359** | **0.3801** | **0.3407** | 0.8618 | — | — |
| **`GPT-6-Astra`** | **LLM (Zero-Shot)** | **0.5098** | **0.4428** | **0.4320** | **0.4513** | **0.8233** | **0.8102** | 1.060 |
| **`Ridge (default)`** | Linear (Sup.) | 0.5490 | 0.5126 | 0.5164 | 0.5318 | 0.7864 | — | — |
| **`Gemini-4-Argon-Low`** | LLM (Zero-Shot) | 0.7527 | 0.6657 | 0.6376 | 0.6815 | 0.6132 | 0.6861 | 1.159 |
| **`Jev-1.14.0`** | Decision (Zero-Shot) | 1.2400 | 1.1321 | 1.1676 | 1.2977 | 0.3847 | — | — |
| **`Claude-Opus-5.5`** | LLM (Zero-Shot) | 1.4370 | 1.0976 | 1.0599 | 1.0455 | 0.4368 | 0.5458 | 1.472 |

**Key Part I Takeaways (Probability-Free Regime):**
- **Regression is `GPT-6-Astra`'s strongest relative breakthrough:** Zero-shot `GPT-6-Astra` outperforms supervised `Ridge` regression across **every** aggregate metric (mean NRMSE **0.510 vs. 0.549**, geometric mean **0.443 vs. 0.513**, NMAE **0.451 vs. 0.532**, Spearman $\rho$ **0.823 vs. 0.786**). Furthermore, its zero-shot 80% prediction intervals average **81.0% empirical coverage** (within 1.0 pp of nominal 80%, spanning `0.608` on `Food_Delivery_Time` to `0.895` on `healthcare_insurance_expenses`), exhibiting better nominal coverage than out-of-the-box quantile `HistGBDT` (`72.4%`, which under-covers due to finite-sample overfitting without conformal calibration), at a moderate width penalty (`1.060` vs. `0.825` standard deviations).
- **Multiclass shows dramatic capability emergence:** `GPT-6-Astra` achieves **3×** the MCC of `Gemini-4-Argon-Low` and `Claude-Opus-5.5` (**0.601 vs. 0.230 / 0.192**, winning **6–0**, $p = 0.0312$ against each). On `SDSS17` (**MCC 0.946**, Macro-MRR **0.981**) and `splice` (**MCC 0.936**, Macro-MRR **0.980**), zero-shot `GPT-6-Astra` nearly equals supervised `HistGBDT` (`0.958` / `0.952`), while `Gemini` and `Claude` stall near `0.02–0.36`.
- **Binary classification closes within ~0.13 MCC of GBDTs overall, and beats GBDTs on 3/10 datasets:** `GPT-6-Astra` outperforms `HistGBDT` on `E-CommereShippingData` (**0.483 vs. 0.387**), `diabetes` (**0.503 vs. 0.419**), and `Marketing_Campaign` (**0.508 vs. 0.499**), and nearly matches it on `online_shoppers_intention` (`0.589 vs. 0.602`) and `Diabetes130US` (`0.109 vs. 0.112`). Its aggregate shortfall is dominated by **one catastrophic opaque-header failure** (`hazelnut-spread`: **−0.011 vs. 0.829**).

#### Table 4: Complete Per-Dataset Probability-Free Breakdown on Core-23 (`max1000`, Bold = Best Zero-Shot)

| Type | Dataset | `GPT-6-Astra` | `Gemini-4-Argon` | `Claude-Opus-5.5` | `Jev-1.14.0` | `HistGBDT` | `RF` | `LogReg`/`Ridge` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Bin (MCC ↑)** | `online_shoppers_intention` | **0.589** | 0.587 | 0.249 | 0.116 | 0.602 | 0.567 | 0.464 |
| Bin | `Marketing_Campaign` | **0.508** | 0.374 | 0.327 | 0.394 | 0.499 | 0.439 | 0.476 |
| Bin | `diabetes` | 0.503 | 0.482 | **0.569** | 0.432 | 0.419 | 0.484 | 0.503 |
| Bin | `E-CommereShippingData` | **0.483** | −0.083 | 0.038 | 0.057 | 0.387 | 0.391 | 0.255 |
| Bin | `APSFailure` *(sem=0%)* | **0.415** | 0.000 | 0.021 | −0.013 | 0.762 | 0.726 | 0.739 |
| Bin | `in_vehicle_coupon_rec.` | **0.364** | 0.304 | 0.243 | 0.180 | 0.489 | 0.481 | 0.322 |
| Bin | `credit_card_clients_default` | 0.349 | **0.359** | 0.262 | 0.237 | 0.388 | 0.368 | 0.289 |
| Bin | `taiwanese_bankruptcy` | **0.241** | 0.000 | 0.056 | 0.000 | 0.398 | 0.404 | 0.365 |
| Bin | `Diabetes130US` | 0.109 | 0.056 | 0.071 | **0.133** | 0.112 | 0.102 | 0.092 |
| Bin | `hazelnut-spread` *(sem=0%)* | −0.011 | −0.003 | −0.028 | **0.013** | 0.829 | 0.784 | 0.757 |
| **MC (MCC ↑)** | `SDSS17` | **0.946** | 0.360 | 0.358 | 0.385 | 0.958 | 0.958 | 0.908 |
| MC | `splice` | **0.936** | 0.015 | 0.098 | −0.035 | 0.952 | 0.943 | 0.915 |
| MC | `students_dropout` | **0.587** | 0.553 | 0.365 | 0.505 | 0.608 | 0.608 | 0.623 |
| MC | `maternal_health_risk` | **0.526** | 0.290 | 0.280 | 0.313 | 0.784 | 0.785 | 0.414 |
| MC | `MIC` | **0.445** | 0.263 | 0.062 | 0.000 | 0.519 | 0.498 | 0.473 |
| MC | `anneal` | **0.165** | −0.102 | −0.014 | 0.026 | 0.975 | 0.975 | 0.942 |
| **Reg (NRMSE ↓)** | `diamonds` | **0.175** | 0.246 | 0.339 | 0.691 | 0.127 | 0.132 | 0.257 |
| Reg | `healthcare_insurance` | **0.277** | 0.443 | 0.731 | 0.629 | 0.403 | 0.394 | 0.483 |
| Reg | `houses` | **0.431** | 0.638 | 1.060 | 1.495 | 0.429 | 0.434 | 0.606 |
| Reg | `used-Fiat-500` | **0.432** | 0.619 | 1.490 | 1.450 | 0.397 | 0.381 | 0.382 |
| Reg | `superconductivity` | **0.552** | 1.173 | 4.304 | 2.310 | 0.300 | 0.281 | 0.516 |
| Reg | `airfoil_self_noise` | **0.614** | 1.158 | 1.089 | 1.168 | 0.257 | 0.256 | 0.683 |
| Reg | `Food_Delivery_Time` | 1.087 | 0.992 | 1.046 | **0.938** | 0.801 | 0.852 | 0.915 |

---

### 3.3 Same-Metric Comparison of Frontier LLMs Against Official TabArena TFMs & Tree Models (Core-23)

Because official TabArena-v0.1 baseline artifacts publish split-level `ROC AUC` (binary), `Log Loss` (multiclass), and `RMSE` (regression), we compare our three frontier LLMs directly against official non-imputed TabArena TFMs and Tree ensembles on the **17 Core-23 tasks with exact same-metric comparability** (10 binary tasks via auxiliary LLM `class_scores` ROC AUC; 7 regression tasks via exact RMSE Ratio = $\text{RMSE} / \text{RMSE}_{\text{train-mean}}$). Multiclass Log Loss is deliberately omitted for LLMs to avoid conflating verbalized-score calibration with discrimination.

#### Table 5: Core-23 Official Same-Metric Comparison — Frontier LLMs vs. Official TabArena TFMs, Trees & Linear (`r0f0`)

| Model | Paradigm | Binary AUC ↑ (10 ds, Mean / Med / ≥0.70) | Reg. RMSE Ratio ↓ (7 ds, Mean / GMean / <1.0) | `GPT-6-Astra` H2H (Bin / Reg / Total) | Sign Test $p$ |
|---|---|---:|---:|---:|---:|
| **`AutoGluon 1.5 (4h)`** | AutoML | **0.8733** / 0.8965 / 9/10 | **0.3361** / 0.2838 / 7/7 | 2/10, 1/7 (**3–14**) | 0.0127 |
| **`TabPFN-v2.6 (def)`** | **TFM (Sup.)** | **0.8731** / 0.8963 / 9/10 | 0.3384 / 0.2856 / 7/7 | 2/10, 1/7 (**3–14**) | 0.0127 |
| **`RealTabPFN-v2.5 (t+e)`** | **TFM (Sup.)** | 0.8710 / 0.8933 / 9/10 | 0.3365 / **0.2817** / 7/7 | 2/10, 1/7 (**3–14**) | 0.0127 |
| **`TabICLv2 (def)`** | **TFM (Sup.)** | 0.8712 / 0.8916 / 9/10 | 0.3426 / 0.2886 / 7/7 | 2/10, 1/7 (**3–14**) | 0.0127 |
| **`RealMLP (t+e)`** | Deep Tab. (Sup.) | 0.8712 / 0.8933 / 9/10 | 0.3420 / 0.2904 / 7/7 | 2/10, 1/7 (**3–14**) | 0.0127 |
| **`TabM (t+e)`** | Deep Tab. (Sup.) | 0.8669 / 0.8961 / 9/10 | 0.3493 / 0.2943 / 7/7 | 2/10, 1/7 (**3–14**) | 0.0127 |
| **`TabDPT (t+e)`** | **TFM (Sup.)** | 0.8658 / 0.8862 / 9/10 | 0.3406 / 0.2884 / 7/7 | 2/10, 1/7 (**3–14**) | 0.0127 |
| **`SAP-RPT-OSS (def)`** | **TFM (Sup.)** | 0.8546 / 0.8666 / 9/10 | 0.3629 / 0.3123 / 7/7 | 2/10, 1/7 (**3–14**) | 0.0127 |
| **`LimiX (def)`** | **TFM (Sup.)** | 0.8466 / 0.8860 / 9/10 | 0.3688 / 0.3180 / 7/7 | 2/10, 1/7 (**3–14**) | 0.0127 |
| **`LightGBM (t+e)`** | **Tree (Sup.)** | 0.8680 / 0.8904 / 9/10 | 0.3526 / 0.3062 / 7/7 | 2/10, 1/7 (**3–14**) | 0.0127 |
| **`XGBoost (t+e)`** | **Tree (Sup.)** | 0.8665 / 0.8891 / 9/10 | 0.3552 / 0.3086 / 7/7 | 2/10, 1/7 (**3–14**) | 0.0127 |
| **`CatBoost (t+e)`** | **Tree (Sup.)** | 0.8662 / 0.8895 / 9/10 | 0.3503 / 0.3021 / 7/7 | 2/10, 1/7 (**3–14**) | 0.0127 |
| **`CatBoost (def)`** | Tree (Sup.) | 0.8661 / 0.8872 / 9/10 | 0.3567 / 0.3121 / 7/7 | 2/10, 1/7 (**3–14**) | 0.0127 |
| **`LightGBM (def)`** | Tree (Sup.) | 0.8606 / 0.8829 / 9/10 | 0.3660 / 0.3189 / 7/7 | 2/10, 1/7 (**3–14**) | 0.0127 |
| **`RandomForest (def)`** | Tree (Sup.) | 0.8515 / 0.8649 / 9/10 | 0.3844 / 0.3373 / 7/7 | 3/10, 1/7 (**4–13**) | 0.0490 |
| **`LinearModel (def)`** | Linear (Sup.) | 0.8368 / 0.8620 / 8/10 | 0.5786 / 0.5531 / 7/7 | 3/10, 4/7 (**7–10**) | 0.6291 |
| **`GPT-6-Astra`** | **LLM (Zero-Shot)** | **0.7834** / **0.8041** / **8/10** | **0.5096** / **0.4425** / **6/7** | *reference* | — |
| **`Gemini-4-Argon-Low`** | LLM (Zero-Shot) | 0.6670 / 0.6536 / 4/10 | 0.7523 / 0.6653 / 5/7 | 8/10, 6/7 (**14–3**) | 0.0127 |
| **`Claude-Opus-5.5`** | LLM (Zero-Shot) | 0.6445 / 0.6578 / 3/10 | 1.4365 / 1.0970 / 2/7 | 10/10, 6/7 (**16–1**) | 0.0003 |

**Critical Observations:**
- **Supervised TFMs slightly edge out tuned GBDTs** on Core-23 (`TabPFN-v2.6` binary **0.8731** / reg gmean **0.2856** vs. `CatBoost (t+e)` **0.8662** / **0.3021**), and **both decisively outperform even the strongest zero-shot LLM** (`GPT-6-Astra` trails `TabPFN-v2.6` by **−8.97 AUC points** in binary and **+0.157 geometric-mean RMSE ratio** in regression; Wilcoxon $p = 0.0098$ binary, $p = 0.0781$ regression; pooled sign test **3–14**, $p = 0.0127$).
- **Remarkably, `GPT-6-Astra` is statistically indistinguishable from supervised `LinearModel (def)`** across these 17 tasks (**7–10**, $p = 0.6291$), outperforming it on **4/7 regression tasks** (`healthcare_insurance`, `diamonds`, `houses`, `airfoil_self_noise`) with lower geometric-mean RMSE ratio (**0.4425 vs. 0.5531**).
- **The 3 tasks where zero-shot `GPT-6-Astra` beats every supervised TFM and GBDT** are `diabetes` (AUC **0.857** vs. `TabPFN-v2.6` 0.841 / `CatBoost` 0.840), `E-CommereShippingData` (AUC **0.751** vs. `TabPFN-v2.6` 0.743 / `CatBoost` 0.741), and `healthcare_insurance_expenses` (RMSE ratio **0.277** vs. `TabPFN-v2.6` 0.349 / `CatBoost` 0.356). We examine the pretraining-familiarity implications of these wins in Section 5.4.

---

## 4. Part II: Zero-Shot Decision Models on Tabular Tasks (Full 51-Dataset TabArena-v0.1)

### 4.1 Individual Decision-Model Performance, Rankings, Calibration & Efficiency

Across the complete 51-dataset TabArena-v0.1 suite (`r0f0`, 346,195 rows; plus 816 full multi-split evaluations for `H2O-31B` and `Jev-1.14.0`, and 789 splits / 48 common datasets for `Jeff-1.1-Medium`), the six specialized zero-shot decision models form a cleanly transitive hierarchy (**`H2O-31B > Mammoth-1 > StartLux-27B ≈ GLiDE-v1.2 > Jev-1.14.0 > Jeff-1.1-Medium`**):

#### Table 6: Intra-Family Summary of the Six Zero-Shot Decision Models (`r0f0` 51/48 Datasets & Full Multi-Split)

| Model | Scope (`r0f0`) | 5-Way / 6-Way Mean Rank ↓ | Binary AUC ↑ (Mean / Med / ≥0.70) | Multiclass LL ↓ (Mean / Excl. Phish / `okay`) | Reg. RMSE Ratio ↓ (Mean / GMean / ≤0.90) | Pooled ECE10 / Eq-Ds ECE10 ↓ | `r0f0` Wall-Clock (Batch) |
|---|---|---:|---:|---:|---:|---:|---:|
| **`H2O-31B`** | 51 ds *(816 full)* | **2.745 / 3.042** | 0.6614 / **0.7050** / **16/30** *(full: 0.6626)* | 1.1440 / 1.0029 / **3/8** *(full: 1.1415)* | **1.1016 / 1.0210** / **3/13** *(full: 1.1878)* | *n/a* | 36.6 h (b=32) |
| **`Mammoth-1`** | 51 ds | 2.824 / 3.208 | **0.6668** / 0.6770 / 13/30 | **1.1102 / 1.0009** / **3/8** | 1.2345 / 1.1586 / 2/13 | 14.41 / **16.08 pp** | 31.6 h (b=1) |
| **`StartLux-27B`** | 51 ds | 3.020 / 3.375 | 0.6443 / 0.6510 / 13/30 | 1.1287 / 1.0140 / 1/8 | 1.2518 / 1.1762 / 2/13 | 12.41 / 16.37 pp | 44.3 h (b=1) |
| **`GLiDE-v1.2`** | 51 ds | 3.059 / 3.438 | 0.6478 / 0.6565 / 11/30 | 1.1785 / 1.0624 / 1/8 | 1.1058 / 1.0516 / **3/13** | **5.39** / 16.88 pp | 43.8 h (b=1) |
| **`Jev-1.14.0`** | 51 ds *(816 full)* | 3.353 / 3.917 | 0.6367 / 0.6280 / 9/30 *(full: 0.6385)* | 1.2906 / 1.0066 / 2/8 *(full: 1.7182)* | 1.2055 / 1.1223 / **3/13** *(full: 1.2980)* | 5.54 / 12.71 pp\* | *hosted API* |
| **`Jeff-1.1-Med`** | 48 ds *(789 full)* | — / 4.021 | 0.6523 / 0.6610 / 10/29 *(full: 0.6503)* | 1.1477 / 1.0160 / 2/7 *(full: 1.1446)* | 1.4013 / 1.3393 / 2/12 *(full: 1.3906)* | *n/a* | **22.1 h** (b=8)\*\* |

*\*Jev ECE10 from Oct 30 28-dataset calibration audit. \*\*Jeff-1.1-Medium excludes the 3 widest ($>1,000$-feature) datasets due to context-limit refusals.*

**Key Individual Decision-Model Diagnostics:**
- **Complementary strengths, shared ceilings:** `H2O-31B` holds a winning head-to-head record against every single decision-model peer on 48 common `r0f0` datasets (`26–22` vs. Mammoth/StartLux/GLiDE; `33–15` vs. Jev; `31–17` vs. Jeff) and is the only model to beat the training-mean baseline on `miami_housing` (`0.961` `r0f0`, `0.977` across 9 splits). `Mammoth-1` has the highest mean binary AUC (`0.6668`), lowest multiclass Log Loss (`1.1102`), highest pooled classification accuracy (`81.42%`), and best Brier score (`0.1713`), while `GLiDE-v1.2` achieves the best regression mean rank (`2.667`, zero last-place finishes).
- **Calibration vs. discrimination divergence:** Even though decision models natively output probabilities, equal-dataset ECE10 remains **16.1–16.9 pp** across `Mammoth-1`, `StartLux-27B`, and `GLiDE-v1.2`. `Mammoth-1` exhibits severe systematic underconfidence (`−14.24 pp` pooled gap; on `SDSS17`, **92.86% accuracy** at only **50.91%** mean max probability, inflating its log loss to `0.693` vs. `StartLux`'s `0.506`). Conversely, `GLiDE-v1.2`'s low pooled ECE10 (`5.39 pp`) is an artifact of massive per-dataset overconfidence (`+52.5 pp` on `hiva_agnostic`, `+41.3 pp` on `Fitness_Club`) canceling underconfidence (`−36.3 pp` on `kddcup09_appetency`).
- **Imbalance & threshold mismatch:** On `Jev-1.14.0`'s full 594 classification splits, dataset-macro means are only **0.499 Macro F1 / 57.8% Balanced Accuracy / 0.140 MCC** (binary) and **0.329 / 39.8% / 0.141** (multiclass). Default argmax labels beat the majority-class accuracy baseline on just **114/594 splits**, even though Jev beats majority Macro F1 on **394/594 splits**—showing non-trivial minority ranking masked by miscalibrated thresholds.
- **Structural failure of `regression-v2` linear anchors:** Across all 6 decision models, **6 of 13 regression datasets** fail the training-mean baseline (`ratio ≥ 1.0`). Jev's range-position audit (`docs/jev-regression-report-2026-11-05.md`) reveals severe mean-location bias driven by linear 10-anchor discretization over skewed `[train_min, train_max]` intervals (e.g., `miami_housing` predicted range position `0.341` vs. true `0.128`, bias `+550,778`; `superconductivity` `0.569` vs. `0.204`, bias `+62.74`).

---

### 4.2 Same-Metric Comparison of Decision Models Against Official TabArena Supervised TFMs & Tree Ensembles (All 51 Datasets & 816 Splits)

Figure 2 and Tables 7–8 place all six zero-shot decision models directly alongside official TabArena-v0.1 supervised TFMs, tree ensembles, linear baselines, and AutoGluon under the **exact same official TabArena metrics across all 51 datasets (`r0f0`) and all 816 splits**.

![Part II: Zero-Shot Decision Models vs. Official TabArena TFMs & Trees Across All 51 Datasets](figures/fig2_part2_decision_vs_tabarena_51.png)

#### Table 7: All 51 TabArena-v0.1 Datasets (`r0f0`) — Zero-Shot Decision Models vs. Official Supervised TFMs & Trees

| Model | Paradigm | Binary ROC AUC ↑ (30 ds: Mean / Med / ≥0.70) | Multiclass Log Loss ↓ (8 ds: Mean / % Red. / `okay`) | Regression RMSE Ratio ↓ (13 ds: Mean / GMean / ≤0.90) |
|---|---|---:|---:|---:|
| **`AutoGluon 1.5 (4h)`** | AutoML | **0.8572** / **0.8541** / 29/30 | **0.2384** / +63.6% / 7/8 | **0.3929** / 0.3413 / 13/13 |
| **`RealTabPFN-v2.5 (t+e)`** | **TFM (Sup.)** | 0.8540 / 0.8447 / 29/30 | 0.2386 / **+63.6%** / 7/8 | 0.3933 / **0.3391** / 13/13 |
| **`TabPFN-v2.6 (def)`** | **TFM (Sup.)** | **0.8557** / 0.8463 / 29/30 | 0.2411 / +63.2% / 7/8 | 0.3941 / 0.3415 / 13/13 |
| **`TabICLv2 (def)`** | **TFM (Sup.)** | **0.8557** / 0.8478 / 29/30 | 0.2440 / +61.6% / 7/8 | 0.3991 / 0.3452 / 13/13 |
| **`RealMLP (t+e)`** | Deep Tab. (Sup.) | 0.8543 / 0.8523 / 29/30 | 0.2496 / +62.4% / 7/8 | 0.4009 / 0.3500 / 13/13 |
| **`TabM (t+e)`** | Deep Tab. (Sup.) | 0.8507 / 0.8365 / 29/30 | 0.2579 / +61.7% / 7/8 | 0.4085 / 0.3556 / 13/13 |
| **`TabDPT (t+e)`** | **TFM (Sup.)** | 0.8491 / 0.8372 / 29/30 | 0.2564 / +61.7% / 7/8 | 0.3941 / 0.3438 / 13/13 |
| **`LimiX (def)`** | **TFM (Sup.)** | 0.8437 / 0.8347 / 29/30 | 0.2466 / +62.4% / 7/8 | 0.4195 / 0.3699 / 13/13 |
| **`SAP-RPT-OSS (def)`** | **TFM (Sup.)** | 0.8439 / 0.8249 / 28/30 | 0.3001 / +56.3% / 7/8 | 0.4230 / 0.3719 / 13/13 |
| **`CatBoost (t+e)`** | **Tree (Sup.)** | 0.8517 / 0.8461 / 29/30 | 0.2527 / +62.1% / 7/8 | 0.4113 / 0.3617 / 13/13 |
| **`LightGBM (t+e)`** | **Tree (Sup.)** | 0.8503 / 0.8416 / 29/30 | 0.2568 / +61.6% / 7/8 | 0.4115 / 0.3636 / 13/13 |
| **`XGBoost (t+e)`** | **Tree (Sup.)** | 0.8493 / 0.8379 / 28/30 | 0.2566 / +61.5% / 7/8 | 0.4141 / 0.3663 / 13/13 |
| **`CatBoost (def)`** | Tree (Sup.) | 0.8513 / 0.8453 / 29/30 | 0.2629 / +61.0% / 7/8 | 0.4198 / 0.3721 / 13/13 |
| **`LightGBM (def)`** | Tree (Sup.) | 0.8410 / 0.8270 / 27/30 | 0.2758 / +59.4% / 7/8 | 0.4266 / 0.3792 / 13/13 |
| **`EBM (def)`** | Tree/GAM (Sup.) | 0.8465 / 0.8270 / 29/30 | 0.2757 / +59.7% / 7/8 | 0.4470 / 0.4012 / 13/13 |
| **`RandomForest (def)`** | Tree (Sup.) | 0.8289 / 0.8230 / 26/30 | 0.3183 / +50.5% / 7/8 | 0.4455 / 0.4016 / 13/13 |
| **`LinearModel (def)`** | Linear (Sup.) | 0.8168 / 0.7945 / 28/30 | 0.3967 / +30.6% / 7/8 | 0.6245 / 0.6023 / 12/13 |
| *Trivial Prior / Mean Baseline* | *Baseline* | *0.5000 / 0.5000 / 0/30* | *0.8356 / 0.0% / 0/8* | *1.0000 / 1.0000 / 0/13* |
| **`Mammoth-1`** | **Decision (Zero-Shot)** | **0.6668** / 0.6770 / 13/30 | **1.1102** / −84.5% / 3/8 | 1.2345 / 1.1586 / 2/13 |
| **`H2O-31B`** | **Decision (Zero-Shot)** | 0.6614 / **0.7050** / **16/30** | 1.1440 / −89.7% / 3/8 | **1.1016 / 1.0210** / **3/13** |
| **`Jeff-1.1-Medium`** *(48 ds)* | Decision (Zero-Shot) | 0.6523 / 0.6610 / 10/29 | 1.1477 / −26.8% / 2/7 | 1.4013 / 1.3393 / 2/12 |
| **`GLiDE-v1.2`** | Decision (Zero-Shot) | 0.6478 / 0.6565 / 11/30 | 1.1785 / −106.2% / 1/8 | 1.1058 / 1.0516 / **3/13** |
| **`StartLux-27B`** | Decision (Zero-Shot) | 0.6443 / 0.6510 / 13/30 | 1.1287 / −89.1% / 1/8 | 1.2518 / 1.1762 / 2/13 |
| **`Jev-1.14.0`** | Decision (Zero-Shot) | 0.6367 / 0.6280 / 9/30 | 1.2906 / −99.4% / 2/8 | 1.2055 / 1.1223 / **3/13** |

#### Table 8: Multi-Split Verification (All 816 Official Splits) & 51-Dataset Head-to-Head Win Rates

| Comparison / Multi-Split Scope | Binary AUC ↑ | Multiclass LL ↓ | Reg. RMSE Ratio (Mean / GMean) ↓ | `H2O-31B` Wins (`r0f0`) | `Mammoth-1` Wins (`r0f0`) |
|---|---:|---:|---:|---:|---:|
| **`TabPFN-v2.6 (def)`** *(816 splits)* | **0.8545** | 0.2467 | 0.3964 / 0.3484 | **0 / 51** | **0 / 51** |
| **`TabICLv2 (def)`** *(816 splits)* | 0.8543 | 0.2486 | 0.3986 / 0.3482 | **0 / 51** | **0 / 51** |
| **`RealTabPFN-v2.5 (t+e)`** *(816 splits)* | 0.8530 | **0.2452** | **0.3961 / 0.3461** | **0 / 51** | **0 / 51** |
| **`CatBoost (t+e)`** *(816 splits)* | 0.8497 | 0.2593 | 0.4111 / 0.3644 | **0 / 51** | **1 / 51** (`blood-transfusion`) |
| **`LightGBM (def)`** *(816 splits)* | 0.8407 | 0.2786 | 0.4253 / 0.3794 | **2 / 51** (`diabetes`, `blood-transfusion`) | **2 / 51** (`diabetes`, `blood-transfusion`) |
| **`RandomForest (def)`** *(816 splits)* | 0.8283 | 0.3249 | 0.4449 / 0.4025 | **2 / 51** (`diabetes`, `blood-transfusion`) | **3 / 51** (`+Diabetes130US`) |
| **`LinearModel (def)`** *(816 splits)* | 0.8173 | 0.3959 | 0.6295 / 0.6089 | **3 / 51** (`diabetes`, `churn`, `healthcare_ins`) | **1 / 51** (`diabetes`) |
| **`H2O-31B`** *(816 splits, zero-shot)* | 0.6626 | 1.1415 | 1.1878 / 1.0774 | — | — |
| **`Jev-1.14.0`** *(816 splits, zero-shot)* | 0.6385 | 1.7182 | 1.2980 / 1.1930 | — | — |

**Key Part II Takeaways:**
- **An enormous zero-shot vs. supervised gap persists across all 51 datasets:** Even the best specialized decision models trail supervised TFMs (`TabPFN-v2.6`, `RealTabPFN-v2.5`, `TabICLv2`) and tuned GBDTs (`CatBoost`, `LightGBM`, `XGBoost`) by **~19 ROC AUC points** in binary classification, **~4.6× Log Loss** in multiclass classification, and **~3.0× geometric-mean RMSE ratio** in regression. Even a simple default linear model (`LR`) beats `H2O-31B` on **48/51 datasets** and `Mammoth-1` on **50/51 datasets**.
- **Single-split `r0f0` faithfully mirrors full 816-split dynamics:** Across every supervised baseline (`TabPFN-v2.6`, `CatBoost`, `LightGBM`, `LR`) and full multi-split decision model (`H2O-31B`, `Jev-1.14.0`), `r0f0` means agree with 816-split dataset-macro means to within `0.002` AUC and `0.01` Log Loss (with Jev's 816-split Log Loss inflated to `1.718` by repeat-level `website_phishing` blowups).
- **Zero-shot decision models only compete when $n_{\text{train}} = 0$:** Their isolated head-to-head wins over supervised `LightGBM (def)` or `LR (def)` occur exclusively on tiny, classic clinical/consumer benchmarks (`blood-transfusion-service-center`, `diabetes`, `healthcare_insurance_expenses`, `churn`) where strong domain priors compensate for small training sets.

---

## 5. Part III: Cross-Paradigm Synthesis, Failure Modes, and Scientific Caveats

### 5.1 Four-Paradigm Synthesis on Core-23

Putting all four paradigms on the exact same Core-23 roster (Figure 3 and Table 9) reveals a striking three-tier hierarchy:
1. **Tier 1 — Supervised TFMs & GBDTs:** `TabPFN-v2.6` / `RealTabPFN-v2.5` / `TabICLv2` (Binary AUC `0.871–0.873`, Reg GMean Ratio `0.282–0.289`) narrowly ahead of `CatBoost` / `LightGBM` / `XGBoost` (`0.861–0.868`, `0.302–0.319`).
2. **Tier 2 — Leading Zero-Shot Frontier LLM & Supervised Linear Baseline:** `GPT-6-Astra` (Binary AUC **0.783**, Reg GMean Ratio **0.443**) sits cleanly between supervised `LinearModel` (`0.837`, `0.553`—beating it on regression, trailing on binary) and all other zero-shot models.
3. **Tier 3 — Other Frontier LLMs & Specialized Zero-Shot Decision Models:** `Gemini-4-Argon-Low` (`0.667`, `0.665`—notably ahead of decision models on regression!), `Mammoth-1` (`0.683`, `1.160`), `H2O-31B` (`0.653`, `1.080`), `GLiDE-v1.2` (`0.644`, `1.032`), `Claude-Opus-5.5` (`0.645`, `1.097`), `Jev-1.14.0` (`0.635`, `1.140`), `StartLux-27B` (`0.617`, `1.226`), and `Jeff-1.1-Medium` (`0.645`, `1.395`).

![Part III: Cross-Paradigm Synthesis on Core-23](figures/fig3_part3_cross_paradigm_core23.png)

#### Table 9: Pairwise Head-to-Head of `GPT-6-Astra` vs. All Six Zero-Shot Decision Models (17 Core-23 Official Tasks)

| Zero-Shot Decision Model | Binary AUC Wins (`GPT-6-Astra` vs. Peer) | Binary Wilcoxon $p$ | Reg. RMSE Ratio Wins (`GPT-6-Astra` vs. Peer) | Reg. Wilcoxon $p$ | Pooled Total Wins | Exact Sign $p$ |
|---|---:|---:|---:|---:|---:|---:|
| vs. **`H2O-31B`** | **9 / 10** *(only loss: `credit_card` 0.707 vs 0.742)* | 0.0195 | **7 / 7** | 0.0156 | **16 / 17** | 0.0003 |
| vs. **`Mammoth-1`** | **10 / 10** | 0.0020 | **6 / 7** *(only loss: `Food_Delivery`)* | 0.0312 | **16 / 17** | 0.0003 |
| vs. **`StartLux-27B`** | **10 / 10** | 0.0020 | **6 / 7** *(only loss: `Food_Delivery`)* | 0.0312 | **16 / 17** | 0.0003 |
| vs. **`GLiDE-v1.2`** | **10 / 10** | 0.0020 | **6 / 7** *(only loss: `Food_Delivery`)* | 0.0312 | **16 / 17** | 0.0003 |
| vs. **`Jev-1.14.0`** | **10 / 10** | 0.0020 | **6 / 7** *(only loss: `Food_Delivery`)* | 0.0312 | **16 / 17** | 0.0003 |
| vs. **`Jeff-1.1-Medium`** | **10 / 10** | 0.0020 | **7 / 7** | 0.0156 | **17 / 17** | $< 0.0001$ |

### 5.2 Why `GPT-6-Astra` (and `Gemini-4-Argon-Low` on Regression) Leapfrog Decision Models

Two mechanisms explain why frontier LLMs dramatically outperform specialized zero-shot decision models—especially on regression, where `GPT-6-Astra` (`0.443` gmean) and even `Gemini-4-Argon-Low` (`0.665` gmean) crush every decision model (`1.032–1.395`):
1. **Direct numeric estimation eliminates `regression-v2` linear-anchor compression:** Decision models are restricted to choosing weights over 10 evenly spaced anchors across `[train_min, train_max]`. On skewed or heavy-tailed targets (`houses`, `superconductivity`, `Another-Dataset-on-used-Fiat-500`), linear anchors misplace mass near the range midpoint, yielding severe systematic bias (e.g., `houses` RMSE ratio `1.509–2.278` across all 6 decision models). By contrast, LLMs emit direct continuous point estimates in native units (`houses` RMSE ratio **0.431** for `GPT-6-Astra`, **0.637** for `Gemini-4-Argon-Low`), while also outputting well-calibrated 80% uncertainty bounds.
2. **Multi-step world-knowledge reasoning vs. single-pass classification heads:** On complex domain-reasoning tables (`SDSS17` astronomical photometry, `splice` molecular genetics, `E-CommereShippingData` discount-weight heuristics, `taiwanese_bankruptcy` 94 financial ratios), `GPT-6-Astra`'s reasoning capacity synthesizes multi-feature interactions that smaller 4B–31B decision models miss or even invert (e.g., `H2O-31B` inverts `E-CommereShippingData` to `0.345` AUC, whereas `GPT-6-Astra` reaches `0.751`).

### 5.3 Semantic-vs.-Opaque Regime Stratification

To diagnose *when* zero-shot LLMs succeed vs. fail, we stratify Core-23 into three semantic regimes (Table 10 and Figure 4):

![Semantic-vs.-Opaque Failure Modes & Four-Paradigm Regression Profile](figures/fig4_semantic_vs_opaque_and_regression.png)

#### Table 10: Core-23 Performance Stratified by Feature Semantic Transparency (`max1000`)

| Semantic Regime (Core-23 Datasets) | Task Split | `GPT-6-Astra` | `Gemini-4-Argon` | `Claude-Opus-5.5` | `HistGBDT` (Sup.) | `GPT-6` / `HistGBDT` Retention |
|---|---|---:|---:|---:|---:|---:|
| **High-Semantic Consumer / Clinical / Finance** *(15 ds)* | Cls Mean MCC (10 ds) | **0.426** | 0.292 | 0.246 | 0.469 | **90.9%** |
| *(diabetes, Marketing, online_shoppers, coupon, shipping, credit_card, Diabetes130US, tw_bankruptcy, maternal_health, students_dropout; reg: healthcare, diamonds, houses, Fiat-500, Food_Delivery)* | Reg Mean NRMSE (5 ds) | **0.481** | 0.588 | 0.933 | 0.432 | *(+0.049 NRMSE gap)* |
| **Domain-Technical / Coded / Physics** *(6 ds)* | Cls Mean MCC (4 ds) | **0.623** | 0.134 | 0.126 | 0.851 | **73.2%** |
| *(SDSS17, splice, MIC, anneal; reg: airfoil_self_noise, superconductivity)* | Reg Mean NRMSE (2 ds) | **0.583** | 1.165 | 2.696 | 0.279 | *(+0.304 NRMSE gap)* |
| **Opaque / Anonymized Headers (`sem = 0.00`)** *(2 ds)* | Cls Mean MCC (2 ds) | **0.202** | −0.001 | −0.003 | 0.796 | **25.4%** |
| *(hazelnut-spread-contaminant-detection, APSFailure)* | — | — | — | — | — | — |

The gradient is stark: on **High-Semantic** tables, `GPT-6-Astra` retains **90.9%** of supervised `HistGBDT` classification MCC (`0.426 vs. 0.469`) and lies within `0.049` NRMSE of `HistGBDT` on regression (`0.481 vs. 0.432`). On **Domain-Technical / Physics** tables, `GPT-6-Astra` retains strong classification performance (`0.623` via `SDSS17`/`splice`, collapsing only on coded metallurgy `anneal` at `0.165 vs. 0.975`), while physics regression doubles `HistGBDT`'s error (`0.583 vs. 0.279`) and completely breaks `Gemini` (`1.165`) and `Claude` (`2.696`). On **Opaque (`sem=0%`)** tables, `Gemini` and `Claude` drop to literal chance (`−0.001` and `−0.003` MCC), and `GPT-6-Astra` drops to **−0.011** on `hazelnut-spread` (vs. `HistGBDT` **0.829**, `TabICLv2` AUC **0.993**).

### 5.4 Pretraining Familiarity & Benchmark Contamination Audit

A rigorous academic interpretation **must** confront an extraordinary anomaly in our data:
1. **Why did zero-shot `GPT-6-Astra` beat state-of-the-art supervised `TabPFN-v2.6` by 21% on `healthcare_insurance_expenses` (`0.277 vs. 0.349` RMSE ratio)?** The Kaggle Medical Cost Personal Dataset (`1,338` rows) is one of the most widely reproduced tabular tutorials on the public web, with exact piecewise-linear pricing mechanics (age × smoker × BMI ≥ 30 jumps). Zero-shot beating a supervised TFM trained on 892 labeled rows from the exact same distribution is strong circumstantial evidence of **pretraining familiarity or partial dataset memorization**, not merely generic medical intuition.
2. **Why did `GPT-6-Astra` score `0.958` AUC (`0.415` MCC) on `APSFailure` despite `sem_ratio = 0.00` (170 anonymized sensor headers `aa_000..eg_000`), while scoring `0.506` AUC (`−0.011` MCC) on `hazelnut-spread` (also `sem_ratio = 0.00`)?** Two non-exclusive mechanisms apply: (a) **distributional anomaly cues**—in Scania APS truck sensor histograms, extreme order-of-magnitude spikes and structured `na` patterns correlate with mechanical failure even without column names (consistent with `Jeff-1.1-Medium` reaching `0.661` and `Mammoth-1` `0.624` on `APSFailure`), whereas `hazelnut-spread` features are standardized, symmetric numeric measurements with no univariate anomaly cue; and (b) **dataset recognition**—`APSFailure` (`aa_000..eg_000`) is a classic 2016 UCI/IDA competition benchmark widely documented in pretraining corpora, whereas `hazelnut-spread-contaminant-detection` is a far more recent and obscure benchmark.
3. **Classic UCI/Kaggle benchmarks vs. fresh operational tables:** Similarly, `GPT-6-Astra`'s near-supervised parity on `SDSS17` (`MCC 0.946`), `splice` (`0.936`), `diamonds` (`NRMSE 0.175`), `houses` (`0.431`), and `diabetes` (`AUC 0.857`) occurs on canonical public datasets, whereas on `Food_Delivery_Time` (a noisier modern dataset), `GPT-6-Astra` fails the mean baseline (`1.087`) while `TabPFN-v2.6` reaches `0.787`.

Accordingly, our Core-23 zero-shot LLM results should be interpreted as an **upper bound on real-world cold-start performance for familiar domains**, while `hazelnut-spread`, `anneal`, `Food_Delivery_Time`, and `airfoil_self_noise` reflect realistic zero-shot behavior on private, proprietary, or newly collected enterprise tables.

### 5.5 Operational Cost, Latency, and Practical Deployment Implications

| Criterion | Supervised TFMs (`TabPFN-v2.6` / `TabICLv2`) | Supervised Trees (`CatBoost` / `LightGBM`) | Zero-Shot Decision Models (`H2O-31B` / `Mammoth-1`) | Zero-Shot Frontier LLMs (`GPT-6-Astra`) |
|---|---|---|---|---|
| **Labeled Data Required** | $\ge 50\text{–}100$ rows (in-context) | $\ge 100\text{–}1,000$ rows | **$0$ rows** | **$0$ rows** |
| **Inference Latency / 1k Rows** | **< 1–5 s** (GPU) | **< 0.1 s** (CPU) | ~5–15 min (local 1× GPU) | **~15–25 min** (@ concurrency 8; API rate-limited) |
| **Predictive Accuracy (51 / 23 ds)** | **State-of-the-art** | **Near-SOTA** | Weak (often below trivial prior/mean) | Strong on high-semantic; fails opaque/coded |
| **Schema / API Reliability** | Deterministic numeric tensors | Deterministic numeric tensors | High (local), context-capped at $p > 1,000$ | Vulnerable to relay 429 concurrency caps & occasional prose refusals (Claude) |
| **Recommended Use Case** | Default choice whenever labeled data exists | Default choice for large-scale / CPU production | Legacy baseline; superseded by frontier LLMs | **True cold-start ($n_{\text{train}} = 0$)** on small, semantically rich tables; weak-label bootstrapping |

---

## 6. Limitations, Threats to Validity, and Future Work

1. **Single-split (`r0f0`) & `max-rows=1000` scope for LLMs:** Frontier LLMs were evaluated on `r0f0` with stratified `max-rows=1000` across Core-23 rather than all 816 TabArena splits. While our fidelity audits show `< 0.025` median deviation against full `r0f0` and full 816-split TabArena checks confirm `r0f0` stability, rare-event binary tables (`taiwanese_bankruptcy`, `APSFailure`) carry higher sampling variance at $n = 1,000$.
2. **Absence of probability-free metrics in official TabArena TFM artifacts:** Official TabArena-v0.1 S3 repositories publish split-level primary `metric_error` (`ROC AUC`, `Log Loss`, `RMSE`) without raw test-row predictions, preventing exact `MCC` / `Macro-MRR` / `80% interval` computation for `TabPFN-v2.6` and `TabICLv2`. We mitigated this by (a) fitting exact local `scikit-learn` tree and linear models on the exact `max1000` rows for probability-free parity, and (b) comparing LLMs against official TFMs on exact `ROC AUC` (auxiliary) and `RMSE Ratio`.
3. **Relay infrastructure heterogeneity:** All three LLMs were accessed through a unified OpenAI-compatible API relay (`token-link.shop`), which introduced per-group concurrency caps (`HTTP 429`), variable hidden system-prompt token counts on some upstream channels, and dropped strict JSON schema enforcement for Claude.
4. **Priority Future Work:**
   - **Contamination-proof private/post-cutoff tabular benchmark:** Re-run `GPT-6-Astra`, `TabPFN-v2.6`, and `CatBoost` on newly released post-2026 tabular datasets and column-anonymization ablations (renaming `healthcare_insurance_expenses` and `diamonds` headers to `f1..fk`) to cleanly separate true semantic transfer from pretraining memorization.
   - **Few-shot ($k \in \{4, 16, 64\}$) crossover curve:** Measure the exact labeled-data sample size $k^*$ where supervised `TabPFN-v2.6` / `CatBoost` overtake zero-shot `GPT-6-Astra` on high-semantic tasks.
   - **Quantile-anchor redesign (`regression-v3`) for decision models:** Replace linear `[train_min, train_max]` anchors with quantile/log-spaced anchors to determine how much of the decision-model regression deficit is architectural vs. prompt-formulation artifact.

---

## 7. Conclusion

Our controlled, same-metric evaluation across TabArena-v0.1 establishes a clear empirical map of modern tabular prediction paradigms:
- **When labeled training data exists, supervised Tabular Foundation Models (`TabPFN-v2.6`, `RealTabPFN-v2.5`, `TabICLv2`) and GBDTs (`CatBoost`, `LightGBM`, `XGBoost`) remain undisputed leaders**—faster by orders of magnitude, immune to opaque headers, and decisively more accurate across binary, multiclass, and regression tasks.
- **In the strict zero-shot ($n_{\text{train}} = 0$) regime, frontier reasoning LLMs (`GPT-6-Astra`) have decisively surpassed specialized zero-shot decision models** (`16/17` to `17/17` wins across official metrics; 3× multiclass MCC; 2.4× lower regression error ratio with well-calibrated 80% prediction intervals), even matching or exceeding supervised linear regression on Core-23.
- **Yet zero-shot tabular capability remains fragile and uneven:** it varies dramatically across LLM families (`GPT-6-Astra` $\gg$ `Gemini-4-Argon-Low` $>$ `Claude-Opus-5.5`), degrades sharply from high-semantic (`90.9%` tree MCC retention) to opaque tables (`25.4%`), and exhibits clear signatures of pretraining familiarity on canonical public benchmarks. Consequently, zero-shot frontier LLMs are best deployed today as **cold-start predictors or weak-supervision generators** for semantically rich tables prior to transitioning to supervised TFMs or GBDTs as labeled data accrues.

---

### Reproducibility & Artifact Inventory

- **Report & Figures:** `reports/tabular-llm-decision-models-2026-12-10/report.md`, `figures/fig1_part1_llm_vs_trees_core23.png`, `figures/fig2_part2_decision_vs_tabarena_51.png`, `figures/fig3_part3_cross_paradigm_core23.png`, `figures/fig4_semantic_vs_opaque_and_regression.png`
- **LLM Max-1000 Runs (23/23 Complete):** `outputs/llm-subset-23-gpt-6-astra-max1000/`, `outputs/llm-subset-23-gemini-4-argon-low-max1000/`, `outputs/llm-subset-23-claude-opus-5-5-max1000/`
- **Decision-Model Source Artifacts (51/51 & 816 Splits):** `docs/results-summary-2026-12-06.md`, `docs/jev-current-split-metrics-2026-11-05.csv`, `outputs/full/`, `configs/regression-live/`
- **Core-23 Selection Specification:** `docs/subset-selection-23-2026-12-07.md`
- **Official Supervised Baselines:** TabArena-v0.1 via `TabArenaContext.load_results()` (`34,926` split-level records across 19 model families, 0 imputed rows for primary TFMs/Trees)
