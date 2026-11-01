**Jev 1.14.0: existing TabArena results — 30 October 2026**

Jev is modestly more confident on correct rows overall, but confidence is unreliable on several datasets. Its class probabilities have a pooled expected calibration error (ECE) of **5.54 percentage points**; measured separately per dataset and then averaged, ECE is **12.71 points**. These results do not support a broad claim that Jev is well calibrated on this benchmark.

This report includes only splits with a complete `result.json` and complete, valid row predictions. It covers **477 completed splits across 28 datasets**, out of 594 planned classification splits across 38 datasets. There are **1,332,203 test-row appearances**, representing **467,596 distinct (dataset, row-index) pairs**. Twenty-seven datasets have all their scheduled splits complete; `customer_satisfaction_in_airline` contributes only its three completed splits out of nine. Every unfinished, failed, or incomplete split is excluded, including its successful individual rows. Existing run files are untouched and no new inference requests were made.

The run uses zero-shot Jev with original feature names and class labels, without fitting parameters or sending labeled examples. The saved model identity is `jev-1.14.0`. The configuration supplies no dataset-specific instructions or semantic label descriptions; opaque labels can therefore limit interpretability. Results describe this integration and configuration.

**What TabArena measures**

| Task | Primary metric | Direction | Meaning |
|---|---|---|---|
| Binary classification | ROC AUC | Higher is better; 0.5 is chance ranking | How often a positive row ranks above a negative row |
| Multiclass classification | Log loss | Lower is better; optimum 0 | Negative log probability assigned to the true class; confident errors are heavily penalized |
| Regression | RMSE | Lower is better; optimum 0 | Root mean squared prediction error, in target units |

TabArena combines task scores into **Elo** for its main leaderboard ranking. It also reports normalized Score, Improvability, average/harmonic ranks, and training/prediction time. These comparisons require other methods evaluated on matching datasets. This report does not calculate an Elo rating or compare Jev against trained TabArena baselines. Regression results are outside this report's scope. [TabArena's official metric definitions](https://huggingface.co/spaces/TabArena/leaderboard/blob/main/website_texts.py).

The local AutoGluon scorer stores log loss as a *negative*, higher-is-better `score`; its `error` is positive log loss. All log losses below are positive and lower-is-better. Binary `error` is 1 − AUC. Accuracy and confidence diagnostics below supplement the official metrics.

**Performance on completed splits**

The equal-dataset mean ROC AUC is **0.6402** across 22 binary datasets. The equal-dataset mean log loss is **1.9854** across six multiclass datasets, with `website_phishing` contributing a particularly large loss. These are descriptive averages over available datasets, not official leaderboard aggregations. AUC and log loss are never averaged together.

Binary strengths include `diabetes` (AUC 0.8278), `qsar-biodeg` (0.8239), airline satisfaction (0.8026, partial split coverage), and Polish bankruptcy (0.7977). Five binary datasets have AUC below 0.5. Multiclass `website_phishing` performs especially poorly: log loss 6.6967, accuracy 48.09%, and mean maximum probability 83.92%.

Each metric is the mean ± sample standard deviation across completed splits. Standard deviations describe split variation, not confidence intervals. Accuracy pools row appearances within each dataset. “Majority” is the average observed test-set majority-class fraction: a descriptive imbalance reference, not a separately trained baseline. Jev's accuracy is below this reference on 21 of 28 datasets, despite useful AUC on some of them. This shows why ranking quality, a fixed argmax decision rule, and class imbalance must be assessed separately.

| Dataset | Complete / planned | Metric | Mean ± SD | Accuracy | Majority |
|---|---:|---|---:|---:|---:|
| Amazon_employee_access | 9/9 | AUC ↑ | 0.4948 ± 0.0127 | 94.13% | 94.21% |
| Bank_Customer_Churn | 9/9 | AUC ↑ | 0.6364 ± 0.0072 | 54.76% | 79.63% |
| Diabetes130US | 9/9 | AUC ↑ | 0.6018 ± 0.0068 | 71.10% | 91.20% |
| E-CommereShippingData | 9/9 | AUC ↑ | 0.4786 ± 0.0082 | 59.46% | 59.67% |
| Fitness_Club | 30/30 | AUC ↑ | 0.6615 ± 0.0242 | 54.98% | 69.73% |
| HR_Analytics_Job_Change_of_Data_Scientists | 9/9 | AUC ↑ | 0.5448 ± 0.0045 | 57.44% | 75.07% |
| Is-this-a-good-customer | 30/30 | AUC ↑ | 0.5980 ± 0.0273 | 84.10% | 88.62% |
| Marketing_Campaign | 30/30 | AUC ↑ | 0.7841 ± 0.0211 | 85.82% | 85.09% |
| SDSS17 | 9/9 | Log loss ↓ | 0.8858 ± 0.0628 | 50.94% | 61.00% |
| anneal | 30/30 | Log loss ↓ | 1.5042 ± 0.1300 | 37.61% | 76.17% |
| bank-marketing | 9/9 | AUC ↑ | 0.6453 ± 0.0067 | 88.69% | 88.30% |
| blood-transfusion-service-center | 30/30 | AUC ↑ | 0.7199 ± 0.0382 | 43.32% | 76.20% |
| churn | 9/9 | AUC ↑ | 0.6265 ± 0.0117 | 76.14% | 85.86% |
| coil2000_insurance_policies | 9/9 | AUC ↑ | 0.4775 ± 0.0089 | 94.03% | 94.03% |
| credit-g | 30/30 | AUC ↑ | 0.5093 ± 0.0283 | 48.21% | 70.00% |
| credit_card_clients_default | 9/9 | AUC ↑ | 0.6800 ± 0.0064 | 49.80% | 77.88% |
| customer_satisfaction_in_airline | 3/9 | AUC ↑ | 0.8026 ± 0.0051 | 72.40% | 54.73% |
| diabetes | 30/30 | AUC ↑ | 0.8278 ± 0.0234 | 64.61% | 65.10% |
| hazelnut-spread-contaminant-detection | 30/30 | AUC ↑ | 0.4817 ± 0.0281 | 50.02% | 50.00% |
| heloc | 9/9 | AUC ↑ | 0.5863 ± 0.0135 | 51.59% | 52.19% |
| in_vehicle_coupon_recommendation | 9/9 | AUC ↑ | 0.6040 ± 0.0119 | 54.69% | 56.84% |
| maternal_health_risk | 30/30 | Log loss ↓ | 0.9299 ± 0.0413 | 57.10% | 40.04% |
| polish_companies_bankruptcy | 9/9 | AUC ↑ | 0.7977 ± 0.0148 | 76.11% | 93.06% |
| qsar-biodeg | 30/30 | AUC ↑ | 0.8239 ± 0.0200 | 63.68% | 66.32% |
| seismic-bumps | 9/9 | AUC ↑ | 0.7023 ± 0.0375 | 60.14% | 93.42% |
| splice | 9/9 | Log loss ↓ | 1.1127 ± 0.0041 | 25.62% | 51.88% |
| students_dropout_and_academic_success | 9/9 | Log loss ↓ | 0.7832 ± 0.0299 | 69.56% | 49.93% |
| website_phishing | 30/30 | Log loss ↓ | 6.6967 ± 2.3405 | 48.09% | 51.88% |

**Does confidence distinguish correct from incorrect rows?**

Yes on average, with modest discrimination. Define correctness as whether the probability-argmax prediction matches the true label. **Correctness AUROC** uses that binary correctness indicator as its target and confidence as its score: 0.5 means no useful ranking, 1 means perfect ranking, and below 0.5 means wrong predictions tend to receive higher scores. This is distinct from TabArena's binary class ROC AUC.

| Signal | Mean on correct rows | Mean on incorrect rows | Pooled correctness AUROC | Mean per-dataset AUROC |
|---|---:|---:|---:|---:|
| Maximum class probability | 0.6596 | 0.5983 | 0.6139 | 0.5590 |
| API `confidence` | 0.3572 | 0.2744 | 0.5777 | 0.5591 |

The API sometimes chooses a different label from probability argmax: **11,441 row appearances (0.86%)**. For completeness, measuring API confidence against correctness of its *own* selected label gives AUROC **0.5820**, with confidence **0.3583** on correct choices and **0.2727** on wrong choices. Its own-choice accuracy is **66.46%**, versus **66.65%** for evaluated argmax predictions. All API confidences are present.

TypeSafe defines `confidence` as a statistic of distribution concentration, **not a probability of correctness**. Consequently its numerical value should not be compared directly with accuracy to diagnose calibration. The calibration analysis below uses the maximum class probability for the evaluated argmax prediction. [TypeSafe confidence documentation](https://docs.typesafe.ai/confidence).

**Are the class probabilities calibrated?**

Calibration asks a stronger question than confidence ranking: among predictions assigned probability 0.8, are approximately 80% correct? I measure top-label **expected calibration error** by dividing [0, 1] into 10 equal-width bins and taking the row-weighted average absolute difference between mean maximum probability and observed accuracy in each bin. Bins include the lower endpoint and exclude the upper endpoint, except that probability 1 belongs to the last bin. Zero ECE is ideal. ECE depends on binning and finite sample size. [Guo et al., calibration and ECE](https://proceedings.mlr.press/v70/guo17a.html).

| Quantity | All completed row appearances | Equal-dataset average | Completed splits in repeat 0 only |
|---|---:|---:|---:|
| Accuracy | 66.65% | 62.29% | 65.83% |
| Mean maximum probability | 63.92% | 64.29% | 64.79% |
| Signed probability − accuracy gap | −2.73 points | +2.00 points | −1.04 points |
| ECE, 10 bins | 5.54 points | 12.71 points | 6.58 points |
| Correctness AUROC, max probability | 0.6139 | 0.5590 | 0.6113 |
| Correctness Brier score | 0.2165 | 0.2280 | 0.2183 |

The correctness Brier score is mean `(maximum probability − correctness)^2`, with lower values better. It measures probabilistic quality and also depends on discrimination and underlying difficulty; it is not a pure calibration metric. The CSV files separately include a full-class Brier score, using the unhalved sum over classes, which has a different scale. [Scikit-learn on scoring-rule decomposition and calibration](https://scikit-learn.org/stable/modules/calibration.html).

The pooled average is mildly underconfident, but that small signed gap hides substantial local errors. With 5 and 20 bins the pooled ECE is **4.84** and **5.76** points respectively; the equal-dataset averages are **11.99** and **12.90** points. The broad conclusion survives these bin choices. In the highest probability bin [0.9, 1.0], mean probability is **93.69%**, but accuracy is **84.98%** across 79,772 appearances: an **8.70-point overconfidence gap**.

Pooling weights large datasets and datasets with more completed repeats more heavily. Overconfidence and underconfidence on different datasets can cancel inside a pooled bin. That is why the per-dataset results matter:

| Dataset | Mean max probability | Accuracy | ECE, points ↓ | Correctness AUROC: max probability | Correctness AUROC: API confidence |
|---|---:|---:|---:|---:|---:|
| Amazon_employee_access | 53.24% | 94.13% | 40.94 | 0.4951 | 0.4951 |
| Bank_Customer_Churn | 70.90% | 54.76% | 16.24 | 0.5882 | 0.5882 |
| Diabetes130US | 62.95% | 71.10% | 8.14 | 0.6630 | 0.6630 |
| E-CommereShippingData | 61.57% | 59.46% | 5.60 | 0.4828 | 0.4828 |
| Fitness_Club | 55.05% | 54.98% | 3.40 | 0.5793 | 0.5793 |
| HR_Analytics_Job_Change_of_Data_Scientists | 55.18% | 57.44% | 2.25 | 0.5650 | 0.5650 |
| Is-this-a-good-customer | 64.19% | 84.10% | 19.91 | 0.6976 | 0.6976 |
| Marketing_Campaign | 68.38% | 85.82% | 17.44 | 0.7479 | 0.7479 |
| SDSS17 | 52.66% | 50.94% | 20.36 | 0.4602 | 0.4604 |
| anneal | 31.42% | 37.61% | 7.82 | 0.4842 | 0.4844 |
| bank-marketing | 81.35% | 88.69% | 7.41 | 0.6303 | 0.6303 |
| blood-transfusion-service-center | 60.14% | 43.32% | 16.82 | 0.4746 | 0.4746 |
| churn | 65.02% | 76.14% | 11.12 | 0.6697 | 0.6697 |
| coil2000_insurance_policies | 82.90% | 94.03% | 11.13 | 0.4775 | 0.4775 |
| credit-g | 70.21% | 48.21% | 22.00 | 0.6129 | 0.6129 |
| credit_card_clients_default | 63.58% | 49.80% | 14.86 | 0.4284 | 0.4284 |
| customer_satisfaction_in_airline | 75.65% | 72.40% | 3.26 | 0.6699 | 0.6699 |
| diabetes | 77.08% | 64.61% | 12.47 | 0.6010 | 0.6010 |
| hazelnut-spread-contaminant-detection | 56.59% | 50.02% | 6.57 | 0.4899 | 0.4899 |
| heloc | 66.60% | 51.59% | 15.01 | 0.5971 | 0.5971 |
| in_vehicle_coupon_recommendation | 54.96% | 54.69% | 0.32 | 0.5209 | 0.5209 |
| maternal_health_risk | 65.92% | 57.10% | 9.64 | 0.6163 | 0.6163 |
| polish_companies_bankruptcy | 83.58% | 76.11% | 8.03 | 0.6648 | 0.6648 |
| qsar-biodeg | 66.64% | 63.68% | 3.35 | 0.6238 | 0.6238 |
| seismic-bumps | 70.73% | 60.14% | 15.73 | 0.3477 | 0.3477 |
| splice | 36.80% | 25.62% | 11.18 | 0.4534 | 0.4536 |
| students_dropout_and_academic_success | 62.81% | 69.56% | 7.99 | 0.7420 | 0.7423 |
| website_phishing | 83.92% | 48.09% | 36.94 | 0.2698 | 0.2698 |

The strongest warning is `website_phishing`: **36.94-point ECE** and **0.2698 correctness AUROC** from maximum probability. Its confidence is higher on wrong rows. `Amazon_employee_access` has **40.94-point ECE** in the opposite direction: 53.24% mean maximum probability versus 94.13% accuracy, so it is severely underconfident despite high accuracy driven by class imbalance. `seismic-bumps` also reverses confidence ranking (AUROC 0.3477). Maximum-probability correctness AUROC exceeds 0.5 on only **17 of 28 datasets**.

Conversely, `in_vehicle_coupon_recommendation` has just **0.32-point ECE**, yet correctness AUROC is only **0.5209**. An almost constant probability near the overall accuracy can be calibrated while doing little to identify which individual rows will be wrong. Calibration and useful confidence ranking are separate properties.

![Reliability and confidence distributions](calibration.png)

Repeated outer splits reuse rows, and some predictions also come from cache. Therefore the 1.33 million appearances are not independent observations. No row-independent significance tests or confidence intervals are claimed. Restricting to completed repeat-0 splits gives 409,772 appearances with no repeated row indices within a dataset; its AUROC and ECE support the same broad conclusion, though this subset has a different dataset weighting and excludes incomplete folds. Completion-based selection also limits generalization to the whole benchmark. Top-label ECE does not establish calibration of every individual class probability.

**Interpretation and reproducibility**

Jev has some useful class-ranking ability and its confidence has a weak positive relationship with correctness overall. Probability calibration varies too much by dataset to rely on a global confidence threshold. The numerical API confidence field should be used as a ranking/gating signal, not an accuracy estimate. Any future recalibration or confidence threshold selection should use separate held-out calibration data and be evaluated on untouched test data; this report makes no fitted calibration changes.

The analysis checked every included split's row order against cached official OpenML test indices, aligned cached target labels with the saved class ordering, validated complete probability arrays and argmax predictions, and independently recomputed every official score (including AutoGluon's negative-log-loss sign convention). All 477 splits passed those checks.

Regenerate the metrics and chart offline from the repository root:

```sh
.venv/bin/python scripts/report_existing_results.py
```

The script reads `outputs/full` plus `~/.cache/openml/org/openml/www` and writes only this report directory. Alternative paths are available through `--run`, `--openml-cache`, and `--out`.

Supporting files: [dataset metrics](dataset_metrics.csv), [split metrics](split_metrics.csv), [aggregate JSON](summary.json), [probability reliability bins](prob_reliability.csv), and [API confidence versus own-choice accuracy bins](api_reliability.csv). The last file is a descriptive concentration/accuracy relationship, not a probability calibration assessment. The Markdown narrative is a written interpretation of these generated artifacts.
