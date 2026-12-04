# Results summary

All numbers below were computed by `notebooks/project.ipynb` and are also stored in
`results/metrics.csv`, `results/key_numbers.json` and the other CSV files in `results/`.

## Setup in one paragraph

We took 50,000 FDA CAERS rows and collapsed them to **38,987 reports** (one per `report_id`,
keeping the Suspect product). We removed **34 symptom terms that leak the target** (e.g. DEATH,
HOSPITALISATION, INTENSIVE CARE, INTUBATION; the full list is in `results/leak_scan.csv`). We split
by year: **train ≤ 2014 (25,876 reports), validation 2015 (4,662), test 2016–17 (8,449)**. We
compare a prior baseline, a one-hot + logistic regression (LogReg) baseline, and a neural network (NN,
MLP) on SapBERT symptom embeddings + MiniLM product embeddings + tabular features.

## Labels kept

All 8 candidate labels have at least 200 positives in train, so **none was dropped**:

| Label | Train positives | Test positives |
|---|---:|---:|
| HEALTH_CARE_VISIT (visited a health care provider) | 4,476 | 2,734 |
| ER_VISIT | 3,594 | 851 |
| HOSPITALIZATION | 4,095 | 1,144 |
| LIFE_THREATENING | 1,551 | 250 |
| DEATH | 382 | 495 |
| DISABILITY | 491 | 308 |
| REQ_INTERVENTION (required intervention to prevent permanent impairment) | 1,045 | 114 |
| ANY_SERIOUS (derived) | 6,099 | 2,106 |

Caveat: REQ_INTERVENTION has only 59 positives in the validation year, so its validation AUC is noisy.

## Final model choices (all made on validation 2015)

| Choice | Options tried | Chosen | Why |
|---|---|---|---|
| Symptom pooling | mean, mean + max | **mean** (val 0.769 vs 0.767) | practically tied; mean is simpler and half the size |
| Hidden sizes | (256,64), (512,128) | **(512,128)** | best mean val macro-AUC over 3 seeds |
| Dropout | 0.2, 0.3, 0.5 | **0.3** | " |
| Learning rate | 1e-3, 3e-4 | **3e-4** | " |
| ANY_SERIOUS threshold | 0.05–0.95 | LogReg 0.39, NN 0.42 | maximise F1 on validation |

All 12 hyperparameter settings scored between 0.764 and 0.772 on validation (`hparam_search.csv`),
so the result does not depend on lucky tuning.

## Test results (2016–17)

### Per label

| Label | ROC-AUC LogReg | ROC-AUC NN | PR-AUC Prior | PR-AUC LogReg | PR-AUC NN |
|---|---:|---:|---:|---:|---:|
| HEALTH_CARE_VISIT | **0.639** | 0.635 | 0.324 | **0.433** | 0.424 |
| ER_VISIT | 0.802 | **0.845** | 0.101 | **0.364** | 0.357 |
| HOSPITALIZATION | 0.807 | **0.817** | 0.135 | 0.431 | 0.431 |
| LIFE_THREATENING | 0.865 | **0.869** | 0.030 | 0.183 | **0.219** |
| DEATH | 0.693 | **0.873** | 0.059 | 0.098 | **0.237** |
| DISABILITY | **0.677** | 0.597 | 0.036 | 0.074 | **0.076** |
| REQ_INTERVENTION | 0.689 | **0.748** | 0.013 | 0.051 | **0.087** |
| ANY_SERIOUS | 0.720 | **0.728** | 0.249 | 0.465 | **0.482** |
| **Macro average** | 0.737 | **0.764** | 0.118 | 0.262 | **0.289** |

The prior baseline has ROC-AUC 0.500 on every label by construction. Its PR-AUC equals the positive rate.

### Ablations (what each NN input contributes)

| Model | Val macro-AUC (3-seed mean) | Test macro-AUC |
|---|---:|---:|
| LogReg baseline | 0.730 | 0.737 |
| NN (a) symptom embeddings only | 0.729 | 0.727 |
| NN (b) + product embeddings | 0.755 | 0.733 |
| NN (c) + tabular features (**final model**) | 0.772 | **0.764** |
| NN (d) symptoms + tabular, no product (same information as LogReg) | 0.757 | 0.761 |

- **Symptom embeddings alone** are about as good as the full LogReg baseline (0.727 vs 0.737 on
  test), even though LogReg also sees age, gender and category.
- **Tabular features** (age, gender, category, number of products and symptoms) add the most (+0.03).
- **Product embeddings** helped on validation (+0.025) but barely on test (+0.003, (c) vs. (d)).
  Products change over the years, so knowledge about specific products transfers poorly to the future.
- **(d) vs. LogReg** is the fair comparison (same information, different representation and model).
  The NN still wins by +0.025 macro-AUC.

### Rare-symptom analysis (core test of the hypothesis)

A test report is "rare" if it contains at least one symptom seen in fewer than 20 training reports.
That covers 3,895 of 8,449 test reports (46%). Many of these are the 1,769 ovarian-cancer (talc)
reports. OVARIAN CANCER appears in only 11 training reports but in 1,769 test reports.

| Group | n | LogReg macro-AUC | NN macro-AUC | NN − LogReg [95% bootstrap CI] |
|---|---:|---:|---:|---|
| All test reports | 8,449 | 0.737 | 0.764 | **+0.027 [+0.018, +0.037]** |
| Rare / unseen symptom | 3,895 | 0.712 | 0.750 | **+0.038 [+0.022, +0.054]** |
| Common symptoms only | 4,554 | 0.762 | 0.764 | +0.001 [−0.011, +0.016] (n.s.) |
| Rare, excluding ovarian cancer | 2,126 | 0.687 | 0.743 | **+0.055 [+0.036, +0.074]** |

For ANY_SERIOUS alone, NN − LogReg = +0.008 [−0.002, +0.018] on all test reports. That gap is
**not significant**. It becomes significant only for the rare group without ovarian cancer:
+0.026 [+0.004, +0.047].

DEATH: the NN's large gain (0.693 → 0.873) is not only the ovarian-cancer wave. Without those
reports, DEATH AUC is still 0.814 (LogReg) vs 0.881 (NN), and macro-AUC is 0.741 vs 0.766
(`death_ovarian_check.csv`).

### ANY_SERIOUS as a triage decision (threshold chosen on validation)

| | Threshold | Precision | Recall | F1 | Flagged share of reports |
|---|---:|---:|---:|---:|---:|
| LogReg | 0.39 | 0.387 | 0.694 | 0.497 | 44.7% |
| NN | 0.42 | 0.406 | 0.651 | 0.500 | 39.9% |

At their validation-chosen thresholds, both models catch about two-thirds of serious reports while
flagging about 40–45% of all reports. Serious reports are 25% of the test set, so a reviewer who works
through the flagged reports first finds serious cases about 1.6× as often as by random order.

### Interpretation (LogReg coefficients for ANY_SERIOUS)

The strongest risk-raising features are severe clinical terms: necrotising colitis, cardiac arrest,
botulism, pancreatitis, shock, anaphylactic reaction, myocardial infarction, Salmonella gastroenteritis.
Risk-lowering features include dependence, mouth injury, dysgeusia (taste disturbance), choking,
and macaroni/noodle products. A few odd ones (e.g. "cardiac fibrillation" lowering risk) come from
features that are rare or correlated with others; individual coefficients should not be over-read.
See `figures/eval_logreg_coefficients.png`.

### Clusters (unsupervised)

K-means on the report symptom embeddings, with k chosen by silhouette over k = 4–10, gives **k = 5**.
The silhouette is low (0.17), so the clusters overlap and symptoms form a continuum. The groups are
still clearly interpretable:

| Cluster | Size | Serious rate | Top symptoms |
|---|---:|---:|---|
| Allergic / skin reactions | 12,290 | 25% | hypersensitivity, nausea, pruritus, headache, rash |
| Gastrointestinal (food-poisoning-like) | 10,789 | 17% | diarrhoea, vomiting, abdominal pain, nausea |
| Systemic (heart, liver, hair loss; supplements) | 10,224 | 35% | alopecia, dyspnoea, blood pressure/heart rate increased, convulsion |
| Choking / foreign body | 2,891 | 11% | choking, dysphagia, foreign body trauma |
| Cancer (talc cosmetics) | 2,603 | 23% | ovarian cancer, breast cancer, lung/uterine/colon cancer |

## Does the hypothesis hold?

**Mostly yes, with caveats.**

1. **The NN beats the baseline:** test macro-AUC 0.764 vs 0.737 (+0.027, 95% CI +0.018 to +0.037).
   It still wins when given the same information as LogReg (no product names): +0.025.
2. **The gain is concentrated in reports with rare symptoms:** +0.038 (significant) in the rare
   group and +0.001 (not significant) in the common group. The rare-group gain grows to +0.055 when
   the ovarian-cancer reports are removed, so it is not one topic driving the result. This is the
   pattern the hypothesis predicts. When the bag-of-words has a column for every symptom, the
   embeddings add nothing. They help when the bag-of-words is blind.
3. **But** the gain is uneven across labels: big for DEATH, ER visit and required intervention, and
   negative for DISABILITY. For the triage label ANY_SERIOUS the overall improvement is small and not
   significant. A "better macro-AUC" does not automatically mean a better triage tool.

## Limitations

- **Correlation, not causation.** The model learns which symptoms and products co-occur with
  serious outcomes in reports. It does not show that a product causes the outcome.
- **Only people who had a reaction are reported.** There is no denominator (how many people used
  the product without problems), so the model says **nothing about product safety in general**.
  It can only rank reports that have already arrived.
- **Reporting changes over time.** The talc / ovarian-cancer wave (litigation-driven) appears almost
  only in 2015–17, report volume grows strongly, and the share of each outcome shifts between years.
  The model is trained on the past and will drift. It would need regular retraining.
- **Mean pooling loses information.** Averaging symptom vectors forgets how many and which
  combinations of symptoms occur, and a single severe symptom is diluted by mild ones. (Mean + max did
  not help on validation, but attention-style pooling might.)
- **Redacted products.** 3,264 rows have product name "REDACTED" (zero vector + flag). Many test
  deaths are in redacted cosmetics reports, so the model cannot use product information exactly
  where it might matter.
- **Leak removal is a judgment call.** We removed 34 terms that restate an outcome. Borderline
  terms (e.g. cardiac arrest, "removal of foreign body from throat") were kept, and they may still
  carry some outcome information.
- **Small validation positives.** Some labels (REQ_INTERVENTION: 59 validation positives) make
  validation-based choices noisy. We averaged over 3 seeds to reduce this.
- **One sample of 50,000 rows.** The full CAERS database is larger. Results could differ on it.
