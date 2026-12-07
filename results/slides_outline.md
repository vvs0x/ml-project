# Slides outline (5 slides)

All figures are in `figures/`. Numbers are from the test set (2016–17) unless stated otherwise.

The finished deck is `slides/FDA_CAERS_final.pptx`. It has these 5 slides (slide 3 with a network
diagram: 1,200 inputs → 512 → 128 → 8 outputs) and 5 backup slides that are shown only if asked:
B1 per-outcome AUC, B2 training curve / early stopping, B3 confusion matrix for ANY_SERIOUS,
B4 ablation + robustness checks, B5 clusters. The exact script is in the speaker notes.

---

## Slide 1: Which incoming reports should the FDA read first?

**Bullets**
- The FDA receives thousands of adverse-event reports about foods, supplements and cosmetics every year (CAERS).
- Some describe a hospitalisation or death; most do not. Reviewers have limited time.
- **Task:** from a new report's symptoms, product, product category, age and gender, predict which outcomes it has (8 yes/no labels: ER visit, hospitalisation, death, …, ANY_SERIOUS).
- This is **multi-label classification**: one report can have several outcomes.
- **Use case:** triage. Rank incoming reports so the likely serious ones are reviewed first.

**Figure:** `figures/eda_label_frequencies.png` (how rare each outcome is)

**Speaker notes**
We frame this as a triage problem. A report arrives, and we want a score that says how likely it is to
involve, say, a hospitalisation or a death, so a reviewer can look at those first. Each outcome is
its own yes/no question, because a report can have several outcomes at once. That makes it
multi-label rather than multi-class. Note on the figure how imbalanced the labels are: a quarter
of the reports are serious, but only 2–3% involve death or disability. That will matter for how we
train and how we evaluate.

---

## Slide 2: The data: 50,000 rows → 38,987 reports

**Bullets**
- FDA CAERS sample, 2004–2017. One row = one product, so we **collapsed to one row per report** (Suspect product kept, number of products as a feature).
- Cleaned: age in 5 units → years (46% missing, impossible ages removed), 8 gender spellings → 3, missing category → "Unknown".
- **Removed 34 leaking "symptoms"** that are really outcomes (DEATH, HOSPITALISATION, INTENSIVE CARE, INTUBATION, …).
- Supplements dominate (16k reports) and are most often serious (36%). Fruit, vegetables and nuts: ~7%.
- **Shift over time:** a wave of 1,769 talc/ovarian-cancer reports in 2016–17 (OVARIAN CANCER appears in only 11 training reports).

**Figures:** `figures/eda_serious_by_category.png` (main). Optional second: `figures/eda_reports_per_year.png`.

**Speaker notes**
The raw file has one row per product, so a report with three products appears three times. We
collapse to one row per report so each person counts once and no report can be in both train and
test. The most important cleaning step is removing target leakage: some "symptoms" are really
outcomes, and leaving DEATH in the symptoms would let the model trivially predict death. We
found them by scanning the whole symptom vocabulary and removed them by hand-reviewed rule. The
category chart shows that product type matters a lot. And the time chart shows reporting grows
strongly. The ovarian-cancer wave from talc cosmetics arrives almost entirely after our training
period, which makes this a realistic test of generalising to new situations.

---

## Slide 3: Hypothesis and models

**Bullets**
- **Hypothesis:** pretrained language-model embeddings + a neural network beat one-hot + logistic regression, **most of all for reports with rare symptoms**.
- **Baseline:** bag-of-symptoms (419 symptoms seen ≥ 20× in train) + one-hot gender/category + age etc. → one logistic regression per label, balanced class weights. Plus a "prior" baseline (AUC 0.5).
- **Embeddings:** symptoms → **SapBERT** (biomedical BERT trained so that synonyms of a medical concept get close vectors); products → **MiniLM** sentence model. Report vector = mean of its symptom vectors.
- **NN:** MLP 1,200 → 512 → 128 → 8, ReLU, dropout 0.3, sigmoid outputs; weighted BCE (`pos_weight`) for rare labels; Adam; early stopping on validation.
- Sanity check: SEPSIS's nearest neighbours are septic shock and bacteraemia. URTICARIA's are pruritus and pruritic rash.

**Figure:** `figures/eval_ablation.png` (or a simple diagram: symptoms/product/tabular → MLP → 8 outputs)

**Speaker notes**
The baseline can only use symptoms it has seen often enough to learn a weight for, 419 of them.
A symptom seen 3 times in training gets no column at all. SapBERT gives every symptom term, even
one never seen in our data, a vector placed close to medically similar terms. So the network can
reason "this unseen term looks like other severe terms". That is why we expect the biggest gain on
rare symptoms. We chose SapBERT because it was trained specifically on medical synonyms (UMLS), which
fits the standardised MedDRA terms. We use the network the course taught, an MLP, with pos_weight so
rare outcomes like death are not ignored. The hyperparameters were tuned on 2015 only, and all 12
settings scored within 0.01 of each other.

---

## Slide 4: Validation and results

**Bullets**
- **Temporal split:** train ≤ 2014, tune on 2015, test on 2016–17. Test never used for any choice. Metrics are ROC-AUC and PR-AUC (not accuracy: labels are rare).
- **Overall:** macro-AUC **0.764 (NN) vs 0.737 (LogReg)**, difference +0.027, 95% bootstrap CI [+0.018, +0.037].
- **Rare-symptom reports:** +0.037 [+0.022, +0.054]. **Common-symptom reports:** +0.001 (no difference). Excluding ovarian cancer, the rare-group gain is +0.055.
- Biggest gains: DEATH 0.69 → 0.87, ER visit 0.80 → 0.85. NN is worse on DISABILITY (0.68 → 0.60).
- Triage label ANY_SERIOUS: 0.720 → 0.728 (CI includes 0). At the validation-chosen threshold, ~65–69% of serious reports are caught while flagging ~40–45% of reports.

**Figure:** `figures/eval_rare_vs_common.png` (main). Backup: `figures/eval_per_label_auc.png`, `figures/eval_confusion_any_serious.png`.

**Speaker notes**
We used a temporal split because that is how the model would be used: trained on the past, applied
to new reports. AUC measures ranking quality, which is what triage needs, and it is not fooled by
imbalance the way accuracy is. The key chart: on reports whose symptoms are all common, the two
models are identical. On reports with rare or unseen symptoms, the network is clearly better. That
is exactly the pattern the hypothesis predicts, and the bootstrap interval shows it is not luck of the
test sample. To be sure it is not just the ovarian-cancer wave, we removed those reports, and the gap
got bigger. To be honest about the limits: for the single "any serious" label, the improvement is
small and not significant, and the network is worse on disability.

---

## Slide 5: Conclusions, limitations and next steps

**Bullets**
- **Hypothesis supported:** embeddings + NN win overall (+0.027 macro-AUC), and the gain comes from reports with rare/unseen symptoms, where one-hot features are blind.
- Product embeddings helped in 2015 but barely in 2016–17, since products change. Tabular features (age, category, counts) matter a lot.
- **Limitations:** correlation, not causation; only people with a reaction report, so this says nothing about product safety; reporting shifts over time (talc wave); mean pooling loses information; 3,264 redacted product names.
- **Next steps:** better pooling (attention over symptoms), fine-tune SapBERT, calibrate probabilities, retrain yearly and monitor drift, use the full database.
- Unsupervised view: 5 symptom clusters (allergic, GI, systemic, choking, cancer) with serious rates from 11% to 35%.

**Figure:** `figures/clusters_umap_kmeans.png` (or `figures/eval_roc_any_serious.png`)

**Speaker notes**
Our main conclusion is that pretrained medical embeddings help exactly where a classic model has no
information, on symptoms it has rarely or never seen. On well-known symptoms they add nothing. This
is useful because new kinds of reports, like the talc wave, keep arriving. We want to be clear about
what the model cannot do. It finds associations in reports, not causes. And since only people who had
a problem file a report, it cannot say whether a product is safe. It can only help prioritise
reports that already exist. Reporting habits change over time, so a deployed model would need
retraining. Finally, the clustering shows the embeddings organise reports into meaningful groups
without ever seeing a label.
