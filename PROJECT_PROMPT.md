# Project brief for Claude Code

You are helping two university students build a machine-learning course project. They will present
it in 5 slides and must be able to explain and defend every decision. Build the whole project in this
repository, run it end to end, and explain each step clearly. Clarity matters more than squeezing out
the last bit of performance.

## Context

- Dataset: `food_events.csv` in this repo (find it if the name differs). It is a 50,000-row sample of the
  FDA CAERS database (adverse-event reports for foods, dietary supplements and cosmetics, 2004–2017).
- Columns: `report_id, report_created_date, event_start_date, product_role (Suspect/Concomitant),
  product_name, industry_code, industry_name, age, age_unit, gender, outcomes, symptoms`.
- `outcomes` and `symptoms` are comma-separated lists. Symptoms are standardised MedDRA terms
  (e.g. "DIARRHOEA", "ABDOMINAL PAIN UPPER").
- Known quirks:
  - One row = one product. A report can span several rows (about 39k unique `report_id`s).
  - `age` comes in mixed units (Year(s), Month(s), Week(s), Day(s), Decade(s)) and is about 46% missing.
    Some ages are impossible (>110).
  - `gender` spelling is inconsistent (Female/female/Not Available/...).
  - `industry_name` is about 7% missing.
  - About 3,300 product names are "REDACTED".
  - Some "symptoms" are really outcomes: DEATH, HOSPITALISATION, COMPLETED SUICIDE, etc. They leak the target.
  - 2017 is a partial year.
- Course topics the students know: linear/polynomial/logistic regression, gradient descent, clustering,
  supervised vs. unsupervised learning, neural networks, random forests.

## Learning task

Given a new adverse-event report (symptoms, product name, product category, age, gender), predict
which outcomes it will have. This is multi-label classification, with one binary label per outcome type:

- `VISITED A HEALTH CARE PROVIDER`
- `VISITED AN ER`
- `HOSPITALIZATION`
- `LIFE THREATENING`
- `DEATH`
- `DISABILITY`
- `REQ. INTERVENTION TO PRVNT PERM. IMPRMNT.`
- plus a derived label `ANY_SERIOUS`: hospitalization, death, life threatening, disability, required
  intervention or congenital anomaly

Drop labels with fewer than ~200 positives. Report which labels you kept.

**Hypothesis:** representing symptoms and product names with pretrained language-model embeddings, and
predicting with a neural network, beats a one-hot + logistic regression baseline. The gain should be
largest for reports containing rare symptoms, because the embeddings transfer medical knowledge to
terms the model has seldom seen.

## Steps

### 1. Setup
- Create `requirements.txt`: pandas, numpy, scikit-learn, matplotlib, torch, sentence-transformers,
  umap-learn, jupyter.
- Use a virtual environment. Everything must run on a laptop CPU. A GPU is optional.
- Cache embeddings to disk (`.npy`) so later runs are fast.

### 2. Data preparation (`src/data.py`)
- Collapse to one row per `report_id`:
  - Prefer the "Suspect" product.
  - Keep the number of products as a feature.
  - Keep the full symptom and outcome lists.
- Clean the fields:
  - Convert age to years and set ages >110 to NaN. Add an `age_missing` flag.
  - Normalise gender to Female/Male/Unknown.
  - Fill missing industry with "Unknown".
- Build the multi-label target matrix from `outcomes`.
- Remove target-leaking symptom terms. Scan the full symptom vocabulary for outcome-like terms
  (death, hospitalisation, fatal outcome, intensive care, resuscitation, ...), print the list you
  remove, and justify it.
- Temporal split by `report_created_date` year:
  - train ≤ 2014
  - validation 2015 (tuning and early stopping)
  - test 2016–2017
- Fit every learned transformation on the training split only: vocabulary, scalers and the
  rare-symptom threshold.

### 3. Exploratory analysis (notebook section + saved figures)
- Reports per year
- Age distribution
- Label frequencies
- Serious rate by product category
- Top symptoms
- Number of symptoms per report
- Comment briefly on notable findings (e.g. the large cosmetics / ovarian cancer group).

### 4. Baseline (`src/baseline.py`)
- Features: binary bag-of-symptoms (min frequency ~20 in train), one-hot gender and industry,
  scaled age, age_missing, n_products, n_symptoms.
- Model: `OneVsRestClassifier(LogisticRegression(class_weight="balanced"))`.
- Also include a majority-class / prior baseline, for reference.

### 5. Embeddings (`src/embeddings.py`)
- **Symptoms:** `cambridgeltl/SapBERT-from-PubMedBERT-fulltext` (CLS token embedding).
  - Fallback if it fails: `FremyCompany/BioLORD-2023`.
  - Embed each unique symptom term once, lowercased. Do not embed each report.
  - Report vector = mean of its symptom vectors. Also try mean + max concatenation and keep the
    better one, judged on validation.
- **Product names:** `sentence-transformers/all-MiniLM-L6-v2`.
  - Embed each unique name once.
  - "REDACTED" gets a zero vector plus a `product_redacted` flag.
- Verify the embeddings make sense: print the 5 nearest neighbours for a few symptoms (e.g. SEPSIS,
  VOMITING, URTICARIA) and a few products.

### 6. Neural network (`src/model_nn.py`, PyTorch)
- Input:
  - symptom embedding
  - product embedding
  - the same tabular features as the baseline (standardised)
- Architecture: MLP. Start with input → 256 → 64 → n_labels, ReLU, dropout 0.3, sigmoid outputs.
- Training:
  - Loss: `BCEWithLogitsLoss` with `pos_weight` per label to handle imbalance.
  - Optimiser: Adam.
  - Early stopping on validation macro-AUC.
  - Fixed random seeds.
- Do a small, documented hyperparameter search on validation only: hidden size, dropout, learning rate.
  Keep it small.
- Ablations, so you can show what each part contributes:
  - (a) symptoms embeddings only
  - (b) + product embeddings
  - (c) + tabular features

### 7. Evaluation (`src/evaluate.py`)
- On the 2016–17 test set, for the baseline and the NN:
  - ROC-AUC and PR-AUC per label
  - macro-AUC
- Rare-symptom analysis:
  - Split test reports into those with at least one symptom that is rare or unseen in train
    (frequency < 20) versus the others.
  - Compare both models on each group. This is the core test of the hypothesis.
- For `ANY_SERIOUS`: ROC curves for both models, confusion matrix at a threshold chosen on
  validation, and precision/recall.
- Bootstrap 95% confidence intervals for the AUC difference between the NN and the baseline, so the
  comparison is honest.
- Interpretation: the top positive and negative logistic-regression coefficients for `ANY_SERIOUS`.

### 8. Unsupervised extra (`src/clusters.py`)
- UMAP the report symptom embeddings to 2D. Plot a random 10k subsample, coloured by `ANY_SERIOUS`
  and by top product categories.
- K-means: choose k via silhouette score on a sample, trying k = 4–10.
- Print each cluster's size, its serious rate and its top symptoms. Give each cluster a short
  human-readable name.

## Deliverables

- `notebooks/project.ipynb`:
  - Runs top to bottom.
  - Calls the `src/` modules.
  - Has markdown cells that explain each step in plain language, plus the "why" behind each decision.
  - Executed, with outputs saved.
- `figures/`: all plots as PNG, clean and readable, with titles and axis labels. Size them for slides.
- `results/metrics.csv` and `results/summary.md`:
  - The final numbers in tables.
  - Whether the hypothesis holds.
  - Limitations:
    - Correlation, not causation.
    - Only people who had a reaction are reported, so the model says nothing about product safety
      in general.
    - Reporting changes over time.
    - Mean pooling loses information.
    - The redacted products.
- `results/slides_outline.md`: the content for exactly 5 slides. For each slide, give the title,
  3–5 bullet points, which figure to use, and speaker notes. The slides must cover:
  1. Learning task and motivation (e.g. triage: helping the FDA prioritise which incoming reports to
     review first)
  2. The data: understanding and visualisation
  3. Hypothesis and models, with why we chose them
  4. Validation and results
  5. Conclusions, limitations and next steps
- `results/qa_prep.md`: 10–15 likely teacher questions with short answers, e.g.:
  - Why SapBERT?
  - Why a temporal split?
  - Why AUC and not accuracy?
  - What is an embedding?
  - Why one row per report?
  - What is target leakage?
  - Why pos_weight?
  - What can the model not tell us?
- `README.md`: how to install and run everything, plus a one-paragraph project summary.

## Rules

- Run everything yourself and fix any errors. Do not report a number you did not actually compute.
  If the NN does not beat the baseline, say so honestly and analyse why. That is still a valid result.
- Keep the code simple and well commented. The students must understand it. Avoid clever one-liners
  and unnecessary abstractions.
- Never use the test set for any choice: model selection, thresholds or hyperparameters.
- Work in this order, and tell me briefly when each stage is done before continuing:
  setup → data prep + EDA → baseline → embeddings → NN → evaluation → clusters → deliverables.
- At the end, give me:
  - a short summary of the results
  - the 3 most important things the students must understand to present this confidently
