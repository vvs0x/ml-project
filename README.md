# Predicting outcomes of food & cosmetic adverse-event reports (FDA CAERS)

**Team:** Aisosa Omokaro, Valentin Schwarz, and Phineas Berdelis

**Summary.** Using a 50,000-row sample of the FDA CAERS database (2004–2017), we predict which
outcomes an adverse-event report will have (health-care visit, ER visit, hospitalisation, life
threatening, death, disability, required intervention, and a derived "any serious" label) from its
symptoms, product, product category, age and gender. The intended use is triage: helping reviewers
look at the likely serious reports first. After collapsing to 38,987 reports, removing symptom terms
that leak the outcome, and splitting by year (train ≤ 2014, validation 2015, test 2016–17), we
compare a one-hot + logistic-regression baseline with a neural network on pretrained embeddings
(SapBERT for symptoms, MiniLM for product names). The network reaches a test macro-AUC of
**0.764 vs 0.737** (+0.027, 95% bootstrap CI +0.018 to +0.037). As hypothesised, the gain is
concentrated in reports with rare or unseen symptoms (+0.038). On reports with only common
symptoms there is no difference. Details, limitations and all numbers are in `results/summary.md`.

## How to run

Requirements: Python 3.10–3.12 (PyTorch does not support newer versions yet), about 3 GB of disk
for the packages and models, and an internet connection on the first run to download the two
embedding models from Hugging Face. A laptop CPU is enough. A GPU is not needed.

```bash
# 1. create and activate a virtual environment
python3.12 -m venv .venv            # or: uv venv --python 3.12 .venv
source .venv/bin/activate

# 2. install the packages
pip install -r requirements.txt     # or: uv pip install -r requirements.txt

# 3. run the whole project (about 8 minutes on a laptop CPU)
cd notebooks
jupyter nbconvert --to notebook --execute --inplace project.ipynb
#    or open it interactively:  jupyter notebook project.ipynb  and "Run All"
```

The first run computes the embeddings and stores them in `cache/` (`.npy` files). Later runs reuse them.

## What is where

| Path | Contents |
|---|---|
| `food_events.csv` | the dataset |
| `notebooks/project.ipynb` | the full project, executed, with explanations of every step |
| `src/config.py` | paths, seeds, label list, split years, list of removed leaking terms |
| `src/data.py` | cleaning, one row per report, labels, leak removal, temporal split |
| `src/eda.py` | exploratory figures |
| `src/baseline.py` | prior baseline and one-hot + logistic regression |
| `src/embeddings.py` | SapBERT / MiniLM embeddings, caching, nearest-neighbour check |
| `src/model_nn.py` | PyTorch MLP, training with early stopping, hyperparameter search, ablations |
| `src/evaluate.py` | metrics, rare-symptom analysis, bootstrap CIs, threshold, evaluation figures |
| `src/clusters.py` | UMAP and k-means |
| `src/plots.py` | shared plot style |
| `figures/` | all figures (PNG, slide-sized) |
| `results/metrics.csv` | every test metric (model × label × group) |
| `results/summary.md` | final numbers, whether the hypothesis holds, limitations |
| `results/slides_outline.md` | content for the 5 slides |
| `results/qa_prep.md` | likely questions with short answers |
| `results/*.csv`, `key_numbers.json` | intermediate tables (leak scan, hyperparameter search, ablations, bootstrap, clusters, …) |

`food_events.ipynb` is the original starter notebook and is not part of the pipeline.

## Reproducibility

All random seeds are fixed (`config.SEED = 42`). Every choice (pooling, hyperparameters, early
stopping, decision threshold) is made on the 2015 validation year. Everything learned from data
(symptom vocabulary, scalers, age median, rare-symptom threshold) is fitted on the training years
only. The 2016–17 test set is used only to report the final numbers.

## Original project proposal (draft)

The first plan for the project, kept for reference. The final pipeline above differs from it in places (e.g. SapBERT symptom embeddings and an MLP, 8 labels instead of 12).

### Research question

Can we use age, gender, product categories, symptoms, and product names to predict which outcomes are recorded in a report? Do embeddings from a pre-trained language model improve predictions compared with simple word features?

Our hypothesis is that embeddings capture similarities between related product names, even when the names use different words. For example, the model might represent `VITAMIN D` and `CHOLECALCIFEROL` in a similar way. We will test whether these similarities help predict outcomes, especially for names that were absent from the training data.

### Data and prediction task

[food_events.csv](food_events.csv) contains **50,000 rows and 38,987 unique reports**. A report can list more than one product, so we group rows by `report_id` before training and testing. We explore the data in [food_events.ipynb](food_events.ipynb).

We predict all **12 outcome labels** in the dataset. For each label, the training target is `1` if it appears in the report's `outcomes` field and `0` if it is absent from a recorded outcome list. We keep the explicit label `NONE` and check missing outcome values separately.

A report can have several outcomes at once. This is called **multi-label classification**. For example, a model could predict a 70% probability of an emergency room visit and a 55% probability of hospitalization for the same report. These are example values. The probabilities describe separate outcomes and do not have to add up to 100%.

### What the model uses

- **Age and gender:** Convert age to a common unit and account for missing values.
- **Product categories:** Record which product categories appear in each report.
- **Symptoms:** Split the symptom list into separate entries. Keep phrases such as `FEELING ABNORMAL` together as single symptoms.
- **Product names:** Use a pre-trained language model to turn each available name into an **embedding**, a list of numbers representing the text. If a report lists several product names, average their embeddings. Track whether a usable name is available.

The pre-trained model creates the product-name embeddings. We then train our own prediction model on those embeddings together with the other report features.

### What we compare

| Version | Inputs | What it tells us |
| --- | --- | --- |
| Baseline | Age, gender, product categories, and symptoms | How much can we predict without product names? |
| Product-name words | Baseline inputs plus words and word pairs from product names, weighted with TF-IDF | Do the words in product names improve predictions? |
| Product-name embeddings | Baseline inputs plus embeddings from the pre-trained model | Do pre-trained embeddings improve on the word features? |

We use **logistic regression** in all three versions and train one classifier per outcome. Keeping the classifier the same helps us measure the effect of changing the product-name features. Logistic regression produces probabilities. We can turn a probability into a yes/no prediction by choosing a threshold.

### How we evaluate the results

1. **Describe the data.** Plot how often each outcome occurs and use a heatmap to show which of the 12 outcomes appear together. Show how often age and product names are missing.
2. **Use the same test reports for all three versions.** Split the data after grouping by report ID. Fit TF-IDF and any preprocessing that learns from the data using the training reports only.
3. **Report results for all 12 labels.** Compare average precision for each label and show how many positive test cases it has. Some labels are rare. For example, congenital anomaly appears in only 34 reports in the full dataset, so its test result will be less stable.
4. **Check the probabilities.** Use a calibration plot for a common outcome such as hospitalization. If the model is well calibrated, about 30% of reports given a probability near 30% should have a recorded hospitalization.
5. **Look at unfamiliar names.** Compare results for reports with product names seen during training and reports with new names, where there are enough positive cases.

The results describe outcomes documented in the reports. Estimating the risk of an outcome for someone using a particular product would require data on how many people used it.

### Proposed team split

1. **Data and symptoms:** Prepare the reports and visualize symptoms and outcomes.
2. **Product names:** Build the TF-IDF features and embeddings, then inspect examples of similar names.
3. **Models and evaluation:** Train the three versions and compare their predictions and probability estimates.
