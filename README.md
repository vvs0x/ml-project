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
concentrated in reports with rare or unseen symptoms (+0.037). On reports with only common
symptoms there is no difference. Details, limitations and all numbers are in `results/summary.md`.

## How to run

Requirements: Python 3.12 (the version the results were produced and tested with), about 3 GB of
disk for the packages and models, and an internet connection on the first run to download the two
embedding models from Hugging Face. A laptop CPU is enough. A GPU is not needed.

**With uv (easiest):** `uv sync` creates `.venv` with Python 3.12 and the exact package versions
from `uv.lock`. Then run step 3 below with `uv run jupyter ...`.

**With plain pip:**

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
| `slides/FDA_CAERS_final.pptx` | the presentation: 5 slides + 5 backup slides, script in the speaker notes |
| `slides/FDA_CAERS_5min.pptx` | previous version of the deck (no network diagram, no backups) |
| `STUDY_GUIDE.md` | the whole project explained from zero, linked to the slides and the code |
| `results/*.csv`, `key_numbers.json` | intermediate tables (leak scan, hyperparameter search, ablations, bootstrap, clusters, …) |

`food_events.ipynb` is the original starter notebook and is not part of the pipeline.

## Reproducibility

All random seeds are fixed (`config.SEED = 42`). Every choice (pooling, hyperparameters, early
stopping, decision threshold) is made on the 2015 validation year. Everything learned from data
(symptom vocabulary, scalers, age median, rare-symptom threshold) is fitted on the training years
only. The 2016–17 test set is used only to report the final numbers.
