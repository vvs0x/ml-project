"""Shared settings for the whole project: paths, seeds, labels and split years.

Keeping these in one place means every module (and the notebook) uses the same choices.
"""
from pathlib import Path

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parent.parent
DATA_CSV = ROOT / "food_events.csv"
CACHE_DIR = ROOT / "cache"        # embeddings (.npy) are stored here
FIG_DIR = ROOT / "figures"
RESULTS_DIR = ROOT / "results"
for d in (CACHE_DIR, FIG_DIR, RESULTS_DIR):
    d.mkdir(exist_ok=True)

# ---------------------------------------------------------------- reproducibility
SEED = 42

# ---------------------------------------------------------------- temporal split
TRAIN_LAST_YEAR = 2014   # train = reports created <= 2014
VAL_YEAR = 2015          # validation = 2015 (tuning + early stopping)
# test = 2016 and 2017 (2017 is a partial year)

# ---------------------------------------------------------------- labels
# Candidate outcome labels (exact strings as they appear in the `outcomes` column).
OUTCOME_LABELS = [
    "VISITED A HEALTH CARE PROVIDER",
    "VISITED AN ER",
    "HOSPITALIZATION",
    "LIFE THREATENING",
    "DEATH",
    "DISABILITY",
    "REQ. INTERVENTION TO PRVNT PERM. IMPRMNT.",
]
# ANY_SERIOUS = at least one of these outcomes happened.
SERIOUS_OUTCOMES = [
    "HOSPITALIZATION",
    "DEATH",
    "LIFE THREATENING",
    "DISABILITY",
    "REQ. INTERVENTION TO PRVNT PERM. IMPRMNT.",
    "CONGENITAL ANOMALY",
]
MIN_LABEL_POSITIVES = 200   # labels with fewer positives in TRAIN are dropped

# Short names for plots and tables.
SHORT_NAMES = {
    "VISITED A HEALTH CARE PROVIDER": "HEALTH_CARE_VISIT",
    "VISITED AN ER": "ER_VISIT",
    "HOSPITALIZATION": "HOSPITALIZATION",
    "LIFE THREATENING": "LIFE_THREATENING",
    "DEATH": "DEATH",
    "DISABILITY": "DISABILITY",
    "REQ. INTERVENTION TO PRVNT PERM. IMPRMNT.": "REQ_INTERVENTION",
    "ANY_SERIOUS": "ANY_SERIOUS",
}

# ---------------------------------------------------------------- symptoms
MIN_SYMPTOM_FREQ = 20    # bag-of-symptoms vocabulary + "rare symptom" threshold (train counts)

# Symptom terms removed because they restate the outcome (target leakage).
# They were found by scanning the full vocabulary with LEAK_SCAN_PATTERN (see data.py) and then
# reviewed by hand. Rule: remove a term if it *is* an outcome (death, hospital stay, disability,
# congenital anomaly, life-threatening event) or *is* a medical intervention that only happens in
# hospital / as "intervention to prevent permanent impairment" (ICU, intubation, resuscitation,
# surgery, transplant, dialysis). Clinical conditions that merely sound severe (cardiac arrest,
# coma, suicidal ideation) are KEPT: a triage nurse would know them when the report arrives.
LEAK_TERMS = {
    # --- death (label DEATH)
    "DEATH": "is the DEATH outcome itself",
    "APPARENT DEATH": "restates death",
    "BRAIN DEATH": "restates death",
    "SUDDEN DEATH": "restates death",
    "CARDIAC DEATH": "restates death",
    "SUDDEN CARDIAC DEATH": "restates death",
    "INTRA-UTERINE DEATH": "restates death",
    "SUDDEN INFANT DEATH SYNDROME": "restates death",
    "COMPLETED SUICIDE": "a suicide that was completed is a death",
    "AUTOPSY": "only performed after death",
    # --- hospital / care setting (labels HOSPITALIZATION, VISITED AN ER)
    "HOSPITALISATION": "is the HOSPITALIZATION outcome itself",
    "INTENSIVE CARE": "an ICU stay implies hospitalisation",
    "EMERGENCY CARE": "restates an ER visit",
    "EMERGENCY CARE EXAMINATION": "restates an ER visit",
    # --- life threatening
    "APPARENT LIFE THREATENING EVENT": "restates LIFE THREATENING",
    # --- disability
    "DISABILITY": "is the DISABILITY outcome itself",
    "PHYSICAL DISABILITY": "restates disability",
    "WALKING DISABILITY": "restates disability",
    # --- congenital anomaly (part of ANY_SERIOUS)
    "CONGENITAL ANOMALY": "is the CONGENITAL ANOMALY outcome itself",
    # --- interventions (REQ. INTERVENTION / HOSPITALIZATION)
    "RESUSCITATION": "an intervention, implies hospital care",
    "INTUBATION": "an intervention, implies hospital care",
    "ENDOTRACHEAL INTUBATION": "an intervention, implies hospital care",
    "MECHANICAL VENTILATION": "an intervention, implies hospital care",
    "MEDICAL INDUCTION OF COMA": "an intervention, implies ICU",
    "DIALYSIS": "an intervention, implies hospital care",
    "LIVER TRANSPLANT": "an intervention, implies hospitalisation",
    "RENAL TRANSPLANT": "an intervention, implies hospitalisation",
    "BONE MARROW TRANSPLANT": "an intervention, implies hospitalisation",
    "CORNEAL TRANSPLANT": "an intervention",
    "SURGERY": "an intervention, implies hospital care",
    "RENAL SURGERY": "an intervention, implies hospital care",
    "NEUROSURGERY": "an intervention, implies hospital care",
    "CORONARY ARTERY SURGERY": "an intervention, implies hospital care",
    "LAPAROSCOPIC SURGERY": "an intervention, implies hospital care",
}

# ---------------------------------------------------------------- embedding models
SYMPTOM_MODEL = "cambridgeltl/SapBERT-from-PubMedBERT-fulltext"
SYMPTOM_MODEL_FALLBACK = "FremyCompany/BioLORD-2023"
PRODUCT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def set_seeds(seed=SEED):
    """Fix all random seeds so results are reproducible."""
    import random
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass
