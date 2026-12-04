"""Data preparation: load the raw CSV, clean it, collapse to one row per report,
build the multi-label targets, remove leaking symptom terms and make the temporal split.

Main entry point: `prepare_data()`. It returns a dict with the train / val / test DataFrames,
the label names and the fitted tabular-feature transformer.
"""
import re

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import config

# Factor that converts each age unit to years.
AGE_UNIT_TO_YEARS = {
    "Year(s)": 1.0,
    "Month(s)": 1 / 12,
    "Week(s)": 1 / 52,
    "Day(s)": 1 / 365,
    "Decade(s)": 10.0,
}

# Regex used to *find candidate* leaking terms in the symptom vocabulary.
# Every match is then reviewed by hand; the final list is config.LEAK_TERMS.
LEAK_SCAN_PATTERN = re.compile(
    r"DEATH|DEAD|DIED|FATAL|HOSPITAL|INTENSIVE CARE|RESUSCITAT|SUICID|LIFE THREAT|DISABILIT"
    r"|COMA|ARREST|EMERGENCY|SURGERY|TRANSPLANT|DIALYSIS|INTUBATION|VENTILATION|CONGENITAL|AUTOPSY"
)


# ======================================================================= loading + cleaning
def load_raw(path=config.DATA_CSV):
    """Read the raw CSV (one row = one product in one report)."""
    return pd.read_csv(path)


def split_list(text):
    """Turn 'A, B, C' into ['A', 'B', 'C'] (empty list for missing values)."""
    if pd.isna(text):
        return []
    return [item.strip() for item in str(text).split(", ") if item.strip()]


def age_in_years(age, unit):
    """Convert an age with a unit to years. Unknown units or impossible ages (>110) -> NaN."""
    if pd.isna(age) or unit not in AGE_UNIT_TO_YEARS:
        return np.nan
    years = age * AGE_UNIT_TO_YEARS[unit]
    if years > 110 or years < 0:
        return np.nan
    return years


def normalise_gender(g):
    """Map the many spellings to Female / Male / Unknown."""
    g = str(g).strip().lower()
    if g == "female":
        return "Female"
    if g == "male":
        return "Male"
    return "Unknown"


def clean_rows(df):
    """Row-level cleaning (still one row per product)."""
    df = df.copy()
    df["created"] = pd.to_datetime(df["report_created_date"], format="%m/%d/%Y")
    df["year"] = df["created"].dt.year
    df["age_years"] = [age_in_years(a, u) for a, u in zip(df["age"], df["age_unit"])]
    df["gender"] = df["gender"].apply(normalise_gender)
    df["industry_name"] = df["industry_name"].fillna("Unknown")
    df["product_name"] = df["product_name"].fillna("REDACTED").str.strip().str.upper()
    df["symptom_list"] = df["symptoms"].apply(split_list)
    df["outcome_list"] = df["outcomes"].apply(split_list)
    return df


# ======================================================================= one row per report
def unique_in_order(lists):
    """Union of several lists, keeping the first-seen order and no duplicates."""
    seen = []
    for lst in lists:
        for item in lst:
            if item not in seen:
                seen.append(item)
    return seen


def collapse_reports(rows):
    """Collapse to one row per report_id.

    - The product (name + industry) comes from the "Suspect" row if there is one.
    - n_products = how many product rows the report had.
    - Symptoms and outcomes are the union over the report's rows (they are almost always identical).
    """
    # Sort so that, inside each report, Suspect rows come first.
    rows = rows.copy()
    rows["is_suspect"] = (rows["product_role"] == "Suspect").astype(int)
    rows = rows.sort_values(["report_id", "is_suspect"], ascending=[True, False])

    grouped = rows.groupby("report_id", sort=False)
    reports = grouped.first()[["created", "year", "product_name", "industry_name",
                               "age_years", "gender"]]
    reports["n_products"] = grouped.size()
    reports["symptom_list"] = grouped["symptom_list"].apply(unique_in_order)
    reports["outcome_list"] = grouped["outcome_list"].apply(unique_in_order)
    return reports.reset_index()


# ======================================================================= labels
def build_labels(reports):
    """Add one 0/1 column per outcome label plus the derived ANY_SERIOUS label."""
    reports = reports.copy()
    for label in config.OUTCOME_LABELS:
        reports[config.SHORT_NAMES[label]] = reports["outcome_list"].apply(lambda o: int(label in o))
    serious = set(config.SERIOUS_OUTCOMES)
    reports["ANY_SERIOUS"] = reports["outcome_list"].apply(lambda o: int(len(serious & set(o)) > 0))
    return reports


def all_label_names():
    return [config.SHORT_NAMES[l] for l in config.OUTCOME_LABELS] + ["ANY_SERIOUS"]


# ======================================================================= target leakage
def leak_candidates(reports):
    """Scan the full symptom vocabulary for outcome-like words. Returns (term, count) pairs."""
    counts = pd.Series([s for lst in reports["symptom_list"] for s in lst]).value_counts()
    return [(term, n) for term, n in counts.items() if LEAK_SCAN_PATTERN.search(term)]


def remove_leaks(reports):
    """Remove the hand-reviewed leaking terms (config.LEAK_TERMS) from every symptom list."""
    reports = reports.copy()
    leak = set(config.LEAK_TERMS)
    reports["symptom_list"] = reports["symptom_list"].apply(lambda lst: [s for s in lst if s not in leak])
    reports["n_symptoms"] = reports["symptom_list"].apply(len)
    return reports


# ======================================================================= split
def temporal_split(reports):
    """train <= 2014, validation = 2015, test = 2016-2017 (by report creation year)."""
    train = reports[reports["year"] <= config.TRAIN_LAST_YEAR].reset_index(drop=True)
    val = reports[reports["year"] == config.VAL_YEAR].reset_index(drop=True)
    test = reports[reports["year"] > config.VAL_YEAR].reset_index(drop=True)
    return train, val, test


# ======================================================================= tabular features
TABULAR_CATEGORICAL = ["gender", "industry_name"]
TABULAR_NUMERIC = ["age_years", "n_products", "n_symptoms"]
TABULAR_FLAGS = ["age_missing", "product_redacted"]


def add_simple_flags(reports):
    reports = reports.copy()
    reports["age_missing"] = reports["age_years"].isna().astype(int)
    reports["product_redacted"] = (reports["product_name"] == "REDACTED").astype(int)
    return reports


def fit_tabular_transformer(train):
    """One-hot gender + industry, median-impute and standardise the numbers, pass flags through.

    Fitted on the TRAINING split only (median, mean/std and category list come from train).
    """
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler())])
    transformer = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), TABULAR_CATEGORICAL),
        ("num", numeric, TABULAR_NUMERIC),
        ("flags", "passthrough", TABULAR_FLAGS),
    ])
    transformer.fit(train)
    return transformer


# ======================================================================= everything together
def prepare_data(verbose=True):
    rows = clean_rows(load_raw())
    reports = collapse_reports(rows)
    reports = build_labels(reports)

    candidates = leak_candidates(reports)
    reports = remove_leaks(reports)
    reports = add_simple_flags(reports)

    train, val, test = temporal_split(reports)
    assert train["year"].max() < val["year"].min() <= val["year"].max() < test["year"].min()

    # Keep labels with enough positives in TRAIN (decided on train only).
    kept, dropped = [], []
    for name in all_label_names():
        (kept if train[name].sum() >= config.MIN_LABEL_POSITIVES else dropped).append(name)

    tabular = fit_tabular_transformer(train)

    if verbose:
        print(f"raw rows: {len(rows):,}  ->  reports: {len(reports):,}")
        print(f"train {len(train):,} | val {len(val):,} | test {len(test):,}")
        print("labels kept:", kept)
        print("labels dropped (<%d train positives):" % config.MIN_LABEL_POSITIVES, dropped)

    return {
        "reports": reports, "train": train, "val": val, "test": test,
        "labels": kept, "dropped_labels": dropped,
        "leak_candidates": candidates, "tabular": tabular,
    }


def tabular_feature_names(tabular):
    return list(tabular.get_feature_names_out())


def label_matrix(df, labels):
    return df[labels].to_numpy(dtype=np.float32)
