"""Exploratory data analysis: six figures saved to figures/ plus small summary tables.

Every function takes the one-row-per-report DataFrame (after cleaning) and returns the
path of the saved PNG, so the notebook can display it.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from . import config
from .plots import BLUE, ORANGE, AQUA, GREY, INK_2, save


def reports_per_year(reports):
    counts = reports["year"].value_counts().sort_index()
    colors = [BLUE if y <= config.TRAIN_LAST_YEAR else ORANGE if y == config.VAL_YEAR else AQUA
              for y in counts.index]
    fig, ax = plt.subplots()
    ax.bar(counts.index, counts.values, color=colors, width=0.8)
    ax.set_title("Reports per year (coloured by split)")
    ax.set_xlabel("Year the report was created")
    ax.set_ylabel("Number of reports")
    ax.set_xticks(counts.index)
    ax.tick_params(axis="x", rotation=45)
    # legend built from dummy bars
    handles = [Patch(color=c, label=lab) for c, lab in
               [(BLUE, "train (≤2014)"), (ORANGE, "validation (2015)"), (AQUA, "test (2016–17)")]]
    ax.legend(handles=handles, loc="upper left")
    ax.text(2017, counts.get(2017, 0) + counts.max() * 0.02, "partial\nyear",
            ha="center", va="bottom", color=INK_2, fontsize=11)
    return save(fig, "eda_reports_per_year")


def age_distribution(reports):
    ages = reports["age_years"].dropna()
    fig, ax = plt.subplots()
    ax.hist(ages, bins=np.arange(0, 111, 5), color=BLUE, edgecolor="white")
    missing = reports["age_years"].isna().mean()
    ax.set_title(f"Age distribution (age missing in {missing:.0%} of reports)")
    ax.set_xlabel("Age in years (converted from months/weeks/days/decades)")
    ax.set_ylabel("Number of reports")
    return save(fig, "eda_age_distribution")


def label_frequencies(reports, labels):
    rates = reports[labels].mean().sort_values()
    fig, ax = plt.subplots()
    ax.barh(rates.index, rates.values * 100, color=BLUE, height=0.6)
    for i, (name, r) in enumerate(rates.items()):
        n = int(reports[name].sum())
        ax.text(r * 100 + 0.5, i, f"{r:.1%}  (n={n:,})", va="center", color=INK_2, fontsize=11)
    ax.set_title("How often each outcome occurs (all reports)")
    ax.set_xlabel("% of reports with this outcome")
    ax.set_xlim(0, rates.max() * 100 * 1.35)
    ax.grid(axis="y", visible=False)
    return save(fig, "eda_label_frequencies")


def serious_rate_by_category(reports, top=12):
    table = (reports.groupby("industry_name")["ANY_SERIOUS"]
             .agg(n="size", serious_rate="mean")
             .sort_values("n", ascending=False).head(top)
             .sort_values("serious_rate"))
    overall = reports["ANY_SERIOUS"].mean()
    fig, ax = plt.subplots(figsize=(11, 6))
    ax.barh(table.index, table["serious_rate"] * 100, color=BLUE, height=0.6)
    for i, (name, row) in enumerate(table.iterrows()):
        ax.text(row["serious_rate"] * 100 + 0.5, i, f"{row['serious_rate']:.0%}  (n={int(row['n']):,})",
                va="center", color=INK_2, fontsize=10)
    ax.axvline(overall * 100, color=GREY, linestyle="--", linewidth=1.5)
    ax.text(overall * 100 + 0.5, len(table) - 0.45, f"overall {overall:.0%}", color=INK_2, fontsize=10)
    ax.set_title(f"Share of serious reports by product category (top {top} by volume)")
    ax.set_xlabel("% of reports that are serious (ANY_SERIOUS)")
    ax.set_xlim(0, table["serious_rate"].max() * 100 * 1.3)
    ax.grid(axis="y", visible=False)
    path = save(fig, "eda_serious_by_category")
    return path, table


def symptom_counts(reports):
    return pd.Series([s for lst in reports["symptom_list"] for s in lst]).value_counts()


def top_symptoms(reports, top=20):
    counts = symptom_counts(reports).head(top).sort_values()
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh(counts.index, counts.values, color=BLUE, height=0.6)
    ax.set_title(f"Top {top} symptoms (MedDRA terms)")
    ax.set_xlabel("Number of reports mentioning the symptom")
    ax.grid(axis="y", visible=False)
    return save(fig, "eda_top_symptoms")


def symptoms_per_report(reports):
    n = reports["n_symptoms"].clip(upper=20)
    fig, ax = plt.subplots()
    ax.hist(n, bins=np.arange(-0.5, 21.5, 1), color=BLUE, edgecolor="white")
    ax.set_title(f"Symptoms per report (median {reports['n_symptoms'].median():.0f})")
    ax.set_xlabel("Number of symptoms in the report (20 = 20 or more)")
    ax.set_ylabel("Number of reports")
    return save(fig, "eda_symptoms_per_report")


def ovarian_cancer_check(reports):
    """How large is the cosmetics / ovarian cancer group (talc lawsuits)?"""
    has_oc = reports["symptom_list"].apply(lambda s: "OVARIAN CANCER" in s)
    by_cat = reports[has_oc]["industry_name"].value_counts().head(3)
    by_year = reports[has_oc]["year"].value_counts().sort_index()
    return has_oc.sum(), by_cat, by_year
