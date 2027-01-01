"""Figure 4: amino-acid composition and physicochemical descriptors,
active against inactive, per pathogen.

    python plot_figure4.py

Writes figures/Figure4.{png,pdf}, figures/FigureS6_descriptors.{png,pdf}
and results/figure4_descriptor_stats.csv.
"""

import os

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

from config import PROJECT_ROOT, RAW_DIR
from features import build_feature_table
from plot_style import (ACTIVE, BI, INACTIVE, PATHOGENS, SPECIES, apply_style,
                        plt, save)

RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")

RESIDUES = list("EDKQISTRWHMPYGNCVAFL")

NAMES = {
    "Length": "Peptide length (aa)",
    "Hydrophobicity": "Hydrophobic residues (count)",
    "Flexibility": "Flexible residues (fraction)",
    "Isoelectric_Point": "Isoelectric point (pI)",
    "Molecular_Weight": "Molecular weight (Da)",
    "Charge": "Net charge",
    "Helix": "Helix-favouring residues (count)",
    "Sheet": "Sheet-favouring residues (count)",
    "Turn": "Turn-favouring residues (count)",
    "Number_of_Disulfide_Bridges": "Cysteine pairs (count)",
    "Number_of_Cysteines": "Number of cysteines",
}
HEADLINE = ["Charge", "Isoelectric_Point", "Length",
            "Hydrophobicity", "Molecular_Weight"]
ALL_DESCRIPTORS = list(NAMES)

FOOTNOTE = ("Two-sided Mann-Whitney U test, Active vs Inactive. "
            "Unadjusted p-values; * p < 0.05")


def table(pathogen):
    raw = pd.read_csv(f"{RAW_DIR}/{pathogen}/raw_sequences.csv", sep="\t")
    X = build_feature_table(raw.Sequence)
    X["Activity"] = raw.Activity.values
    return X


def analyse(pathogen):
    X = table(pathogen)
    act, inact = X[X.Activity == 1], X[X.Activity == 0]
    residue_p = np.array([
        mannwhitneyu(act[r], inact[r], alternative="two-sided").pvalue
        for r in RESIDUES])

    rows = []
    for column in ALL_DESCRIPTORS:
        result = mannwhitneyu(act[column], inact[column],
                              alternative="two-sided")
        rows.append({"pathogen": pathogen, "descriptor": NAMES[column],
                     "column": column,
                     "inactive_median": float(X[X.Activity == 0][column]
                                              .median()),
                     "active_median": float(X[X.Activity == 1][column]
                                            .median()),
                     "mannwhitney_u": float(result.statistic),
                     "p_value": float(result.pvalue)})
    return X, residue_p, {r["column"]: r for r in rows}, rows


def composition(ax, X, residue_p, ylim, fs):
    act, inact = X[X.Activity == 1], X[X.Activity == 0]
    x = np.arange(len(RESIDUES))
    act_means = [act[r].mean() for r in RESIDUES]
    inact_means = [inact[r].mean() for r in RESIDUES]
    ax.bar(x - 0.2, act_means, 0.4, color=ACTIVE, label="Active")
    ax.bar(x + 0.2, inact_means, 0.4, color=INACTIVE, label="Inactive")

    for i, (a, n) in enumerate(zip(act_means, inact_means)):
        if residue_p[i] < 0.05:
            ax.text(i, max(a, n) + ylim * 0.025, "*", ha="center",
                    va="bottom", fontsize=fs)

    ax.set_xticks(x)
    ax.set_xticklabels(RESIDUES, fontsize=6.5)
    ax.set_xlabel("Residue", fontsize=fs - 1, **BI)
    ax.set_ylabel("Mean composition (%)", fontsize=fs - 1, **BI)
    ax.tick_params(axis="y", labelsize=fs - 1.5)
    ax.tick_params(axis="x", length=0, pad=1.5)
    ax.set_ylim(0, ylim)
    ax.set_xlim(-0.7, len(RESIDUES) - 0.3)


def box(ax, X, column, stat, fs, xlabels):
    act, inact = X[X.Activity == 1][column], X[X.Activity == 0][column]
    bp = ax.boxplot([inact, act], widths=0.55, patch_artist=True,
                    tick_labels=["Inactive", "Active"],
                    medianprops=dict(color="black", lw=0.8),
                    flierprops=dict(marker=".", markersize=1.5,
                                    markerfacecolor="0.4",
                                    markeredgecolor="0.4"))
    for patch, colour in zip(bp["boxes"], (INACTIVE, ACTIVE)):
        patch.set_facecolor(colour)
    p = float(stat["p_value"])
    p_text = f"{p:.4f}"
    star = " *" if p < 0.05 else ""
    p_label = f"p = {p_text}{star}"
    ax.set_title(f"{NAMES[column]}\n{p_label}",
                 fontsize=fs - 1, **BI)
    ax.tick_params(axis="y", labelsize=fs - 1.5)
    if xlabels:
        ax.tick_params(axis="x", labelsize=fs - 1, length=0, pad=2)
    else:
        ax.set_xticklabels([])
        ax.tick_params(axis="x", length=0)


def legend(fig, y):
    handles = [plt.Rectangle((0, 0), 1, 1, color=ACTIVE, label="Active"),
               plt.Rectangle((0, 0), 1, 1, color=INACTIVE, label="Inactive")]
    fig.legend(handles=handles, fontsize=8, frameon=False, ncol=2,
               loc="lower center", bbox_to_anchor=(0.5, y),
               columnspacing=2.0, handlelength=1.4, handleheight=0.9)


def build_main(data, fs=9.0):
    fig = plt.figure(figsize=(6.9, 9.3))
    outer = fig.add_gridspec(1, 3, wspace=0.30, left=0.070, right=0.985,
                             top=0.925, bottom=0.075)
    ylim = max(max(X[X.Activity == v][r].mean() for r in RESIDUES
                   for v in (0, 1)) for X, _, _, _ in data.values()) * 1.22

    for col, (pathogen, _) in enumerate(PATHOGENS):
        X, residue_p, stats, _ = data[pathogen]
        inner = outer[0, col].subgridspec(
            len(HEADLINE) + 1, 1, hspace=0.80,
            height_ratios=[1.7] + [1] * len(HEADLINE))

        ax = fig.add_subplot(inner[0, 0])
        composition(ax, X, residue_p, ylim, fs)
        ax.text(0.5, 1.30, SPECIES[pathogen], transform=ax.transAxes,
                fontsize=9.5, ha="center", va="bottom", **BI)
        ax.text(-0.20, 1.34, "ABC"[col], transform=ax.transAxes, fontsize=12,
                fontweight="bold", va="top")

        for i, column in enumerate(HEADLINE):
            box(fig.add_subplot(inner[1 + i, 0]), X, column, stats[column],
                fs, xlabels=(i == len(HEADLINE) - 1))

    legend(fig, 0.030)
    #fig.text(0.5, 0.004, FOOTNOTE, ha="center", va="bottom", fontsize=6.5,
    #         fontstyle="italic", color="0.25")
    return fig


def build_supplement(data, fs=8.0):
    rows = len(ALL_DESCRIPTORS)
    fig, axes = plt.subplots(rows, 3, figsize=(6.9, 9.4),
                             gridspec_kw=dict(hspace=0.95, wspace=0.38,
                                              left=0.075, right=0.985,
                                              top=0.935, bottom=0.095))
    for col, (pathogen, _) in enumerate(PATHOGENS):
        X, _, stats, _ = data[pathogen]
        for row, column in enumerate(ALL_DESCRIPTORS):
            ax = axes[row, col]
            box(ax, X, column, stats[column], fs,
                xlabels=(row == rows - 1))
            if row == 0:
                ax.text(0.5, 1.82, SPECIES[pathogen], transform=ax.transAxes,
                        fontsize=10, ha="center", va="bottom", **BI)
                ax.text(-0.24, 1.86, "ABC"[col], transform=ax.transAxes,
                        fontsize=12, fontweight="bold", va="top")
    legend(fig, 0.032)
    fig.text(0.5, 0.002, FOOTNOTE, ha="center", va="bottom",
             fontsize=6.5, fontstyle="italic", color="0.25")
    return fig


def main():
    apply_style()
    data = {pathogen: analyse(pathogen) for pathogen, _ in PATHOGENS}
    print("writing:")
    save(build_main(data), "Figure4.png", smallest_pt=6.5)
    save(build_supplement(data), "FigureS6_descriptors.png", smallest_pt=6.5)

    stats = pd.DataFrame([row for _, _, _, rows in data.values()
                          for row in rows]).drop(columns="column")
    stats.to_csv(f"{RESULTS_DIR}/figure4_descriptor_stats.csv", index=False)
    print(f"\nstatistics -> {RESULTS_DIR}/figure4_descriptor_stats.csv")


if __name__ == "__main__":
    main()
