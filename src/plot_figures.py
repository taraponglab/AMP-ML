"""Per-model diagnostic figures written by pipeline.py: ROC, precision-recall,
confusion matrix, permutation importance and Y-randomization, one set per
pathogen and algorithm.
"""

import numpy as np
from sklearn.metrics import (ConfusionMatrixDisplay, average_precision_score,
                             confusion_matrix, precision_recall_curve,
                             roc_auc_score, roc_curve)

from config import FIGURES_DIR
from plot_style import ACTIVE, BI, INACTIVE, SPECIES, apply_style, plt, save

apply_style()

SMALLEST_PT = 7.0


def _title(pathogen, model_name):
    return f"{SPECIES.get(pathogen, pathogen)}  {model_name}"


def _save(fig, filename):
    save(fig, filename, smallest_pt=SMALLEST_PT, figdir=FIGURES_DIR,
         quiet=True)


def plot_roc_curve(y_test, y_prob, pathogen, model_name):
    fig, ax = plt.subplots(figsize=(3.4, 3.4))
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    ax.plot(fpr, tpr, color=ACTIVE,
            label=f"AUROC = {roc_auc_score(y_test, y_prob):.3f}")
    ax.plot([0, 1], [0, 1], ls="--", lw=0.8, color="0.5")
    ax.set_xlabel("False positive rate", **BI)
    ax.set_ylabel("True positive rate", **BI)
    ax.set_title(f"ROC  {_title(pathogen, model_name)}", **BI)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.legend(loc="lower right", frameon=False)
    _save(fig, f"{pathogen}_{model_name}_roc.png")


def plot_pr_curve(y_test, y_prob, pathogen, model_name):
    fig, ax = plt.subplots(figsize=(3.4, 3.4))
    precision, recall, _ = precision_recall_curve(y_test, y_prob)
    ax.plot(recall, precision, color=ACTIVE,
            label=f"AUPRC = {average_precision_score(y_test, y_prob):.3f}")
    ax.axhline(np.mean(y_test), ls="--", lw=0.8, color="0.5",
               label=f"prevalence = {np.mean(y_test):.3f}")
    ax.set_xlabel("Recall", **BI)
    ax.set_ylabel("Precision", **BI)
    ax.set_title(f"Precision-recall  {_title(pathogen, model_name)}",
                 **BI)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.legend(loc="lower left", frameon=False)
    _save(fig, f"{pathogen}_{model_name}_pr.png")


def plot_confusion_matrix_figure(y_test, y_pred, pathogen, model_name):
    fig, ax = plt.subplots(figsize=(3.4, 3.4))
    ConfusionMatrixDisplay(
        confusion_matrix=confusion_matrix(y_test, y_pred),
        display_labels=["Inactive", "Active"]).plot(ax=ax, colorbar=False,
                                                    cmap="Blues")
    ax.set_xlabel("Predicted label", **BI)
    ax.set_ylabel("True label", **BI)
    ax.set_title(f"Confusion matrix  {_title(pathogen, model_name)}",
                 **BI)
    _save(fig, f"{pathogen}_{model_name}_confusion_matrix.png")


def plot_permutation_importance(perm_df, pathogen, top_n=15):
    plot_df = perm_df.head(top_n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    ax.barh(plot_df["feature"], plot_df["importance_mean"],
            xerr=plot_df["importance_std"], color=ACTIVE,
            error_kw=dict(lw=0.7, ecolor="0.3"))
    ax.set_xlabel("Permutation importance (mean AP decrease)", **BI)
    ax.set_ylabel("Feature", **BI)
    ax.set_title(f"Permutation importance  "
                 f"{SPECIES.get(pathogen, pathogen)}  RF", **BI)
    ax.grid(axis="x", lw=0.4, color="0.9")
    ax.set_axisbelow(True)
    _save(fig, f"{pathogen}_rf_permutation_importance.png")


def plot_y_randomization(yrand_df, pathogen, model_name):
    subset = yrand_df[(yrand_df["pathogen"] == pathogen)
                      & (yrand_df["model"] == model_name)]
    if subset.empty:
        return
    fig, ax = plt.subplots(figsize=(3.4, 3.4))
    ax.plot(subset["run"], subset["pr_auc"], marker="o", markersize=3,
            color=ACTIVE, label="AUPRC")
    ax.plot(subset["run"], subset["roc_auc"], marker="s", markersize=3,
            color=INACTIVE, label="AUROC")
    ax.set_xlabel("Randomization run", **BI)
    ax.set_ylabel("Score", **BI)
    ax.set_ylim(0, 1.02)
    ax.set_title(f"Y-randomization  {_title(pathogen, model_name)}",
                 **BI)
    ax.legend(frameon=False)
    ax.grid(axis="y", lw=0.4, color="0.9")
    ax.set_axisbelow(True)
    _save(fig, f"{pathogen}_{model_name}_y_randomization.png")
