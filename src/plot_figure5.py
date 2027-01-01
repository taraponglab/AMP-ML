"""Figure 5: model comparison on the identity-disjoint split.

    python plot_figure5.py

Writes figures/Figure5.png and Figure5.pdf.
"""

import os

import joblib
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec
from sklearn.metrics import (average_precision_score, matthews_corrcoef,
                             precision_recall_curve, roc_auc_score, roc_curve)

from config import PROJECT_ROOT
from plot_style import BI, PATHOGENS, apply_style, plt, save
from validation import y_randomization_test

PROC = os.path.join(PROJECT_ROOT, "data", "processed")
MODELS = os.path.join(PROJECT_ROOT, "models")
RESULTS = os.path.join(PROJECT_ROOT, "results")

ORDER = [("random_forest", "RF"), ("gradient_boosting", "GB"),
         ("adaboost", "ADA"), ("xgboost", "XGB"), ("svm", "SVM")]
COLUMNS = ["accuracy", "precision", "sensitivity", "f1",
           "specificity", "mcc"]
HEADERS = ["ACC", "PRE", "SENS", "F1", "SPEC", "MCC"]
COLOURS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]

SMALLEST_PT = 6.0


def load(pathogen):
    X = pd.read_csv(f"{PROC}/{pathogen}/X_test.csv")
    y = pd.read_csv(f"{PROC}/{pathogen}/y_test.csv").iloc[:, 0].values
    return X, y


def heatmap(ax, metrics, pathogen):
    rows = []
    for key, _ in ORDER:
        r = metrics[(metrics.pathogen == pathogen) & (metrics.model == key)]
        rows.append([float(r[c].iloc[0]) for c in COLUMNS])
    data = np.array(rows)
    im = ax.imshow(data, cmap="Blues", vmin=0.0, vmax=1.0, aspect="auto")
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            ax.text(j, i, f"{data[i, j]:.2f}", ha="center", va="center",
                    fontsize=SMALLEST_PT, fontstyle="italic",
                    color="white" if data[i, j] > 0.6 else "black")
    ax.set_xticks(range(len(HEADERS)))
    ax.set_xticklabels(HEADERS, rotation=45, ha="right",
                       fontsize=SMALLEST_PT, **BI)
    ax.set_yticks(range(len(ORDER)))
    ax.set_yticklabels([s for _, s in ORDER], fontsize=6.5, **BI)
    ax.set_title("TEST Metrics Heatmap", fontsize=7.5, **BI)
    ax.tick_params(length=0)
    cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04,
                      ticks=np.arange(0, 1.01, 0.2))
    cb.ax.tick_params(labelsize=SMALLEST_PT)
    for t in cb.ax.get_yticklabels():
        t.set_fontweight("bold"); t.set_fontstyle("italic")
    return data


def curves(ax_roc, ax_pr, pathogen, X, y):
    for (key, short), colour in zip(ORDER, COLOURS):
        model = joblib.load(f"{MODELS}/{pathogen}/{key}.joblib")
        p = model.predict_proba(X)[:, 1]
        fpr, tpr, _ = roc_curve(y, p)
        ax_roc.plot(fpr, tpr, color=colour, lw=1.0,
                    label=f"{short} (AUROC={roc_auc_score(y, p):.3f})")
        prec, rec, _ = precision_recall_curve(y, p)
        ax_pr.plot(rec, prec, color=colour, lw=1.0,
                   label=f"{short} (AUPRC={average_precision_score(y, p):.3f})")
    ax_roc.plot([0, 1], [0, 1], "k--", lw=0.8)
    for ax, xlab, ylab, title in (
            (ax_roc, "1 − SPEC", "SENS", "AUROC Curve"),
            (ax_pr, "SENS", "PRE", "AUPRC Curve")):
        ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1.05)
        ax.set_xlabel(xlab, fontsize=7, **BI)
        ax.set_ylabel(ylab, fontsize=7, **BI)
        ax.set_title(title, fontsize=7.5, **BI)
        ax.tick_params(labelsize=SMALLEST_PT)
        for t in ax.get_xticklabels() + ax.get_yticklabels():
            t.set_fontweight("bold"); t.set_fontstyle("italic")
        ax.legend(fontsize=SMALLEST_PT,
                  loc="lower right" if ax is ax_roc else "lower left",
                  frameon=True, framealpha=1.0, edgecolor="0.5",
                  handlelength=1.4, borderpad=0.3, labelspacing=0.25)


def yrand(ax, pathogen, short, X_test, y_test):
    Xtr = pd.read_csv(f"{PROC}/{pathogen}/X_train.csv")
    ytr = pd.read_csv(f"{PROC}/{pathogen}/y_train.csv").iloc[:, 0].values
    rf = joblib.load(f"{MODELS}/{pathogen}/random_forest.joblib")
    runs = pd.DataFrame(y_randomization_test(rf, Xtr, ytr, X_test, y_test,
                                             n_runs=10, random_state=42))
    p = rf.predict_proba(X_test)[:, 1]
    orig_pr = average_precision_score(y_test, p)
    orig_mcc = matthews_corrcoef(y_test, rf.predict(X_test))

    ax.scatter(runs.pr_auc, runs.mcc, s=26, color="#1f77b4", label="Y-random",
               zorder=3)
    ax.scatter([orig_pr], [orig_mcc], s=26, color="#ff7f0e", label="Original",
               zorder=4)
    ax.set_title(short, fontsize=8, **BI)
    ax.set_xlabel("AUPRC", fontsize=7, **BI)
    ax.set_ylabel("MCC", fontsize=7, **BI)
    ax.tick_params(labelsize=SMALLEST_PT)
    for t in ax.get_xticklabels() + ax.get_yticklabels():
        t.set_fontweight("bold"); t.set_fontstyle("italic")
    ax.legend(fontsize=SMALLEST_PT, loc="upper left", frameon=True,
              framealpha=1.0,
              edgecolor="0.5", handlelength=1.0, borderpad=0.3)
    runs["auprc_original"] = orig_pr
    runs["mcc_original"] = orig_mcc
    ax.text(0.97, 0.03,
            f"AUPRC_random: {runs.pr_auc.mean():.3f}\n"
            f"MCC_random: {runs.mcc.mean():.3f}\n"
            f"AUPRC_original: {orig_pr:.3f}\n"
            f"MCC_original: {orig_mcc:.3f}",
            transform=ax.transAxes, fontsize=SMALLEST_PT, ha="right",
            va="bottom")
    return runs


def main():
    apply_style()
    metrics = pd.read_csv(f"{RESULTS}/all_model_results.csv")

    fig = plt.figure(figsize=(7.6, 10.6))
    gs = GridSpec(4, 3, figure=fig, hspace=0.80, wspace=0.42,
                  width_ratios=[1.3, 1, 1],
                  height_ratios=[1, 1, 1, 1.15])

    collected = []
    for row, (pathogen, short) in enumerate(PATHOGENS):
        X, y = load(pathogen)
        ax_h = fig.add_subplot(gs[row, 0])
        ax_roc = fig.add_subplot(gs[row, 1])
        ax_pr = fig.add_subplot(gs[row, 2])
        heatmap(ax_h, metrics, pathogen)
        curves(ax_roc, ax_pr, pathogen, X, y)
        ax_h.text(-0.42, 1.22, "ABC"[row], transform=ax_h.transAxes,
                  fontsize=13, fontweight="bold", va="top")

    for col, (pathogen, short) in enumerate(PATHOGENS):
        X, y = load(pathogen)
        ax = fig.add_subplot(gs[3, col])
        collected.append(yrand(ax, pathogen, short, X, y).assign(pathogen=pathogen))
        if col == 0:
            ax.text(-0.42, 1.22, "D", transform=ax.transAxes, fontsize=13,
                    fontweight="bold", va="top")

    pd.concat(collected).to_csv(
        f"{RESULTS}/y_randomization_rf_with_mcc.csv", index=False)
    print("writing:")
    save(fig, "Figure5.png", smallest_pt=SMALLEST_PT)


if __name__ == "__main__":
    main()
