"""Permutation importance and SHAP for the fitted models."""

import os

import numpy as np
import pandas as pd
import shap
from sklearn.inspection import permutation_importance

from config import FIGURES_DIR, RANDOM_STATE, RESULTS_DIR
from plot_style import BI, SPECIES, apply_style, plt, save

apply_style()

SHAP_SAMPLE = 100


def binary_shap_values(values):
    if isinstance(values, list):
        values = values[1] if len(values) == 2 else values[0]
    elif isinstance(values, np.ndarray) and values.ndim == 3:
        values = values[:, :, 1]
    values = np.asarray(values)
    if values.ndim != 2:
        raise ValueError(f"expected a 2D SHAP matrix, got {values.shape}")
    return values


def run_permutation_importance(model, X_test, y_test, pathogen=None):
    result = permutation_importance(
        model, X_test, y_test, n_repeats=10, random_state=RANDOM_STATE,
        scoring="average_precision")

    perm_df = pd.DataFrame({
        "feature": X_test.columns,
        "importance_mean": result.importances_mean,
        "importance_std": result.importances_std
    }).sort_values("importance_mean", ascending=False)

    if pathogen is not None:
        os.makedirs(RESULTS_DIR, exist_ok=True)
        perm_df.to_csv(
            os.path.join(RESULTS_DIR,
                         f"{pathogen}_rf_permutation_importance.csv"),
            index=False)

    return result, perm_df


def run_shap_analysis(model, X_test, pathogen, max_display=15):
    os.makedirs(FIGURES_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    sample = (X_test.sample(SHAP_SAMPLE, random_state=RANDOM_STATE)
              if len(X_test) > SHAP_SAMPLE else X_test)
    values = binary_shap_values(shap.TreeExplainer(model).shap_values(sample))

    shap_df = pd.DataFrame({
        "feature": sample.columns,
        "mean_abs_shap": np.abs(values).mean(axis=0)
    }).sort_values("mean_abs_shap", ascending=False)
    shap_df.to_csv(
        os.path.join(RESULTS_DIR, f"{pathogen}_rf_shap_importance.csv"),
        index=False)

    for plot_type, suffix in (("bar", "bar"), ("dot", "beeswarm")):
        plt.figure()
        shap.summary_plot(values, sample, plot_type=plot_type,
                          max_display=max_display, show=False)
        fig = plt.gcf()
        ax = plt.gca()
        ax.set_xlabel(ax.get_xlabel(), **BI)
        ax.set_title(f"SHAP  {SPECIES.get(pathogen, pathogen)}  RF", **BI)
        ax.tick_params(labelsize=6.5)
        for text in fig.findobj(plt.Text):
            if text.get_fontsize() < 6.5:
                text.set_fontsize(6.5)
        fig.set_size_inches(5.2, 4.2)
        save(fig, f"{pathogen}_rf_shap_{suffix}.png", smallest_pt=6.5,
             figdir=FIGURES_DIR, quiet=True)

    return shap_df
