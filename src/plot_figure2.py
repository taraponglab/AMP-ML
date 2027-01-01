"""Figure 2: active and inactive peptide counts per dataset.

    python plot_figure2.py

Writes figures/Figure2.png and Figure2.pdf.
"""

import os

import numpy as np
import pandas as pd

from config import PROJECT_ROOT, RAW_DIR, VALID_PATHOGENS
from plot_style import (ACTIVE, BI, INACTIVE, PATHOGENS, apply_style, plt,
                        save)

PROC = os.path.join(PROJECT_ROOT, "data", "processed")
RESULTS = os.path.join(PROJECT_ROOT, "results")


def counts(pathogen):
    out = {}
    for split in ("train", "test"):
        y = pd.read_csv(f"{PROC}/{pathogen}/y_{split}.csv").iloc[:, 0]
        out[split] = (int((y == 0).sum()), int((y == 1).sum()))
    return out


def inactive_pool():
    raw = pd.read_csv(f"{RAW_DIR}/{VALID_PATHOGENS[0]}/raw_sequences.csv",
                      sep="\t")
    return int((raw["Activity"] == 0).sum())


def main():
    apply_style()
    pool = inactive_pool()
    fig, axes = plt.subplots(3, 2, figsize=(7.0, 8.6),
                             gridspec_kw=dict(width_ratios=[1, 1.5],
                                              hspace=0.55, wspace=0.28))
    rows = []
    for r, (pathogen, short) in enumerate(PATHOGENS):
        c = counts(pathogen)
        tr_in, tr_act = c["train"]
        te_in, te_act = c["test"]

        pie = axes[r, 0]
        pie.pie([tr_in, tr_act], colors=[INACTIVE, ACTIVE],
                autopct="%1.1f%%", startangle=90, counterclock=False,
                textprops=dict(color="white", fontsize=8, **BI),
                wedgeprops=dict(linewidth=0.4, edgecolor="white"))
        pie.set_title(f"{short} - Train Set", fontsize=9, **BI)
        pie.legend(["Inactive (0)", "Active (1)"], fontsize=7.5,
                   loc="upper center", bbox_to_anchor=(0.5, -0.02),
                   ncol=2, frameon=False, columnspacing=1.0, handlelength=1.2)
        pie.text(-0.22, 1.02, "ABC"[r], transform=pie.transAxes, fontsize=12,
                 fontweight="bold", va="bottom")

        bar = axes[r, 1]
        x = np.arange(2)
        bar.bar(x - 0.2, [tr_in, te_in], 0.4, color=INACTIVE,
                label="Inactive (0)")
        bar.bar(x + 0.2, [tr_act, te_act], 0.4, color=ACTIVE,
                label="Active (1)")
        for xi, v in zip(x - 0.2, (tr_in, te_in)):
            bar.text(xi, v + 8, str(v), ha="center", fontsize=8, **BI)
        for xi, v in zip(x + 0.2, (tr_act, te_act)):
            bar.text(xi, v + 8, str(v), ha="center", fontsize=8, **BI)
        bar.set_xticks(x)
        bar.set_xticklabels(["Train", "Test"], fontsize=8.5, **BI)
        bar.set_xlabel("Data Set", fontsize=8.5, **BI)
        bar.set_ylabel("Count", fontsize=8.5, **BI)
        bar.set_title(short, fontsize=9, **BI)
        bar.set_ylim(0, max(tr_in, tr_act) * 1.32)
        bar.tick_params(labelsize=8)
        bar.grid(axis="y", lw=0.4, color="0.9")
        bar.set_axisbelow(True)
        bar.legend(fontsize=7.5, frameon=False, loc="upper right")

        rows.append({"pathogen": pathogen, "train_inactive": tr_in,
                     "train_active": tr_act, "test_inactive": te_in,
                     "test_active": te_act,
                     "train_total": tr_in + tr_act,
                     "test_total": te_in + te_act})

    #fig.text(0.5, 0.012,
    #         f"All {pool} peptides without reported antimicrobial activity "
    #         f"are used, as one pool shared by all three models.",
    #         ha="center", fontsize=7.5, **BI)

    for row in rows:
        row["inactive_pool_shared"] = pool
    pd.DataFrame(rows).to_csv(f"{RESULTS}/dataset_counts.csv", index=False)
    print("writing:")
    save(fig, "Figure2.png", smallest_pt=7.5)
    print()
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
