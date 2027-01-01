"""Figure 3: UMAP of the descriptor space (A-C) and Spearman correlation
networks of descriptors in active peptides (D-F), plus one full-page
network per pathogen carrying every edge value.

    python plot_figure3.py

Writes figures/Figure3.{png,pdf},
figures/FigureS{3,4,5}_network_{KP,EC,PS}.{png,pdf},
results/figure3_umap_coordinates.csv and
results/spearman_network_edges.csv.
"""

import os

import numpy as np
import pandas as pd
import umap
from matplotlib.patheffects import withStroke
from scipy.stats import spearmanr
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from config import PROJECT_ROOT, RANDOM_STATE, RAW_DIR
from features import AMINO_ACIDS, build_feature_table
from plot_style import (ACTIVE, BI, INACTIVE, PATHOGENS, SPECIES, apply_style,
                        plt, save)

RESULTS = os.path.join(PROJECT_ROOT, "results")

DESCRIPTOR_NODE, RESIDUE_NODE = "#1BA87E", "#E8601C"
POSITIVE_EDGE, NEGATIVE_EDGE = "#2C5F9E", "#B03A2E"
RHO_MIN, P_MAX, STRONG, LABEL_MIN = 0.3, 0.05, 0.5, 0.7
SMALLEST_PT = 6.0
SUPPLEMENT_NUMBER = {"KP": 3, "EC": 4, "PS": 5}
PANEL_SPAN = 2.50

DESCRIPTORS = ["Length", "Charge", "Hydrophobicity", "Molecular_Weight",
               "Number_of_Cysteines", "Number_of_Disulfide_Bridges",
               "Isoelectric_Point", "Helix", "Turn", "Sheet", "Flexibility"]
SHORT = {"Number_of_Disulfide_Bridges": "CysPr",
         "Number_of_Cysteines": "Cys",
         "Isoelectric_Point": "pI", "Molecular_Weight": "MW",
         "Hydrophobicity": "Hphob", "Flexibility": "Flex",
         "Length": "Len", "Charge": "Chg"}


def table(pathogen):
    raw = pd.read_csv(f"{RAW_DIR}/{pathogen}/raw_sequences.csv", sep="\t")
    X = build_feature_table(raw.Sequence)
    X["Activity"] = raw.Activity.values
    return X


def _emptiest_corner(Z, box=0.34):
    corners = {"upper right": (Z[:, 0] > 1 - box) & (Z[:, 1] > 1 - box),
               "upper left": (Z[:, 0] < box) & (Z[:, 1] > 1 - box),
               "lower right": (Z[:, 0] > 1 - box) & (Z[:, 1] < box),
               "lower left": (Z[:, 0] < box) & (Z[:, 1] < box)}
    return min(corners, key=lambda k: corners[k].sum())


def umap_panel(ax, X, short, species):
    cols = [c for c in X.columns if c != "Activity"]
    Z = umap.UMAP(n_neighbors=15, min_dist=0.1, metric="euclidean",
                  random_state=RANDOM_STATE).fit_transform(
        StandardScaler().fit_transform(X[cols]))
    Z = MinMaxScaler().fit_transform(Z)
    y = X.Activity.values
    ax.scatter(Z[y == 0, 0], Z[y == 0, 1], s=9, color=INACTIVE,
               label="Inactive", linewidths=0)
    ax.scatter(Z[y == 1, 0], Z[y == 1, 1], s=9, color=ACTIVE, label="Active",
               linewidths=0)
    ax.set_title(species, fontsize=9, **BI)
    ax.set_xlabel("UMAP1", fontsize=8, **BI)
    ax.set_ylabel("UMAP2", fontsize=8, **BI)
    ax.tick_params(labelsize=7)
    ax.legend(fontsize=6.5, frameon=False, loc=_emptiest_corner(Z),
              handletextpad=0.25, borderpad=0.25, labelspacing=0.3,
              markerscale=1.1)
    return pd.DataFrame({"pathogen": short, "UMAP1": Z[:, 0],
                         "UMAP2": Z[:, 1], "Activity": y})


def correlations(X, short):
    act = X[X.Activity == 1]
    cols = [c for c in DESCRIPTORS + list(AMINO_ACIDS) if act[c].std() > 0]
    act = act[cols]
    rho, pval = spearmanr(act.values)
    names = list(act.columns)
    ordered = ([n for n in DESCRIPTORS if n in names]
               + [n for n in AMINO_ACIDS if n in names])

    pairs = [(i, j) for i in range(len(names))
             for j in range(i + 1, len(names))]

    edges, links = [], []
    # Use unadjusted Spearman p-values for edge selection.
    for i, j in pairs:
        if abs(rho[i, j]) >= RHO_MIN and pval[i, j] < P_MAX:
            links.append((names[i], names[j], abs(rho[i, j])))
            edges.append({"pathogen": short, "a": names[i], "b": names[j],
                          "rho": round(float(rho[i, j]), 3),
                          "p": f"{pval[i, j]:.2e}"})
    return ordered, links, edges, len(pairs)


def _fit(pos, half=1.0):
    pos = pos - (pos.max(axis=0) + pos.min(axis=0)) / 2
    span = (pos.max(axis=0) - pos.min(axis=0)).max()
    return pos * (2 * half / span) if span > 0 else pos


def _spread(pos, src, dst, weights, seed, iterations):
    rng = np.random.default_rng(seed)
    pos = pos + rng.normal(0, 0.01, pos.shape)
    k = 2.2 * np.sqrt(1.0 / len(pos))
    temperature = 0.30
    for _ in range(iterations):
        delta = pos[:, None, :] - pos[None, :, :]
        dist = np.linalg.norm(delta, axis=-1)
        np.fill_diagonal(dist, np.inf)
        dist = np.maximum(dist, 0.02)
        disp = (delta * (k ** 2 / dist ** 2)[..., None]).sum(axis=1)
        if len(src):
            d = pos[src] - pos[dst]
            dnorm = np.maximum(np.linalg.norm(d, axis=1), 1e-9)
            pull = (d / dnorm[:, None]) * (dnorm ** 2 / k)[:, None] \
                * weights[:, None]
            np.add.at(disp, src, -pull)
            np.add.at(disp, dst, pull)
        length = np.maximum(np.linalg.norm(disp, axis=1), 1e-9)
        pos += disp / length[:, None] * np.minimum(length, temperature)[:, None]
        temperature *= 0.985
    return pos


def _separate(pos, half_w, half_h, iterations=400, step=0.35):
    need_x = half_w[:, None] + half_w[None, :]
    need_y = half_h[:, None] + half_h[None, :]
    eye = np.eye(len(pos), dtype=bool)
    for _ in range(iterations):
        dx = pos[:, None, 0] - pos[None, :, 0]
        dy = pos[:, None, 1] - pos[None, :, 1]
        over_x, over_y = need_x - np.abs(dx), need_y - np.abs(dy)
        hit = (over_x > 0) & (over_y > 0) & ~eye
        if not hit.any():
            break
        wide = (over_x / need_x) < (over_y / need_y)
        push_x = np.where(hit & wide,
                          np.copysign(over_x * step / 2,
                                      np.where(dx == 0, 1.0, dx)), 0.0)
        push_y = np.where(hit & ~wide,
                          np.copysign(over_y * step / 2,
                                      np.where(dy == 0, 1.0, dy)), 0.0)
        pos[:, 0] += push_x.sum(axis=1)
        pos[:, 1] += push_y.sum(axis=1)
    return pos


def _label_size(name, panel_in, pad=0.035):
    text = SHORT.get(name, name).replace("$_{", "").replace("}$", "")
    units_per_in = PANEL_SPAN / panel_in
    width = (0.58 * SMALLEST_PT * len(text) / 72.0) * units_per_in
    height = (1.35 * SMALLEST_PT / 72.0) * units_per_in
    return width / 2 + pad, height / 2 + pad * 0.85


def _text_size(text, panel_in, pad=0.035):
    units_per_in = PANEL_SPAN / panel_in
    width = (0.58 * SMALLEST_PT * len(text) / 72.0) * units_per_in
    height = (1.35 * SMALLEST_PT / 72.0) * units_per_in
    return width / 2 + pad, height / 2 + pad * 0.85


def spring_layout(nodes, links, edges, panel_in, label_from, fill=1.0,
                  seed=RANDOM_STATE, iterations=500):
    idx = {name: i for i, name in enumerate(nodes)}
    n = len(nodes)
    angle = np.linspace(0, 2 * np.pi, n, endpoint=False)
    pos = np.c_[np.cos(angle), np.sin(angle)]

    w = np.array([w for _, _, w in links], dtype=float)
    if len(w):
        w = 0.25 + 0.75 * (w - w.min()) / max(w.max() - w.min(), 1e-9)
    src = np.array([idx[a] for a, _, _ in links], dtype=int)
    dst = np.array([idx[b] for _, b, _ in links], dtype=int)

    pos = _fit(_spread(pos, src, dst, w, seed, iterations), fill)
    sizes = np.array([_label_size(name, panel_in) for name in nodes])

    tagged = [] if label_from is None else [
        (idx[a], idx[b], f"{e['rho']:.2f}")
        for (a, b, weight), e in zip(links, edges) if weight >= label_from]

    if tagged:
        half = np.array(list(sizes) + [_text_size(t, panel_in, pad=0.020)
                                       for _, _, t in tagged])
        lab = np.array([(pos[a] + pos[b]) / 2 for a, b, _ in tagged])
        for _ in range(6):
            pts = _separate(np.vstack([pos, lab]), half[:, 0], half[:, 1],
                            iterations=200)
            pos, lab = pts[:n], pts[n:]
            for k, (a, b, _) in enumerate(tagged):
                span = pos[b] - pos[a]
                t = np.clip(float((lab[k] - pos[a]) @ span)
                            / (float(span @ span) or 1.0), 0.24, 0.76)
                lab[k] = pos[a] + t * span
            both = _fit(np.vstack([pos, lab]), fill)
            pos, lab = both[:n], both[n:]

    for _ in range(5):
        pos = _fit(_separate(pos, sizes[:, 0], sizes[:, 1]), fill)

    placed = []
    if tagged:
        taken = [(pos[i, 0], pos[i, 1], *_label_size(name, panel_in,
                                                     pad=0.012))
                 for i, name in enumerate(nodes)]
        for a, b, text in sorted(tagged, key=lambda t: -len(t[2])):
            hw, hh = _text_size(text, panel_in, pad=0.012)
            for t in (0.5, 0.42, 0.58, 0.34, 0.66, 0.28, 0.72, 0.24, 0.76):
                x, y = pos[a] + t * (pos[b] - pos[a])
                if _free((x, y, hw, hh), taken):
                    taken.append((x, y, hw, hh))
                    placed.append((x, y, text))
                    break
    return {name: pos[i] for name, i in idx.items()}, placed


def _free(box, taken):
    x, y, hw, hh = box
    for bx, by, bhw, bhh in taken:
        if abs(x - bx) < hw + bhw and abs(y - by) < hh + bhh:
            return False
    return True


def network_panel(ax, ordered, links, edges, species, panel_in, n_tests,
                  label_from=None, node_scale=1.0, subtitle=True, fill=1.0):
    pos, labelled = spring_layout(ordered, links, edges, panel_in,
                                  label_from, fill)
    strong = sum(1 for _, _, w in links if w >= STRONG)

    for (a, b, w), e in zip(links, edges):
        (x0, y0), (x1, y1) = pos[a], pos[b]
        ax.plot([x0, x1], [y0, y1],
                lw=(0.25 + 2.2 * max(0.0, w - RHO_MIN)) * node_scale ** 0.4,
                color=POSITIVE_EDGE if e["rho"] > 0 else NEGATIVE_EDGE,
                alpha=0.16 + 0.70 * (max(0.0, w - RHO_MIN) / 0.7) ** 0.8,
                solid_capstyle="round", zorder=1)

    for x, y, text in labelled:
        ax.text(x, y, text, fontsize=SMALLEST_PT, ha="center", va="center",
                zorder=2, color="0.1",
                bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none",
                          alpha=0.85))

    for n in ordered:
        x, y = pos[n]
        descriptor = n in DESCRIPTORS
        ax.scatter([x], [y], s=(210 if descriptor else 120) * node_scale,
                   zorder=3, linewidths=0.5, edgecolors="0.15",
                   color=DESCRIPTOR_NODE if descriptor else RESIDUE_NODE)
        ax.text(x, y, SHORT.get(n, n), fontsize=SMALLEST_PT, ha="center",
                va="center", zorder=4, color="black", fontweight="bold",
                clip_on=False,
                path_effects=[withStroke(linewidth=1.5, foreground="white",
                                         alpha=0.85)])

    half = PANEL_SPAN / 2
    ax.set_xlim(-half, half)
    ax.set_ylim(-half - 0.22, half + (0.40 if subtitle else 0.10))
    ax.set_aspect("equal")
    ax.axis("off")
    ax.text(0, half + (0.24 if subtitle else 0.05), species, ha="center",
            va="bottom", fontsize=8.5, **BI)
    #if subtitle:
    #    ax.text(0, half + 0.08, "Spearman correlation network", ha="center",
    #            va="bottom", fontsize=7.5, color="0.25")
    shown = ("every ρ labelled" if label_from == RHO_MIN
             else f"ρ shown for |ρ| ≥ {LABEL_MIN}; all in Figs S3-S5")
    #ax.text(0, -half - 0.06,
    #        f"|ρ| ≥ {RHO_MIN}, p < {P_MAX:.2f} (unadjusted,\n"
    #        f"{n_tests} pairs)   {len(edges)} edges, "
    #        f"{strong} at |ρ| ≥ {STRONG}\n{shown}",
    #        ha="center", va="top", fontsize=6.5, color="0.25",
    #        linespacing=1.5)


def legend(fig, y):
    dot = dict(marker="o", ls="", markersize=5, markeredgecolor="none")
    handles = [plt.Line2D([], [], markerfacecolor=DESCRIPTOR_NODE,
                          label="Physicochemical descriptors", **dot),
               plt.Line2D([], [], markerfacecolor=RESIDUE_NODE,
                          label="Residue", **dot),
               plt.Line2D([], [], color=POSITIVE_EDGE, lw=1.4,
                          label="Positive ρ"),
               plt.Line2D([], [], color=NEGATIVE_EDGE, lw=1.4,
                          label="Negative ρ")]
    fig.legend(handles=handles, fontsize=7, frameon=False, ncol=4,
               loc="lower center", bbox_to_anchor=(0.5, y), columnspacing=2.2)


def supplement(ordered, links, edges, species, short, n_tests):
    fig = plt.figure(figsize=(7.0, 7.9))
    ax = fig.add_axes([0.01, 0.065, 0.98, 0.915])
    network_panel(ax, ordered, links, edges, species, 6.8, n_tests,
                  label_from=RHO_MIN, node_scale=2.6, subtitle=False,
                  fill=1.12)
    legend(fig, 0.004)
    save(fig, f"FigureS{SUPPLEMENT_NUMBER[short]}_network_{short}.png",
         smallest_pt=SMALLEST_PT)


def main():
    apply_style()
    fig = plt.figure(figsize=(7.0, 6.3))
    gs_top = fig.add_gridspec(1, 3, wspace=0.34, left=0.075, right=0.985,
                              top=0.960, bottom=0.640)
    gs_bottom = fig.add_gridspec(1, 3, wspace=0.03, left=0.015, right=0.995,
                                 top=0.551, bottom=0.105)

    coords, all_edges = [], []
    print("writing:")
    for col, (pathogen, short) in enumerate(PATHOGENS):
        X = table(pathogen)
        species = SPECIES[pathogen]
        ordered, links, edges, n_tests = correlations(X, short)
        all_edges += edges

        top = fig.add_subplot(gs_top[0, col])
        coords.append(umap_panel(top, X, short, species))
        top.text(-0.26, 1.16, "ABC"[col], transform=top.transAxes,
                 fontsize=12, fontweight="bold", va="top")

        bottom = fig.add_subplot(gs_bottom[0, col])
        network_panel(bottom, ordered, links, edges, species, 2.25,
                      n_tests, label_from=LABEL_MIN)
        bottom.text(0.01, 1.07, "DEF"[col], transform=bottom.transAxes,
                    fontsize=12, fontweight="bold", va="top")

        supplement(ordered, links, edges, species, short, n_tests)

    legend(fig, 0.035)
    pd.concat(coords).to_csv(f"{RESULTS}/figure3_umap_coordinates.csv",
                             index=False)
    pd.DataFrame(all_edges).to_csv(f"{RESULTS}/spearman_network_edges.csv",
                                   index=False)
    save(fig, "Figure3.png", smallest_pt=SMALLEST_PT)
    for short in ("KP", "EC", "PS"):
        n = sum(1 for e in all_edges if e["pathogen"] == short)
        print(f"  {short}: {n} significant correlations")


if __name__ == "__main__":
    main()