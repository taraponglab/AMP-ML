"""Plot corrected MTT Figure 7D: columns 1–5 map to 32,16,8,4,2 ug/mL.

Run from any directory: python src/plot_figure7d_corrected_mtt.py
Uses the same six-plate independence assumption as the Colab pipeline.
"""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
WORKBOOK = ROOT / 'src' / 'Thesis_In-Vitro_Data-Bank_EN_SL.V06.xlsx'
CONCENTRATIONS = [2, 4, 8, 16, 32]
COLUMN_BY_CONCENTRATION = {2: 5, 4: 4, 8: 3, 16: 2, 32: 1}
LAYOUT = {'SST-01': ['A', 'B'], 'Original AMP': ['D', 'E']}
COLORS = {'Control': '#1F5FA8', 'SST-01': '#F28E1C', 'Original AMP': '#2E9B3A'}


def analyse():
    raw = pd.read_excel(WORKBOOK, sheet_name='MTT experiment', header=None)
    plates, controls = [], []
    for exp, c0 in {1: 2, 2: 17}.items():
        for rnd, r0 in {1: 1, 2: 11, 3: 21}.items():
            plate = raw.iloc[r0:r0 + 8, c0:c0 + 12].astype(float)
            plate.index = list('ABCDEFGH')
            plate.columns = range(1, 13)
            blank = plate.loc['G', 1]
            control = plate.loc['G', [2, 3, 4]] - blank
            denominator = control.mean()
            if not np.isfinite(denominator) or denominator <= 0:
                raise ValueError(f'Invalid control: experiment {exp}, round {rnd}')
            controls.extend(control / denominator * 100)
            for group, rows in LAYOUT.items():
                for conc in CONCENTRATIONS:
                    column = COLUMN_BY_CONCENTRATION[conc]
                    values = (plate.loc[rows, column] - blank) / denominator * 100
                    if not np.isfinite(values).all():
                        raise ValueError(f'Missing MTT data: {exp}, {rnd}, {group}, {conc}')
                    plates.append(dict(exp=exp, rnd=rnd, group=group,
                                       concentration=conc, viability=values.mean()))
    data = pd.DataFrame(plates)
    summaries, tests = [], []
    for conc in CONCENTRATIONS:
        groups = {'Control': np.full(6, 100.0)}
        groups.update({g: data.loc[(data.group == g) &
                                   (data.concentration == conc), 'viability'].to_numpy()
                       for g in LAYOUT})
        omnibus = stats.kruskal(*groups.values())
        comparisons = {}
        if omnibus.pvalue < 0.05:
            names = list(groups)
            for i, a in enumerate(names):
                for b in names[i + 1:]:
                    result = stats.mannwhitneyu(groups[a], groups[b],
                                               alternative='two-sided', method='asymptotic')
                    tests.append(dict(concentration=conc, group_a=a, group_b=b,
                                      U=result.statistic, p_value=result.pvalue))
                    if a == 'Control':
                        comparisons[b] = result.pvalue
        for group in LAYOUT:
            values = groups[group]
            summaries.append(dict(concentration=conc, group=group,
                                  mean=values.mean(), sd=values.std(ddof=1),
                                  kruskal_p=omnibus.pvalue,
                                  p_vs_control=comparisons.get(group, np.nan)))
    return pd.DataFrame(summaries), np.asarray(controls), pd.DataFrame(tests)


def main():
    summary, controls, tests = analyse()
    output = ROOT / 'figures' / 'figure7_corrected_mtt'
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9,
                         'pdf.fonttype': 42, 'axes.spines.top': False,
                         'axes.spines.right': False, 'axes.labelweight': 'bold'})
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    x, width = np.arange(len(CONCENTRATIONS)), 0.26
    for index, group in enumerate(['Control', *LAYOUT]):
        if group == 'Control':
            means = np.full(5, controls.mean())
            deviations = np.full(5, controls.std(ddof=1))
            pvalues = None
        else:
            rows = summary[summary.group == group].set_index('concentration').loc[CONCENTRATIONS]
            means, deviations, pvalues = rows['mean'], rows.sd, rows.p_vs_control
        positions = x + (index - 1) * width
        ax.bar(positions, means, width, yerr=deviations, capsize=3,
               color=COLORS[group], edgecolor='black', linewidth=0.5,
               hatch='///' if group == 'Original AMP' else None,
               label='RPMI + 10% FBS (control)' if group == 'Control' else group)
        if pvalues is not None:
            for xpos, mean, sd, p in zip(positions, means, deviations, pvalues):
                if np.isfinite(p):
                    ax.text(xpos, mean + sd + 1.5, f'p = {p:.4f}',
                            ha='center', va='bottom', fontsize=7, rotation=90)
    ax.set_xticks(x, [str(c) for c in CONCENTRATIONS])
    ax.set_xlabel('Peptide concentration (µg/mL)')
    ax.set_ylabel('Cell viability (%)')
    ax.set_ylim(0, 145)
    ax.set_yticks(range(0, 141, 20))
    ax.text(-0.08, 1.03, 'D', transform=ax.transAxes, fontsize=12, fontweight='bold')
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.17), ncol=3, frameon=False)
    #fig.text(0.5, 0.015,
    #         'Kruskal–Wallis per concentration; post hoc two-sided Mann–Whitney U vs control.\n'
    #         'Unadjusted p; labels shown only when omnibus p < 0.05. Six plates assumed independent.',
    #         ha='center', fontsize=7)
    fig.subplots_adjust(bottom=0.26, top=0.93)
    for extension in ('png', 'pdf'):
        target = output / f'Figure7D_corrected_MTT_pvalues.{extension}'
        fig.savefig(target, dpi=400, bbox_inches='tight')
        print(target)
    plt.close(fig)
    summary.to_csv(output / 'Figure7D_corrected_MTT_summary.csv', index=False)
    tests.to_csv(output / 'Figure7D_corrected_MTT_posthoc.csv', index=False)


if __name__ == '__main__':
    main()
