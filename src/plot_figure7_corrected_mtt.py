"""Figure 7 with corrected, reversed MTT concentration-to-column mapping.

User-corrected layout: columns 1,2,3,4,5 = 32,16,8,4,2 ug/mL.
Raw OD readings and time-kill calculations are unchanged.
Run: python src/plot_figure7_corrected_mtt.py
Outputs: figures/figure7_corrected_mtt/ (new files; originals preserved).
Six plates are still assumed independent for the requested KW/MWU analysis.
"""
from pathlib import Path
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
XLSX = ROOT / 'src' / 'Thesis_In-Vitro_Data-Bank_EN_SL.V06.xlsx'
OUT = ROOT / 'figures' / 'figure7_corrected_mtt'
OUT.mkdir(parents=True, exist_ok=True)
SHEETS = pd.ExcelFile(XLSX).sheet_names
# 2. Settings
# Time-kill (A-C): set to True ONLY if 'Raw counts' are your own measured drop-plate counts.
# Leave False while their origin is unconfirmed: the time-kill figure is then not made.
TIMEKILL_COUNTS_CONFIRMED_MEASURED = True   # author confirmed 2026-12-12: own measured drop-plate counts
# --- MTT plate layout (confirmed): rows A-B = SST-01, rows D-E = Original AMP,
#     columns 1-5 = 32, 16, 8, 4, 2 ug/mL, untreated control = G2-G4, blank = G1
MTT_LAYOUT      = {'SST-01': ['A', 'B'], 'Original AMP': ['D', 'E']}
MTT_CONCS       = [2, 4, 8, 16, 32]
MTT_COLUMN_BY_CONC = {2: 5, 4: 4, 8: 3, 16: 2, 32: 1}
CONTROL_WELLS   = ('G', [2, 3, 4])
BLANK_WELL      = ('G', 1)
EXPERIMENT_COLS = {1: 2, 2: 17}          # first data column of each experiment (0-based)
ROUND_ROWS      = {1: 1, 2: 11, 3: 21}   # first data row of each round (0-based)

# --- Time-kill drop plate
DROP_VOLUME_ML = 0.01                    # 10 uL drops
TK_STYLE = {   # condition: (colour, marker, line style), as in the example figure
    'Growth control':        ('#2CA02C', '^', ':'),
    'Gentamicin (16 µg/mL)': ('#FF7F0E', 's', '--'),
    'SST-01 (16 µg/mL)':     ('#1F77B4', 'o', '-'),
}
TK_SPECIES = ['Klebsiella pneumoniae', 'Escherichia coli', 'Pseudomonas aeruginosa']

MTT_COL = {'Control': '#1F5FA8', 'SST-01': '#F28E1C', 'Original AMP': '#2E9B3A'}
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'savefig.dpi': 400,
                     'savefig.bbox': 'tight', 'pdf.fonttype': 42, 'axes.spines.top': False, 'axes.spines.right': False,
                     'xtick.labelsize': 8, 'ytick.labelsize': 8, 'legend.fontsize': 9,
                     'axes.labelweight': 'bold', 'mathtext.default': 'bf'})   # bold axis titles, incl. Log10 subscript

def bold_ticks(fig):
    """Make the x- and y-axis numbers bold on every panel."""
    for ax in fig.axes:
        for lab in ax.get_xticklabels() + ax.get_yticklabels():
            lab.set_fontweight('bold')

# 3. Data checks (always run; saved with the outputs)
R = pd.read_excel(XLSX, sheet_name='Raw counts'); R.columns = [str(c).strip() for c in R.columns]
calc_rows = R[R['Result status'] == 'Calculated'].copy()
key = ['Species', 'Time', 'Condition']
sets = calc_rows.groupby(key)['CFU/mL'].apply(lambda v: tuple(round(float(x), 1) for x in sorted(v)))
report = [f'Time-kill run values: {sets.nunique()} distinct sets of 3 run values across {len(sets)} time points with colonies.',
          'Most repeated sets: ' + '; '.join(f'{k} at {v} points' for k, v in sets.value_counts().head(3).items()),
          'Independent plate counts rarely repeat like this: confirm these are measured counts before publishing.']
print('\n'.join(report))

"""## A-C · Time-kill in PPB (from raw drop-plate counts)

CFU/mL per run = mean colonies of the 3 drops at the selected dilution ÷ 0.01 mL × dilution factor; log10 per run, 0 where no colonies (detection limit 333 CFU/mL, log10 2.5: state it in the legend). Points = mean of 3 runs, error bars = SD.
"""

# 4. Time-kill: CFU/mL from raw counts

def cfu_from_row(r):
    e = int(r['Selected exponent'])
    drops = pd.to_numeric(r.reindex([f'10^{e} drop {k}' for k in (1, 2, 3)]), errors='coerce')   # 'TNTC' -> NaN
    total = pd.to_numeric(r.get(f'10^{e} total colonies (3 drops)'), errors='coerce')        # rows where only the 3-drop total was recorded
    mean = drops.mean() if drops.notna().any() else (total / 3 if pd.notna(total) else np.nan)
    if pd.isna(mean):   # counts not found (e.g. a renamed column): use the sheet's own mean, and flag it below
        mean = pd.to_numeric(r.get('Mean colonies per drop'), errors='coerce')
    return mean / DROP_VOLUME_ML * 10.0 ** (-e)

R['CFU_calc'] = R.apply(cfu_from_row, axis=1)
R['log10_calc'] = np.where(R['CFU_calc'] > 0, np.log10(R['CFU_calc'].where(R['CFU_calc'] > 0)), 0.0)
if 'CFU/mL' in R:
    ok = R['CFU/mL'] > 0
    worst = np.nanmax(np.abs(R.loc[ok, 'CFU_calc'] / R.loc[ok, 'CFU/mL'] - 1)) if ok.any() else 0
    print(f'Check vs sheet CFU/mL column: largest relative difference = {worst:.2e}', '(OK)' if worst < 1e-6 else '(CHECK!)')
    drops_found = R.apply(lambda r: pd.to_numeric(r.reindex([f"10^{int(r['Selected exponent'])} drop {k}" for k in (1, 2, 3)]), errors='coerce').notna().any()
                          or pd.notna(pd.to_numeric(r.get(f"10^{int(r['Selected exponent'])} total colonies (3 drops)"), errors='coerce')), axis=1)
    lost = R[(R['CFU/mL'] > 0) & ~drops_found]
    if len(lost):
        print(f'WARNING: {len(lost)} row(s) with colonies whose counts were not found (check the column headers in Raw counts); the sheet mean was used:')
        print(lost[['Species', 'Time', 'Condition', 'Independent run', 'Selected exponent']].to_string(index=False))

TK = (R.groupby(['Species', 'Condition', 'Time (min)'], sort=False)['log10_calc']
        .agg(mean_log10='mean', sd_log10='std', n_runs='count').reset_index())
if TIMEKILL_COUNTS_CONFIRMED_MEASURED:
    TK.to_csv(f'{OUT}/05.01_Thesis_Table_Time-Kill-Summary_EN_SL.V09.csv', index=False)

# flag values typed in the 'Plot summary' Figure column that differ from the raw counts
if 'Plot summary' in SHEETS:
    PS = pd.read_excel(XLSX, sheet_name='Plot summary'); PS.columns = [str(c).strip() for c in PS.columns]
    if 'Figure' in PS:
        chk = PS.merge(TK, on=['Species', 'Condition', 'Time (min)'])
        bad = chk[np.abs(pd.to_numeric(chk['Figure'], errors='coerce') - chk['mean_log10']) > 0.06]
        if len(bad):
            report.append('Plot summary "Figure" values not supported by the raw counts: ' + '; '.join(f'{r.Species} {r.Time} {r.Condition}: Figure {r.Figure}, raw {r.mean_log10:.2f}' for r in bad.itertuples()))
            print('\nWARNING - Plot summary "Figure" values not supported by the raw counts:')
            print(bad[['Species', 'Time', 'Condition', 'Figure', 'mean_log10']].round(2).to_string(index=False))
print(TK.round(2).to_string(index=False))
open(f'{OUT}/06_Thesis_Data-Checks_EN_SL.V09.txt', 'w').write('\n'.join(report) + '\n')

"""### Time-kill: formulas

For each run and time point, colonies were counted on 3 drops of the dilution chosen for counting (the "selected exponent" $k$, dilution $10^{k}$):

$$\bar{c} = \frac{c_1 + c_2 + c_3}{3} \qquad \text{(mean colonies per drop; TNTC drops are left out)}$$

$$\text{CFU/mL} = \frac{\bar{c}}{V_{\text{drop}}} \times 10^{-k}, \qquad V_{\text{drop}} = 0.01\ \text{mL}\ (10\ \mu\text{L})$$

$$y = \log_{10}(\text{CFU/mL}), \qquad y = 0 \ \text{when no colonies grew at any dilution}$$

Across the $n = 3$ independent runs:

$$\bar{y} = \frac{1}{n}\sum_{i=1}^{n} y_i, \qquad SD = \sqrt{\frac{\sum_{i=1}^{n}(y_i - \bar{y})^2}{n-1}}$$

**Detection limit:** 1 colony in 3 drops of the $10^{-1}$ dilution $= \dfrac{1/3}{0.01} \times 10 = 333$ CFU/mL ($\log_{10} = 2.52$); where undiluted drops were plated (column `10^0 total colonies (3 drops)`), $\dfrac{1/3}{0.01} = 33$ CFU/mL ($\log_{10} = 1.52$). A plotted 0 means "below the detection limit".

**Log reduction** at time $t$: $\Delta \log_{10} = \bar{y}_{0} - \bar{y}_{t}$. A reduction of $\ge 3\ \log_{10}$ (99.9 % kill) is bactericidal.
"""

# 5. Time-kill proof: one row worked by hand, then every row checked, then log reductions
r = R[(R.Species == 'Klebsiella pneumoniae') & (R.Time == '0 min') & R.Condition.str.startswith('SST') & (R['Independent run'] == 1)].iloc[0]
k = int(r['Selected exponent']); drops = [r[f'10^{k} drop {i}'] for i in (1, 2, 3)]
cbar = np.mean(pd.to_numeric(pd.Series(drops), errors='coerce'))
cfu_hand = cbar / DROP_VOLUME_ML * 10.0 ** (-k)
print('Worked example: K. pneumoniae, 0 min, SST-01 (16 ug/mL), run 1')
print(f'  drops at 10^{k}: {drops}  ->  mean = {cbar:.4g} colonies/drop')
print(f'  CFU/mL = {cbar:.4g} / {DROP_VOLUME_ML} mL x 10^{-k} = {cfu_hand:,.0f}   (sheet: {r["CFU/mL"]:,.0f})')
print(f'  log10 CFU/mL = {np.log10(cfu_hand):.4f}   (sheet: {r["Log₁₀ CFU/mL"]:.4f})')
ys = R[(R.Species == r.Species) & (R.Time == r.Time) & (R.Condition == r.Condition)]['log10_calc'].values
print(f'  3 runs: {np.round(ys, 4)} -> mean {ys.mean():.4f}, SD {ys.std(ddof=1):.4f}')
print(f'All {len(R)} rows recalculated; largest difference from the sheet CFU/mL: {cfu_diff if "cfu_diff" in globals() else np.nanmax(np.abs(R.loc[R["CFU/mL"] > 0, "CFU_calc"] / R.loc[R["CFU/mL"] > 0, "CFU/mL"] - 1)):.1e}')

base = TK[TK['Time (min)'] == 0][['Species', 'Condition', 'mean_log10']].rename(columns={'mean_log10': 'log10_0'})
LR = TK.merge(base, on=['Species', 'Condition'])
LR['log_reduction'] = LR['log10_0'] - LR['mean_log10']
LR['bactericidal (>=3 log)'] = LR['log_reduction'] >= 3
first = (LR[LR['bactericidal (>=3 log)']].groupby(['Species', 'Condition'])['Time (min)'].min()
           .rename('first time >=3 log reduction (min)').reset_index())
print(first.to_string(index=False))
LR.to_csv(f'{OUT}/05.05_Thesis_Table_Time-Kill-Log-Reduction_EN_SL.V09.csv', index=False)

# 7. MTT: % viability
m = pd.read_excel(XLSX, sheet_name='MTT experiment', header=None)
plate_rows, ctrl = [], []
for exp, c0 in EXPERIMENT_COLS.items():
    for rnd, r0 in ROUND_ROWS.items():
        p = m.iloc[r0:r0+8, c0:c0+12].astype(float); p.index = list('ABCDEFGH'); p.columns = range(1, 13)
        blank = p.loc[BLANK_WELL]; cw = p.loc[CONTROL_WELLS[0], CONTROL_WELLS[1]] - blank; cm = cw.mean()
        ctrl += list(cw / cm * 100)
        for grp, rows in MTT_LAYOUT.items():
            for cc in MTT_CONCS:
                j = MTT_COLUMN_BY_CONC[cc]
                plate_rows.append(dict(exp=exp, rnd=rnd, group=grp, conc=cc,
                                       pct=((p.loc[rows, j] - blank) / cm * 100).mean()))
P = pd.DataFrame(plate_rows); ctrl = np.array(ctrl)
# Inference uses one value per plate for every group. Each normalized
# control plate mean is 100%; individual control wells are not independent n.
# This retains the existing assumption that the six plates are independent.
summary_rows, omnibus_rows, posthoc_rows = [], [], []
for c in MTT_CONCS:
    groups = {'Control': np.full(len(EXPERIMENT_COLS) * len(ROUND_ROWS), 100.0)}
    groups.update({g: P[(P.group == g) & (P.conc == c)].pct.to_numpy()
                   for g in MTT_LAYOUT})
    h, kw_p = stats.kruskal(*groups.values())
    omnibus_rows.append(dict(conc_ug_mL=c, H=h, p_value=kw_p))
    control_p = {}
    if kw_p < 0.05:
        names = list(groups)
        for i, ga in enumerate(names):
            for gb in names[i + 1:]:
                result = stats.mannwhitneyu(groups[ga], groups[gb],
                                            alternative='two-sided',
                                            method='asymptotic')
                posthoc_rows.append(dict(conc_ug_mL=c, group_a=ga, group_b=gb,
                                         U=result.statistic, p_value=result.pvalue))
                if ga == 'Control':
                    control_p[gb] = result.pvalue
    for g in MTT_LAYOUT:
        v = groups[g]
        summary_rows.append(dict(group=g, conc_ug_mL=c, n_plates=len(v),
                                 mean_pct=v.mean(), sd_pct=v.std(ddof=1),
                                 kruskal_p=kw_p,
                                 p_vs_control=control_p.get(g, np.nan)))
S = pd.DataFrame(summary_rows)
pd.DataFrame(omnibus_rows).to_csv(f'{OUT}/MTT_Kruskal_Wallis.csv', index=False)
pd.DataFrame(posthoc_rows, columns=['conc_ug_mL', 'group_a', 'group_b', 'U', 'p_value']).to_csv(
    f'{OUT}/MTT_Mann_Whitney_Posthoc.csv', index=False)
P.to_csv(f'{OUT}/05.03_Thesis_Table_MTT-Per-Plate_EN_SL.V09.csv', index=False); S.to_csv(f'{OUT}/05.02_Thesis_Table_MTT-Summary_EN_SL.V09.csv', index=False)
print(f'Control: {ctrl.mean():.1f} ± {ctrl.std(ddof=1):.1f} % (n = {len(ctrl)} wells)')
print(S.round(3).to_string(index=False))

"""### MTT: formulas

On every plate (2 experiments × 3 rounds = 6 plates), with blank well $B$ = G1 and untreated control wells $C_1..C_3$ = G2–G4:

$$\overline{OD}_{\text{ctrl}} = \frac{1}{3}\sum_{j=1}^{3}\left(OD_{C_j} - OD_B\right)$$

$$\text{Viability (\%)} = \frac{OD_{\text{well}} - OD_B}{\overline{OD}_{\text{ctrl}}} \times 100$$

Each peptide concentration has 2 wells per plate; the plate value is their mean. Across the $n = 6$ plates: mean and SD as above.

**Statistics:** Kruskal–Wallis compares the three groups at each concentration.
Only if its p < 0.05, two-sided Mann–Whitney U tests compare all three pairs.
Post hoc p-values are unadjusted. Stars on peptide bars refer to the comparison
against Control: * p < 0.05, ** p < 0.01, *** p < 0.001; ns = not significant.
No annotation is shown when the omnibus test is not significant.
The six plate means are assumed independent; verify the experimental design.
Control plate means equal 100% by normalization; their between-plate variance
is removed. Control error bars still describe the 18 normalized control wells.
"""


def p_label(p):
    return f'p = {p:.4f}' if np.isfinite(p) else ''

# 13. Figure 7 (one figure): A-C time-kill in PPB, D MTT bar chart
if TIMEKILL_COUNTS_CONFIRMED_MEASURED:
    import matplotlib.gridspec as gridspec
    fig = plt.figure(figsize=(7.2, 12.4))
    gs = gridspec.GridSpec(4, 2, figure=fig, height_ratios=[1, 1, 1, 1.15], hspace=0.62, wspace=0.30)
    for i, sp in enumerate(TK_SPECIES):
        for j, (lo, hi, div, xl, ticks) in enumerate([(0, 60, 1, 'Time (min)', [0, 5, 10, 15, 30, 60]),
                                                       (60, 1440, 60, 'Time (h)', [1, 2, 4, 6, 24])]):
            ax = fig.add_subplot(gs[i, j])
            for cond, (c, mk, ls) in TK_STYLE.items():
                d = TK[(TK.Species == sp) & (TK.Condition == cond) & TK['Time (min)'].between(lo, hi)]
                ax.errorbar(d['Time (min)'] / div, d.mean_log10, yerr=d.sd_log10, color=c, marker=mk, ls=ls,
                            lw=1.4, ms=5, capsize=2.5, label=cond, zorder=3 if cond.startswith('SST') else 2)
            ax.set_ylim(-0.4, 9); ax.set_yticks(range(10)); ax.set_xticks(ticks)
            ax.set_xlim(-3, 63) if j == 0 else ax.set_xlim(-0.2, 25.2)
            ax.set_xlabel(xl, fontsize=9); ax.set_ylabel(r'Log$_{10}$ CFU/mL', fontsize=9)
            ax.grid(axis='y', ls='--', alpha=0.35)
            if j == 0:
                ax.text(-0.22, 1.10, 'ABC'[i], transform=ax.transAxes, fontsize=12, fontweight='bold')
                ax_left = ax
        if i == 0: tk_handles, tk_labels = ax_left.get_legend_handles_labels()
        fig.text(0.5, ax_left.get_position().y1 + 0.012, r'MDR $\it{' + sp.replace(' ', r'\ ') + '}$',
                 ha='center', fontsize=10, fontweight='bold')
    # shared time-kill legend under panel C
    yC = fig.axes[-1].get_position().y0
    fig.legend(tk_handles, tk_labels, loc='upper center', ncol=3, frameon=False, fontsize=8.5,
               bbox_to_anchor=(0.5, yC - 0.028))
    # D: MTT bar chart only
    ax = fig.add_subplot(gs[3, :])
    pos = ax.get_position(); ax.set_position([pos.x0 + 0.12, pos.y0 - 0.01, pos.width - 0.24, pos.height])
    xg, w = np.arange(len(MTT_CONCS)), 0.26
    for k, grp in enumerate(['Control'] + list(MTT_LAYOUT)):
        if grp == 'Control':
            mu, sd, pv = np.full(len(MTT_CONCS), ctrl.mean()), np.full(len(MTT_CONCS), ctrl.std(ddof=1)), None
        else:
            dd = S[S.group == grp]; mu, sd, pv = dd.mean_pct.values, dd.sd_pct.values, dd.p_vs_control.values
        xs = xg + (k - 1) * w
        ax.bar(xs, mu, w, color=MTT_COL[grp], edgecolor='black', linewidth=0.5,
               label='RPMI + 10% FBS (control)' if grp == 'Control' else grp, yerr=sd, capsize=2.5,
               error_kw=dict(elinewidth=0.8, capthick=0.8), hatch='///' if grp == 'Original AMP' else None)
        if pv is not None:
            for xi, mi, si, p_ in zip(xs, mu, sd, pv):
                ax.text(xi, mi + si + 1.5, p_label(p_), ha='center', va='bottom', fontsize=7, rotation=90)
    ax.set_xticks(xg); ax.set_xticklabels([str(c) for c in MTT_CONCS])
    ax.set_xlabel('Peptide concentration (µg/mL)', fontsize=9); ax.set_ylabel('Cell viability (%)', fontsize=9)
    ax.set_ylim(0, 150); ax.set_yticks(range(0, 141, 20))
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.22), ncol=3, frameon=False, fontsize=8.5)
    ax.text(-0.13, 1.08, 'D', transform=ax.transAxes, fontsize=12, fontweight='bold')
    bold_ticks(fig); fig.savefig(f'{OUT}/Figure7_corrected_MTT.png'); fig.savefig(f'{OUT}/Figure7_corrected_MTT.pdf'); plt.show()
else:
    print('Figure 7 not made: time-kill counts not confirmed as measured.')


S.to_csv(OUT / 'Figure7D_corrected_summary.csv', index=False)
pd.DataFrame({'concentration_ug_mL': MTT_CONCS,
              'plate_column': [MTT_COLUMN_BY_CONC[c] for c in MTT_CONCS]}).to_csv(
                  OUT / 'MTT_concentration_mapping.csv', index=False)
print('New Figure 7 saved in:', OUT)
