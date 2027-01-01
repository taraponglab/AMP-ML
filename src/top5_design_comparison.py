"""Search all inactive templates and compare original/modified RF probabilities.

Reports only the SST-01 substitution-rule search space.
Run: python src/top5_design_comparison.py
"""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from config import RAW_DIR, MODEL_DIR, RESULTS_DIR, VALID_PATHOGENS
from features import build_feature_table
from design_rules_sst01 import redesign, check_amp_criteria as sst_filters, SST01


def main():
    output = Path(RESULTS_DIR) / 'top5_design_comparison'
    output.mkdir(parents=True, exist_ok=True)
    raw_path = Path(RAW_DIR) / 'klebsiella/raw_sequences.csv'
    raw = pd.read_csv(raw_path, sep='\t')
    inactive = raw.loc[raw.Activity == 0, 'Sequence'].tolist()
    models = {p: joblib.load(Path(MODEL_DIR) / p / 'random_forest.joblib')
              for p in VALID_PATHOGENS}
    manifest = {'run_utc': datetime.now(timezone.utc).isoformat(),
                'inactive_templates': len(inactive),
                'ranking': 'Physicochemical filters first, descending mean RF probability; sequence tie-break.',
                'probability_rule': 'All three probabilities >0.5 is reported separately, not imposed for ranking.',
                'model_sha256': {p: hashlib.sha256((Path(MODEL_DIR) / p / 'random_forest.joblib').read_bytes()).hexdigest()
                                 for p in VALID_PATHOGENS},
                'raw_sha256': hashlib.sha256(raw_path.read_bytes()).hexdigest(), 'searches': {}}
    for name, generate, filters in [
            ('sst01_rules', lambda s: [redesign(s)], sst_filters)]:
        pairs = pd.DataFrame([(seq, v) for seq in inactive for v in generate(seq)],
                             columns=['original_sequence', 'modified_sequence'])
        # Preserve all parent relationships before deduplicating variants.
        pairs.to_csv(output / f'{name}_all_parent_variant_links.csv', index=False)
        frame = pairs.drop_duplicates('modified_sequence').copy()
        x = build_feature_table(frame.modified_sequence)
        for p, model in models.items():
            assert list(model.feature_names_in_) == list(x.columns)
            frame[f'modified_{p}'] = model.predict_proba(x)[:, list(model.classes_).index(1)]
        score_cols = [f'modified_{p}' for p in VALID_PATHOGENS]
        frame['modified_mean'] = frame[score_cols].mean(axis=1)
        frame['passes_filters'] = [filters(row) for _, row in x.iterrows()]
        frame['modified_all_three_above_0_5'] = (frame[score_cols] > 0.5).all(axis=1)
        frame = frame.sort_values(['passes_filters', 'modified_mean', 'modified_sequence'],
                                   ascending=[False, False, True]).reset_index(drop=True)
        frame.insert(0, 'rank', np.arange(1, len(frame) + 1))
        frame.to_csv(output / f'{name}_all_candidates.csv', index=False)
        top = frame[frame.passes_filters].head(5).copy()
        parents = build_feature_table(top.original_sequence)
        for p, model in models.items():
            top[f'original_{p}'] = model.predict_proba(parents)[:, list(model.classes_).index(1)]
        top['original_mean'] = top[[f'original_{p}' for p in VALID_PATHOGENS]].mean(axis=1)
        top['mean_probability_increase'] = top.modified_mean - top.original_mean
        top.to_csv(output / f'{name}_top5_full.csv', index=False)
        view = pd.DataFrame({'Rank': top['rank'], 'Original sequence': top.original_sequence,
                             'Modified sequence': top.modified_sequence,
                             'Original (KP / EC / PS)': [' / '.join(f'{r[f"original_{p}"]:.2f}' for p in VALID_PATHOGENS)
                                                          for _, r in top.iterrows()],
                             'Modified (KP / EC / PS)': [' / '.join(f'{r[f"modified_{p}"]:.2f}' for p in VALID_PATHOGENS)
                                                          for _, r in top.iterrows()],
                             'Modified mean': top.modified_mean.map(lambda v: f'{v:.2f}'),
                             'All three >0.5': top.modified_all_three_above_0_5.map({True:'Yes',False:'No'})})
        view.to_csv(output / f'{name}_top5_table.csv', index=False)
        view.to_latex(output / f'{name}_top5_table.tex', index=False, escape=True)
        lines = ['| ' + ' | '.join(view.columns) + ' |', '| ' + ' | '.join(['---']*len(view.columns)) + ' |']
        lines += ['| ' + ' | '.join(str(v) for v in row) + ' |' for row in view.itertuples(index=False, name=None)]
        (output / f'{name}_top5_table.md').write_text('\n'.join(lines)+'\n')
        manifest['searches'][name] = dict(unique_variants=len(frame), passing=int(frame.passes_filters.sum()),
                                         sst01_generated=bool((frame.modified_sequence == SST01).any()),
                                         sst01_in_top5=bool((top.modified_sequence == SST01).any()))
        print('\n'+name+'\n'+view.to_string(index=False))
    manifest['code_sha256'] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in
                              [Path(__file__), Path(__file__).with_name('features.py'),
                               Path(__file__).with_name('design_rules_sst01.py'),
                               Path(__file__).with_name('design_peptides.py')]}
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest['searches'], indent=2))


if __name__ == '__main__':
    main()
