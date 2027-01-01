"""Audit current train/test partitions with the real CD-HIT-2D executable.

    python src/cdhit_train_test.py --binary /path/to/cd-hit-2d

No resplitting or retraining. Writes Table S5, per-test calls, input FASTAs,
raw CD-HIT outputs, commands, hashes and a replacement Results paragraph.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PATHOGENS = [('klebsiella', 'KP'), ('ecoli', 'EC'), ('pseudomonas', 'PS')]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fasta_records(path):
    records = {}
    for line in path.read_text().splitlines():
        if line.startswith('>'):
            name = line[1:].split()[0]
            if name in records:
                raise ValueError(f'Duplicate FASTA ID: {name}')
            records[name] = ''
        elif line.strip():
            records[name] += line.strip()
    return records


def load_partition(folder):
    assignment = folder / 'split_assignment.csv'
    frame = pd.read_csv(assignment)
    if not set(frame.split) <= {'train', 'test'}:
        raise ValueError(f'Invalid split labels: {assignment}')
    partitions, hashes = {}, {str(assignment): digest(assignment)}
    for split in ('train', 'test'):
        rows = frame.loc[frame.split == split]
        xp, yp = folder / f'X_{split}.csv', folder / f'y_{split}.csv'
        x, y = pd.read_csv(xp), pd.read_csv(yp).iloc[:, 0]
        if len(rows) != len(x) or rows.Activity.tolist() != y.tolist():
            raise ValueError(f'Assignment does not match X/y: {folder}, {split}')
        # Verify row order and sequence-derived features, not just split counts.
        from features import build_feature_table
        import numpy as np
        rebuilt = build_feature_table(rows.Sequence)
        if not set(rebuilt.columns) <= set(x.columns) or not np.allclose(
                rebuilt.to_numpy(), x[rebuilt.columns].to_numpy(), rtol=1e-7, atol=1e-6):
            raise ValueError(f'Sequences do not reproduce X: {folder}, {split}')
        seqs = rows.Sequence.tolist()
        if not seqs or any(not isinstance(s, str) or not re.fullmatch('[ACDEFGHIKLMNPQRSTVWY]+', s)
                           or len(s) < 5 for s in seqs):
            raise ValueError(f'Invalid/empty peptide partition: {folder}, {split}')
        partitions[split] = {f'{split}_{i:05d}': s for i, s in enumerate(seqs)}
        hashes.update({str(p): digest(p) for p in (xp, yp)})
    return partitions, hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', default='cd-hit-2d')
    parser.add_argument('--processed', type=Path, default=ROOT / 'data/processed')
    parser.add_argument('--output', type=Path, default=ROOT / 'results/cdhit_2d')
    args = parser.parse_args()
    binary = shutil.which(args.binary)
    if binary is None:
        parser.error('CD-HIT-2D missing. Install CD-HIT or pass --binary /path/to/cd-hit-2d.')
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    help_run = subprocess.run([binary, '-h'], capture_output=True, text=True)
    help_text = help_run.stdout + help_run.stderr
    (output / 'cdhit_help_version.txt').write_text(help_text)
    manifest = {'binary': str(Path(binary).resolve()), 'binary_sha256': digest(Path(binary)),
                'input_sha256': {}, 'commands': [],
                'identity': 'Identical aligned residues / full shorter sequence length (-G 1).',
                'parameters': 'Word size 2 for short peptides; minimum retained length 5 (-l 4); '
                'both train/test length directions allowed (-s2 0, -S2 999999); '
                'no extra alignment-coverage cutoff; one thread.',
                'interpretation': 'No detected match is threshold-specific, not proof of independence.'}
    summary, calls = [], []
    for pathogen, short in PATHOGENS:
        parts, hashes = load_partition(args.processed / pathogen)
        manifest['input_sha256'].update(hashes)
        folder = output / pathogen
        folder.mkdir(exist_ok=True)
        for split, sequences in parts.items():
            (folder / f'{split}.fasta').write_text(''.join(f'>{name}\n{seq}\n' for name, seq in sequences.items()))
        ntrain, ntest = len(parts['train']), len(parts['test'])
        for threshold in (90, 80, 70):
            novel = folder / f'test_unmatched_{threshold}.fasta'
            command = [binary, '-i', str(folder / 'train.fasta'), '-i2', str(folder / 'test.fasta'),
                       '-o', str(novel), '-c', str(threshold / 100), '-n', '2', '-l', '4',
                       '-G', '1', '-g', '1', '-s2', '0', '-S2', '999999',
                       '-d', '0', '-T', '1', '-M', '1000']
            manifest['commands'].append(command)
            run = subprocess.run(command, capture_output=True, text=True)
            (folder / f'run_{threshold}.log').write_text(run.stdout + run.stderr)
            run.check_returncode()
            unmatched = fasta_records(novel)
            if not set(unmatched) <= set(parts['test']):
                raise ValueError('Unexpected output FASTA IDs')
            # Every test sequence must occur either in the novel FASTA or as a
            # matched member of the cluster output; reject silently omitted inputs.
            cluster = Path(str(novel) + '.clstr').read_text()
            matched = set(re.findall(r'>(test_\d+)\.\.\.', cluster))
            if matched & set(unmatched) or matched | set(unmatched) != set(parts['test']):
                raise ValueError(f'Incomplete CD-HIT accounting: {short} {threshold}')
            independent = len(unmatched)
            summary.append(dict(Dataset=short, Threshold_pct=threshold, Training=ntrain,
                                Test=ntest, Similar_n=len(matched), Similar_pct=100*len(matched)/ntest,
                                Independent_n=independent, Independent_pct=100*independent/ntest))
            for name, sequence in parts['test'].items():
                calls.append(dict(dataset=short, threshold_pct=threshold, test_id=name,
                                  sequence=sequence, similar_to_training=name in matched))
            print(f'{short} {threshold}%: {len(matched)}/{ntest} similar; {independent}/{ntest} unmatched')
    table = pd.DataFrame(summary)
    table.to_csv(output / 'TableS5_cdhit_2d.csv', index=False)
    pd.DataFrame(calls).to_csv(output / 'per_test_sequence.csv', index=False)
    (output / 'run_manifest.json').write_text(json.dumps(manifest, indent=2))
    formatted = table.copy()
    formatted['Similar n (%)'] = [f'{r.Similar_n} ({r.Similar_pct:.1f})' for r in table.itertuples()]
    formatted['Independent n (%)'] = [f'{r.Independent_n} ({r.Independent_pct:.1f})' for r in table.itertuples()]
    formatted = formatted[['Dataset', 'Threshold_pct', 'Training', 'Test', 'Similar n (%)', 'Independent n (%)']]
    formatted.to_latex(output / 'TableS5_cdhit_2d.tex', index=False, escape=True)
    (output / 'TableS5_cdhit_2d.txt').write_text(formatted.to_string(index=False))
    details = []
    for short in ('KP', 'EC', 'PS'):
        rows = table[table.Dataset == short].set_index('Threshold_pct')
        details.append(f"{short}: " + ', '.join(
            f"{int(rows.loc[t, 'Independent_n'])}/{int(rows.loc[t, 'Test'])} "
            f"({rows.loc[t, 'Independent_pct']:.1f}\\%) at {t}\\%" for t in (90,80,70)))
    text = (
        'To assess residual sequence similarity between the training and test sets, '
        'the current partitions were compared using CD-HIT-2D at sequence identity thresholds '
        'of 70\\%, 80\\%, and 90\\% \\cite{fu2012cd} (\\textbf{Supplementary Table S5}). '
        'Global identity was defined relative to the full length of the shorter sequence. '
        'A word size of 2 and a minimum retained length of 5 residues were used to include short peptides; '
        'matches were permitted regardless of which sequence was longer. '
        + '; '.join(details) + '. '
        'Here, an unmatched test peptide denotes one without a training-set match detected by '
        'CD-HIT-2D under the specified settings. This analysis quantifies residual sequence overlap '
        'but does not establish statistical independence or exclude other sources of evaluation bias.\n')
    (output / 'results_paragraph.tex').write_text(text)
    print('\n' + formatted.to_string(index=False))


if __name__ == '__main__':
    main()
