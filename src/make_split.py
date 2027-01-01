"""Cluster-based train/test splitting.

    python make_split.py                 # write partitions

    python make_split.py --report-only   # measure redundancy, write nothing
"""

import argparse
import os

import numpy as np
import pandas as pd
from Bio import Align

from config import (RAW_DIR, PROCESSED_DIR, RESULTS_DIR, VALID_PATHOGENS,
                    TEST_SIZE, RANDOM_STATE, CLUSTER_IDENTITY,
                    SEQUENCE_COLUMN, TARGET_COLUMN)
from features import build_feature_table

_aligner = Align.PairwiseAligner(mode="global", match_score=1,
                                 mismatch_score=0, open_gap_score=-10,
                                 extend_gap_score=-0.5)


def identity(a, b):
    return _aligner.score(a, b) / min(len(a), len(b))


def cluster_sequences(sequences, threshold):
    order = sorted(range(len(sequences)), key=lambda i: -len(sequences[i]))
    seeds, labels = [], [-1] * len(sequences)
    for i in order:
        for c, seed in enumerate(seeds):
            if identity(sequences[i], sequences[seed]) >= threshold:
                labels[i] = c
                break
        else:
            labels[i] = len(seeds)
            seeds.append(i)
    return np.array(labels)


def split_by_cluster(labels, y, test_size, seed):
    rng = np.random.default_rng(seed)
    clusters = list(set(labels))
    rng.shuffle(clusters)
    target = int(round(len(labels) * test_size))
    target_pos = int(round(y.sum() * test_size))

    test_clusters, n, n_pos = set(), 0, 0
    for c in clusters:
        members = np.where(labels == c)[0]
        if n >= target:
            break
        if n_pos >= target_pos and y[members].sum() > 0:
            continue
        test_clusters.add(c)
        n += len(members)
        n_pos += int(y[members].sum())

    is_test = np.array([lab in test_clusters for lab in labels])
    return ~is_test, is_test


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--threshold", type=float, default=CLUSTER_IDENTITY)
    args = parser.parse_args()

    for pathogen in VALID_PATHOGENS:
        raw = pd.read_csv(f"{RAW_DIR}/{pathogen}/raw_sequences.csv", sep="\t")
        sequences = raw[SEQUENCE_COLUMN].tolist()
        y = raw[TARGET_COLUMN].to_numpy()

        labels = cluster_sequences(sequences, args.threshold)
        train_mask, test_mask = split_by_cluster(labels, y, TEST_SIZE,
                                                 RANDOM_STATE)

        train_seqs = [s for s, m in zip(sequences, train_mask) if m]
        test_seqs = [s for s, m in zip(sequences, test_mask) if m]
        worst = [max(identity(s, t) for t in train_seqs) for s in test_seqs]
        worst = np.array(worst)

        print(f"{pathogen:12s} clusters {labels.max() + 1:4d}  "
              f"train {train_mask.sum():4d}  test {test_mask.sum():4d}  "
              f"test positives {int(y[test_mask].sum()):3d}  "
              f"max identity to any training peptide: "
              f"median {np.median(worst):.3f}, max {worst.max():.3f}")

        assignment = pd.DataFrame({
            "Sequence": sequences,
            "Activity": y,
            "cluster": labels,
            "split": np.where(train_mask, "train", "test"),
        })
        os.makedirs(RESULTS_DIR, exist_ok=True)
        assignment.to_csv(f"{RESULTS_DIR}/split_assignment_{pathogen}.csv",
                          index=False)

        if args.report_only:
            continue

        out = os.path.join(PROCESSED_DIR, pathogen)
        os.makedirs(out, exist_ok=True)
        X = build_feature_table(sequences)
        X[train_mask].to_csv(f"{out}/X_train.csv", index=False)
        X[test_mask].to_csv(f"{out}/X_test.csv", index=False)
        pd.Series(y[train_mask], name=TARGET_COLUMN).to_csv(
            f"{out}/y_train.csv", index=False)
        pd.Series(y[test_mask], name=TARGET_COLUMN).to_csv(
            f"{out}/y_test.csv", index=False)
        assignment.to_csv(f"{out}/split_assignment.csv", index=False)


if __name__ == "__main__":
    main()
