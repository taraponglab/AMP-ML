"""The substitution rule set that generates SST-01.

    python design_rules_sst01.py
"""

import os

import joblib
import pandas as pd

from config import MODEL_DIR, RAW_DIR, RESULTS_DIR, VALID_PATHOGENS
from features import build_feature_table, calculate_features

PARENT = "DEGKTIAIGKVLKLVPEKD"
SST01 = "CKRAKTIAIAKVLKLVPRKKC"

SUBSTITUTIONS = {"D": "K", "E": "R", "G": "A"}


def redesign(seq, core_length=20):
    core = "".join(SUBSTITUTIONS.get(aa, aa) for aa in seq.strip().upper()[:core_length])
    if not core.startswith("C"):
        core = "C" + core
    if not core.endswith("C"):
        core = core + "C"
    return core[:22]


def check_amp_criteria(f):
    proline_count = f["P"] * f["Length"] / 100.0
    return (f["Length"] <= 22
            and 2 <= f["Charge"] <= 9
            and f["Isoelectric_Point"] > 9
            and f["Helix"] / f["Length"] >= 0.3
            and proline_count <= 1)


def main():
    assert redesign(PARENT) == SST01, "rule set no longer reproduces SST-01"
    print(f"parent  {PARENT}")
    print(f"redesign {redesign(PARENT)}  == SST-01: True\n")

    models = {p: joblib.load(f"{MODEL_DIR}/{p}/random_forest.joblib")
              for p in VALID_PATHOGENS}
    raw = pd.read_csv(f"{RAW_DIR}/klebsiella/raw_sequences.csv", sep="\t")
    inactive = raw[raw.Activity == 0].Sequence.tolist()

    frame = pd.DataFrame({"template": inactive,
                          "variant": [redesign(s) for s in inactive]})
    frame = frame.drop_duplicates(subset=["variant"]).reset_index(drop=True)
    print(f"{len(inactive)} inactive templates -> {len(frame)} unique redesigns")

    X = build_feature_table(frame.variant)
    for p, m in models.items():
        frame[f"RF_{p}"] = m.predict_proba(X)[:, 1]
    frame["RF_mean"] = frame[[f"RF_{p}" for p in VALID_PATHOGENS]].mean(axis=1)
    frame["passes_filters"] = [check_amp_criteria(calculate_features(v))
                               for v in frame.variant]

    frame = frame.sort_values(["passes_filters", "RF_mean"], ascending=[False, False])
    frame = frame.reset_index(drop=True)
    frame.insert(0, "rank", frame.index + 1)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    frame.to_csv(f"{RESULTS_DIR}/design_candidates_sst01_rules.csv", index=False)

    passing = frame[frame.passes_filters]
    print(f"{len(passing)} redesigns pass the stated filters\n")
    print("Top 10 by mean random-forest probability:")
    print(passing.head(10)[["rank", "template", "variant", "RF_mean"]]
          .to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    hit = frame[frame.variant == SST01]
    if len(hit):
        r = hit.iloc[0]
        print(f"\nSST-01 rank {int(r['rank'])} of {len(frame)} "
              f"({int(r['rank'])} of {len(passing)} passing), "
              f"mean probability {r['RF_mean']:.3f}")
        print(f"  from template {r['template']}")
    print(f"\nwritten to {RESULTS_DIR}/design_candidates_sst01_rules.csv")


if __name__ == "__main__":
    main()
