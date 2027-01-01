"""End-to-end design run: inactive templates -> variants -> screening ->
ranking.

    python design_peptides.py

Writes results/design_candidates.csv and reports whether SST-01
(CKRAKTIAIAKVLKLVPRKKC) is among the variants the rules generate.
"""

import os

import joblib
import pandas as pd

from config import MODEL_DIR, RAW_DIR, RESULTS_DIR, VALID_PATHOGENS
from features import build_feature_table, calculate_features

SST01 = "CKRAKTIAIAKVLKLVPRKKC"
PARENT = "DEGKTIAIGKVLKLVPEKD"


def generate_mutation_variants(seq, max_variants=30):
    seq = seq.strip().upper()
    core = seq[:20]
    variants = set()

    mutated = list(core)
    for i, aa in enumerate(mutated):
        if aa in ("D", "E"):
            mutated[i] = "K"
        elif aa in ("S", "T", "N", "Q"):
            mutated[i] = "R"
        elif aa == "P":
            mutated[i] = "A"
    base = "".join(mutated)
    variants.add(base)

    for target in ("K", "R"):
        for i, aa in enumerate(core):
            if aa not in ("K", "R", "C"):
                temp = list(base)
                temp[i] = target
                variants.add("".join(temp))

    for i, aa in enumerate(core):
        if aa in ("P", "G"):
            temp = list(base)
            temp[i] = "A"
            variants.add("".join(temp))

    for i, aa in enumerate(core):
        if aa in ("S", "T", "N", "Q", "D", "E"):
            temp = list(base)
            temp[i] = "W"
            variants.add("".join(temp))

    capped = set()
    for v in variants:
        if not v.startswith("C"):
            v = "C" + v
        if not v.endswith("C"):
            v = v + "C"
        capped.add(v[:22])
    return sorted(capped)[:max_variants]


def check_amp_criteria(f):
    proline_count = f["P"] * f["Length"] / 100.0
    return (f["Length"] <= 22
            and 2 <= f["Charge"] <= 9
            and f["Isoelectric_Point"] > 9
            and f["Helix"] / f["Length"] >= 0.3
            and proline_count <= 1
            and f["Number_of_Cysteines"] >= 2)


def main():
    models = {p: joblib.load(f"{MODEL_DIR}/{p}/random_forest.joblib")
              for p in VALID_PATHOGENS}
    raw = pd.read_csv(f"{RAW_DIR}/klebsiella/raw_sequences.csv", sep="\t")
    inactive = raw[raw.Activity == 0].Sequence.tolist()
    print(f"{len(inactive)} inactive templates")

    rows = []
    for template in inactive:
        for variant in generate_mutation_variants(template):
            rows.append({"template": template, "variant": variant})
    frame = pd.DataFrame(rows).drop_duplicates(subset=["variant"])
    print(f"{len(frame)} unique variants generated")

    X = build_feature_table(frame.variant)
    for p, m in models.items():
        frame[f"RF_{p}"] = m.predict_proba(X)[:, 1]
    frame["RF_mean"] = frame[[f"RF_{p}" for p in VALID_PATHOGENS]].mean(axis=1)
    frame["passes_filters"] = [check_amp_criteria(calculate_features(v))
                               for v in frame.variant]

    frame = frame.sort_values(["passes_filters", "RF_mean"],
                              ascending=[False, False])
    os.makedirs(RESULTS_DIR, exist_ok=True)
    frame.to_csv(f"{RESULTS_DIR}/design_candidates.csv", index=False)

    passing = frame[frame.passes_filters]
    print(f"{len(passing)} variants pass the stated filters\n")
    print("Top 10 candidates:")
    print(passing.head(10)[["variant", "RF_mean", "passes_filters"]]
          .to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    print(f"\nIs SST-01 among the generated variants? "
          f"{'YES' if SST01 in set(frame.variant) else 'NO'}")
    print(f"Is it generated from the reported parent template? "
          f"{'YES' if SST01 in set(generate_mutation_variants(PARENT)) else 'NO'}")
    print("\nVariants the rules produce from the reported parent template:")
    for v in generate_mutation_variants(PARENT)[:5]:
        print(f"  {v}")
    print(f"  SST-01 as published: {SST01}")


if __name__ == "__main__":
    main()
