"""Feature calculation, matching the deposited tables in data/processed/."""

from Bio.SeqUtils.ProtParam import ProteinAnalysis

AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"

HYDROPHOBIC_SET = set("AVILMFWP")
FLEXIBLE_SET = set("AFILMVWY")
HELIX_SET = set("AFILMVWY")
TURN_SET = set("GP")
SHEET_SET = set("FWY")

HYDROPHOBICITY_FRACTION = False

FEATURE_ORDER = [
    "Length", "Charge", "Hydrophobicity", "Molecular_Weight",
    "Number_of_Cysteines", "Number_of_Disulfide_Bridges",
    "Isoelectric_Point", "Helix", "Turn", "Sheet", "Flexibility",
] + list(AMINO_ACIDS)


def calculate_features(sequence):
    seq = sequence.strip().upper()
    length = len(seq)
    if length == 0:
        raise ValueError("Empty sequence")

    analysis = ProteinAnalysis(seq)

    n_hydrophobic = sum(residue in HYDROPHOBIC_SET for residue in seq)
    n_flexible = sum(residue in FLEXIBLE_SET for residue in seq)
    n_cysteine = seq.count("C")

    features = {
        "Length": length,
        "Charge": (seq.count("K") + seq.count("R") + seq.count("H")
                   - seq.count("D") - seq.count("E")),
        "Hydrophobicity": (n_hydrophobic / length if HYDROPHOBICITY_FRACTION
                           else n_hydrophobic),
        "Molecular_Weight": analysis.molecular_weight(),
        "Number_of_Cysteines": n_cysteine,
        "Number_of_Disulfide_Bridges": n_cysteine // 2,
        "Isoelectric_Point": analysis.isoelectric_point(),
        "Helix": sum(residue in HELIX_SET for residue in seq),
        "Turn": sum(residue in TURN_SET for residue in seq),
        "Sheet": sum(residue in SHEET_SET for residue in seq),
        "Flexibility": n_flexible / length,
    }

    for residue in AMINO_ACIDS:
        features[residue] = seq.count(residue) / length * 100

    return {name: features[name] for name in FEATURE_ORDER}


def build_feature_table(sequences):
    import pandas as pd
    return pd.DataFrame(
        [calculate_features(s) for s in sequences], columns=FEATURE_ORDER
    )


if __name__ == "__main__":
    import os
    import sys
    from collections import defaultdict

    import pandas as pd
    from config import RAW_DIR, PROCESSED_DIR, VALID_PATHOGENS

    ok = True
    for pathogen in VALID_PATHOGENS:
        train = f"{PROCESSED_DIR}/{pathogen}/X_train.csv"
        test = f"{PROCESSED_DIR}/{pathogen}/X_test.csv"
        if not (os.path.exists(train) and os.path.exists(test)):
            print(f"{pathogen:12s} no partition yet; run make_split.py")
            continue
        raw = pd.read_csv(
            f"{RAW_DIR}/{pathogen}/raw_sequences.csv", sep="\t"
        )
        rebuilt = build_feature_table(raw["Sequence"])
        deposited = pd.concat(
            [pd.read_csv(train), pd.read_csv(test)], ignore_index=True,
        )
        missing = [c for c in FEATURE_ORDER if c not in deposited.columns]
        checked = [c for c in FEATURE_ORDER if c in deposited.columns]
        if missing:
            print(f"{pathogen:12s} not in deposited table: {', '.join(missing)}")
        exact = [c for c in ("Length", "Charge", "Number_of_Cysteines",
                             "Number_of_Disulfide_Bridges", "Helix", "Turn",
                             "Sheet") if c in checked]
        pool = defaultdict(list)
        for key, row in zip(map(tuple, rebuilt[exact].values),
                            rebuilt[checked].values):
            pool[key].append(row)

        matched, total, worst = 0, len(deposited), 0.0
        for key, row in zip(map(tuple, deposited[exact].values),
                            deposited[checked].values):
            gaps = [abs(cand - row).max() for cand in pool.get(key, ())]
            if gaps and min(gaps) <= 5e-4:
                matched += 1
                worst = max(worst, min(gaps))
        print(f"{pathogen:12s} {matched}/{total} partition rows reproduce "
              f"on all {len(checked)} columns "
              f"(largest column gap {worst:.1e})")
        ok = ok and matched == total
    sys.exit(0 if ok else 1)
