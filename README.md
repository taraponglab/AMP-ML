# Machine learning-informed redesign of an inactive peptide yields an antimicrobial peptide against multidrug-resistant Gram-negative bacteria

**Sievlong Roeub¹, Sakawrat Kanthawong¹, Tarapong Srisongkram²**

¹ Division of Microbiology, Faculty of Medicine, Khon Kaen University, Khon Kaen 40002, Thailand  
² Division of Pharmaceutical Chemistry, Faculty of Pharmaceutical Sciences, Khon Kaen University, Khon Kaen 40002, Thailand

**Correspondence:** Tarapong Srisongkram — [tarasri@kku.ac.th](mailto:tarasri@kku.ac.th)

**Keywords:** Antimicrobial Peptides; Machine Learning; QSAR; Drug Development; Multidrug-Resistant

Repository: https://github.com/taraponglab/AMP-ML

## Code and data

This is a focused snapshot for sharing the current computational analysis.
It includes split data, trained models, plotting code and the substitution rules that generate SST-01.
Generated image files, duplicate pickle models, manuscript files and older Colab pipelines are omitted.

## Setup

Use Python 3.11. From this folder:

```sh
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Requirements record the versions used in the model-validation environment, including scikit-learn 1.8.0.
Load the included joblib models with compatible package versions.
No retraining is needed to reproduce predictions or plots from the supplied models.

## Current snapshot and legacy files

The current workflow uses `models/{pathogen}/*.joblib`, `results/all_model_results.csv`, and the scripts documented below. Older notebook, flat model paths (`models/*_rf.joblib`) and results under `results/metrics`, `results/interpretability`, and `results/validation` are retained in GitHub for historical reference and should not be mixed with the current workflow.

## Data and models

- `data/processed/{pathogen}/`: X_train, X_test, y_train, y_test and sequence split assignments.
- `data/raw/{pathogen}/raw_sequences.csv`: sequences required by Figure 3, Figure 4 and redesign.
- `models/{pathogen}/*.joblib`: RF, SVM, AdaBoost, gradient boosting and XGBoost models.
- `src/Thesis_In-Vitro_Data-Bank_EN_SL.V06.xlsx`: workbook for Figure 7.
- `results/`: selected current metrics, SHAP results and the SST-01-rule Top 5 table.

Dataset sizes (inactive / active): KP 363/113; EC 363/98; PS 363/94.
The same 363 inactive sequences are shared across the three datasets.

## Recreate figures

```sh
python src/plot_figure2.py
python src/plot_figure3.py
python src/plot_figure4.py
python src/plot_figure5.py
python src/plot_figure7_corrected_mtt.py
python src/plot_figure7d_corrected_mtt.py
```

Figures 2–5 write to `figures/`. The corrected Figure 7 writes to `figures/figure7_corrected_mtt/`.
Figure 7 MTT column mapping is 1–5 = 32,16,8,4,2 ug/mL, following the author’s correction.
Its analysis retains the assumption of six independent plates; control plate means are normalized to 100%, while control error bars use individual wells.
Kruskal–Wallis is followed by unadjusted two-sided Mann–Whitney U tests only when the omnibus test is significant.

## Generate SST-01 and compare Top 5 predictions

```sh
python src/design_rules_sst01.py
python src/top5_design_comparison.py
```

The first script uses the first 20 residues of each inactive template, substitutions D→K, E→R and G→A, and terminal cysteine addition if absent, with a maximum final length of 22.
Filters: length <=22, charge +2 to +9, pI >9, helix-associated residue fraction >=0.30, proline count <=1.
Hydrophobicity percentage and all-three probability >0.5 are not search filters in this script.
Candidates are ranked by mean RF probability after physicochemical filtering.
The second script writes only the SST-01-rule Top 5 table, including original/modified probabilities for KP, EC and PS. Full-precision values are retained separately from the two-decimal display tables.
`design_peptides.py` is included as a dependency and separate alternative generator; its rules do not reproduce SST-01 and its results must not be described as the same search.
The retrospective rerun does not establish how the original experimental shortlist was selected.

## SHAP

Current summary CSVs are included. To regenerate SHAP plots without retraining:

```sh
python - <<'PYCODE'
import sys
sys.path.insert(0, 'src')
import joblib
import pandas as pd
from interpretability import run_shap_analysis
for p in ['klebsiella', 'ecoli', 'pseudomonas']:
    model = joblib.load(f'models/{p}/random_forest.joblib')
    X = pd.read_csv(f'data/processed/{p}/X_test.csv')
    run_shap_analysis(model, X, p)
PYCODE
```

## Optional retraining and CD-HIT

`python src/pipeline.py` retrains all models on the supplied split and overwrites models/results.
`python src/make_split.py` rebuilds split features and assignments from raw sequences; preserve the supplied data if reproducing the included models.

CD-HIT is an external executable, not a pip package. Install CD-HIT, then run:

```sh
python src/cdhit_train_test.py --binary cd-hit-2d
```

Table S5 included here reports no detected match as “unmatched”, not proof of statistical independence.
The custom split algorithm is not CD-HIT and does not guarantee all cross-split pairs are below its clustering threshold.

## Upload to GitHub

Extract this ZIP and upload the contents of this folder to retain browsable source/data paths.
Uploading the ZIP itself does not unpack it into a repository.
Each included file is below GitHub’s browser upload size limit; use Git for convenient bulk upload.
No project licence is assigned by this snapshot; retain/choose appropriate licensing and data-source attribution when publishing.

`MANIFEST.json` lists file sizes and SHA-256 checksums for this snapshot.
