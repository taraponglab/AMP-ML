import os

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_DIR = os.path.join(PROJECT_ROOT, "data")
RAW_DIR = os.path.join(DATA_DIR, "raw")

WORKBOOK = os.path.join(RAW_DIR, "peptide_dataset_separated.xlsx")
PROCESSED_DIR = os.path.join(DATA_DIR, "processed")

MODEL_DIR = os.path.join(PROJECT_ROOT, "models")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
FIGURES_DIR = os.path.join(PROJECT_ROOT, "figures")

SEQUENCE_COLUMN = "Sequence"
TARGET_COLUMN = "Activity"

TEST_SIZE = 0.2
RANDOM_STATE = 42

CLUSTER_IDENTITY = 0.70

VALID_PATHOGENS = ["klebsiella", "ecoli", "pseudomonas"]

MODEL_LIST = [
    "random_forest",
    "svm",
    "adaboost",
    "gradient_boosting",
    "xgboost"
]
