"""Model construction and training."""

import os
import joblib
import pickle

from sklearn.ensemble import (RandomForestClassifier, AdaBoostClassifier,
                              GradientBoostingClassifier)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

from config import MODEL_DIR, RANDOM_STATE

TUNE = True
CV_FOLDS = 5
SCORING = "f1"

SEARCH_LOG = []

PARAM_GRIDS = {
    "random_forest": {
        "n_estimators": [100, 200, 500],
        "max_depth": [None, 10, 20],
        "min_samples_split": [2, 5, 10],
    },
    "adaboost": {"n_estimators": [50, 100, 200]},
    "gradient_boosting": {"n_estimators": [50, 100, 200]},
    "xgboost": {"n_estimators": [100, 200], "max_depth": [3, 6]},
    "svm": {
        "clf__C": [0.1, 1, 10, 100],
        "clf__kernel": ["linear", "rbf"],
    },
}


def get_model(name):
    if name == "random_forest":
        return RandomForestClassifier(random_state=RANDOM_STATE)
    if name == "svm":
        return Pipeline([
            ("scale", StandardScaler()),
            ("clf", SVC(probability=True, random_state=RANDOM_STATE)),
        ])
    if name == "adaboost":
        return AdaBoostClassifier(random_state=RANDOM_STATE)
    if name == "gradient_boosting":
        return GradientBoostingClassifier(random_state=RANDOM_STATE)
    if name == "xgboost":
        return XGBClassifier(random_state=RANDOM_STATE, eval_metric="logloss")
    raise ValueError(f"Unknown model name: {name}")


def train_model(model, X_train, y_train, name=None, pathogen=None):
    if TUNE and name in PARAM_GRIDS:
        cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True,
                             random_state=RANDOM_STATE)
        search = GridSearchCV(model, PARAM_GRIDS[name], scoring=SCORING,
                              cv=cv, n_jobs=-1, refit=True)
        search.fit(X_train, y_train)
        print(f"    best params: {search.best_params_}")
        print(f"    best CV {SCORING}: {search.best_score_:.4f}")
        SEARCH_LOG.append({"pathogen": pathogen, "model": name,
                           "best_params": search.best_params_,
                           f"best_cv_{SCORING}": round(search.best_score_, 4)})
        return search.best_estimator_
    model.fit(X_train, y_train)
    return model


def save_model(model, pathogen, model_name):
    pathogen_model_dir = os.path.join(MODEL_DIR, pathogen)
    os.makedirs(pathogen_model_dir, exist_ok=True)

    joblib_path = os.path.join(pathogen_model_dir, f"{model_name}.joblib")
    pkl_path = os.path.join(pathogen_model_dir, f"{model_name}.pkl")

    joblib.dump(model, joblib_path)
    with open(pkl_path, "wb") as f:
        pickle.dump(model, f)

    if isinstance(model, XGBClassifier):
        model.save_model(os.path.join(pathogen_model_dir,
                                      f"{model_name}.json"))

    return joblib_path, pkl_path
