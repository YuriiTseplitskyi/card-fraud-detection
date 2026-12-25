"""The final model, its out-of-fold scores and the nested choice of the F1 threshold."""

from collections.abc import Sequence

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold

from card_fraud.behaviour import CATEGORICAL

SEED = 42
THRESHOLD_SEED = SEED + 999
MODEL_SEEDS = 3
# Trial 14 of the Optuna search in experiment 14
PARAMS = {
    "objective": "binary",
    "n_estimators": 1400,
    "learning_rate": 0.04380979157495535,
    "num_leaves": 144,
    "max_depth": 12,
    "min_child_samples": 80,
    "min_split_gain": 0.04879954961448965,
    "colsample_bytree": 0.7676985004103839,
    "subsample": 0.9343748470046234,
    "reg_alpha": 0.15678628993531618,
    "reg_lambda": 0.757414084663949,
    "verbosity": -1,
}
Folds = Sequence[tuple[np.ndarray, np.ndarray]]


def user_folds(y: np.ndarray, count: int = 5, seed: int = SEED) -> Folds:
    """Stratified folds. A row is a user, so no user is in two folds."""
    splitter = StratifiedKFold(count, shuffle=True, random_state=seed)
    return list(splitter.split(np.zeros(len(y)), y))


def out_of_fold_scores(
    frame: pd.DataFrame, y: np.ndarray, folds: Folds, trees: int = PARAMS["n_estimators"]
) -> np.ndarray:
    """Every user is scored by three models that were trained without that user."""
    features = frame.drop(columns=["id_user", "is_fraud"])
    categorical = [c for c in CATEGORICAL if c in features]
    features = features.astype(dict.fromkeys(categorical, "category"))
    params = {**PARAMS, "n_estimators": trees, "scale_pos_weight": (y == 0).sum() / y.sum()}
    scores = np.zeros(len(y))
    for train, valid in folds:
        for seed in range(SEED, SEED + MODEL_SEEDS):
            model = LGBMClassifier(**params, random_state=seed)
            model.fit(features.iloc[train], y[train], categorical_feature=categorical)
            scores[valid] += model.predict_proba(features.iloc[valid])[:, 1] / MODEL_SEEDS
    return scores


def best_threshold(y: np.ndarray, scores: np.ndarray) -> float:
    """The threshold with the highest F1."""
    precision, recall, thresholds = precision_recall_curve(y, scores)
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-12, None)
    return float(thresholds[np.argmax(f1[:-1])])


def nested_threshold(y: np.ndarray, scores: np.ndarray, folds: int = 5) -> pd.DataFrame:
    """Chooses the threshold on four parts of the scores and measures F1 on the fifth."""
    rows = []
    for chosen_on, measured_on in user_folds(y, folds, THRESHOLD_SEED):
        threshold = best_threshold(y[chosen_on], scores[chosen_on])
        f1 = f1_score(y[measured_on], scores[measured_on] >= threshold)
        rows.append({"threshold": threshold, "f1": f1})
    return pd.DataFrame(rows)


def evaluate(y: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    """`nested_f1` is the headline number. Precision and recall use the mean threshold."""
    parts = nested_threshold(y, scores)
    threshold = parts["threshold"].mean()
    flagged = scores >= threshold
    return {
        "nested_f1": parts["f1"].mean(),
        "threshold": threshold,
        "precision": precision_score(y, flagged, zero_division=0),
        "recall": recall_score(y, flagged),
        "pr_auc": average_precision_score(y, scores),
        "roc_auc": roc_auc_score(y, scores),
    }
