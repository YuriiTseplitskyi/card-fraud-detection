"""How unusual the identity of a user is, by a detector that never sees a label.

The detector is a robust covariance estimate (EllipticEnvelope) on the name and e-mail columns.
Every user gets the score from the fold where the user was held out.
"""

from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.covariance import EllipticEnvelope
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler

IDENTITY_SUMMARY = [
    "icv_hard_mismatch_tx_share",
    "icv_has_identity_break",
    "icv_matched_tx_share",
    "icv_mean_holder_similarity",
    "icv_min_holder_similarity",
    "icv_postbreak_tx_share",
    "icv_std_holder_similarity",
    "icv_tx_after_break",
    "icv_tx_before_break",
]
COMPONENTS = 18
MAX_TRAIN_USERS = 60_000
SEED = 42


def identity_columns(frame: pd.DataFrame) -> list[str]:
    names = [c for c in frame.columns if c.startswith(("heap_", "hcc_", "holder_"))]
    return sorted([*names, *IDENTITY_SUMMARY])


def anomaly_features(
    frame: pd.DataFrame, folds: Sequence[tuple[np.ndarray, np.ndarray]]
) -> pd.DataFrame:
    """`anomaly_rank` is the share of training users that look less unusual."""
    values = frame[identity_columns(frame)].to_numpy(dtype=float)
    rank = np.zeros(len(frame))
    for number, (train, valid) in enumerate(folds):
        rank[valid] = held_out_rank(values[train], values[valid], SEED + number)
    tail = np.clip((rank - 0.8) / 0.2, 0, 1)
    return pd.DataFrame({"anomaly_rank": rank, "anomaly_tail": tail}, index=frame.index)


def held_out_rank(train: np.ndarray, valid: np.ndarray, seed: int) -> np.ndarray:
    components = min(COMPONENTS, *train.shape)
    prepare = make_pipeline(
        SimpleImputer(strategy="median"),
        RobustScaler(quantile_range=(5, 95)),
        PCA(components, random_state=seed, svd_solver="randomized"),
    )
    train = prepare.fit_transform(train)
    valid = prepare.transform(valid)
    if len(train) > MAX_TRAIN_USERS:
        keep = np.random.default_rng(seed).choice(len(train), MAX_TRAIN_USERS, replace=False)
        train = train[np.sort(keep)]
    detector = EllipticEnvelope(contamination=0.06, support_fraction=0.85, random_state=seed)
    detector.fit(train)
    ordered = np.sort(-detector.score_samples(train))
    return np.searchsorted(ordered, -detector.score_samples(valid), side="right") / len(ordered)
