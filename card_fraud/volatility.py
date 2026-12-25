"""How unstable the cards and holder names around a user are from week to week.

Each card or holder name gets a weekly history over all of its users. A user then gets the mean,
the maximum and the payment-weighted maximum over the cards and names the user touched.

`estate_` columns use every payment of every user, labelled or not. `icv_mismatch_` columns use the
payments of the labelled users where the name on the card does not look like the e-mail handle.
"""

import numpy as np
import pandas as pd

from card_fraud.tables import MISSING

WEEK = 7 * 86400
MONDAY = 4 * 86400  # 1970-01-05, the first Monday after the epoch
MEASURES = [
    "tx_count",
    "unique_user_count",
    "success_rate",
    "fail_rate",
    "antifraud_error_share",
    "country_entropy",
]
ENTITIES = {"holder": "card_holder", "card": "card_mask_hash"}
LOW_SIMILARITY, HARD_MISMATCH, MATCH = 0.35, 0.20, 0.65


def entity_volatility(users: pd.DataFrame, tx: pd.DataFrame, prefix: str) -> pd.DataFrame:
    """120 columns: 2 entities x 3 ways to aggregate x 20 volatility measures."""
    tx = tx.copy()
    week = (tx["epoch"] - MONDAY) // WEEK
    tx["week"] = (week - week.min()).astype(int) if len(tx) else 0
    tx["payment_country"] = tx["payment_country"].replace("", MISSING)
    parts = []
    for entity, column in ENTITIES.items():
        rows = tx[tx[column] != ""].rename(columns={column: "entity"})
        history = entity_history(rows)
        parts.append(to_users(rows, history).add_prefix(f"{prefix}_{entity}_"))
    out = pd.concat(parts, axis=1).rename_axis("id_user").reset_index()
    return users[["id_user"]].merge(out, on="id_user", how="left").fillna(0)


def entity_history(rows: pd.DataFrame) -> pd.DataFrame:
    """Volatility measures of every card or holder name, from an entity x week matrix."""
    names = [f"{m}_{kind}" for m in MEASURES for kind in ["weekly_std", "max_wow_jump"]]
    names += [f"{m}_recent2_vs_prior6" for m in MEASURES] + ["burst_concentration", "entropy_drift"]
    if rows.empty:
        return pd.DataFrame(columns=names, dtype=float)

    weekly = rows.groupby(["entity", "week"]).agg(
        tx_count=("id_user", "size"),
        unique_user_count=("id_user", "nunique"),
        success_rate=("is_success", "mean"),
        fail_rate=("is_fail", "mean"),
        antifraud_error_share=("is_antifraud", "mean"),
    )
    by_country = rows.groupby(["entity", "week", "payment_country"]).size()
    share = by_country / by_country.groupby(["entity", "week"]).transform("sum")
    weekly["country_entropy"] = (-share * np.log(share)).groupby(["entity", "week"]).sum()
    weekly = weekly.reset_index()

    code, entities = pd.factorize(weekly["entity"])
    week = weekly["week"].to_numpy()
    first = weekly.groupby(code)["week"].min().to_numpy()
    last = weekly.groupby(code)["week"].max().to_numpy()
    span = last - first + 1
    weeks = np.arange(week.max() + 1)
    # A jump counts between two weeks inside the life of the entity
    alive = (weeks[1:] > first[:, None]) & (weeks[1:] <= last[:, None])

    out = pd.DataFrame(index=entities)
    for measure in MEASURES:
        matrix = np.zeros((len(entities), len(weeks)), dtype=np.float32)
        matrix[code, week] = weekly[measure]
        mean = matrix.sum(axis=1) / span
        variance = (matrix**2).sum(axis=1) / span - mean**2
        out[f"{measure}_weekly_std"] = np.sqrt(variance.clip(min=0))
        jumps = np.where(alive, np.abs(np.diff(matrix, axis=1)), 0)
        out[f"{measure}_max_wow_jump"] = jumps.max(axis=1, initial=0)
        recent = window_mean(matrix, np.maximum(first, last - 1), last)
        prior = window_mean(matrix, np.maximum(first, last - 7), last - 2)
        out[f"{measure}_recent2_vs_prior6"] = recent - prior
        if measure == "tx_count":
            out["burst_concentration"] = matrix.max(axis=1) / matrix.sum(axis=1)
        if measure == "country_entropy":
            start = window_mean(matrix, first, np.minimum(last, first + 1))
            out["entropy_drift"] = recent - start
    return out[names].copy()


def window_mean(matrix: np.ndarray, start: np.ndarray, end: np.ndarray) -> np.ndarray:
    """Row means over the weeks start..end; 0 where the window is empty."""
    total = np.concatenate([np.zeros((len(matrix), 1)), matrix.cumsum(axis=1)], axis=1)
    rows = np.arange(len(matrix))
    size = np.maximum(end - start + 1, 0)
    stop = np.where(size > 0, end + 1, start)
    return (total[rows, stop] - total[rows, start]) / np.maximum(size, 1)


def to_users(rows: pd.DataFrame, history: pd.DataFrame) -> pd.DataFrame:
    pairs = rows.groupby(["id_user", "entity"]).size().rename("count").reset_index()
    share = pairs["count"] / pairs.groupby("id_user")["count"].transform("sum")
    values = history.reindex(pairs["entity"]).reset_index(drop=True)
    ids = pairs["id_user"]
    return pd.concat(
        [
            values.groupby(ids).mean().add_prefix("mean_"),
            values.groupby(ids).max().add_prefix("max_"),
            values.mul(share, axis=0).groupby(ids).max().add_prefix("tx_weighted_max_"),
        ],
        axis=1,
    )


def identity_volatility(
    users: pd.DataFrame, tx: pd.DataFrame, similarity: pd.Series
) -> pd.DataFrame:
    """`similarity` says for each payment how well the holder name fits the e-mail handle."""
    low = similarity < LOW_SIMILARITY
    broken = low.astype(int).groupby(tx["id_user"]).cummax()
    # Payments in the same second as the first mismatch count as after it
    broken = broken.groupby([tx["id_user"], tx["epoch"]]).transform("max")
    ids = tx["id_user"]
    by_user = similarity.groupby(ids)
    summary = pd.DataFrame(
        {
            "icv_mean_holder_similarity": by_user.mean(),
            "icv_min_holder_similarity": by_user.min(),
            "icv_std_holder_similarity": by_user.std(),
            "icv_mismatch_tx_share": low.groupby(ids).mean(),
            "icv_hard_mismatch_tx_share": (similarity < HARD_MISMATCH).groupby(ids).mean(),
            "icv_matched_tx_share": (similarity >= MATCH).groupby(ids).mean(),
            "icv_postbreak_tx_share": broken.groupby(ids).mean(),
            "icv_tx_before_break": (1 - broken).groupby(ids).sum(),
            "icv_tx_after_break": broken.groupby(ids).sum(),
            "icv_has_identity_break": broken.groupby(ids).max(),
        }
    )
    out = users[["id_user"]].merge(summary.reset_index(), on="id_user", how="left").fillna(0)
    return out.merge(entity_volatility(users, tx[low], "icv_mismatch"), on="id_user")
