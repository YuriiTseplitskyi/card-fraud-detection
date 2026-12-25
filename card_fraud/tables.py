"""The input tables: their columns, loading and cleaning."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

USER_COLUMNS = ["id_user", "email", "gender", "reg_country", "traffic_type", "timestamp_reg"]
TX_COLUMNS = [
    "id_user",
    "timestamp_tr",
    "amount",
    "status",
    "transaction_type",
    "error_group",
    "currency",
    "card_type",
    "card_country",
    "card_holder",
    "card_mask_hash",
    "payment_country",
]
MISSING = "__MISSING__"


@dataclass(frozen=True)
class Tables:
    """`users` holds the labelled users and, when there are any, the unlabelled ones.

    Unlabelled users have no value in `is_fraud`. They are never trained on or scored in the
    validation, but the shared-entity counts include them.
    """

    users: pd.DataFrame
    tx: pd.DataFrame

    @property
    def labelled(self) -> pd.DataFrame:
        return self.users[self.users["is_fraud"].notna()]


def load_tables(folder: Path) -> Tables:
    """Reads train_users.csv and train_transactions.csv, and the test_ pair when it is there."""
    users = [pd.read_csv(folder / "train_users.csv", usecols=[*USER_COLUMNS, "is_fraud"])]
    tx = [pd.read_csv(folder / "train_transactions.csv", usecols=TX_COLUMNS)]
    if (folder / "test_users.csv").exists():
        users.append(pd.read_csv(folder / "test_users.csv", usecols=USER_COLUMNS))
        tx.append(pd.read_csv(folder / "test_transactions.csv", usecols=TX_COLUMNS))
    return clean_tables(pd.concat(users, ignore_index=True), pd.concat(tx, ignore_index=True))


def clean_tables(users: pd.DataFrame, tx: pd.DataFrame) -> Tables:
    if users["id_user"].duplicated().any():
        raise ValueError("id_user is not unique in the user table")
    labels = users["is_fraud"].dropna()
    if not labels.isin([0, 1]).all() or labels.nunique() < 2:
        raise ValueError("is_fraud must hold both classes, as 0 and 1")

    users = users.sort_values("id_user").reset_index(drop=True)
    users["email"] = users["email"].fillna("").astype(str).str.strip().str.lower()
    for column in ["gender", "reg_country", "traffic_type"]:
        users[column] = users[column].fillna(MISSING).astype(str)
    users["reg_epoch"] = to_epoch(users["timestamp_reg"])

    tx = tx.copy()
    tx["amount"] = pd.to_numeric(tx["amount"], errors="coerce").fillna(0.0)
    for column in TX_COLUMNS[3:]:
        tx[column] = tx[column].fillna("").astype(str)
    tx["epoch"] = to_epoch(tx["timestamp_tr"])
    tx = tx[tx["epoch"].notna() & tx["id_user"].isin(users["id_user"])]
    tx = tx.sort_values(["id_user", "epoch"], kind="mergesort").reset_index(drop=True)
    tx["is_success"] = (tx["status"] == "success").astype(int)
    tx["is_fail"] = (tx["status"] == "fail").astype(int)
    tx["is_antifraud"] = (tx["error_group"] == "antifraud").astype(int)
    tx["is_recurring"] = (tx["transaction_type"] == "card_recurring").astype(int)
    return Tables(users=users, tx=tx)


def to_epoch(timestamps: pd.Series) -> pd.Series:
    """Seconds since 1970, NaN for a missing or unreadable time."""
    parsed = pd.to_datetime(timestamps, errors="coerce", utc=True).dt.tz_localize(None)
    return (parsed - pd.Timestamp("1970-01-01")) // pd.Timedelta(seconds=1)


def ratio(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    """Division that gives 0 where the denominator is 0."""
    return (numerator / denominator.replace(0, np.nan)).fillna(0.0)


def nunique_filled(frame: pd.DataFrame, key: str, column: str) -> pd.Series:
    """Distinct non-empty values of `column` for each `key`."""
    return frame[frame[column] != ""].groupby(key)[column].nunique()
