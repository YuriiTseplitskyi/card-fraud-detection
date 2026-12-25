"""Joins the feature families into one table: a row per labelled user."""

import numpy as np
import pandas as pd

from card_fraud.behaviour import CATEGORICAL, behaviour_features
from card_fraud.identity import alias_features, holder_content_features, holder_pairs
from card_fraud.lifecycle import lifecycle_features
from card_fraud.population import card_graph_features, frequency_features, holder_embedding
from card_fraud.recurring import recurring_features
from card_fraud.tables import Tables
from card_fraud.volatility import entity_volatility, identity_volatility

GRAPH_COLUMNS = {
    "card_graph_degree",
    "shares_card",
    "freq_card_multi_holder_rate",
    "freq_holder_shared_3p_rate",
}
COUNT_COLUMNS = {
    "card_max_uc",
    "card_mean_uc",
    "cards_shared_3p",
    "n_cards_total",
    "domain_user_count",
    "domain_is_rare",
}


def build_frame(tables: Tables) -> pd.DataFrame:
    """The features of the labelled users, with `id_user` and `is_fraud` as first columns.

    Shared-entity features are counted over all users in `tables`. The labels are only attached
    at the end: no feature builder gets them.
    """
    everyone = tables.users.drop(columns="is_fraud")
    labelled = everyone[tables.users["is_fraud"].notna()].reset_index(drop=True)
    everyone_tx = tables.tx
    own_tx = everyone_tx[everyone_tx["id_user"].isin(labelled["id_user"])].reset_index(drop=True)

    own = behaviour_features(labelled, own_tx)
    pairs = holder_pairs(labelled, own_tx)
    content = holder_content_features(labelled, own_tx, pairs)
    base = own.merge(content[["id_user", "recurring_rate"]], on="id_user")
    parts = [
        own,
        lifecycle_features(labelled, own_tx),
        recurring_features(everyone, everyone_tx, behaviour_features(everyone, everyone_tx)),
        card_graph_features(everyone, everyone_tx),
        frequency_features(everyone, everyone_tx),
        holder_embedding(everyone, everyone_tx),
        entity_volatility(everyone, everyone_tx, "estate"),
        content,
        alias_features(labelled, pairs, base),
        identity_volatility(labelled, own_tx, payment_similarity(own_tx, pairs)),
    ]
    frame = tables.labelled[["id_user", "is_fraud"]].astype({"is_fraud": int})
    for part in parts:
        frame = frame.merge(part, on="id_user", how="left", validate="one_to_one")
    numeric = frame.columns.difference([*CATEGORICAL, "id_user", "is_fraud"])
    frame[numeric] = frame[numeric].astype(np.float32)
    return frame


def payment_similarity(tx: pd.DataFrame, pairs: pd.DataFrame) -> pd.Series:
    holder = tx["card_holder"].str.lower().str.findall("[a-z]+").str.join(" ")
    keys = pd.MultiIndex.from_arrays([tx["id_user"], holder])
    lookup = pairs.set_index(["id_user", "holder"])["best_similarity"]
    return pd.Series(lookup.reindex(keys).to_numpy(), index=tx.index)


def family_of(column: str) -> str:
    """The family of a column. E-mail, graph and anomaly are the groups of the team's ablation."""
    if column.startswith("anomaly_"):
        return "anomaly"
    if column.startswith("ge_") or column in GRAPH_COLUMNS:
        return "graph"
    if column.startswith(("heap_", "ehs_")) or "email" in column or column == "is_freemail":
        return "email"
    if column.startswith("estate_"):
        return "entity volatility"
    if column.startswith("icv_"):
        return "identity volatility"
    if column.startswith(("hcc_", "holder_")):
        return "holder content"
    if column.startswith(("sr_", "rec_", "f5_")) or column in {
        "time_to_rec_h",
        "suc_unique_cards",
        "hour_disp",
    }:
        return "recurring"
    if column.startswith("freq_") or column in COUNT_COLUMNS:
        return "frequency"
    if column.startswith("dt_") or column == "days_reg_to_first_tx":
        return "lifecycle"
    return "behaviour"
