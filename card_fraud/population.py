"""How the user's cards, names, domains and countries are shared with other users.

Counts run over every user in the tables, labelled or not, and use no labels. Together with
`volatility.py` this is the transductive part of the features: see "Leakage analysis" in the README.
"""

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfTransformer

from card_fraud.behaviour import email_domain

FREEMAIL = {
    "gmail.com",
    "yahoo.com",
    "outlook.com",
    "hotmail.com",
    "icloud.com",
    "mail.com",
    "protonmail.com",
    "aol.com",
    "yandex.com",
    "mail.ru",
}
SEED = 42


def card_graph_features(users: pd.DataFrame, tx: pd.DataFrame) -> pd.DataFrame:
    """The user as a node in a graph where two users are linked by a shared card."""
    rows = tx.loc[tx["card_mask_hash"] != "", ["id_user", "card_mask_hash"]].copy()
    rows["card_users"] = rows.groupby("card_mask_hash")["id_user"].transform("nunique")
    by_user = rows.groupby("id_user")
    out = pd.DataFrame(
        {
            "card_max_uc": by_user["card_users"].max(),
            "card_mean_uc": by_user["card_users"].mean(),
            "n_cards_total": by_user["card_mask_hash"].nunique(),
        }
    )
    popular = rows[rows["card_users"] >= 3]
    out["cards_shared_3p"] = popular.groupby("id_user")["card_mask_hash"].nunique()
    out["shares_card"] = (out["card_max_uc"] > 1).astype(int)

    shared = rows[rows["card_users"] > 1].drop_duplicates()
    card_owners = shared.groupby("card_mask_hash")["id_user"].agg(set)
    cards_of = shared.groupby("id_user")["card_mask_hash"].agg(list)
    out["card_graph_degree"] = pd.Series(
        {user: len(set().union(*card_owners[cards])) - 1 for user, cards in cards_of.items()},
        dtype=float,
    )
    return align(out, users)


def frequency_features(users: pd.DataFrame, tx: pd.DataFrame) -> pd.DataFrame:
    """Popularity and rarity of everything the user touches."""
    domain = email_domain(users["email"])
    out = users[["id_user"]].copy()
    out["domain_user_count"] = users.groupby(domain)["id_user"].transform("size")
    out["domain_is_rare"] = (out["domain_user_count"] <= 3).astype(int)
    out["is_freemail"] = domain.isin(FREEMAIL).astype(int)
    out["freq_reg_country_user_count"] = users.groupby("reg_country")["id_user"].transform("size")
    out["freq_domain_country_user_count"] = users.groupby([domain, users["reg_country"]])[
        "id_user"
    ].transform("size")
    out["freq_domain_country_is_rare"] = (out["freq_domain_country_user_count"] <= 3).astype(int)

    counts = pd.DataFrame(index=tx.index)
    for name, key, counted in [
        ("card_user_count", "card_mask_hash", "id_user"),
        ("card_holder_count_per_card", "card_mask_hash", "card_holder"),
        ("holder_user_count", "card_holder", "id_user"),
        ("holder_card_count", "card_holder", "card_mask_hash"),
        ("pay_country_user_count", "payment_country", "id_user"),
        ("card_country_user_count", "card_country", "id_user"),
        ("currency_user_count", "currency", "id_user"),
        ("tx_type_user_count", "transaction_type", "id_user"),
        ("card_type_user_count", "card_type", "id_user"),
    ]:
        counts[name] = tx.groupby(key)[counted].transform("nunique").where(tx[key] != "", 0)
    for name, key in [
        ("pay_cur_tx_count", "payment_country"),
        ("type_cur_tx_count", "transaction_type"),
        ("cardtype_cur_tx_count", "card_type"),
    ]:
        same = tx.groupby([key, "currency"])["id_user"].transform("size")
        counts[name] = same.where(tx[key] != "", 0)

    ids = tx["id_user"]
    stats = pd.DataFrame(index=pd.Index(ids.unique(), name="id_user"))
    for name in counts.columns:
        by_user = counts[name].groupby(ids)
        stats[f"freq_{name}_mean"] = by_user.mean()
        if name in {"holder_user_count", "holder_card_count", "card_holder_count_per_card"}:
            stats[f"freq_{name}_max"] = by_user.max()
        else:
            stats[f"freq_{name}_min"] = by_user.min()
    stats["freq_card_user_count_max"] = counts["card_user_count"].groupby(ids).max()
    stats["freq_card_user_count_std"] = counts["card_user_count"].groupby(ids).std()
    for name, flag in {
        "holder_shared_3p": counts["holder_user_count"] >= 3,
        "card_multi_holder": counts["card_holder_count_per_card"] >= 2,
        "rare_pay_cur": counts["pay_cur_tx_count"].between(1, 100),
        "rare_type_cur": counts["type_cur_tx_count"].between(1, 100),
        "rare_card_country": counts["card_country_user_count"].between(1, 100),
        "card_shared_3p": counts["card_user_count"] >= 3,
        "card_shared_5p": counts["card_user_count"] >= 5,
    }.items():
        stats[f"freq_{name}_rate"] = flag.groupby(ids).mean()
    return out.merge(stats.reset_index(), on="id_user", how="left").fillna(0)


def holder_embedding(users: pd.DataFrame, tx: pd.DataFrame, size: int = 12) -> pd.DataFrame:
    """TF-IDF and SVD of the user x holder-name matrix, over names that two users share."""
    names = [f"ge_holder12_{i:02d}" for i in range(size)]
    out = pd.DataFrame(0.0, index=users["id_user"], columns=[*names, "ge_holder12_norm"])
    pairs = tx[tx["card_holder"] != ""].groupby(["id_user", "card_holder"]).size()
    pairs = pairs.rename("count").reset_index()
    pairs = pairs[pairs.groupby("card_holder")["id_user"].transform("size") >= 2]
    rows = out.index.get_indexer(pairs["id_user"])
    columns, holders = pd.factorize(pairs["card_holder"])
    components = min(size, len(out) - 1, len(holders) - 1)
    if components < 1:
        return out.reset_index()

    counts = sparse.csr_matrix((pairs["count"], (rows, columns)), (len(out), len(holders)), float)
    weights = TfidfTransformer(sublinear_tf=True).fit_transform(counts)
    vectors = TruncatedSVD(components, random_state=SEED).fit_transform(weights)
    out.iloc[:, :components] = vectors
    out["ge_holder12_norm"] = np.linalg.norm(vectors, axis=1)
    return out.reset_index()


def align(features: pd.DataFrame, users: pd.DataFrame) -> pd.DataFrame:
    """One row per user in `users`, 0 where the user has no value."""
    return (
        users[["id_user"]]
        .merge(features.rename_axis("id_user").reset_index(), on="id_user", how="left")
        .fillna(0)
    )
