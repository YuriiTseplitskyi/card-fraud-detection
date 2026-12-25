"""Fraud that hides behind clean payments: a good first payment, then recurring charges.

Uses the user's own rows, except the `sr_motif_` columns, which count how many users in the
whole population share an amount pattern.
"""

import numpy as np
import pandas as pd

from card_fraud.tables import ratio

NEVER = 9999.0  # hours, when the event did not happen
HOUR = 3600


def recurring_features(users: pd.DataFrame, tx: pd.DataFrame, own: pd.DataFrame) -> pd.DataFrame:
    """One row per user in `users`. `own` is the output of `behaviour_features`."""
    tx = tx.copy()
    tx["position"] = tx.groupby("id_user").cumcount()
    tx["clean_success"] = ((tx["is_success"] == 1) & (tx["error_group"] == "")).astype(int)
    tx["amount_bucket"] = np.rint(tx["amount"]).clip(0, 500).astype(int)
    recurring = tx[tx["is_recurring"] == 1].copy()

    parts = [
        first_payments(tx, recurring),
        clean_start(tx),
        same_card_links(tx, recurring),
        shared_amounts(recurring),
    ]
    out = users[["id_user"]].merge(pd.concat(parts, axis=1).reset_index(), on="id_user", how="left")
    hours = [c for c in out.columns if c.startswith("sr_") and c.endswith("_h")]
    out[hours] = out[hours].fillna(NEVER)
    out = out.fillna(0)

    own = own.set_index("id_user").loc[out["id_user"]].reset_index()
    no_antifraud = 1 - own["has_antifraud_error"]
    linked = out["sr_link_rec_with_prior_clean_success_rate"]
    out["sr_flag_stealth_recurring_intensity"] = (
        linked
        * out["sr_link_rec_dominant_card_share"]
        * (1 - own["cross_country_rate"])
        * no_antifraud
    )
    out["sr_flag_clean_samecard_intensity"] = (
        out["sr_link_rec_same_card_same_amount_rate"]
        * out["sr_core_first5_clean_success_rate"]
        * (own["unique_cards"] <= 3)
    )
    out["sr_flag_fast_samecard_recurring"] = (
        (out["sr_core_min_clean_success_to_rec_same_card_h"] <= 24) * linked * no_antifraud
    )
    return out


def first_payments(tx: pd.DataFrame, recurring: pd.DataFrame) -> pd.DataFrame:
    """The first five payments, the recurring amounts, hours until the first recurring charge."""
    by_user = tx.groupby("id_user")
    out = pd.DataFrame(index=by_user.size().index)
    first_recurring = recurring.groupby("id_user")["epoch"].min()
    out["time_to_rec_h"] = ((first_recurring - by_user["epoch"].min()) / HOUR).fillna(NEVER)
    amounts = recurring.groupby("id_user")["amount"]
    out["rec_amt_mean"] = amounts.mean()
    out["rec_amt_std"] = amounts.std()
    out["rec_amt_cv"] = out["rec_amt_std"] / out["rec_amt_mean"].replace(0, np.nan)
    out["rec_count"] = amounts.size()
    first5 = tx[tx["position"] < 5].groupby("id_user")
    out["f5_suc_rate"] = first5["is_success"].mean()
    out["f5_count"] = first5.size()
    out["f5_amt_max"] = first5["amount"].max()
    paid = tx[(tx["is_success"] == 1) & (tx["card_mask_hash"] != "")]
    out["suc_unique_cards"] = paid.groupby("id_user")["card_mask_hash"].nunique()
    hours = (tx["epoch"] % (24 * HOUR) // HOUR).groupby(tx["id_user"]).nunique()
    out["hour_disp"] = (hours / by_user.size()).clip(0, 1)

    for name, rows in {
        "success": tx[tx["is_success"] == 1],
        "clean_success": tx[tx["clean_success"] == 1],
    }.items():
        wait = (first_recurring - rows.groupby("id_user")["epoch"].min()) / HOUR
        out[f"sr_core_first_{name}_to_first_rec_h"] = wait.where(wait >= 0)
    spread = amounts.std(ddof=0) / amounts.mean().clip(lower=1e-6)
    out["sr_core_rec_amount_cv"] = spread.where(amounts.size() > 1)
    return out


def longest_run(rows: pd.DataFrame) -> pd.Series:
    """Longest run of clean successful payments per user."""
    clean = rows["clean_success"] == 1
    run = (~clean).groupby(rows["id_user"]).cumsum()
    streak = clean.astype(int).groupby([rows["id_user"], run]).cumsum()
    return streak.groupby(rows["id_user"]).max()


def clean_start(tx: pd.DataFrame) -> pd.DataFrame:
    first5 = tx[tx["position"] < 5]
    size = first5.groupby("id_user").size()

    def top_share(column: str) -> pd.Series:
        return first5.groupby(["id_user", column]).size().groupby("id_user").max() / size

    clean_position = (
        first5[(first5["clean_success"] == 1) & (first5["card_mask_hash"] != "")]
        .groupby(["id_user", "card_mask_hash"])["position"]
        .min()
        .rename("clean_position")
        .reset_index()
    )
    linked = first5[first5["is_recurring"] == 1].merge(
        clean_position, on=["id_user", "card_mask_hash"]
    )
    linked = linked[linked["position"] >= linked["clean_position"]]
    return pd.DataFrame(
        {
            "sr_core_max_clean_success_streak": longest_run(tx),
            "sr_core_first5_clean_success_streak": longest_run(first5),
            "sr_core_first5_clean_success_rate": first5.groupby("id_user")["clean_success"].mean(),
            "sr_core_first5_same_card_share": top_share("card_mask_hash"),
            "sr_core_first5_same_amount_share": top_share("amount_bucket"),
            "sr_core_first5_rec_after_clean_success_same_card": (
                linked.groupby("id_user").size().clip(upper=1)
            ),
        }
    )


def same_card_links(tx: pd.DataFrame, recurring: pd.DataFrame) -> pd.DataFrame:
    """How each recurring charge relates to earlier payments with the same card."""
    pair = ["id_user", "card_mask_hash"]
    count = recurring.groupby("id_user").size()
    rows = recurring[recurring["card_mask_hash"] != ""]
    init = tx[tx["transaction_type"] == "card_init"].groupby(pair)["position"].min()
    clean = tx[tx["clean_success"] == 1].groupby(pair)[["position", "epoch"]].min()
    rows = rows.join(init.rename("init_position"), on=pair)
    rows = rows.join(clean.add_prefix("clean_"), on=pair)

    after_init = rows["position"] > rows["init_position"]
    after_clean = rows["position"] > rows["clean_position"]
    wait = ((rows["epoch"] - rows["clean_epoch"]) / HOUR).where(after_clean)
    same_amount = rows.groupby(pair)["amount_bucket"].shift() == rows["amount_bucket"]

    def rate(flag: pd.Series) -> pd.Series:
        return flag.groupby(rows["id_user"]).sum() / count

    def top_share(column: str) -> pd.Series:
        return rows.groupby(["id_user", column]).size().groupby("id_user").max() / count

    out = pd.DataFrame(index=count.index)
    out["sr_core_min_clean_success_to_rec_same_card_h"] = wait.groupby(rows["id_user"]).min()
    out["sr_link_rec_with_prior_init_rate"] = rate(after_init)
    out["sr_link_rec_without_prior_init_rate"] = rate(~after_init)
    out["sr_link_rec_with_prior_clean_success_rate"] = rate(after_clean)
    out["sr_link_rec_after_clean_success_24h_rate"] = rate(wait <= 24)
    out["sr_link_rec_after_clean_success_7d_rate"] = rate(wait <= 24 * 7)
    out["sr_link_rec_same_card_same_amount_rate"] = rate(same_amount)
    out["sr_link_rec_dominant_card_share"] = top_share("card_mask_hash")
    out["sr_link_rec_dominant_amount_share"] = top_share("amount_bucket")
    out["sr_link_rec_unique_cards"] = rows.groupby("id_user")["card_mask_hash"].nunique()
    out["sr_link_cards_with_clean_success_then_rec"] = (
        rows[after_clean].groupby("id_user")["card_mask_hash"].nunique()
    )
    out["sr_link_cards_with_clean_success_then_rec_rate"] = ratio(
        out["sr_link_cards_with_clean_success_then_rec"].fillna(0),
        out["sr_link_rec_unique_cards"].fillna(0),
    )
    out["sr_link_max_rec_same_card_streak"] = longest_recurring_run(tx)
    return out


def longest_recurring_run(tx: pd.DataFrame) -> pd.Series:
    """Longest run of consecutive recurring charges on one card."""
    is_recurring = tx["is_recurring"] == 1
    previous = tx.groupby("id_user")[["is_recurring", "card_mask_hash"]].shift()
    continues = (
        is_recurring
        & (previous["is_recurring"] == 1)
        & (tx["card_mask_hash"] != "")
        & (previous["card_mask_hash"] == tx["card_mask_hash"])
    )
    run = (~continues).groupby(tx["id_user"]).cumsum()
    streak = is_recurring.astype(int).groupby([tx["id_user"], run]).cumsum()
    return streak.groupby(tx["id_user"]).max()


def shared_amounts(recurring: pd.DataFrame) -> pd.DataFrame:
    """How many users share the amount pattern of a recurring charge."""
    rows = recurring[["id_user"]].copy()
    for name, key in {
        "amt_cur": ["amount_bucket", "currency"],
        "amt_pay": ["amount_bucket", "payment_country"],
        "holder_amt": ["card_holder", "amount_bucket"],
    }.items():
        rows[name] = recurring.groupby(key)["id_user"].transform("nunique")
    rows["holder_amt"] = rows["holder_amt"].where(recurring["card_holder"] != "", 0)
    out = {}
    for name in ["amt_cur", "amt_pay", "holder_amt"]:
        by_user = rows[name].groupby(rows["id_user"])
        out[f"sr_motif_rec_{name}_uc_mean"] = by_user.mean()
        out[f"sr_motif_rec_{name}_uc_min"] = by_user.min()
        out[f"sr_motif_rec_{name}_rare_rate"] = (rows[name] <= 3).groupby(rows["id_user"]).mean()
    out["sr_motif_rec_holder_amt_common_rate"] = (
        (rows["holder_amt"] >= 20).groupby(rows["id_user"]).mean()
    )
    return pd.DataFrame(out)
