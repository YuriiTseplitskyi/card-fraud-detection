"""What the user did: amounts, declines, retries, card switching, country mismatches.

Uses only the user's own rows.
"""

import numpy as np
import pandas as pd

from card_fraud.tables import MISSING, nunique_filled, ratio

ERRORS = {
    "antifraud": "err_antifraud_cnt",
    "fraud": "err_fraud_cnt",
    "insufficient funds error": "err_insufficient_cnt",
    "card problem": "err_card_problem_cnt",
    "issuer decline": "err_issuer_decline_cnt",
    "3ds error": "err_3ds_cnt",
    "do not honor": "err_do_not_honor_cnt",
    "invalid data": "err_invalid_data_cnt",
    "limit exceeded error": "err_limit_exceeded_cnt",
    "technical issue": "err_technical_issue_cnt",
    "expired error": "err_expired_cnt",
}
TYPES = {
    "card_init": "tx_card_init_cnt",
    "card_recurring": "tx_card_recurring_cnt",
    "google-pay": "tx_google_pay_cnt",
    "apple-pay": "tx_apple_pay_cnt",
    "resign": "tx_resign_cnt",
}
CURRENCIES = {"USD": "cur_usd_cnt", "EUR": "cur_eur_cnt", "GBP": "cur_gbp_cnt"}
CARD_TYPES = {
    "DEBIT": "card_debit_cnt",
    "CREDIT": "card_credit_cnt",
    "PREPAID": "card_prepaid_cnt",
}
CATEGORICAL = ["gender", "traffic_type", "reg_country", "email_domain"]
DAY = 86400


def behaviour_features(users: pd.DataFrame, tx: pd.DataFrame) -> pd.DataFrame:
    """One row per user in `users`."""
    out = users[["id_user", "gender", "traffic_type"]].copy()
    out["reg_country"] = keep_top(users["reg_country"], 80)
    out["email_domain"] = keep_top(email_domain(users["email"]), 30)
    reg_day = users["reg_epoch"] // DAY
    out["reg_date_ord"] = reg_day.fillna(reg_day.median())

    tx = tx.merge(users[["id_user", "reg_country"]], on="id_user")
    flags = transaction_flags(tx)
    tx = pd.concat([tx, flags], axis=1)
    by_user = tx.groupby("id_user")

    stats = by_user[list(flags.columns)].sum()
    stats["txn_count"] = by_user.size()
    stats["fail_count"] = by_user["is_fail"].sum()
    stats["success_count"] = by_user["is_success"].sum()
    for name in ["sum", "mean", "std", "max", "min", "median"]:
        stats[f"amount_{name}"] = by_user["amount"].agg(name)
    stats["unique_amounts"] = by_user["amount"].nunique()
    for column, name in {
        "card_mask_hash": "unique_cards",
        "card_holder": "unique_holders",
        "payment_country": "unique_payment_countries",
        "card_country": "unique_card_countries",
        "error_group": "unique_error_groups",
        "transaction_type": "unique_tx_types",
    }.items():
        stats[name] = nunique_filled(tx, "id_user", column)
    first_day = by_user["epoch"].min() // DAY
    last_day = by_user["epoch"].max() // DAY
    stats["first_day"] = first_day
    stats["active_days"] = last_day - first_day
    stats = stats.join(retry_features(tx)).join(daily_peaks(tx))

    out = out.merge(stats.reset_index(), on="id_user", how="left")
    has_tx = out["txn_count"].notna()
    out["days_reg_to_first_tx"] = (out["first_day"] - out["reg_date_ord"]).fillna(0)
    numeric = out.columns.difference(CATEGORICAL)
    out[numeric] = out[numeric].fillna(0)
    return add_ratios(out, has_tx).drop(columns="first_day")


def transaction_flags(tx: pd.DataFrame) -> pd.DataFrame:
    """0/1 columns whose sums are the count features."""
    hour = (tx["epoch"] % DAY) // 3600
    flags = {
        "low_amount_cnt": tx["amount"] <= 1,
        "medium_low_amount_cnt": tx["amount"] <= 5,
        "high_amount_cnt": tx["amount"] >= 20,
        "round_amount_cnt": np.isclose(tx["amount"] % 1.0, 0.0),
        "night_count": hour <= 5,
        "pay_country_mismatch_count": (tx["payment_country"] != "")
        & (tx["payment_country"] != tx["reg_country"]),
        "card_country_mismatch_count": (tx["card_country"] != "")
        & (tx["card_country"] != tx["reg_country"]),
    }
    for column, names in [
        (tx["error_group"], ERRORS),
        (tx["transaction_type"], TYPES),
        (tx["currency"], CURRENCIES),
        (tx["card_type"].str.upper(), CARD_TYPES),
    ]:
        for value, name in names.items():
            flags[name] = column == value
    return pd.DataFrame(flags, index=tx.index).astype(int)


def retry_features(tx: pd.DataFrame) -> pd.DataFrame:
    """Gaps between attempts, the longest run of declines, declines followed by a success."""
    users = tx["id_user"]
    failed = tx["is_fail"] == 1
    run = (~failed).groupby(users).cumsum()
    steps = pd.DataFrame(
        {
            "id_user": users,
            "gap_hours": tx.groupby("id_user")["epoch"].diff() / 3600,
            "streak": failed.astype(int).groupby([users, run]).cumsum(),
            "fail_to_success": (tx["is_success"] == 1)
            & (tx.groupby("id_user")["is_fail"].shift() == 1),
        }
    )
    return steps.groupby("id_user").agg(
        gap_hours_mean=("gap_hours", "mean"),
        gap_hours_std=("gap_hours", "std"),
        gap_hours_min=("gap_hours", "min"),
        max_fail_streak=("streak", "max"),
        fail_to_success_cnt=("fail_to_success", "sum"),
    )


def daily_peaks(tx: pd.DataFrame) -> pd.DataFrame:
    days = tx.groupby(["id_user", tx["epoch"] // DAY]).agg(
        count=("amount", "size"), fails=("is_fail", "sum"), amount=("amount", "sum")
    )
    return days.groupby("id_user").agg(
        max_tx_per_day=("count", "max"),
        mean_tx_per_day=("count", "mean"),
        max_fail_per_day=("fails", "max"),
        max_amount_per_day=("amount", "max"),
    )


def add_ratios(out: pd.DataFrame, has_tx: pd.Series) -> pd.DataFrame:
    count = out["txn_count"]
    span = (out["active_days"] + 1).where(has_tx, 0)
    for source, name in {
        "fail_count": "fail_rate",
        "night_count": "night_rate",
        "pay_country_mismatch_count": "pay_country_mismatch_rate",
        "card_country_mismatch_count": "card_country_mismatch_rate",
        "unique_cards": "unique_cards_per_txn",
        "unique_amounts": "unique_amount_ratio",
        "low_amount_cnt": "low_amount_rate",
        "medium_low_amount_cnt": "medium_low_amount_rate",
        "high_amount_cnt": "high_amount_rate",
        "round_amount_cnt": "round_amount_rate",
        "fail_to_success_cnt": "fail_to_success_rate",
        "max_fail_streak": "max_fail_streak_rate",
        "max_tx_per_day": "max_tx_per_day_rate",
    }.items():
        out[name] = ratio(out[source], count)
    out["cross_country_rate"] = (
        out["pay_country_mismatch_rate"] + out["card_country_mismatch_rate"]
    ) / 2
    out["duplicate_amount_share"] = (1 - out["unique_amount_ratio"]).clip(0, 1)
    out["txn_per_active_day"] = ratio(count, span)
    out["fail_per_active_day"] = ratio(out["fail_count"], span)
    out["unique_cards_per_active_day"] = ratio(out["unique_cards"], span)

    out["has_antifraud_error"] = (out["err_antifraud_cnt"] > 0).astype(int)
    out["has_fraud_error"] = (out["err_fraud_cnt"] > 0).astype(int)
    out["has_resign"] = (out["tx_resign_cnt"] > 0).astype(int)
    out["has_cross_country"] = (out["cross_country_rate"] > 0).astype(int)
    out["has_retry_burst"] = (out["max_fail_streak"] >= 3).astype(int)
    out["has_card_churn"] = (out["unique_cards"] >= 3).astype(int)
    out["has_daily_burst"] = (out["max_tx_per_day"] >= 5).astype(int)
    return out


def email_domain(email: pd.Series) -> pd.Series:
    domain = email.str.rsplit("@", n=1).str[-1].str.strip()
    return domain.where(email.str.contains("@", regex=False) & (domain != ""), MISSING)


def keep_top(values: pd.Series, top: int) -> pd.Series:
    """Rare categories become one category."""
    return values.where(values.isin(values.value_counts().head(top).index), "__OTHER__")
