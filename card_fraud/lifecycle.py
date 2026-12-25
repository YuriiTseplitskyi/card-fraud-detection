"""When things happened, relative to the registration and to the first payment.

Uses only the user's own rows.
"""

import pandas as pd

HOUR = 3600
DAY = 24 * HOUR


def lifecycle_features(users: pd.DataFrame, tx: pd.DataFrame) -> pd.DataFrame:
    """One row per user in `users`; a missing event gives 0."""
    registered = pd.to_datetime(users["reg_epoch"], unit="s")
    out = pd.DataFrame(
        {
            "id_user": users["id_user"],
            "dt_reg_month": registered.dt.month,
            "dt_reg_dow": registered.dt.day_of_week,
            "dt_reg_hour": registered.dt.hour,
        }
    )
    out["dt_reg_is_weekend"] = (out["dt_reg_dow"] >= 5).astype(int)

    when = pd.to_datetime(tx["epoch"], unit="s")
    since_first = (tx["epoch"] - tx.groupby("id_user")["epoch"].transform("min")) / HOUR
    day_one = since_first <= 24
    calendar = pd.DataFrame(
        {
            "id_user": tx["id_user"],
            "month": when.dt.month,
            "dow": when.dt.day_of_week,
            "hour": when.dt.hour,
            "weekend": when.dt.day_of_week >= 5,
            "business": when.dt.hour.between(9, 18),
            "within_1h": since_first <= 1,
            "within_24h": day_one,
            "within_7d": since_first <= 24 * 7,
            "success_24h": day_one & (tx["is_success"] == 1),
            "fail_24h": day_one & (tx["is_fail"] == 1),
        }
    ).groupby("id_user")
    stats = calendar.agg(
        dt_tx_weekend_rate=("weekend", "mean"),
        dt_tx_business_hour_rate=("business", "mean"),
        dt_tx_month_nu=("month", "nunique"),
        dt_tx_dow_nu=("dow", "nunique"),
        dt_tx_hour_nu=("hour", "nunique"),
        dt_tx_first_1h_share=("within_1h", "mean"),
        dt_tx_first_24h_share=("within_24h", "mean"),
        dt_tx_first_7d_share=("within_7d", "mean"),
        dt_success_first_24h_rate=("success_24h", "mean"),
        dt_fail_first_24h_rate=("fail_24h", "mean"),
        dt_tx_first_24h_count=("within_24h", "sum"),
    )

    by_user = tx.groupby("id_user")["epoch"]
    events = pd.DataFrame(
        {
            "first": by_user.min(),
            "last": by_user.max(),
            "second": tx[tx.groupby("id_user").cumcount() == 1].set_index("id_user")["epoch"],
            "success": tx[tx["is_success"] == 1].groupby("id_user")["epoch"].min(),
            "fail": tx[tx["is_fail"] == 1].groupby("id_user")["epoch"].min(),
            "recurring": tx[tx["is_recurring"] == 1].groupby("id_user")["epoch"].min(),
        }
    )
    events["reg"] = users.set_index("id_user")["reg_epoch"]
    stats["dt_days_reg_to_first_tx"] = (events["first"] - events["reg"]) / DAY
    stats["dt_active_span_days"] = (events["last"] - events["first"]) / DAY
    for name, start, end in [
        ("dt_hours_reg_to_first_success", "reg", "success"),
        ("dt_hours_reg_to_first_fail", "reg", "fail"),
        ("dt_hours_first_fail_to_success", "fail", "success"),
        ("dt_hours_first_tx_to_second_tx", "first", "second"),
        ("dt_hours_first_tx_to_rec", "first", "recurring"),
    ]:
        stats[name] = (events[end] - events[start]) / HOUR
    stats["dt_first_success_within_24h"] = stats["dt_hours_reg_to_first_success"] <= 24
    stats["dt_first_fail_before_success"] = events["fail"] < events["success"]
    stats["dt_recurring_within_24h"] = stats["dt_hours_first_tx_to_rec"] <= 24
    stats["dt_first_tx_month"] = pd.to_datetime(events["first"], unit="s").dt.month
    stats["dt_last_tx_month"] = pd.to_datetime(events["last"], unit="s").dt.month
    out = out.merge(stats.astype(float).reset_index(), on="id_user", how="left")
    return out.fillna(0)
