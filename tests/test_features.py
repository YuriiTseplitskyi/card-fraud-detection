import numpy as np
import pandas as pd
import pytest

from card_fraud.anomaly import anomaly_features, held_out_rank
from card_fraud.behaviour import behaviour_features
from card_fraud.frame import build_frame, family_of
from card_fraud.identity import alias_metrics, holder_pairs
from card_fraud.lifecycle import lifecycle_features
from card_fraud.model import user_folds
from card_fraud.population import card_graph_features
from card_fraud.tables import TX_COLUMNS, clean_tables
from card_fraud.volatility import entity_history, window_mean

HOUR = pd.Timedelta(hours=1)


def users(count: int, email: str = "ba.do1@mail.example") -> pd.DataFrame:
    return pd.DataFrame(
        {
            "id_user": range(1, count + 1),
            "email": email,
            "gender": "f",
            "reg_country": "QA1",
            "traffic_type": "ads",
            "timestamp_reg": "2001-01-01",
            "is_fraud": [i % 2 for i in range(count)],
        }
    )


def payments(rows: list[dict]) -> pd.DataFrame:
    """`hours` is the time since the registration; missing columns get a normal payment."""
    default = {
        "id_user": 1,
        "amount": 5.0,
        "status": "success",
        "transaction_type": "card_init",
        "error_group": None,
        "currency": "EUR",
        "card_type": "DEBIT",
        "card_country": "QA1",
        "card_holder": "BA DO",
        "card_mask_hash": "a",
        "payment_country": "QA1",
    }
    full = [default | row for row in rows]
    for row in full:
        row["timestamp_tr"] = (pd.Timestamp("2001-01-01") + row.pop("hours") * HOUR).isoformat()
    return pd.DataFrame(full)[TX_COLUMNS]


def test_the_frame_has_every_feature_of_the_final_model_that_was_not_constant(frame):
    # 569 columns of the final model, minus 10 that were all zero and 2 anomaly columns
    assert frame.shape[1] - 2 == 557
    assert frame["id_user"].is_unique
    assert not frame.isna().any().any()
    counts = pd.Series([family_of(c) for c in frame.columns[2:]]).value_counts()
    assert counts["email"] == 66
    assert counts["graph"] == 17


def test_labels_do_not_change_any_feature(made_up, frame):
    people, tx = made_up
    flipped = people.assign(is_fraud=1 - people["is_fraud"])
    other = build_frame(clean_tables(flipped, tx))
    pd.testing.assert_frame_equal(
        frame.drop(columns="is_fraud"), other.drop(columns="is_fraud"), check_exact=False
    )


def test_unlabelled_users_change_shared_counts_but_not_own_behaviour(made_up, frame):
    people, tx = made_up
    known = people[people["is_fraud"].notna()]
    alone = build_frame(clean_tables(known, tx[tx["id_user"].isin(known["id_user"])]))
    assert not np.allclose(
        frame["freq_card_type_user_count_mean"], alone["freq_card_type_user_count_mean"]
    )
    own = [c for c in frame if family_of(c) in {"behaviour", "lifecycle", "holder content"}][2:]
    pd.testing.assert_frame_equal(frame[own], alone[own])


def test_behaviour_counts_declines_and_retries():
    tables = clean_tables(
        users(2),
        payments(
            [
                {"hours": 1, "status": "fail", "error_group": "fraud"},
                {"hours": 2, "status": "fail", "error_group": "antifraud", "card_mask_hash": "b"},
                {"hours": 3, "payment_country": "QB2"},
            ]
        ),
    )
    row = behaviour_features(tables.users, tables.tx).iloc[0]
    assert row["txn_count"] == 3
    assert row["err_fraud_cnt"] == 1
    assert row["err_antifraud_cnt"] == 1
    assert row["max_fail_streak"] == 2
    assert row["fail_to_success_cnt"] == 1
    assert row["unique_cards"] == 2
    assert row["pay_country_mismatch_rate"] == pytest.approx(1 / 3)


def test_a_user_without_payments_gets_zeros():
    tables = clean_tables(users(2), payments([{"hours": 1}]))
    row = behaviour_features(tables.users, tables.tx).iloc[1]
    assert row["txn_count"] == 0
    assert row["fail_rate"] == 0


def test_hours_to_the_second_payment():
    tables = clean_tables(users(2), payments([{"hours": 30}, {"hours": 4}, {"hours": 9}]))
    row = lifecycle_features(tables.users, tables.tx).iloc[0]
    assert row["dt_hours_first_tx_to_second_tx"] == 5
    assert row["dt_active_span_days"] == pytest.approx(26 / 24)


def test_users_are_linked_through_a_shared_card():
    tables = clean_tables(
        users(4),
        payments(
            [
                {"hours": 1, "id_user": 1, "card_mask_hash": "a"},
                {"hours": 1, "id_user": 2, "card_mask_hash": "a"},
                {"hours": 2, "id_user": 2, "card_mask_hash": "b"},
                {"hours": 1, "id_user": 3, "card_mask_hash": "b"},
                {"hours": 1, "id_user": 4, "card_mask_hash": "c"},
            ]
        ),
    )
    graph = card_graph_features(tables.users, tables.tx)
    assert graph["card_graph_degree"].tolist() == [1, 2, 1, 0]
    assert graph["shares_card"].tolist() == [1, 1, 1, 0]


def test_similarity_of_the_holder_name_and_the_handle():
    tables = clean_tables(
        users(2, email="do.ba7@mail.example"),
        payments([{"hours": 1}, {"hours": 2, "card_holder": "ZUZU KEKE"}]),
    )
    pairs = holder_pairs(tables.users, tables.tx).set_index("holder")
    assert pairs.loc["ba do", "best_similarity"] == 1  # the reversed name is the handle
    assert pairs.loc["zuzu keke", "best_similarity"] < 0.35


@pytest.mark.parametrize(
    ("handle", "alias"),
    [
        ("kelivopi", "firstlast"),
        ("kvopi", "firsti_last"),
        ("keliv", "first_lasti"),
        ("kv", "initials"),
    ],
)
def test_alias_patterns(handle, alias):
    metrics = alias_metrics(handle, ["keli", "vopi"])
    assert metrics[f"{alias}_exact"] == 1
    assert metrics["alias_score"] == 1
    assert metrics["no_alias"] == 0


def test_an_unrelated_handle_has_no_alias():
    assert alias_metrics("zuzuzu", ["keli", "vopi"])["no_alias"] == 1


def test_weekly_history_counts_the_empty_weeks():
    rows = pd.DataFrame(
        {
            "entity": "a",
            "week": [0, 0, 0, 0, 2],
            "id_user": [1, 1, 2, 2, 1],
            "payment_country": "QA1",
            "is_success": 1,
            "is_fail": 0,
            "is_antifraud": 0,
        }
    )
    history = entity_history(rows).loc["a"]
    assert history["tx_count_weekly_std"] == pytest.approx(np.std([4, 0, 1]))
    assert history["tx_count_max_wow_jump"] == 4
    assert history["burst_concentration"] == pytest.approx(0.8)
    assert history["unique_user_count_weekly_std"] == pytest.approx(np.std([2, 0, 1]))


def test_window_mean_of_an_empty_window_is_zero():
    matrix = np.array([[1.0, 3.0, 5.0]])
    assert window_mean(matrix, np.array([1]), np.array([2])) == 4
    assert window_mean(matrix, np.array([0]), np.array([-1])) == 0


def test_anomaly_rank_is_high_for_an_outlier():
    train = np.random.default_rng(0).normal(size=(500, 4))
    ranks = held_out_rank(train, np.array([[0.0] * 4, [30.0] * 4]), seed=0)
    assert ranks[0] < 0.2
    assert ranks[1] == 1


def test_anomaly_score_is_fitted_without_the_held_out_users(frame):
    folds = user_folds(frame["is_fraud"].to_numpy())
    train, valid = folds[0]
    before = anomaly_features(frame, folds)["anomaly_rank"]
    changed = frame.copy()
    changed.loc[valid[1:], "holder_entropy"] += 5
    after = anomaly_features(changed, folds)["anomaly_rank"]
    assert after[valid[0]] == before[valid[0]]
    assert not np.allclose(after[train], before[train])


def test_bad_tables_are_rejected():
    tx = payments([{"hours": 1}])
    with pytest.raises(ValueError, match="not unique"):
        clean_tables(pd.concat([users(2), users(2)]), tx)
    with pytest.raises(ValueError, match="both classes"):
        clean_tables(users(2).assign(is_fraud=0), tx)
