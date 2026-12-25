import json
import sys

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import f1_score

from card_fraud import __main__ as cli
from card_fraud.model import (
    best_threshold,
    evaluate,
    nested_threshold,
    out_of_fold_scores,
    user_folds,
)
from card_fraud.synthetic import make_tables, write_tables
from card_fraud.tables import clean_tables, load_tables


def noisy_scores(count: int = 2000) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    y = (rng.random(count) < 0.1).astype(int)
    return y, np.clip(0.3 * y + rng.normal(0.4, 0.15, count), 0, 1)


def test_every_user_is_held_out_once():
    y = np.array([0, 1] * 50)
    held_out = np.concatenate([valid for _, valid in user_folds(y)])
    assert sorted(held_out) == list(range(100))
    assert all(set(train).isdisjoint(valid) for train, valid in user_folds(y))


def test_best_threshold_beats_every_other_one():
    y, scores = noisy_scores()
    best = f1_score(y, scores >= best_threshold(y, scores))
    assert best == pytest.approx(max(f1_score(y, scores >= t) for t in np.unique(scores)))


def test_nested_f1_is_not_above_the_f1_of_a_threshold_fitted_on_everyone():
    y, scores = noisy_scores()
    fitted = f1_score(y, scores >= best_threshold(y, scores))
    parts = nested_threshold(y, scores)
    assert len(parts) == 5
    assert 0 < parts["f1"].mean() <= fitted


def test_metrics_of_perfect_scores():
    y = np.array([0, 1] * 50)
    metrics = evaluate(y, y * 0.9)
    assert metrics["nested_f1"] == metrics["precision"] == metrics["recall"] == 1


def test_out_of_fold_scores_find_a_signal_but_not_noise():
    rng = np.random.default_rng(0)
    y = (rng.random(1500) < 0.3).astype(int)
    frame = pd.DataFrame({"id_user": range(1500), "is_fraud": y, "noise": rng.random(1500)})
    folds = user_folds(y)
    noise = evaluate(y, out_of_fold_scores(frame, y, folds, trees=20))["roc_auc"]
    frame["signal"] = y + rng.normal(0, 0.5, 1500)
    signal = evaluate(y, out_of_fold_scores(frame, y, folds, trees=20))["roc_auc"]
    assert 0.4 < noise < 0.6
    assert signal > 0.85


def test_made_up_data_is_seeded():
    first, second, other = (make_tables(50, 10, seed=seed) for seed in [3, 3, 4])
    pd.testing.assert_frame_equal(first[1], second[1])
    assert not first[0]["email"].equals(other[0]["email"])


def test_tables_survive_the_round_trip_through_csv(tmp_path):
    users, tx = make_tables(60, 20, fraud_share=0.3)
    write_tables(tmp_path, users, tx)
    loaded, direct = load_tables(tmp_path), clean_tables(users, tx)
    assert len(loaded.users) == 80
    assert len(loaded.labelled) == 60
    pd.testing.assert_frame_equal(loaded.tx, direct.tx, check_dtype=False)


def test_the_command_line_runs_the_whole_pipeline(tmp_path, monkeypatch, capsys):
    out = tmp_path / "metrics.json"
    arguments = [
        "demo",
        "--users",
        "300",
        "--trees",
        "5",
        "--data",
        str(tmp_path),
        "--out",
        str(out),
    ]
    monkeypatch.setattr(sys, "argv", ["card_fraud", *arguments])
    cli.main()
    printed = capsys.readouterr().out
    assert "MADE-UP DATA" in printed
    assert "says nothing about the real result" in printed
    result = json.loads(out.read_text(encoding="utf-8"))
    assert result["made_up_data"] is True
    assert result["users"] == 300
    assert 0 <= result["variants"]["all features"]["nested_f1"] <= 1
