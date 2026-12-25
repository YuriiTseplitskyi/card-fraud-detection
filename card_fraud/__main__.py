"""Command line: `demo` on made-up data, `run` on a folder with the four tables."""

import argparse
import json
import time
from pathlib import Path

import pandas as pd

from card_fraud.anomaly import anomaly_features
from card_fraud.frame import build_frame, family_of
from card_fraud.model import PARAMS, evaluate, out_of_fold_scores, user_folds
from card_fraud.synthetic import make_tables, write_tables
from card_fraud.tables import Tables, load_tables

ABLATION = ["email", "graph", "anomaly"]


def validate(tables: Tables, trees: int, ablation: bool) -> dict:
    """Features -> out-of-fold scores -> nested threshold -> metrics."""
    started = time.perf_counter()
    frame = build_frame(tables)
    y = frame["is_fraud"].to_numpy()
    folds = user_folds(y)
    frame = pd.concat([frame, anomaly_features(frame, folds)], axis=1)
    families = pd.Series({c: family_of(c) for c in frame.columns[2:]})
    print(f"users {len(y)}, fraud {y.sum()} ({y.mean():.1%}), features {len(families)}")
    print(f"features built in {time.perf_counter() - started:.0f} s")

    variants = {"all features": []}
    if ablation:
        variants |= {f"without {f}": list(families[families == f].index) for f in ABLATION}
    rows = {}
    for label, dropped in variants.items():
        scores = out_of_fold_scores(frame.drop(columns=dropped), y, folds, trees)
        rows[label] = evaluate(y, scores) | {"features": len(families) - len(dropped)}
        print(f"{label}: nested F1 {rows[label]['nested_f1']:.3f}")
    table = pd.DataFrame(rows).T.astype({"features": int})
    print(table.round(3).to_string())
    return {
        "users": len(y),
        "fraud_users": int(y.sum()),
        "families": families.value_counts().to_dict(),
        "variants": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(prog="card_fraud", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    demo = commands.add_parser("demo", help="make up data and run the whole pipeline on it")
    demo.add_argument("--users", type=int, default=3000, help="labelled users")
    demo.add_argument("--seed", type=int, default=0)
    demo.add_argument("--data", type=Path, default=Path("data/made_up"))
    run = commands.add_parser("run", help="run the pipeline on a folder with the CSV files")
    run.add_argument("data", type=Path)
    for command, trees in [(demo, 100), (run, PARAMS["n_estimators"])]:
        command.add_argument("--trees", type=int, default=trees, help="trees per model")
        command.add_argument("--ablation", action="store_true", help="also drop one family each")
        command.add_argument("--out", type=Path, help="write the metrics to this JSON file")
    args = parser.parse_args()

    if args.command == "demo":
        users, tx = make_tables(args.users, args.users // 3, seed=args.seed)
        write_tables(args.data, users, tx)
        print(f"MADE-UP DATA in {args.data}: {len(users)} users, {len(tx)} transactions.")
    result = validate(load_tables(args.data), args.trees, args.ablation)
    if args.command == "demo":
        print("This score is on made-up data. It says nothing about the real result.")
    if args.out:
        result["made_up_data"] = args.command == "demo"
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
