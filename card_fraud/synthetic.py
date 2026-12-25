"""Made-up users and transactions with the column layout of the competition tables.

Nothing here comes from real rows. Names are random syllables, e-mail domains end in .example,
countries are codes that do not exist, and every rate below was picked by hand. The
only purpose is to have something to run the pipeline on.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from card_fraud.behaviour import ERRORS
from card_fraud.tables import TX_COLUMNS, USER_COLUMNS

SYLLABLES = ["ba", "do", "ke", "li", "mo", "na", "pi", "ru", "sa", "te", "vo", "zu"]
COUNTRIES = ["QA1", "QB2", "QC3", "QD4", "QE5", "QF6"]
DOMAINS = ["mail.example", "post.example", "inbox.example", "letters.example"]
CURRENCY = dict(zip(COUNTRIES, ["USD", "EUR", "EUR", "GBP", "USD", "EUR"], strict=True))
PRICES = [0.99, 4.99, 9.99, 19.99, 29.99, 49.0]
START = pd.Timestamp("2001-01-01")
FIRST_ID = 900_000_000  # far above the ids of the competition


@dataclass(frozen=True)
class Card:
    number: str
    holder: str
    country: str
    kind: str


def make_tables(
    labelled: int = 3000, unlabelled: int = 1000, fraud_share: float = 0.08, seed: int = 0
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Users (`is_fraud` is empty for the unlabelled ones) and their transactions."""
    rng = np.random.default_rng(seed)
    count = labelled + unlabelled
    fraud = rng.random(count) < fraud_share
    # A pool of stolen cards that fraudulent users share
    stolen = [make_card(rng, name(rng)) for _ in range(max(20, int(count * fraud_share)))]
    users, payments = [], []
    for number in range(count):
        user, rows = make_user(rng, number, bool(fraud[number]), stolen)
        users.append({**user, "is_fraud": float(fraud[number]) if number < labelled else np.nan})
        payments.extend(rows)
    return (
        pd.DataFrame(users)[[*USER_COLUMNS, "is_fraud"]],
        pd.DataFrame(payments)[TX_COLUMNS],
    )


def make_user(
    rng: np.random.Generator, number: int, fraud: bool, stolen: list[Card]
) -> tuple[dict, list[dict]]:
    own_name = name(rng)
    country = str(rng.choice(COUNTRIES))
    registered = START + pd.Timedelta(minutes=int(rng.integers(0, 300 * 24 * 60)))
    # Part of the fraud looks like a normal user, part of the normal users look odd
    loud = rng.random() < (0.7 if fraud else 0.06)
    named_handle = rng.random() < (0.3 if loud else 0.8)
    handle = own_name.replace(" ", ".") if named_handle else word(rng) + word(rng)
    user = {
        "id_user": FIRST_ID + number,
        "email": f"{handle}{rng.integers(1, 99)}@{rng.choice(DOMAINS)}",
        "gender": str(rng.choice(["f", "m"])),
        "reg_country": country,
        "traffic_type": str(rng.choice(["ads", "direct", "partner"], p=[0.5, 0.3, 0.2])),
        "timestamp_reg": registered.isoformat(),
    }
    if loud:
        picks = rng.integers(0, len(stolen), size=rng.integers(1, 5))
        cards = [stolen[i] for i in picks]
        if rng.random() < 0.5:
            cards.append(make_card(rng, own_name, country))
        fail, wait, size = 0.7, 3.0, 4 + rng.poisson(6)
    else:
        cards = [make_card(rng, own_name, country) for _ in range(1 + (rng.random() < 0.15))]
        fail, wait, size = 0.2, 250.0, 1 + rng.poisson(5)

    rows = []
    moment = registered
    price = float(rng.choice(PRICES))
    paid: set[str] = set()
    for _ in range(size):
        moment += pd.Timedelta(seconds=int(rng.exponential(wait) * 3600) + 1)
        card = cards[rng.integers(len(cards))]
        failed = rng.random() < fail
        recurring = card.number in paid and rng.random() < 0.7
        first_type = str(rng.choice(["card_init", "google-pay", "apple-pay"], p=[0.7, 0.2, 0.1]))
        if not failed:
            paid.add(card.number)
        rows.append(
            {
                "id_user": user["id_user"],
                "timestamp_tr": moment.isoformat(),
                "amount": price if rng.random() < 0.8 else float(rng.choice(PRICES)),
                "status": "fail" if failed else "success",
                "transaction_type": "card_recurring" if recurring else first_type,
                "error_group": str(rng.choice(list(ERRORS))) if failed else None,
                "currency": CURRENCY[country],
                "card_type": card.kind,
                "card_country": card.country,
                "card_holder": card.holder if rng.random() < 0.95 else None,
                "card_mask_hash": card.number,
                "payment_country": country if rng.random() < 0.9 else str(rng.choice(COUNTRIES)),
            }
        )
    return user, rows


def make_card(rng: np.random.Generator, holder: str, country: str | None = None) -> Card:
    return Card(
        number=f"made-up-{rng.integers(0, 2**48):012x}",
        holder=holder.upper(),
        country=country or str(rng.choice(COUNTRIES)),
        kind=str(rng.choice(["DEBIT", "CREDIT", "PREPAID"], p=[0.6, 0.3, 0.1])),
    )


def word(rng: np.random.Generator) -> str:
    return "".join(rng.choice(SYLLABLES, size=rng.integers(2, 4)))


def name(rng: np.random.Generator) -> str:
    return f"{word(rng)} {word(rng)}"


def write_tables(folder: Path, users: pd.DataFrame, tx: pd.DataFrame) -> None:
    """Writes the four files that `load_tables` reads."""
    folder.mkdir(parents=True, exist_ok=True)
    known = users["is_fraud"].notna()
    in_train = tx["id_user"].isin(users.loc[known, "id_user"])
    train = users[known].astype({"is_fraud": int})
    train.to_csv(folder / "train_users.csv", index=False)
    users[~known].drop(columns="is_fraud").to_csv(folder / "test_users.csv", index=False)
    tx[in_train].to_csv(folder / "train_transactions.csv", index=False)
    tx[~in_train].to_csv(folder / "test_transactions.csv", index=False)
