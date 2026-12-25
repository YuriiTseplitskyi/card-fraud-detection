import pandas as pd
import pytest

from card_fraud.frame import build_frame
from card_fraud.synthetic import make_tables
from card_fraud.tables import Tables, clean_tables


@pytest.fixture(scope="session")
def made_up() -> tuple[pd.DataFrame, pd.DataFrame]:
    return make_tables(labelled=400, unlabelled=100, fraud_share=0.15, seed=1)


@pytest.fixture(scope="session")
def tables(made_up) -> Tables:
    return clean_tables(*made_up)


@pytest.fixture(scope="session")
def frame(tables) -> pd.DataFrame:
    return build_frame(tables)
