from pathlib import Path

import pytest

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def book_csv() -> Path:
    return FIXTURES / "book_snapshot_5.csv"


@pytest.fixture
def trades_csv() -> Path:
    return FIXTURES / "trades.csv"
