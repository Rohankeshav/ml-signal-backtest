import datetime as dt

from mlsignal.data.manifest import (
    DATASET_VERSION,
    EXCHANGE,
    PINNED_DAYS,
    PINNED_FILES,
    SYMBOL,
    find_pinned,
)


def test_twelve_monthly_days_in_2024():
    assert tuple(dt.date(2024, month, 1) for month in range(1, 13)) == PINNED_DAYS
    assert len(PINNED_FILES) == 24


def test_every_day_has_book_and_trades():
    pairs = {(f.data_type, f.day) for f in PINNED_FILES}
    for day in PINNED_DAYS:
        assert ("book_snapshot_5", day) in pairs
        assert ("trades", day) in pairs


def test_hashes_are_sha256_hex_and_unique():
    hashes = [f.sha256 for f in PINNED_FILES]
    assert all(len(h) == 64 and set(h) <= set("0123456789abcdef") for h in hashes)
    assert len(set(hashes)) == len(hashes)


def test_url_and_path_are_stable():
    pinned = find_pinned("trades", dt.date(2024, 3, 1))
    assert pinned.url == (
        "https://datasets.tardis.dev/v1/binance-futures/trades/2024/03/01/ETHUSDT.csv.gz"
    )
    assert pinned.relative_path == "binance-futures/ETHUSDT/trades/2024-03-01.csv.gz"
    assert EXCHANGE in pinned.relative_path and SYMBOL in pinned.relative_path


def test_unknown_day_is_rejected():
    try:
        find_pinned("trades", dt.date(2024, 3, 2))
    except KeyError as exc:
        assert "2024-03-02" in str(exc)
    else:
        raise AssertionError("expected KeyError")


def test_dataset_version_is_set():
    assert DATASET_VERSION.startswith("tardis-")
    assert EXCHANGE == "binance-futures"
    assert SYMBOL == "ETHUSDT"
