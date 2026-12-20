"""The pinned dataset: exactly which files this project uses, and their SHA-256 hashes.

Source: Tardis.dev downloadable CSV files (https://docs.tardis.dev/downloadable-csv-files).
Tardis publishes the first day of every month free, with no API key. We use 12 such days of
Binance USD-M futures ETHUSDT from 2024, and two data types per day:

- `book_snapshot_5`: the top 5 bid and ask levels, one row every time any of them changes.
- `trades`: every trade (tick), with the aggressor side.

Tardis serves these through redirects to signed object-storage URLs, so there is no commit hash
to pin like on Hugging Face. Instead every file is pinned by its size and SHA-256. A download
that doesn't match is rejected, so if Tardis ever regenerates a file, we notice instead of
silently training on different data.
"""

import datetime as dt
from dataclasses import dataclass
from typing import Literal

DataType = Literal["book_snapshot_5", "trades"]
DATA_TYPES: tuple[DataType, ...] = ("book_snapshot_5", "trades")

SOURCE_URL = "https://datasets.tardis.dev/v1"
EXCHANGE = "binance-futures"
SYMBOL = "ETHUSDT"

# Bump this (and the hashes below) whenever the set of files changes. Later milestones record
# it with every MLflow run, so each result names the exact data it came from.
DATASET_VERSION = "tardis-binance-futures-ETHUSDT-2024-monthly-v1"


@dataclass(frozen=True)
class PinnedFile:
    """One downloadable file: what it is, and the exact bytes we expect."""

    data_type: DataType
    day: dt.date
    sha256: str
    size_bytes: int

    @property
    def url(self) -> str:
        # e.g. https://datasets.tardis.dev/v1/binance-futures/trades/2024/03/01/ETHUSDT.csv.gz
        return (
            f"{SOURCE_URL}/{EXCHANGE}/{self.data_type}/"
            f"{self.day:%Y/%m/%d}/{SYMBOL}.csv.gz"
        )

    @property
    def relative_path(self) -> str:
        """Where the file lives under the data directory."""
        return f"{EXCHANGE}/{SYMBOL}/{self.data_type}/{self.day.isoformat()}.csv.gz"


# fmt: off
PINNED_FILES: tuple[PinnedFile, ...] = (
    PinnedFile("book_snapshot_5", dt.date(2024, 1, 1), "7465d9d3d4764efc65764c3cadc4ec9592c4761a475faa027686afcd49c0ea9f", 25_095_197),  # noqa: E501
    PinnedFile("trades", dt.date(2024, 1, 1), "ddc9e9f8c11254fd804f936e3d4a59ccb45e10b10fb3007cb71d19514560cc53", 16_706_913),  # noqa: E501
    PinnedFile("book_snapshot_5", dt.date(2024, 2, 1), "b05e6b376cb3be7202cb7bd734b631456f35cda63249814b78c01b06b55c542a", 28_496_670),  # noqa: E501
    PinnedFile("trades", dt.date(2024, 2, 1), "69f627b10eeaa50a40cef32ff498fc68d06b87cf86aabd71bf1ecc8b9800280a", 21_942_225),  # noqa: E501
    PinnedFile("book_snapshot_5", dt.date(2024, 3, 1), "858cca364abc2725199d52a6a258748b47438c13102ba55151c8fbe402ebbda2", 31_802_890),  # noqa: E501
    PinnedFile("trades", dt.date(2024, 3, 1), "c56e5a1febf87af5fb5e01d616fa568880849d5ca5bacbbfba6a22e3ce0636d3", 36_280_825),  # noqa: E501
    PinnedFile("book_snapshot_5", dt.date(2024, 4, 1), "5929294d1d2abf8e4909cccd48b07485b95e03c8e1fbc9b51bba982cd8fa99b4", 29_493_450),  # noqa: E501
    PinnedFile("trades", dt.date(2024, 4, 1), "e49e4560a10c6059c19a56ba2d59eff6ef2603af86d05f4b9b8c4a34593d4140", 37_006_378),  # noqa: E501
    PinnedFile("book_snapshot_5", dt.date(2024, 5, 1), "7cb2c589951184aed7c34eb793789f15104f0e9f0c72aa2aaf7ad772799d72ab", 39_350_530),  # noqa: E501
    PinnedFile("trades", dt.date(2024, 5, 1), "897c2cffc86206c1b1d44327a972de7f37253cb8289822efac4c7ea6db3bf2e2", 56_462_840),  # noqa: E501
    PinnedFile("book_snapshot_5", dt.date(2024, 6, 1), "2646ab3c6b740759b91b6a3ea2702bccaa0383fa9cc9d6616fe2774021563c1e", 22_192_603),  # noqa: E501
    PinnedFile("trades", dt.date(2024, 6, 1), "522ea17fbab0d044537034aa8c049df2181bd79056c38f0ee81a10f59e7e0156", 16_549_172),  # noqa: E501
    PinnedFile("book_snapshot_5", dt.date(2024, 7, 1), "6d4e5e0e8a467f6ba28ec7b6d728fb7b075ee5b4d56cc5dca5c502d4d0c71db0", 25_440_961),  # noqa: E501
    PinnedFile("trades", dt.date(2024, 7, 1), "4fccaf923501e666e4cf2aaac2c16c85e174924db6a4c00ea34704e93f5bb398", 21_814_153),  # noqa: E501
    PinnedFile("book_snapshot_5", dt.date(2024, 8, 1), "6b77975c09ba89b566045f143b823b1a63e394ff3a7fb9060fb37c118e355c10", 38_063_869),  # noqa: E501
    PinnedFile("trades", dt.date(2024, 8, 1), "63278881bb1b7a7fe039eb95517551e6dfbffc4feef7d4d233df062019b9a34e", 38_381_584),  # noqa: E501
    PinnedFile("book_snapshot_5", dt.date(2024, 9, 1), "df987e3e4e40d9c11ec1f2c050e83149b61cb73d0225eeb57782b350f84b2a1b", 30_375_332),  # noqa: E501
    PinnedFile("trades", dt.date(2024, 9, 1), "e0ee3853d277d651558934269f0a8658763f6d7b3a563bc9773d0bed6212b66b", 27_876_090),  # noqa: E501
    PinnedFile("book_snapshot_5", dt.date(2024, 10, 1), "274739dc74352ce3be6a4c2e2c28c474d1090fc5e2bd5d7e82957ae39df25152", 35_768_820),  # noqa: E501
    PinnedFile("trades", dt.date(2024, 10, 1), "5f9f4471b4b9eeb18f2d75618b8756c1f8d20210a342284c38e9bee4bf52940f", 52_198_821),  # noqa: E501
    PinnedFile("book_snapshot_5", dt.date(2024, 11, 1), "8764e98c4775f4ae9d21dac15574bce5c39b8f74364704971f38004b5770d434", 30_341_558),  # noqa: E501
    PinnedFile("trades", dt.date(2024, 11, 1), "ad8a6d86ef5c768ce594a0f6d0b747b9ce81f137eb96afe1f2fac324282e91f9", 41_660_836),  # noqa: E501
    PinnedFile("book_snapshot_5", dt.date(2024, 12, 1), "0666e9d090e794ab42b285767ff4a60a589d96fe449a3b2fab2f3e3909267fb4", 29_874_652),  # noqa: E501
    PinnedFile("trades", dt.date(2024, 12, 1), "3665b3acee6f7e57f1e9ad4e877a0c837e36fab242aa352754abbce0633ad434", 36_888_581),  # noqa: E501
)
# fmt: on

PINNED_DAYS: tuple[dt.date, ...] = tuple(sorted({f.day for f in PINNED_FILES}))


def find_pinned(data_type: DataType, day: dt.date) -> PinnedFile:
    """Return the pinned file for one data type and day, or raise if it isn't in the manifest."""
    for pinned in PINNED_FILES:
        if pinned.data_type == data_type and pinned.day == day:
            return pinned
    days = ", ".join(d.isoformat() for d in PINNED_DAYS)
    raise KeyError(f"no pinned {data_type} file for {day}; pinned days are: {days}")
