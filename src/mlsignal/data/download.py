"""Download the pinned Tardis.dev files and verify every byte against the manifest.

Usage:
    uv run mlsignal-download                          # all 12 pinned days, about 0.8 GB
    uv run mlsignal-download --days 2024-03-01        # just one day, about 68 MB
    uv run mlsignal-download --data-dir data/tardis --force
"""

import argparse
import datetime as dt
import hashlib
import urllib.request
from collections.abc import Iterable
from pathlib import Path

from mlsignal.data.manifest import PINNED_DAYS, PINNED_FILES, PinnedFile

DEFAULT_DATA_DIR = Path("data/tardis")
CHUNK_BYTES = 1 << 20  # 1 MiB


class ChecksumMismatchError(RuntimeError):
    """A file's size or SHA-256 differs from the manifest."""


def sha256_of(path: Path) -> str:
    """SHA-256 of a file, read in chunks so memory stays flat for large files."""
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def is_verified(path: Path, pinned: PinnedFile) -> bool:
    """True if `path` exists and has exactly the pinned size and hash."""
    if not path.exists() or path.stat().st_size != pinned.size_bytes:
        return False
    return sha256_of(path) == pinned.sha256


def download_file(url: str, destination: Path, sha256: str, size_bytes: int) -> None:
    """Stream `url` into `destination`, hashing as we go.

    The bytes go to a `.part` file that is renamed only once the size and hash match, so an
    interrupted or altered download never leaves a file that looks complete.
    """
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + ".part")
    digest = hashlib.sha256()
    size = 0
    with urllib.request.urlopen(url, timeout=60) as response, partial.open("wb") as out:
        while chunk := response.read(CHUNK_BYTES):
            digest.update(chunk)
            out.write(chunk)
            size += len(chunk)
    if size != size_bytes or digest.hexdigest() != sha256:
        partial.unlink()
        raise ChecksumMismatchError(
            f"{url}: got {size} bytes with sha256 {digest.hexdigest()}, "
            f"expected {size_bytes} bytes with sha256 {sha256}. "
            "The upstream file changed; do not use it without re-pinning the manifest."
        )
    partial.rename(destination)


def download_dataset(
    data_dir: Path = DEFAULT_DATA_DIR,
    days: Iterable[dt.date] | None = None,
    force: bool = False,
) -> list[Path]:
    """Download (if needed) every pinned file for `days` (default: all). Returns their paths.

    A file that is already on disk is re-hashed, not trusted: if it doesn't match the pin it is
    downloaded again.
    """
    wanted = set(PINNED_DAYS if days is None else days)
    unknown = wanted - set(PINNED_DAYS)
    if unknown:
        raise ValueError(f"days not in the manifest: {sorted(d.isoformat() for d in unknown)}")

    paths = []
    for pinned in PINNED_FILES:
        if pinned.day not in wanted:
            continue
        path = Path(data_dir) / pinned.relative_path
        if not force and is_verified(path, pinned):
            print(f"ok      {pinned.relative_path}")
        else:
            print(f"fetch   {pinned.relative_path}  ({pinned.size_bytes / 1e6:.1f} MB)")
            download_file(pinned.url, path, pinned.sha256, pinned.size_bytes)
        paths.append(path)
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Download the pinned Tardis.dev sample data.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument(
        "--days",
        nargs="+",
        type=dt.date.fromisoformat,
        help="ISO dates to fetch (default: every pinned day)",
    )
    parser.add_argument("--force", action="store_true", help="re-download even if verified")
    args = parser.parse_args()
    paths = download_dataset(args.data_dir, args.days, force=args.force)
    print(f"{len(paths)} files verified under {args.data_dir}")


if __name__ == "__main__":
    main()
