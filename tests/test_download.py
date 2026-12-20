import datetime as dt
import gzip
import hashlib
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from mlsignal.data.download import (
    ChecksumMismatchError,
    download_file,
    is_verified,
    sha256_of,
)
from mlsignal.data.manifest import PinnedFile


def _serve(body: bytes):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server


def test_download_writes_file_when_hash_matches(tmp_path):
    body = b"pinned-bytes"
    server = _serve(body)
    dest = tmp_path / "out.csv.gz"
    try:
        download_file(
            f"http://127.0.0.1:{server.server_port}/file",
            dest,
            hashlib.sha256(body).hexdigest(),
            len(body),
        )
    finally:
        server.shutdown()
    assert dest.read_bytes() == body
    assert not dest.with_suffix(".gz.part").exists()


def test_download_rejects_hash_mismatch_and_leaves_no_file(tmp_path):
    body = b"tampered"
    server = _serve(body)
    dest = tmp_path / "out.csv.gz"
    try:
        with pytest.raises(ChecksumMismatchError, match="upstream file changed"):
            download_file(
                f"http://127.0.0.1:{server.server_port}/file",
                dest,
                hashlib.sha256(b"expected").hexdigest(),
                len(b"expected"),
            )
    finally:
        server.shutdown()
    assert not dest.exists()
    assert list(tmp_path.iterdir()) == []


def test_is_verified_checks_size_then_hash(tmp_path):
    path = tmp_path / "f.bin"
    path.write_bytes(b"abc")
    pinned = PinnedFile(
        "trades",
        dt.date(2024, 1, 1),
        sha256_of(path),
        3,
    )
    assert is_verified(path, pinned)
    path.write_bytes(b"abcd")
    assert not is_verified(path, pinned)


def test_gzip_fixture_roundtrip(tmp_path, book_csv):
    """The real files are gzipped; Polars must read the same bytes through gzip."""
    from mlsignal.data.loader import read_book_csv

    gz = tmp_path / "book.csv.gz"
    with gzip.open(gz, "wb") as out:
        out.write(Path(book_csv).read_bytes())
    plain = read_book_csv(book_csv)
    zipped = read_book_csv(gz)
    assert plain.equals(zipped)
