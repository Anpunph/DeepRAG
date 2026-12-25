"""Download only the pinned shard. Verify the same bytes subsequently parsed."""

import hashlib
import os
import tempfile
from datetime import UTC, datetime
from email.message import Message
from http.client import HTTPException
from pathlib import Path
from typing import IO
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

import pyarrow as pa
import pyarrow.parquet as pq

from .contracts import (
    REVISION, ROWS, SHA256, SHARD, SIZE, SOURCE, URL, DataError, canonical, outside_repo,
    write_json,
)

HOSTS = {"huggingface.co", "us.aws.cdn.hf.co", "cas-bridge.xethub.hf.co"}


class SafeRedirect(HTTPRedirectHandler):
    def redirect_request(self, req: Request, fp: IO[bytes], code: int, msg: str,
                         headers: Message, newurl: str) -> Request | None:
        target = urlsplit(newurl)
        if target.scheme != "https" or target.netloc not in HOSTS:
            raise DataError("UNTRUSTED_REDIRECT")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def download(path: Path) -> str:
    try:
        with build_opener(SafeRedirect()).open(Request(URL), timeout=60) as response:
            if response.status != 200:
                raise DataError(f"HTTP_{response.status}")
            with path.open("wb") as output:
                while block := response.read(256 * 1024):
                    if output.tell() + len(block) > SIZE:
                        raise DataError("SIZE_MISMATCH")
                    output.write(block)
            return urlsplit(response.url).netloc
    except HTTPError as exc:
        raise DataError(f"HTTP_{exc.code}") from None
    except (URLError, TimeoutError, HTTPException):
        raise DataError("NETWORK_FAILURE") from None


def location(root: Path) -> Path:
    return outside_repo(root / "trusted" / REVISION / SHARD)


def verified_bytes(path: Path) -> bytes:
    if not path.is_file():
        raise DataError("SNAPSHOT_MISSING")
    with path.open("rb") as source:
        data = source.read(SIZE + 1)
    if len(data) != SIZE:
        raise DataError("SIZE_MISMATCH")
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise DataError("SHA256_MISMATCH")
    return data


def verify(path: Path) -> dict:
    data = verified_bytes(path)
    try:
        parquet = pq.ParquetFile(pa.BufferReader(data))
        fields = parquet.schema_arrow
        text = pa.string()
        texts = pa.list_(text)
        required = pa.schema([
            ("id", text), ("question", text), ("answer", text),
            ("type", text), ("level", text),
            ("supporting_facts", pa.struct([
                ("title", texts), ("sent_id", pa.list_(pa.int32()))])),
            ("context", pa.struct([("title", texts), ("sentences", pa.list_(texts))])),
        ])
        if not fields.equals(required, check_metadata=False):
            raise DataError("SCHEMA_MISMATCH")
        rows = sum(batch.num_rows for batch in parquet.iter_batches(batch_size=256))
    except pa.ArrowException:
        raise DataError("INVALID_PARQUET") from None
    if rows != ROWS:
        raise DataError("ROW_COUNT_MISMATCH")
    return {**SOURCE, "url": URL, "license": "CC-BY-SA-4.0",
            "actual_size_bytes": len(data), "snapshot_digest": SHA256,
            "actual_rows": rows, "schema_check": "PASS"}


def acquire(root: Path) -> dict:
    target = location(root)
    manifest = target.with_name("source.json")
    if target.exists():
        info = verify(target)
        if manifest.exists() and manifest.read_bytes() != canonical(info):
            raise DataError("SOURCE_MANIFEST_MISMATCH")
        if not manifest.exists():
            write_json(manifest, info)
        return {**info, "reused": True}

    target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=target.parent, delete_on_close=False) as tmp:
        tmp.close()
        pending = Path(tmp.name)
        host = download(pending)
        info = verify(pending)
        try:
            os.link(pending, target)  # Never replace a concurrent successful writer.
        except FileExistsError:
            return {**verify(target), "reused": True}
    write_json(manifest, info)
    write_json(target.with_name("acquisition.json"), {
        "fetched_at": datetime.now(UTC).isoformat(), "source": URL,
        "resolved_host": host, "path": str(target),
    })
    return {**info, "reused": False}
