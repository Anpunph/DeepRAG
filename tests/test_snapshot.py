"""T04, T05, T16. No real download or modification of the pinned file."""

import hashlib
from pathlib import Path

import pytest

from deeprag.data import snapshot
from deeprag.data.contracts import DataError, outside_repo


def test_interruption_and_bad_download_never_publish(tmp_path, monkeypatch):
    def interrupted(path):
        path.write_bytes(b"partial")
        raise DataError("NETWORK_FAILURE")

    monkeypatch.setattr(snapshot, "download", interrupted)
    with pytest.raises(DataError, match="NETWORK_FAILURE"):
        snapshot.acquire(tmp_path)
    target = snapshot.location(tmp_path)
    assert not target.exists() and not list(target.parent.iterdir())

    monkeypatch.setattr(snapshot, "download", lambda p: p.write_bytes(b"short"))
    with pytest.raises(DataError, match="SIZE_MISMATCH"):
        snapshot.acquire(tmp_path)
    assert not list(target.parent.iterdir())


def test_verified_reuse_and_concurrent_writer(tmp_path, monkeypatch):
    payload = b"verified test bytes"
    monkeypatch.setattr(snapshot, "SIZE", len(payload))
    monkeypatch.setattr(snapshot, "SHA256", hashlib.sha256(payload).hexdigest())
    target = snapshot.location(tmp_path)

    def racing_failure(path):
        path.write_bytes(b"incomplete")
        target.write_bytes(payload)
        raise DataError("INTERRUPTED")

    monkeypatch.setattr(snapshot, "download", racing_failure)
    with pytest.raises(DataError, match="INTERRUPTED"):
        snapshot.acquire(tmp_path)
    assert snapshot.verified_bytes(target) == payload
    for data, reason in ((payload[1:], "SIZE_MISMATCH"), (b"!" + payload[1:], "SHA256_MISMATCH")):
        target.write_bytes(data)
        with pytest.raises(DataError, match=reason):
            snapshot.acquire(tmp_path)
        assert target.read_bytes() == data


def test_source_boundaries(tmp_path):
    for url in ("http://us.aws.cdn.hf.co/file", "https://huggingface.co.evil.invalid",
                "https://someone@huggingface.co", "https://huggingface.co:8080/file"):
        with pytest.raises(DataError, match="UNTRUSTED_REDIRECT"):
            snapshot.SafeRedirect().redirect_request(None, None, 302, "", {}, url)
    link = tmp_path / "linked"
    link.symlink_to(Path(__file__).resolve().parents[1])
    with pytest.raises(DataError, match="DATA_IN_REPOSITORY"):
        outside_repo(link / "data")


def test_reject_structural_faults_before_publication(tmp_path, monkeypatch):
    import pyarrow as pa
    import pyarrow.parquet as pq

    buf = pa.BufferOutputStream()
    pq.write_table(pa.table({"id": ["toy"]}), buf)
    data = buf.getvalue().to_pybytes()
    monkeypatch.setattr(snapshot, "SIZE", len(data))
    monkeypatch.setattr(snapshot, "SHA256", hashlib.sha256(data).hexdigest())
    monkeypatch.setattr(snapshot, "download", lambda p: p.write_bytes(data))
    with pytest.raises(DataError, match="SCHEMA_MISMATCH"):
        snapshot.acquire(tmp_path)
    assert not snapshot.location(tmp_path).exists()
