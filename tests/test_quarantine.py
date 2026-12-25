"""Policy input is data, never an approval channel. Tests use no production override."""

import json
from pathlib import Path

import pytest

from deeprag.data.contracts import APPROVED_POLICY, DataError, canonical, digest
from deeprag.data.quarantine import INTEGER_FIELDS, eligibility_digest, parse_policy

POLICY = Path(__file__).resolve().parents[1] / "policies/quarantine-v1.json"


def test_closed_schema_and_independent_approval(monkeypatch):
    raw = POLICY.read_bytes()
    valid = parse_policy(raw)
    assert (valid["policy_version"], digest(valid)) == APPROVED_POLICY
    assert parse_policy(canonical(valid)) == valid
    assert parse_policy(json.dumps(dict(reversed(valid.items()))).encode()) == valid
    for key, value in valid.items():
        missing = dict(valid)
        del missing[key]
        with pytest.raises(DataError, match="POLICY_FIELDS"):
            parse_policy(canonical(missing))
        changed = {**valid, key: value + 1 if type(value) is int else value + "-other"}
        with pytest.raises(DataError, match="UNAPPROVED_POLICY"):
            parse_policy(canonical(changed))
    fake = dict(valid, sample_id="0" * 64)
    monkeypatch.setenv("QUARANTINE_POLICY_DIGEST", digest(fake))
    monkeypatch.setenv("APPROVED_POLICY", "true")
    for forged in (fake, dict(fake, approved=True), dict(fake, digest=digest(fake)),
                   dict(valid, approval_status="approved")):
        with pytest.raises(DataError):
            parse_policy(canonical(forged))


def test_reject_ambiguous_json_and_conversions():
    raw = canonical(json.loads(POLICY.read_bytes()))
    duplicate = b'{"sent_id":1,' + raw[1:]
    with pytest.raises(DataError, match="DUPLICATE_POLICY_KEY"):
        parse_policy(duplicate)
    for value in (b"[]", b"null", b"{}", b"\xff", b"{", raw + raw):
        with pytest.raises(DataError):
            parse_policy(value)
    for field in INTEGER_FIELDS:
        valid = json.loads(raw)
        value = valid[field]
        for invalid in (str(value), float(value), True, False, None):
            with pytest.raises(DataError):
                parse_policy(canonical({**valid, field: invalid}))
    for number in (b"NaN", b"Infinity", b"-Infinity", b"1e999"):
        with pytest.raises(DataError, match="INVALID_POLICY_NUMBER"):
            parse_policy(raw.replace(b'"sent_id":902', b'"sent_id":' + number))


def test_eligibility_preconditions():
    assert eligibility_digest(["b", "a"]) == eligibility_digest(["a", "b"])
    with pytest.raises(DataError, match="DUPLICATE_ID"):
        eligibility_digest(["a", "a"])
