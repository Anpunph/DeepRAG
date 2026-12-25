"""Tests are offline, including those marked real."""

import socket
from pathlib import Path

import pytest


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption("--data-root", type=Path, help="External trusted HotpotQA data root")


@pytest.fixture(scope="session", autouse=True)
def offline():
    def deny(*args, **kwargs):
        raise AssertionError("network access during offline tests")

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(socket.socket, "connect", deny)
        patch.setattr(socket.socket, "connect_ex", deny)
        patch.setattr(socket, "getaddrinfo", deny)
        yield


@pytest.fixture(scope="session")
def real_root(request: pytest.FixtureRequest, offline) -> Path:
    root = request.config.getoption("--data-root")
    if root is None:
        pytest.skip("supply --data-root for real-shard checks")
    return root


@pytest.fixture
def official() -> dict:
    return {
        "_id": "synthetic-alpha", "question": "Which toy was made in 2017?",
        "context": [["Toy", ["First.", "", "Third."]], ["Toy shop", ["Shelf."]]],
        "answer": "Toy", "supporting_facts": [["Toy", 2], ["Toy shop", 0]],
        "type": "bridge", "level": "easy",
    }


@pytest.fixture
def hf(official: dict) -> dict:
    return {
        "id": official["_id"], "question": official["question"],
        "context": {"title": ["Toy", "Toy shop"],
                    "sentences": [["First.", "", "Third."], ["Shelf."]]},
        "answer": "Toy", "supporting_facts": {"title": ["Toy", "Toy shop"], "sent_id": [2, 0]},
        "type": "bridge", "level": "easy",
    }
