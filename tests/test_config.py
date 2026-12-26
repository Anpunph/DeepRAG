"""Public YAML, historical A09 identity and isolated credential tests."""

import asyncio
import json
import shutil
import subprocess
from dataclasses import replace

import pytest

from deeprag.config import CONFIGS, SETTINGS, Budget, load_config
from deeprag.data.contracts import DataError, digest
from deeprag.evaluation import retrieval
from deeprag.experiments import phase1a, smoke
from deeprag.generation import transport
from deeprag.generation.offline import PACKING
from deeprag.retrieval.bm25 import PARAMETERS
from deeprag.retrieval.chunks import windows


@pytest.fixture
def configs(tmp_path):
    return shutil.copytree(CONFIGS, tmp_path / "configs")


def edit(folder, name, old, new):
    file = folder / (name + ".yaml")
    text = file.read_text()
    assert old in text
    file.write_text(text.replace(old, new))


@pytest.mark.parametrize("name,old,new", [
    ("models", "rpm: 300", "rpm: 300\n  rpm: 11"),
    ("models", "rpm: 300", "rpm: 300\n  password: synthetic"),
    ("models", "rpm: 300", "rpm: true"),
    ("models", "rpm: 300", "rpm: '10'"),
    ("models", "rpm: 300", "rpm: &rate 10"),
    ("models", "rpm: 300", "rpm: !!python/object:builtins.str {}"),
    ("models", "max_retries: 1", "max_retries: 2"),
    ("models", "max_tokens: 512", "max_tokens: 1048577"),
    ("models", "enable_thinking: false", "enable_thinking: true"),
    ("models", "input: 0.8", "input: 0"),
    ("models", "RAG_LLM_API_KEY", "LLM_API_KEY"),
    ("models", "EMBEDDING_API_KEY", "RERANKER_API_KEY"),
    ("models", "qianwenaiapi.com/compatible-mode/v1", "moonshot.cn@unsafe.invalid/v1"),
    ("models", "qianwenaiapi.com/compatible-mode/v1", "qianwenaiapi.com/compatible-mode/v1?path=/"),
    ("models", "https:", "http:"),
    ("models", "qwen3.8-flash", "k3.1-pro"),
    ("retrieval", "overlap: 0", "overlap: 3"),
    ("retrieval", "b: 0.75", "b: .nan"),
    ("retrieval", "budget: 1200", "budget: -1"),
    ("retrieval", "preserve_sentence_ids: true", "preserve_sentence_ids: 1"),
    ("experiment", "mode: mock", "mode: online"),
    ("experiment", "smoke", "final"),
    ("experiment", "seed: 42", "seed: 0"),
    ("experiment", "[1, 3, 5, 10]", "[true, 3, 5, 10]"),
    ("experiment", "max_cost_cny: 0.0", "max_cost_cny: .inf"),
    ("experiment", "save_reasoning: false", "save_reasoning: true"),
])
def test_strict_yaml(configs, name, old, new):
    edit(configs, name, old, new)
    with pytest.raises(DataError) as exc:
        load_config(configs)
    assert "synthetic" not in str(exc.value)


@pytest.mark.parametrize("values", [
    "[]", "1", "null", "[0, 1, 3, 5, 10]", "[-1, 1, 3, 5, 10]",
    "[true, 3, 5, 10]", "[false, 1, 3, 5, 10]", "[1.0, 3, 5, 10]",
    "[1, 2.5, 3, 5, 10]", "['1', 3, 5, 10]", "[1, 3, 5, 10, bad]",
    "[1, 3, 5]", "[1, 3, 3, 5, 10]", "[3, 1, 5, 10]", "[1, 3, 5, 10, 1001]",
])
def test_invalid_top_k_rejected_at_load(configs, values):
    edit(configs, "experiment", "[1, 3, 5, 10]", values)
    with pytest.raises(DataError, match="INVALID_TOP_K_VALUES"):
        load_config(configs)


@pytest.mark.parametrize("ks", [[1, 3, 5, 10], [1, 2, 3, 5, 10, 1000]])
def test_valid_top_k_beyond_catalog(configs, monkeypatch, ks):
    edit(configs, "experiment", "[1, 3, 5, 10]", str(ks))
    loaded = load_config(configs).evaluation.top_k_values
    assert loaded == tuple(ks)
    monkeypatch.setattr(retrieval, "KS", loaded)
    one, = windows("Card", ("Synthetic.",))
    ref = retrieval.Reference(frozenset([(one.document_id, 0)]), frozenset([one.chunk_id]))
    result = retrieval.evaluate_one(ref, {one.chunk_id: one}, [one.chunk_id])
    for k in ks:
        hit = result["at"][str(k)]
        assert hit["complete"] and hit["chunk"]["depth"] == 1
        assert hit["chunk"]["ndcg"] == hit["document"]["ndcg"] == 1


def test_reloads_digest_typing_and_override(configs, monkeypatch):
    monkeypatch.setattr("os.environ", {"LLM_MODEL": "unsafe", "RAG_LLM_API_KEY": "synthetic-only",
                                       "RAG_LLM_BASE_URL": "https://unsafe.invalid"})
    edit(configs, "models", "llm:", "# public\nllm:")
    original = load_config(configs)
    assert original == SETTINGS and original.llm.model == "qwen3.8-flash"
    snap = original.snapshot()
    assert snap["effective_config_sha256"] == digest(snap["effective_config"])
    assert "synthetic-only" not in json.dumps(snap)
    assert SETTINGS.budget == Budget(0, 0, 0)
    edit(configs, "models", "max_tokens: 512", "max_tokens: 256")
    changed = load_config(configs)
    assert changed.snapshot()["effective_config_sha256"] != snap["effective_config_sha256"]
    assert changed.llm.max_tokens == 256
    edit(configs, "experiment", "max_requests: 0", "max_requests: 100")
    forced = load_config(configs).offline("retrieval_only", "Distractor")
    assert forced.budget == SETTINGS.budget and forced.experiment.protocol == "distractor"
    assert forced.experiment.mode == "retrieval_only"
    with pytest.raises(DataError):
        SETTINGS.offline("online", "Pooled")
    (configs / "models.yaml").unlink()
    with pytest.raises(DataError):
        load_config(configs)


def test_cli_defaults_and_priority(tmp_path, monkeypatch):
    def inspect(root, run_id, mode, protocol, source):
        raise DataError(mode + "-" + protocol)

    monkeypatch.setattr(phase1a, "create", inspect)
    with pytest.raises(DataError, match="mock-Pooled"):
        phase1a.action(tmp_path, "test", "new")
    with pytest.raises(DataError, match="retrieval_only-Distractor"):
        phase1a.action(tmp_path, "test", "new", mode="retrieval_only", protocol="Distractor")


def test_template_and_ignore_rules():
    repo = CONFIGS.parent
    for name, status in [(".env.example", 1), (".env.local", 0)]:
        assert subprocess.run(["git", "check-ignore", "--no-index", "-q", name],
                              cwd=repo, env={}).returncode == status
    assert (repo / ".env.example").read_text().splitlines() == [
        "RAG_LLM_API_KEY=", "EMBEDDING_API_KEY=", "RERANKER_API_KEY="]


def test_credentials_only_from_approved_name(tmp_path):
    model = SETTINGS.llm
    fake = {"LLM_API_KEY": "unrelated", "EMBEDDING_API_KEY": "other"}

    def read(m=model):
        return transport._credential(m, tmp_path, fake)

    with pytest.raises(DataError, match="INVALID_CREDENTIAL"):
        read()
    fake["RAG_LLM_API_KEY"] = "env-only"
    assert read() == "env-only"
    local = tmp_path / ".env.local"
    local.write_text("LLM_API_KEY=ignored\nRAG_LLM_API_KEY=file-only\n")
    assert read() == "file-only"
    with pytest.raises(DataError, match="UNTRUSTED"):
        read(replace(model, api_key_env="LLM_API_KEY"))
    for text in ["", "x y", "x\nRAG_LLM_API_KEY=y", "$OTHER"]:
        local.write_text("RAG_LLM_API_KEY=" + text)
        with pytest.raises(DataError):
            read()
    local.unlink()
    local.symlink_to(tmp_path / "absent")
    with pytest.raises(DataError):
        read()


def test_no_release_even_with_positive_config(monkeypatch):
    def forbid(*args):
        pytest.fail("offline read or network")

    monkeypatch.setattr(transport, "_credential", forbid)
    monkeypatch.setattr(transport.httpx, "AsyncClient", forbid)

    async def attempt(config):
        async with transport.chat_session(config):
            pytest.fail("unauthorized session")

    with pytest.raises(DataError, match="BUDGET_EXHAUSTED"):
        asyncio.run(attempt(SETTINGS))
    with pytest.raises(DataError, match="ONLINE_NOT_AUTHORIZED"):
        asyncio.run(attempt(replace(SETTINGS, budget=Budget(2, 5140, .007))))


def test_sealed_a09_identities():
    # Public configuration digests from the four sealed a09v2 fresh runs.
    assert PARAMETERS == {"k1": 1.5, "b": .75, "epsilon": .25}
    assert PACKING["top_k"] == 10 and PACKING["budget"] == 1200
    baseline = {
        ("mock", "Distractor"):
            "400ff79cfb64a4d54957ffbee80ac4ea850da4c2aaf66ff542247f575c434c04",
        ("retrieval_only", "Distractor"):
            "98e6e738dcb69b1b3fda75d383ffbbdb04e3355cafd2f8c4458b64b973940c37",
        ("mock", "Pooled"):
            "2e4dfb3c5c5011590e07ea51597c75aa4bfc9aeba2ec4401553f74f89f42d37e",
        ("retrieval_only", "Pooled"):
            "2687cecd0f9ca779371b7c23bf2e6d0834e1f9e651a6d00a889561ee4bf1cab4",
    }
    for (mode, protocol), identity in baseline.items():
        assert digest(smoke.configuration(mode, protocol)) == identity
