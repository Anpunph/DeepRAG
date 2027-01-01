"""Synthetic final contexts and scripted judgments, without labels or a provider."""

import asyncio
import json
from dataclasses import replace

import httpx
import pytest
from test_planning import BRIDGE, envelope

from deeprag.data.contracts import digest
from deeprag.generation.offline import GenerationResult, Prediction, QuestionInput, pack, parse
from deeprag.generation.verification import verify
from deeprag.query.tasks import OfflineTasks
from deeprag.retrieval.chunks import windows

ITEM = QuestionInput("private-id", BRIDGE)
LINK = "Glass Harbor was written by Dawn, the pen name of Iris Vale."
CITY = "Iris Vale was born in Rome."
OTHER = "Iris Vale was born in Paris."


def context(*facts):
    chunks = [windows(f"Book {i}", (fact,))[0] for i, fact in enumerate(facts)]
    return pack(ITEM, chunks), {c.chunk_id: c for c in chunks}


def claim(text, kind, detail, *citations):
    return dict(claim=text, finding=kind, detail=detail,
                citations=[dict(ref=r, quote=q) for r, q in citations])


def run(data, answer, refs, *claims, prediction=None, expected=None, reply=None):
    packed, catalog = data
    pred = prediction or Prediction(ITEM.sample_id, "mock", answer, refs, None)
    sent = []

    def judge(request):
        assert not sent and (claims or reply is not None), "unexpected dispatch"
        sent.append(len(request.content))
        assert "authorization" not in request.headers
        body = json.loads(request.content)
        assert body["response_format"]["json_schema"]["name"] == "verification_v1"
        assert body["max_completion_tokens"] == 512
        visible = json.loads(body["messages"][1]["content"])
        assert visible == dict(question=ITEM.question, answer=answer,
                               evidence=expected if expected is not None else packed.request.context)
        assert "private-id" not in str(body) and "HIDDEN" not in str(body)
        return reply or envelope(dict(claims=list(claims)))

    tasks = OfflineTasks(httpx.MockTransport(judge))
    result = asyncio.run(verify(ITEM, packed, pred, catalog, tasks))
    if sent:
        assert result.receipt.bound == sent[0] + 128
    return result


def test_alternative_chain_resolves_original_sources_and_projects_only_cited_sentences():
    data = context("HIDDEN uncited answer", LINK, CITY)
    packed, catalog = data
    packed.stats["gold"] = "HIDDEN"
    packed.mapping["S2"]["private"] = "HIDDEN"
    hidden = windows("Other", ("HIDDEN retrieved only",))[0]
    catalog[hidden.chunk_id] = hidden
    row = claim("Rome", "supported", "Author linked by alias", ("S2", "Dawn, the pen name of Iris Vale"),
                ("S3", "born in Rome"))
    refs = ["S3", "S2", "S3"]
    result = run(data, "Rome", refs, row, expected=f"[Book 1]\n[S2] {LINK}\n[Book 2]\n[S3] {CITY}\n")
    assert result.citation_status == "valid" and result.status == "supported" and not result.gaps
    assert result.receipt.settled and result.claims[0].refs == ("S2", "S3")
    assert [s.ref for s in result.sources] == ["S2", "S3"] and refs == ["S3", "S2", "S3"]
    for source in result.sources:
        original = catalog[source.chunk_id]
        assert source.document_id == original.document_id and source.title == original.document_title
        assert source.text == original.sentences[original.sentence_ids.index(source.sent_id)]


def test_valid_citation_does_not_supply_uncited_bridge():
    data = context(LINK, CITY)
    row = claim("Rome", "chain", "Missing authorship link", ("S2", "born in Rome"))
    result = run(data, "Rome", ["S2"], row, expected=f"[Book 1]\n[S2] {CITY}\n")
    assert result.status == "chain" and result.citation_status == "valid"
    assert result.gaps[0].detail == "Missing authorship link"


def test_masked_chunk_uses_original_sentence_numbers_for_joint_support():
    chunk = windows("Book", ("HIDDEN removed", LINK, CITY), hidden=frozenset({0}))[0]
    data = pack(ITEM, [chunk]), {chunk.chunk_id: chunk}
    row = claim("Rome", "supported", "Author and city", ("S1", LINK), ("S2", "Rome"))
    result = run(data, "Rome", ["S1", "S2"], row)
    assert result.status == "supported" and [s.sent_id for s in result.sources] == [1, 2]


def test_partial_answer_keeps_only_unsupported_claim_in_gaps():
    first = claim("Rome.", "supported", "Birthplace", ("S1", LINK), ("S2", "Rome"))
    extra = claim("She was born in 1960.", "unsupported", "Birth year absent")
    result = run(context(LINK, CITY), "Rome. She was born in 1960.", ["S1", "S2"], first, extra)
    assert result.status == "partial" and len(result.claims) == 2
    assert result.gaps == (result.claims[1],) and result.gaps[0].claim == extra["claim"]


def test_direct_counterevidence_and_conflicting_sources_are_distinct():
    direct = "The author of Glass Harbor was born in Paris."
    row = claim("Rome", "contradicted", "Different birthplace", ("S1", "born in Paris"))
    result = run(context(direct), "Rome", ["S1"], row)
    assert result.status == "contradicted" and result.citation_status == "valid"
    conflict = claim("Rome", "conflict", "Incompatible birthplaces",
                     ("S1", LINK), ("S2", "Rome"), ("S3", "Paris"))
    both = run(context(LINK, CITY, OTHER), "Rome", ["S1", "S2", "S3"], conflict)
    assert both.status == "conflict" and both.gaps[0].quotes == (LINK, "Rome", "Paris")


def test_copied_answer_and_quote_preserve_corpus_marks():
    city = "New\u00a0York\u200e"
    row = claim(city, "supported", "Direct evidence", ("S1", city))
    result = run(context(f"The author of Glass Harbor was born in {city}."), city, ["S1"], row)
    assert result.status == "supported" and result.claims[0].quotes == (city,)


def test_empty_missing_invalid_and_noanswer_stay_distinct_without_dispatch():
    data = context(CITY)
    empty = run(data, "Rome", [])
    assert empty.status == "unsupported" and empty.citation_status == "empty" and empty.gaps
    no_answer = run(data, "noanswer", [])
    assert no_answer.status == "no_answer" and not no_answer.gaps
    for refs, state in [(None, "missing"), (["S1", 1], "malformed"), (["S1", "S2"], "invalid")]:
        invalid = run(data, "Rome", refs)
        assert invalid.status == "error" and invalid.citation_status == state
        assert not invalid.sources and not invalid.gaps and invalid.receipt is None
    raw = GenerationResult('{"answer":"Rome","citations":["S1","S9"]}', "stop", "simulation")
    prediction = parse(ITEM.sample_id, raw, data[0].request.allowed)
    assert prediction.citations is None
    assert run(data, None, None, prediction=prediction).error == "UNKNOWN_CITATION"
    wrong = replace(prediction, sample_id="other")
    assert run(data, None, None, prediction=wrong).error == "QUESTION_MISMATCH"


def test_formatting_only_answer_is_a_generation_error_not_an_evidence_gap():
    for refs in ([], ["S1"]):
        result = run(context(CITY), "\u200e\u00a0", refs)
        assert result.error == "MISSING_ANSWER" and not result.gaps and result.receipt is None


def test_identical_sentence_in_skipped_edition_cannot_replace_the_visible_source():
    first = windows("Iris", ("First edition.", CITY))[0]
    second = windows("Iris", ("New edition.", CITY))[0]
    catalog = {c.chunk_id: c for c in (first, second)}
    packed = pack(ITEM, [first, second], leaders=tuple(catalog), fits=lambda req: len(req.allowed) <= 3)
    skipped, = packed.stats["skipped"]
    assert skipped["document_id"] == second.document_id
    row = claim("Rome", "chain", "Missing author link", ("S3", "Rome"))
    valid = run((packed, catalog), "Rome", ["S3"], row, expected=f"[Iris]\n[S3] {CITY}\n")
    assert valid.sources[0].document_id == first.document_id
    packed.mapping["S3"].update(document_id=second.document_id, chunk_id=second.chunk_id)
    invalid = run((packed, catalog), "Rome", ["S3"])
    assert invalid.error == "UNMAPPED_EVIDENCE" and not invalid.sources and not invalid.gaps


def test_wrong_version_missing_sentence_and_rewritten_text_are_not_valid_sources():
    packed, catalog = context(CITY)
    cid, original = next(iter(catalog.items()))
    version = windows(original.document_title, (CITY, "A different edition."))[0]
    for wrong in (version, replace(original, document_id=version.document_id),
                  replace(original, sentence_ids=(1,)), replace(original, sentences=(OTHER,))):
        result = run((packed, {cid: wrong}), "Rome", ["S1"])
        assert result.error == "SOURCE_MISMATCH" and not result.sources
    request = replace(packed.request, context=packed.request.context.replace(CITY, OTHER))
    edited = replace(packed, request=request, stats=dict(packed.stats, context_digest=digest(request.context)))
    assert run((edited, catalog), "Paris", ["S1"]).error == "SOURCE_MISMATCH"


def test_corrupt_chunk_and_unencodable_answer_fail_locally():
    packed, catalog = context(CITY)
    cid, chunk = next(iter(catalog.items()))
    for bad in (replace(chunk, sentences=()), replace(chunk, sentence_ids=(False,)),
                replace(chunk, sentence_ids=(0, 0), sentences=(CITY, OTHER))):
        result = run((packed, {cid: bad}), "Rome", ["S1"])
        assert result.error == "UNSAFE_CHUNK" and not result.sources
    assert run((packed, catalog), "\ud800", ["S1"]).error == "BAD_RESPONSE"


@pytest.mark.parametrize("answer,row,code", [
    ("Rome and Paris", claim("Rome", "supported", "Omitted tail", ("S1", "Rome")), "CLAIM_MISMATCH"),
    ("Not Rome", claim("Rome", "supported", "Dropped negation", ("S1", "Rome")), "CLAIM_MISMATCH"),
    ("Rome", claim("Rome", "supported", "Uncited bridge", ("S2", LINK)), "INVALID_REFERENCE"),
    ("Rome", claim("Rome", "supported", "Invented", ("S1", "Paris")), "QUOTE_MISMATCH"),
    ("Rome", claim("Rome", "supported", "No source"), "MISSING_SUPPORT"),
    ("Rome", claim("Rome", "conflict", "One side", ("S1", "Rome")), "MISSING_CONFLICT_SIDES"),
])
def test_judge_fault_is_not_a_semantic_gap(answer, row, code):
    result = run(context(CITY, LINK), answer, ["S1"], row, expected=f"[Book 0]\n[S1] {CITY}\n")
    assert result.status == "error" and result.citation_status == "valid" and result.error == code
    assert not result.claims and not result.gaps and result.receipt.settled


def test_budget_and_incomplete_checks_are_technical_errors():
    large = run(context("界" * 1100), "Rome", ["S1"])
    assert large.error == "INPUT_BUDGET" and not large.receipt.settled and not large.gaps
    cut = run(context(CITY), "Rome", ["S1"], reply=envelope({}, finish="length"))
    assert cut.error == "INCOMPLETE_OUTPUT" and cut.receipt.settled and not cut.gaps
