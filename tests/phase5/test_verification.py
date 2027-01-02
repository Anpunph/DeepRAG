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


def claim(text, kind, *refs, sides=()):
    row = dict(finding=kind, refs=list(refs), sides=list(sides))
    if text is not None:
        row["claim"] = text
    return row


def run(data, answer, refs, *claims, prediction=None, expected=None, reply=None):
    packed, catalog = data
    pred = prediction or Prediction(ITEM.sample_id, "mock", answer, refs, None)
    sent = []

    def judge(request):
        assert not sent and (claims or reply is not None), "unexpected dispatch"
        sent.append(len(request.content))
        assert "authorization" not in request.headers
        body = json.loads(request.content)
        assert body["response_format"]["json_schema"]["name"] == "verification_v3"
        assert body["max_completion_tokens"] == 512
        schema = body["response_format"]["json_schema"]["schema"]["properties"]["claims"]
        assert "detail" not in schema["items"]["properties"]
        if "claim" not in schema["items"]["properties"]:
            assert schema["minItems"] == schema["maxItems"] == 1
        else:
            assert "claim" in schema["items"]["required"]
        ids = schema["items"]["properties"]["refs"]["items"]["enum"]
        assert ids == [r for r in packed.request.allowed if r in refs]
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
    row = claim(None, "supported", "S2", "S3")
    refs = ["S3", "S2", "S3"]
    result = run(data, "Rome", refs, row, expected=f"[Book 1]\n[S2] {LINK}\n[Book 2]\n[S3] {CITY}\n")
    assert result.citation_status == "valid" and result.status == "supported" and not result.gaps
    assert result.receipt.settled and result.claims[0].refs == ("S2", "S3")
    assert result.claims[0].claim == "Rome" and result.claims[0].quotes == (LINK, CITY)
    assert [s.ref for s in result.sources] == ["S2", "S3"] and refs == ["S3", "S2", "S3"]
    for source in result.sources:
        original = catalog[source.chunk_id]
        assert source.document_id == original.document_id and source.title == original.document_title
        assert source.text == original.sentences[original.sentence_ids.index(source.sent_id)]


def test_valid_citation_does_not_supply_uncited_bridge():
    data = context(LINK, CITY)
    row = claim(None, "chain", "S2")
    result = run(data, "Rome", ["S2"], row, expected=f"[Book 1]\n[S2] {CITY}\n")
    assert result.status == "chain" and result.citation_status == "valid"
    assert result.gaps[0].claim == "Rome" and result.gaps[0].quotes == (CITY,)


def test_masked_chunk_uses_original_sentence_numbers_for_joint_support():
    chunk = windows("Book", ("HIDDEN removed", LINK, CITY), hidden=frozenset({0}))[0]
    data = pack(ITEM, [chunk]), {chunk.chunk_id: chunk}
    row = claim(None, "supported", "S1", "S2")
    result = run(data, "Rome", ["S1", "S2"], row)
    assert result.status == "supported" and [s.sent_id for s in result.sources] == [1, 2]


def test_partial_answer_keeps_only_unsupported_claim_in_gaps():
    first = claim("Rome.", "supported", "S1", "S2")
    extra = claim("She was born in 1960.", "unsupported")
    result = run(context(LINK, CITY), "Rome. She was born in 1960.", ["S1", "S2"], first, extra)
    assert result.status == "partial" and len(result.claims) == 2
    assert result.gaps == (result.claims[1],) and result.gaps[0].claim == extra["claim"]


def test_unspaced_compound_answer_still_requires_full_coverage():
    data = context("The list includes Rome.")
    answer = "罗马和巴黎"
    first = claim("罗马", "supported", "S1")
    second = claim("和巴黎", "unsupported")
    result = run(data, answer, ["S1"], first, second)
    assert result.status == "partial" and result.gaps[0].claim == "和巴黎"
    for incomplete in (first, dict(first, claim="ALL")):
        assert run(data, answer, ["S1"], incomplete).error == "CLAIM_MISMATCH"


@pytest.mark.parametrize("answer", ["Rome. She was born in 1960.", "Rome and Paris"])
def test_all_cannot_turn_one_supported_fact_into_a_supported_compound_answer(answer):
    row = claim("ALL", "supported", "S1", "S2")
    result = run(context(LINK, CITY), answer, ["S1", "S2"], row)
    assert result.error == "CLAIM_MISMATCH" and result.receipt.settled
    assert result.status == "error" and not result.claims and not result.gaps


def test_name_with_conjunction_can_still_be_one_verbatim_claim():
    name = "Trinidad and Tobago"
    row = claim(name, "supported", "S1")
    result = run(context(f"The author of Glass Harbor was born in {name}."), name, ["S1"], row)
    assert result.status == "supported" and result.claims[0].claim == name


@pytest.mark.parametrize("answer", ["NYC", "ALL"])
def test_single_value_binds_original_and_rejects_expanded_claims(answer):
    data = context(f"The author of Glass Harbor was born in {answer}.")
    row = claim(None, "supported", "S1")
    result = run(data, answer, ["S1"], row)
    assert result.status == "supported" and result.claims[0].claim == answer
    expanded = dict(row, claim=f"The author was born in {answer}.")
    assert run(data, answer, ["S1"], expanded).error == "OBJECT_FIELDS"
    assert run(data, answer, ["S1"], expanded, expanded, expanded).error == "ARRAY_SHAPE"


def test_expanded_answer_is_rejected_even_when_it_contains_the_original():
    data = context(LINK, CITY)
    answer = "Rome, according to Iris Vale"
    row = claim("ALL", "supported", "S1", "S2")
    assert run(data, answer, ["S1", "S2"], row).claims[0].claim == answer
    for parts in [("The answer is ", answer, " in Italy."), ("ALL", answer)]:
        result = run(data, answer, ["S1", "S2"], *(dict(row, claim=part) for part in parts))
        assert result.error == "CLAIM_MISMATCH" and not result.claims


def test_direct_counterevidence_and_conflicting_sources_are_distinct():
    direct = "The author of Glass Harbor was born in Paris."
    row = claim(None, "contradicted", "S1")
    result = run(context(direct), "Rome", ["S1"], row)
    assert result.status == "contradicted" and result.citation_status == "valid"
    conflict = claim(None, "conflict", "S2", "S3", "S1", sides=("Rome", "Paris"))
    both = run(context(LINK, CITY, OTHER), "Rome", ["S1", "S2", "S3"], conflict)
    assert both.status == "conflict" and both.gaps[0].quotes == ("Rome", "Paris", LINK)
    swapped = dict(conflict, sides=["Paris", "Rome"])
    assert run(context(LINK, CITY, OTHER), "Rome", ["S1", "S2", "S3"], swapped).error == "QUOTE_MISMATCH"


def test_bound_answer_and_quote_preserve_corpus_marks():
    city = "New\u00a0York\u200e"
    row = claim("ALL", "supported", "S1")
    fact = f"The author of Glass Harbor was born in {city}."
    result = run(context(fact), city, ["S1"], row)
    assert result.status == "supported" and result.claims[0].quotes == (fact,)
    assert result.claims[0].claim == city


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
    row = claim(None, "chain", "S3")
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
    ("Rome and Paris", claim("Rome", "supported", "S1"), "CLAIM_MISMATCH"),
    ("Not Rome", claim("Rome", "supported", "S1"), "CLAIM_MISMATCH"),
    ("Rome\u202e", claim("ALL", "supported", "S1"), "INVALID_STRING_CLAIM_CHARACTER"),
    ("Rome", claim(None, "supported", "S2"), "INVALID_REFERENCE"),
    ("Rome", claim(None, "supported", "S1", sides=["Paris"]), "QUOTE_MISMATCH"),
    ("Rome", claim(None, "supported"), "MISSING_SUPPORT"),
    ("Rome", claim(None, "conflict", "S1", sides=["Rome"]), "MISSING_CONFLICT_SIDES"),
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
