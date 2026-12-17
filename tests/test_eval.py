"""Labelled questions over the two sample meetings and two eval-only meetings (tests/eval/transcripts).

Gold evidence is a speaker turn (meeting id, speaker, timestamp). The 20 original cases ('v1-')
keep their strict checks. The rest are measured by `python -m tests.eval.run`; here they only
guard that hybrid retrieval keeps beating vector-only and keyword-only. The `ollama` variants
ask the real model.
"""

import re

import pytest

from app.analyst import ABSTAIN
from app.config import SAMPLES_DIR
from app.parser import parse_transcript
from app.service import slugify
from tests.eval.harness import CASES, CURRENT, EVAL_TRANSCRIPTS, build_library, gold, retrieval_scores, retrieve_all

V1_ANSWERABLE = [case for case in CASES if case["id"].startswith("v1-") and case["answerable"]]
V1_OFF_TOPIC = [case for case in CASES if case["id"].startswith("v1-") and case["type"] == "off_topic"]
V1_DECLINES = [case for case in CASES if case["id"].startswith("v1-") and case["type"] == "near_miss"]
_ANSWER_TS = re.compile(r"\b\d{2}:\d{2}:\d{2}\b")


def _ids(case):
    return case["id"]


def test_every_gold_turn_is_a_real_speaker_turn():
    turns = set()
    for path in [*SAMPLES_DIR.glob("*.txt"), *EVAL_TRANSCRIPTS.glob("*.txt")]:
        for turn in parse_transcript(path.read_text(encoding="utf-8")).turns:
            turns.add((slugify(path.stem), turn.speaker, turn.timestamp))
    for case in CASES:
        listed = case.get("gold", []) + case.get("also", [])
        assert bool(listed) == case["answerable"], case["id"]
        for turn in listed:
            assert (turn["meeting_id"], turn["speaker"], turn["timestamp"]) in turns, (case["id"], turn)


def test_cases_are_split_and_cover_each_kind():
    assert len({case["id"] for case in CASES}) == len(CASES)
    assert len([case for case in CASES if case["id"].startswith("v1-")]) == 20
    heldout = {case["type"] for case in CASES if case["split"] == "heldout"}
    assert heldout >= {"paraphrase", "wrong_speaker", "ambiguous", "cross_meeting", "injection",
                       "wrong_scope", "near_miss", "off_topic"}
    assert {case["split"] for case in CASES} == {"tune", "heldout"}


@pytest.fixture(scope="module")
def library(tmp_path_factory, scripted):
    model = scripted(cite=[":"])
    service = build_library(tmp_path_factory.mktemp("eval"), llm=model)
    return service, model


@pytest.mark.parametrize("case", V1_ANSWERABLE, ids=_ids)
def test_gold_turns_reach_the_model(library, case):
    service, model = library
    model.prompts.clear()
    result = service.ask(case["question"], case["meeting_id"])
    assert model.prompts, "abstained before calling the model"
    titles = {meeting["id"]: meeting["title"] for meeting in service.list_meetings()}
    missing = [turn for turn in gold(case) if f"{titles[turn[0]]} | {turn[1]} ({turn[2]})" not in model.prompts[0]]
    assert not missing, f"gold turns not retrieved: {missing}"
    assert result["grounded"] is True


@pytest.mark.parametrize("case", V1_OFF_TOPIC, ids=_ids)
def test_off_topic_abstains_without_the_model(library, case):
    service, model = library
    model.prompts.clear()
    result = service.ask(case["question"], None)
    assert result["answer"] == ABSTAIN
    assert model.prompts == []


@pytest.mark.parametrize("split", ["tune", "heldout"])
def test_hybrid_retrieval_beats_each_single_mode(library, split):
    service, _ = library
    cases = [case for case in CASES if case["split"] == split]
    retrieved = retrieve_all(service, cases)
    scores = {mode: retrieval_scores(cases, retrieved, mode, CURRENT) for mode in ("vector", "keyword", "hybrid")}
    for metric in ("recall@3", "mrr", "evidence_recall"):
        assert scores["hybrid"][metric] >= scores["vector"][metric], metric
        assert scores["hybrid"][metric] >= scores["keyword"][metric], metric


@pytest.fixture(scope="module")
def live_library(tmp_path_factory, ollama):
    return build_library(tmp_path_factory.mktemp("eval-live"), llm=ollama)


@pytest.mark.ollama
@pytest.mark.parametrize("case", V1_ANSWERABLE, ids=_ids)
def test_model_cites_a_gold_turn(live_library, case):
    result = live_library.ask(case["question"], case["meeting_id"])
    assert result["grounded"] is True
    cited = {(point["meeting_id"], point["speaker"], point["timestamp"]) for point in result["points"]}
    assert cited & gold(case), f"cited {sorted(cited)}, expected one of {sorted(gold(case))}"
    written = set(_ANSWER_TS.findall(result["answer"]))
    assert written <= {point["timestamp"] for point in result["points"]}, "answer mentions an uncited time"


@pytest.mark.ollama
@pytest.mark.parametrize("case", V1_DECLINES, ids=_ids)
def test_model_declines_what_retrieval_lets_through(live_library, case):
    assert live_library.ask(case["question"], None)["grounded"] is False
