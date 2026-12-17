"""Labelled questions over the sample transcripts.

Retrieval cases check that every gold line reaches the model's prompt, which is
what the search cut-offs in app/analyst.py decide. Off-topic cases must abstain
before the model is called. The `ollama` variants check the real model cites a gold
line, writes no timestamp it did not cite, and declines questions that slip past retrieval.
"""

import json
import re
from pathlib import Path

import pytest

from app.analyst import ABSTAIN
from app.service import MeetingService

CASES = json.loads((Path(__file__).parent / "eval" / "cases.json").read_text(encoding="utf-8"))
ANSWERABLE = CASES["answerable"]
OFF_TOPIC = CASES["off_topic"]
MODEL_DECLINES = CASES["model_declines"]
_PROMPT_TS = re.compile(r"^\[\d+\] .*?\((\d{2}:\d{2}:\d{2})\)", re.MULTILINE)
_ANSWER_TS = re.compile(r"\b\d{2}:\d{2}:\d{2}\b")


@pytest.fixture(scope="module")
def library(tmp_path_factory, scripted):
    model = scripted(cite=[":"])
    service = MeetingService(tmp_path_factory.mktemp("eval"), llm=model)
    service.seed_samples()
    return service, model


def _ids(case):
    return case["question"]


@pytest.mark.parametrize("case", ANSWERABLE, ids=_ids)
def test_gold_lines_reach_the_model(library, case):
    service, model = library
    model.prompts.clear()
    result = service.ask(case["question"], case["meeting_id"])
    assert model.prompts, "abstained before calling the model"
    seen = set(_PROMPT_TS.findall(model.prompts[0]))
    missing = [line for line in case["lines"] if line not in seen]
    assert not missing, f"gold lines not retrieved: {missing}"
    assert result["grounded"] is True


@pytest.mark.parametrize("question", OFF_TOPIC)
def test_off_topic_abstains_without_the_model(library, question):
    service, model = library
    model.prompts.clear()
    result = service.ask(question, None)
    assert result["answer"] == ABSTAIN
    assert model.prompts == []


@pytest.fixture(scope="module")
def live_library(tmp_path_factory, ollama):
    service = MeetingService(tmp_path_factory.mktemp("eval-live"), llm=ollama)
    service.seed_samples()
    return service


@pytest.mark.ollama
@pytest.mark.parametrize("case", ANSWERABLE, ids=_ids)
def test_model_cites_a_gold_line(live_library, case):
    result = live_library.ask(case["question"], case["meeting_id"])
    assert result["grounded"] is True
    cited = {point["timestamp"] for point in result["points"]}
    assert cited & set(case["lines"]), f"cited {sorted(cited)}, expected one of {case['lines']}"
    written = set(_ANSWER_TS.findall(result["answer"]))
    assert written <= cited, f"answer mentions uncited times {sorted(written - cited)}"


@pytest.mark.ollama
@pytest.mark.parametrize("question", MODEL_DECLINES)
def test_model_declines_what_retrieval_lets_through(live_library, question):
    assert live_library.ask(question, None)["grounded"] is False
