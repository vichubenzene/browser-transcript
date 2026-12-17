"""The labelled eval set, the library it runs against, and the metrics.

Used by tests/test_eval.py and by `python -m tests.eval.run`.

A gold turn is (meeting id, speaker, timestamp). A passage "contains" a gold turn
when one of its lines is that speaker at that time in that meeting.
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path
from typing import Any

from app.analyst import (
    MIN_SIMILARITY,
    MIN_TERM_COVERAGE,
    VECTOR_WEIGHT,
    gather_evidence,
    select_hits,
    support,
    turn_lines,
)
from app.llm import ChatModel
from app.service import MeetingService, slugify

HERE = Path(__file__).parent
CASES: list[dict[str, Any]] = json.loads((HERE / "cases.json").read_text(encoding="utf-8"))["cases"]
EVAL_TRANSCRIPTS = HERE / "transcripts"
K_VALUES = (1, 3, 6)
CURRENT = {"min_similarity": MIN_SIMILARITY, "min_coverage": MIN_TERM_COVERAGE, "vector_weight": VECTOR_WEIGHT}
NEVER = 2.0
# Each mode ranks its own hits. Vector-only gates and ranks on embedding similarity alone,
# keyword-only on the share of question words, hybrid on both (the production path).
MODES = {
    "vector": ("vector_hits", {"min_coverage": NEVER, "vector_weight": 1.0}),
    "keyword": ("lexical_hits", {"min_similarity": NEVER, "vector_weight": 0.0}),
    "hybrid": ("hits", {}),
}
GRID = {
    "min_similarity": [0.20, 0.25, 0.30, 0.34, 0.38, 0.42, 0.46, 0.50],
    "min_coverage": [0.34, 0.50, 0.67, 1.00],
    "vector_weight": [0.50, 0.60, 0.75, 0.90, 1.00],
}


def build_library(data_dir: Path, llm: ChatModel | None = None) -> MeetingService:
    service = MeetingService(data_dir, llm=llm)
    service.seed_samples()
    for path in sorted(EVAL_TRANSCRIPTS.glob("*.txt")):
        meeting_id = slugify(path.stem)
        if service.get_meeting(meeting_id) is None:
            service.ingest_text(path.read_text(encoding="utf-8"), source_name=path.name, meeting_id=meeting_id)
    return service


def key(turn: dict[str, Any]) -> tuple[str, str, str]:
    return (turn["meeting_id"], turn["speaker"], turn["timestamp"])


def gold(case: dict[str, Any]) -> set[tuple[str, str, str]]:
    return {key(turn) for turn in case.get("gold", [])}


def acceptable(case: dict[str, Any]) -> set[tuple[str, str, str]]:
    return gold(case) | {key(turn) for turn in case.get("also", [])}


def passage_turns(hit: dict[str, Any]) -> set[tuple[str, str, str]]:
    return {(hit.get("meeting_id", ""), line["speaker"], line["timestamp"]) for line in turn_lines(hit.get("document", ""))}


def recall(case: dict[str, Any], found: set[tuple[str, str, str]]) -> float:
    wanted = gold(case)
    if case.get("match") == "any":
        return 1.0 if wanted & found else 0.0
    return len(wanted & found) / len(wanted)


def retrieve_all(service: MeetingService, cases: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {case["id"]: service.retrieve(case["question"], case["meeting_id"]) for case in cases}


def ranked(found: dict[str, Any], mode: str, params: dict[str, float]) -> list[dict[str, Any]]:
    field, overrides = MODES[mode]
    return select_hits(found[field], found["terms"], 6, people=found["people"], **{**params, **overrides})


def evidence(found: dict[str, Any], mode: str, params: dict[str, float]) -> list[dict[str, Any]]:
    return gather_evidence(found["intent"], found["terms"], found["decisions"], found["actions"], ranked(found, mode, params))


def mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def abstention(cases: list[dict[str, Any]], abstained: dict[str, bool]) -> dict[str, float | None]:
    """Positive class is 'should abstain'."""
    tp = sum(1 for c in cases if not c["answerable"] and abstained[c["id"]])
    fp = sum(1 for c in cases if c["answerable"] and abstained[c["id"]])
    fn = sum(1 for c in cases if not c["answerable"] and not abstained[c["id"]])
    return {
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
    }


def retrieval_scores(
    cases: list[dict[str, Any]], retrieved: dict[str, dict[str, Any]], mode: str, params: dict[str, float]
) -> dict[str, Any]:
    answerable = [case for case in cases if case["answerable"]]
    at_k: dict[int, list[float]] = {k: [] for k in K_VALUES}
    reciprocal: list[float] = []
    in_evidence: list[float] = []
    blocked: dict[str, bool] = {}
    for case in cases:
        found = retrieved[case["id"]]
        lines = evidence(found, mode, params)
        blocked[case["id"]] = not lines
        if not case["answerable"]:
            continue
        passages = ranked(found, mode, params)
        for k in K_VALUES:
            seen: set[tuple[str, str, str]] = set()
            for hit in passages[:k]:
                seen |= passage_turns(hit)
            at_k[k].append(recall(case, seen))
        rank = next((i for i, hit in enumerate(passages, 1) if passage_turns(hit) & gold(case)), None)
        reciprocal.append(1 / rank if rank else 0.0)
        in_evidence.append(recall(case, {key(point) for point in lines}))
    gate = abstention(cases, blocked)
    return {
        "cases": len(answerable),
        **{f"recall@{k}": mean(at_k[k]) for k in K_VALUES},
        "mrr": mean(reciprocal),
        "evidence_recall": mean(in_evidence),
        "gate_abstain_precision": gate["precision"],
        "gate_abstain_recall": gate["recall"],
    }


def sweep_objective(scores: dict[str, Any]) -> float:
    """Equal weight on getting gold lines to the model, ranking them first, and stopping unanswerable questions early."""
    return ((scores["evidence_recall"] or 0) + (scores["mrr"] or 0) + (scores["gate_abstain_recall"] or 0)) / 3


def sweep(cases: list[dict[str, Any]], retrieved: dict[str, dict[str, Any]]) -> list[tuple[float, dict[str, float], dict]]:
    results = []
    for values in itertools.product(*GRID.values()):
        params = dict(zip(GRID, values))
        scores = retrieval_scores(cases, retrieved, "hybrid", params)
        results.append((sweep_objective(scores), params, scores))
    # Best first; ties go to the configuration closest to the one in production.
    results.sort(key=lambda item: (-round(item[0], 6), sum(abs(item[1][name] - CURRENT[name]) for name in CURRENT)))
    return results


def claim_support(claim: dict[str, Any], people: set[str]) -> float:
    """Share of a claim's content words (names left out) that appear in the line it cites."""
    return support(claim["text"], claim["line"], people)


def score_answer(case: dict[str, Any], result: dict[str, Any], people: set[str]) -> dict[str, Any]:
    cited = [key(point) for point in result["points"]]
    abstained = not result["grounded"]
    answer = result["answer"].lower()
    row: dict[str, Any] = {
        "id": case["id"],
        "abstained": abstained,
        "cited": ["|".join(item) for item in cited],
        "raw_claims": result.get("raw_claims", 0),
        "rejected": result.get("rejected", []),
        "moved": result.get("moved", []),
        "support": [round(claim_support(claim, people), 2) for claim in result.get("claims", [])],
    }
    if not case["answerable"]:
        row["correct"] = abstained
        return row
    has = all(any(phrase in answer for phrase in group) for group in case.get("answer_has", []))
    clean = not any(phrase in answer for phrase in case.get("answer_not", []))
    row["correct"] = (not abstained) and bool(gold(case) & set(cited)) and has and clean
    row["cited_ok"] = sum(1 for item in cited if item in acceptable(case))
    row["cited_total"] = len(cited)
    row["citation_recall"] = recall(case, set(cited)) if not abstained else 0.0
    return row


def answer_scores(cases: list[dict[str, Any]], rows: dict[str, dict[str, Any]]) -> dict[str, Any]:
    answerable = [rows[c["id"]] for c in cases if c["answerable"]]
    grounded = [row for row in answerable if not row["abstained"]]
    cited_total = sum(row["cited_total"] for row in grounded)
    support = [value for row in rows.values() if row["id"] in {c["id"] for c in cases} for value in row["support"]]
    raw = sum(rows[c["id"]]["raw_claims"] for c in cases)
    rejected = sum(len(rows[c["id"]]["rejected"]) for c in cases)
    moved = sum(len(rows[c["id"]]["moved"]) for c in cases)
    gate = abstention(cases, {c["id"]: rows[c["id"]]["abstained"] for c in cases})
    return {
        "cases": len(cases),
        "answer_correct": mean([1.0 if rows[c["id"]]["correct"] else 0.0 for c in cases]),
        "answerable_correct": mean([1.0 if row["correct"] else 0.0 for row in answerable]),
        "citation_precision": sum(row["cited_ok"] for row in grounded) / cited_total if cited_total else None,
        "citation_recall": mean([row["citation_recall"] for row in answerable]),
        "claims_half_supported": mean([1.0 if value >= 0.5 else 0.0 for value in support]),
        "raw_claims_rejected": rejected / raw if raw else None,
        "raw_claims_moved": moved / raw if raw else None,
        "abstain_precision": gate["precision"],
        "abstain_recall": gate["recall"],
    }
