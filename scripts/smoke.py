"""Checks a running container over HTTP. Standard library only, so it runs on a bare CI host.

    python3 scripts/smoke.py first       # fresh stack: ready, UI, ingest, ask
    python3 scripts/smoke.py restarted   # after the app container is recreated: data is still there
"""

from __future__ import annotations

import json
import os
import sys
import time
import urllib.error
import urllib.request

BASE = os.environ.get("SMOKE_URL", "http://127.0.0.1:8000").rstrip("/")
WAIT = float(os.environ.get("SMOKE_WAIT_SECONDS", "600"))
TITLE = "Smoke test storage check"
TRANSCRIPT = (
    "# Title: Smoke test storage check\n"
    "[00:00:05] Priya: We decided to keep the smoke test database on Postgres.\n"
    "[00:00:20] Luis: I'll write the smoke test runbook by Friday.\n"
)
QUESTION = "What did we decide about the smoke test database?"


def call(method: str, path: str, body: dict | None = None, timeout: float = 300) -> tuple[int, dict | str]:
    data = json.dumps(body).encode() if body is not None else None
    request = urllib.request.Request(BASE + path, data=data, method=method, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw, status = response.read().decode(), response.status
    except urllib.error.HTTPError as exc:
        raw, status = exc.read().decode(), exc.code
    try:
        return status, json.loads(raw)
    except json.JSONDecodeError:
        return status, raw


def check(condition: bool, message: str) -> None:
    print(("PASS " if condition else "FAIL ") + message, flush=True)
    if not condition:
        sys.exit(1)


def wait_until_ready() -> dict:
    deadline = time.monotonic() + WAIT
    last: object = None
    while time.monotonic() < deadline:
        try:
            status, body = call("GET", "/api/ready", timeout=10)
            if status == 200:
                return body  # type: ignore[return-value]
            last = body
        except (urllib.error.URLError, ConnectionError, TimeoutError) as exc:
            last = exc
        time.sleep(3)
    check(False, f"ready within {WAIT:.0f}s (last: {last})")
    return {}


def ask(meeting_id: str) -> dict:
    status, body = call("POST", "/api/ask", {"question": QUESTION, "meeting_id": meeting_id})
    check(status == 200, f"POST /api/ask answered by the model (status {status}: {str(body)[:200]})")
    assert isinstance(body, dict)
    print(f"     answer: {body['answer']}")
    if body["grounded"]:
        check(all(p["meeting_id"] == meeting_id for p in body["points"]), "every cited line is from the smoke meeting")
    return body


def first() -> None:
    ready = wait_until_ready()
    check(ready["llm"]["reachable"] and ready["llm"]["model_ready"], f"Ollama reachable with {ready['llm']['model']}")
    check(ready["storage"]["writable"], "data volume writable")
    status, health = call("GET", "/api/health")
    check(status == 200 and health["meetings"] >= 2, "health ok and sample meetings seeded")
    status, page = call("GET", "/")
    check(status == 200 and 'id="root"' in str(page), "React build served at /")
    status, created = call("POST", "/api/meetings", {"title": TITLE, "text": TRANSCRIPT})
    check(status == 200, f"transcript indexed ({status})")
    assert isinstance(created, dict)
    print(f"     meeting id: {created['id']}")
    ask(created["id"])


def restarted() -> None:
    wait_until_ready()
    status, listed = call("GET", "/api/meetings")
    assert isinstance(listed, dict)
    smoke = [m for m in listed["meetings"] if m["title"] == TITLE]
    check(status == 200 and len(smoke) == 1, "meeting from before the restart is still listed, once")
    status, detail = call("GET", f"/api/meetings/{smoke[0]['id']}")
    check(status == 200 and "Postgres" in str(detail), "transcript text survived the restart")
    body = ask(smoke[0]["id"])
    check(body["grounded"] or body["points"] == [], "answer after restart is grounded or a clean abstention")


if __name__ == "__main__":
    phases = {"first": first, "restarted": restarted}
    if len(sys.argv) != 2 or sys.argv[1] not in phases:
        sys.exit(f"usage: {sys.argv[0]} {'|'.join(phases)}")
    phases[sys.argv[1]]()
