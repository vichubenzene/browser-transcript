---
name: meeting-implementation
description: Implement or fix browser-transcript features involving FastAPI, React, meeting storage, speech, Docker or CI. Use when code changes are requested.
---

# Implement a meeting assistant change

1. Read the relevant README section, inspect the working diff and locate the nearest test. Preserve unrelated local edits.
2. Trace the affected behaviour from the React client through the FastAPI handler to the service, store or model boundary. Check the current configuration before relying on defaults.
3. For a bug, reproduce the failure with a minimal synthetic meeting. Add a regression test when existing coverage misses it. Make the smallest change that fixes the behaviour.
4. Reuse existing interfaces, configuration and dependencies. Explain any new dependency in terms of the specific problem it solves.

## Protect the meeting data

- In ingestion and deletion changes, check the transcript file, catalogue and Chroma entries together. Test duplicate titles, interrupted writes and retries. Deleting one meeting must preserve other meetings with the same title.
- Apply the selected meeting scope to both keyword and vector retrieval. Test two meetings with identical timestamps and different decisions.
- Use synthetic fixtures. Keep private transcripts, recordings, credentials, model downloads, local indexes and assignment documents out of commits and diagnostic logs.

## Check runtime behaviour

- For slow transcription or indexing, test a concurrent health request. Check capacity limits and release of resources on exceptions, cancellation and WebSocket disconnects.
- For speech changes, exercise the affected mode. Check browser dictation, Zipformer partial results or Faster-Whisper output after Stop as appropriate. A frontend build alone cannot verify microphone behaviour.
- For UI changes, check failed requests, visible errors, loading state and repeat submissions. Preserve existing API response shapes unless the task requires a coordinated change.

## Run checks that match the change


Run from the repository root unless specified. Inspect the current workflow and package scripts if a command has changed.

| Change | Check |
| --- | --- |
| Backend or API | `python -m pytest -m "not ollama"` |
| Retrieval or chunking | `python -m tests.eval.run` |
| Generation or claim validation | `python -m pytest` and `python -m tests.eval.run --live` with the configured Ollama model available |
| React or TypeScript | Run `npm run build` in `frontend/` and the type check defined in CI |
| Docker or startup | Run `scripts/smoke.sh` in an isolated test environment after checking its volume and cleanup behaviour |
| Documentation | Verify paths, commands, model names and workflow triggers against the checkout |

Use scripted model responses for deterministic validation tests. Measure answer quality with live evaluation. Report skipped jobs separately from passes. A small-model container smoke test verifies integration only.

## Finish

Review the final diff. Summarize what changed, the exact checks run, results and any unverified behaviour. Update documentation when setup, defaults or user-visible behaviour changes. Attribute AI assistance accurately and avoid inventing manual checks, personal decisions or performance figures.
