---
name: meeting-code-review
description: Review a browser-transcript diff, pull request or commit for regressions, missing coverage and data integrity. Use for review requests before merging or submitting changes.
---

# Review a browser-transcript change

## Establish scope

Identify the requested base and head or inspect the current staged and unstaged changes. Include relevant new files. Read the changed functions, their callers and their tests. Preserve the working tree during a review.

## Follow the affected paths

Choose checks relevant to the diff.

- **Storage.** Trace duplicate titles, concurrent ingestion, deletion and indexing failures across the catalogue, files and Chroma. Look for stale vectors or lost meetings.
- **API and speech.** Check whether blocking operations hold the event loop, whether capacity is released on failure and whether a disconnected client leaves a stream running.
- **Frontend.** Compare TypeScript types with actual response bodies. Trace unsuccessful uploads, network errors and repeated submissions through the loading and error states.
- **Answers.** Verify meeting isolation, source line identity, speaker versus task owner and citations after truncation. Use the meeting-rag-eval skill for measured comparisons.
- **Deployment.** Compare Docker paths, readiness checks, model names and persistent volumes with the workflow and README. Check for accidentally tracked recordings, secrets or private documents.

## Report findings

Lead with reproducible defects, ordered by impact. Include file and line, trigger, expected and observed behaviour, and the smallest test that would expose each defect. Label unconfirmed risks clearly. Report commands actually run, skipped checks and the commit reviewed. If no defects are found, state what remains untested. Avoid unrelated style requests.
