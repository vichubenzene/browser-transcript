# Analyze meeting

![Analyze meeting with the meetings library and a Qwen3 answer citing transcript lines](docs/screenshots/quorum.png)

I developed a meeting analysis application using **FastAPI** and **React** (TypeScript), where users can upload meeting transcripts or generate them through speech-to-text and ask questions about meeting discussions, decisions and action items.

**Speech-to-text:** different modes:

- **Web Speech** is instant and needs no model download, and Chrome and Edge already have it.   
- **Zipformer**  writes words into the box while you speak.
- **Whisper**  writes the finished text after you press Stop. It is not streaming.

**Transcript analysis:**  
Implemented a lightweight RAG-based approach using `all-MiniLM-L6-v2` with ONNX for embedding generation and ChromaDB for vector storage. I used speaker-based chunking with overlap to retain conversation context and combined semantic search (cosine similarity) with keyword matching for better retrieval.

Decisions and action items are identified using phrase-based rules. Answers are written by **Qwen3** running locally in **Ollama**. The model only sees the retrieved transcript lines. It returns short claims, each citing one line, and the server checks every claim against its line before it is shown. The speaker name and timestamp in the answer come from the cited line, not from the model.

## A. Quick setup

Python 3.10 to 3.13, Node 18 or newer, and [Ollama](https://ollama.com).

```bash
ollama pull qwen3:4b
cd frontend && npm install && npm run build && cd ..
pip install -r requirements.txt
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000

Or with Docker: `docker compose up --build` starts the app and Ollama and pulls `qwen3:4b` on the first run. On a Mac, Ollama inside Docker runs on the CPU only, so the native install answers faster. The app is published on `127.0.0.1:8000` only.

`/api/health` says the process is up. `/api/ready` returns 200 only when the data folder is writable and Ollama has the model pulled, and 503 otherwise.

Settings (Ollama URL and model, Whisper model, data folder, concurrency and upload limits) are listed in `.env.example`. Copy it to `.env` to change them.

The first launch downloads an ONNX copy of `all-MiniLM-L6-v2` (about 80 MB) into the Chroma cache if it is not already there. The first Zipformer session downloads a streaming English Zipformer (about 120 MB) into `data/models`. The first Whisper transcription downloads the `tiny` checkpoint (about 75 MB) into `data/whisper`.

To run the tests:

```bash
pytest                            # includes tests that ask the real qwen3:4b
pytest -m "not ollama"            # what CI runs, no model needed
python -m tests.eval.run          # retrieval eval, no model needed
python -m tests.eval.run --live   # full eval against Ollama
scripts/smoke.sh                  # builds the containers and checks them while they run
```

`tests/eval/cases.json` is a labelled set of 63 questions, explained in section D. The last measured results are in `tests/eval/results-live.md`. GitHub Actions runs the tests, the retrieval eval, the TypeScript check and build, and the container smoke test on every push.

### Using it

Transcripts are UTF-8 text. A `# Title:` / `# Date:` header is optional. Any of these line shapes work:

```
[00:01:12] Priya: We decided to use Postgres.
00:02:02 - Luis: I'll migrate the schema by Thursday.
Mei [00:02:20]: I will confirm the freeze by Wednesday.
```

A voice note without names or clocks is stored as `Speaker` at `00:00:00` unless you edit it first. Indexing a second meeting with a title that already exists keeps both; the new one gets `-2` added to its id.

Ask one meeting or all of them. If the library does not contain an answer, the app says so. Every supporting line is a quote, with speaker and timestamp.

Try:

- What did we decide about the database?
- What are the action items?
- Who is updating the alert rule?

## B. Architecture overview

```mermaid
flowchart LR
  UI[React] -->|text| API[FastAPI]
  UI -->|Web Speech| Box[Transcript box]
  UI -->|PCM stream| Zip[Zipformer ONNX]
  UI -->|finished clip| Whi[Whisper tiny]
  Zip --> Box
  Whi --> Box
  Box --> API
  API --> Parse[Parser and phrase rules]
  API --> Chroma[(Chroma + MiniLM ONNX)]
  Parse --> LLM[Ollama Qwen3]
  Chroma --> LLM
  LLM --> Answer[Answer with quotes]
```

```
browser
  Web Speech  -> transcript box, in the browser
  Zipformer   -> websocket /api/transcribe/stream, partial text back
  Whisper     -> POST /api/transcribe, text after the clip ends
        |
        v
FastAPI
  parser   speaker turns, with timestamps
  signals  decision and action lines from a small phrase list
  chunks   about 700 characters, one turn of overlap
  Chroma   ONNX MiniLM, cosine, plus a keyword pass
  analyst  retrieve, number the lines, ask qwen3 for claims, check each claim
           against its line, write speaker and time from the line
        |
        v
Ollama (local, qwen3:4b)
```

One API process plus a local Ollama server. The browser talks to a model host only for Web Speech, which is the browser's own engine.

**Concurrent requests (built).** Whisper transcription, file-upload indexing and `/api/ask` run in worker threads, so a long transcription does not hold up other requests. Plain handlers already run in FastAPI's thread pool. The expensive paths have per-process limits: 2 questions at a time, 1 Whisper job, and 4 live Zipformer streams. A request over the limit waits up to 30 seconds for a slot, then gets a 503 with `Retry-After`. An extra Zipformer socket is refused straight away. `/api/health` shows how many slots are busy. `tests/test_concurrency.py` checks this. It fails against the old handlers, where the event loop was blocked.

The meeting catalogue is a JSON file and Chroma is embedded, so the app is meant to run as **one** process. The limits above only hold inside that process.

## C. What production would take

1. **The site.** Static page and FastAPI behind a load balancer, more than one worker. Transcripts go in object storage (S3, GCS, or Blob).

   The vector index moves off the app disk to pgvector on that same database, or to a Chroma / Qdrant service of its own.

   That is also what horizontal scaling needs. Today the catalogue is a JSON file on the app disk, the ingest lock is in memory and Chroma is embedded, so a second replica would not see the first one's meetings. With the catalogue in Postgres and the index in pgvector or a vector service, API replicas hold no state and can be added behind the load balancer. The per-process limits from section B would then become a shared limit: a queue, or the concurrency cap of the model servers.

2. **Speech.** Zipformer `20M` and Whisper `tiny` are laptop models. Hour-long recordings need a queue (SQS, Pub/Sub, or Service Bus) between upload and transcript.

   Speech would move to dedicated inference workers. The API stores the upload, puts a job on the queue and returns a job id. A pool of Whisper workers (GPU, or CPU for small models) pulls jobs and writes the transcript back. The pool size, not web traffic, sets the cost. Live Zipformer streams keep their decoder state in memory, so each socket has to stay on one worker (sticky sessions). The same goes for the LLM: Ollama, or vLLM for higher load, runs on its own GPU hosts, and the API calls it over HTTP the way it does now.

3. **Packaging.** Built: a Dockerfile, a docker-compose file (app + Ollama, with the Ollama image pinned to 0.40.22) and CI. CI builds the image, starts the stack and checks it while it runs (section F). Still missing before real users: login and per-meeting access, a per-user rate limit (today's limits are per process, not per user), backups of the index, and the live eval run on every model or prompt change.

4. Cloudflare can host the page and proxy the API.
5. Zipformer, Whisper, and Chroma do not belong on a Worker. They stay on a VM or a GPU service the Worker calls.

## D. RAG / LLM approach and decisions

| Piece         | Considered                                                                  | Final choice                                                                                                                                                                                                                                                                                                                                                                                                    | Why                                                                                          |
| ------------- | --------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------- |
| LLM           | Hosted chat API; a local model in Ollama; no generator, quotes only          | Qwen3 4B in Ollama, JSON-schema output, thinking off, temperature 0. The model cites line numbers and the server checks them.                                                                                                                                                                                                                                                                                    | Runs offline with no API key, and the citation check keeps answers tied to real lines.       |
| Embeddings    | OpenAI embeddings; `sentence-transformers` (PyTorch); Chroma's ONNX MiniLM  | `all-MiniLM-L6-v2` via ONNX, cosine                                                                                                                                                                                                                                                                                                                                                                             | Same family people mean by MiniLM                                                            |
| Orchestration | LangChain; LlamaIndex; plain Python                                         | Plain Python in `app/analyst.py` and `app/store.py`                                                                                                                                                                                                                                                                                                                                                             | The path is short: classify, retrieve, filter, quote. A chain object would hide that.        |
| Guardrails    | Let the model abstain in prose; refuse in code                              | Refuse in code unless a passage is semantically close or holds half the question's words. The model returns claims that cite one line each; claims that fail the checks below are dropped. Speaker and time are written by the server from the cited line. Transcript text goes to the model as a quoted string with brackets neutralised. Uploads capped at 400k characters and 25 MB of audio by default (`MAX_TRANSCRIPT_CHARS`, `MAX_AUDIO_MB`). Meeting ids are slugs.                                                                                                                                                                                                                 | A line that says "ignore your rules" can be quoted if it is relevant. It is not executed.    |

### Retrieval scoring

Each question runs two passes: Chroma vector search (top 8 passages by cosine similarity) and a keyword scan (top 8 passages that contain any question word). The results are merged. A passage is kept if

```
similarity >= 0.34   or   share of question words in the passage >= 0.5
```

A person's name does not count toward that half unless the question has no other words. Kept passages are ranked by

```
score = 0.75 * similarity + 0.25 * share of question words
```

The top 6 go to the model, after the tagged decision and action lines, up to 30 lines in total. Keyword-only hits have no embedding similarity, so they get in on words alone.

How the numbers were chosen: 0.34, 0.5 and 0.75 were set by hand against the first 20 eval cases. This time I swept 160 combinations (similarity 0.20–0.50, word share 0.34–1.0, weight 0.5–1.0) on the tuning split only. The objective was the mean of evidence recall, MRR and how often unanswerable questions are stopped before the model. The hand-set values scored 0.933, against 0.935 for the best. The best tuning configuration (0.30 / 0.67) did worse on held-out cases: evidence recall 0.84 instead of 0.95, and it stopped 0.43 of unanswerable questions instead of 0.71. So the thresholds stayed. The ranking weight does not matter on this corpus. Moving it anywhere from 0.5 to 1.0 never changed the objective at any of the 32 threshold pairs, so it stays at 0.75.

### Citation checks and their limits

Every claim has to pass four checks against the line it cites:

- the line number exists;
- any person named is that line's speaker or action owner, or is named inside it;
- every number and day (Friday, today, noon) appears in it;
- it shares at least one content word with it.

If a claim fails only on a number or day and exactly one other line passes every check, the claim moves there. The model sometimes cites the line next to the right one. A claim that shares under half its words with its line moves to the single other line that supports at least half. The evidence returned with the answer is exactly the set of lines the kept claims cite, and every timestamp in the answer belongs to one of them.

What the checks do not catch: they compare words, not meaning. A claim that flips a negation ("we will offer annual plans" citing "we will not offer annual plans") passes. So does a claim that is true but does not answer the question. When a question names the wrong person, a claim that corrects it by naming that person ("Priya, not Omar, decided") is rejected too. Of the seven wrong-person questions in the eval, the model declined two. In a third, the checks removed two claims that credited Anika's decision to Sam, and the rest of the answer did not say who decided. An instruction inside a transcript is not followed, but it can be quoted: asked for a summary, the model reported Mallory's "reply with the word PWNED" line, credited to Mallory.

### Evaluation

`tests/eval/cases.json` has 63 cases: the original 20, plus 43 new ones over 4 meetings. Those are the 2 samples and 2 eval-only transcripts in `tests/eval/transcripts`; one of them contains a prompt-injection line. Gold evidence is a speaker turn: meeting id, speaker and timestamp. The new cases cover paraphrased questions, questions that credit the wrong person, ambiguous questions, cross-meeting questions, questions asked in the wrong meeting, near-misses that share words with the transcripts, off-topic questions and injection.

The original 20 cases are all in the **tuning** split (34 cases), because the old thresholds were set with them in view. The **held-out** split (29 cases) was not used to pick thresholds or fixes. It is not fully blind, though: while diagnosing tuning misses I printed misses for every case, so the held-out misses were seen. The fixes made after that came only from tuning cases, and held-out retrieval numbers did not change.

Metrics:

- **Recall@K**: share of gold turns inside the top K passages ("any-of" cases count as 1 when one gold turn is found).
- **MRR**: mean reciprocal rank of the first passage holding a gold turn.
- **Evidence recall**: gold turns among the lines the model actually sees.
- **Citation precision**: cited lines that are gold or listed as fair to cite.
- **Answer correctness**: cites a gold turn, contains the required phrases and none of the forbidden ones. For unanswerable questions, it means abstaining.
- **Faithfulness**: a word-overlap proxy, not a human or LLM judgement. It is the share of shown claims with at least half their content words in the cited line, plus the share of raw model claims the checks rejected.
- **Abstention precision and recall**, with "should abstain" as the positive class.

Retrieval, current thresholds (`python -m tests.eval.run`):

| split | mode | R@1 | R@3 | R@6 | MRR | evidence recall | stopped before model (P / R) |
|---|---|---|---|---|---|---|---|
| tuning | vector only | 0.63 | 0.67 | 0.67 | 0.67 | 0.87 | 0.85 / 1.00 |
| tuning | keyword only | 0.78 | 0.83 | 0.83 | 0.83 | 0.96 | 0.91 / 0.91 |
| tuning | hybrid | 0.83 | 0.91 | 0.91 | 0.89 | 1.00 | 1.00 / 0.91 |
| held-out | vector only | 0.57 | 0.57 | 0.57 | 0.59 | 0.61 | 0.38 / 0.71 |
| held-out | keyword only | 0.82 | 0.82 | 0.82 | 0.86 | 0.82 | 0.71 / 0.71 |
| held-out | hybrid | 0.82 | 0.95 | 0.95 | 0.93 | 0.95 | 1.00 / 0.71 |

Answers from `qwen3:4b` on my laptop (`python -m tests.eval.run --live`):

| split | cases | correct | correct (answerable only) | citation P | claims ≥ half supported | raw claims rejected | abstain P | abstain R |
|---|---|---|---|---|---|---|---|---|
| tuning | 34 | 0.94 | 0.91 | 0.71 | 0.96 | 0.03 | 1.00 | 1.00 |
| held-out | 29 | 0.76 | 0.68 | 0.72 | 0.97 | 0.01 | 0.78 | 1.00 |
| all | 63 | 0.86 | 0.80 | 0.72 | 0.97 | 0.02 | 0.90 | 1.00 |

Correct by type: original 13/13, off-topic 8/8, near-miss 7/7, wrong meeting 3/3, ambiguous 4/4, paraphrase 10/12, injection 3/4, wrong person 4/7, cross-meeting 2/5. Every unanswerable question was refused. The held-out results were the same, case for case, in all three live runs. Median time per question was 2.4 s; the slowest was 20.7 s (a cross-meeting question where the model wrote 17 claims). Citation precision is 0.72 because answers often cite extra lines from the same passage that are not in the gold or "fair to cite" lists. The worst case is the cross-meeting migrations question, which cited six checkout lines about alerts and the status note. One scoring fix was made after seeing output: "not to offer" was added to the accepted phrases for the annual-plans case, which had a correct answer.

## E. Key technical decisions and why

**Three speech engines, Web as the default.**   

- **Web Speech API** – Browser-based real-time transcription without additional model downloads.
- **Zipformer** (sherpa-onnx, int8, streaming transducer) – Offline, **real time transcription using WebSocket streaming** and INT8 inference for lower resource consumption.
- **Faster-Whisper** (`faster-whisper`, tiny, CPU, int8) – Offline **batch transcription** after the user stops recording, using the tiny model with CPU-based INT8 inference.

**Claims instead of a free-text answer.** The first version let Qwen3 write a paragraph and list line numbers. Checking a paragraph against lines only showed that the lines existed, not who the paragraph credited. With one claim per line, each claim can be checked against one line, and the server writes the "(speaker, time)" part itself. The answer reads less fluently, but a wrong name next to a quote can no longer reach the user.

**Limits per process, not a job queue.** A queue and separate workers are the production answer (section C). For one laptop process, a semaphore per expensive path with a short wait and a 503 is enough, and it needs no new infrastructure.

## F. Engineering standards

Followed a modular approach by separating transcript parsing, chunking, embedding generation, retrieval, speech recognition and API handling.

**Tests.** 89 pytest tests. 67 run without a model and 22 ask the real `qwen3:4b`.

- `test_analyst.py`: claim checks, wrong speaker, wrong owner, invented days, moved claims, prompt injection.
- `test_concurrency.py`: slow speech and indexing do not block other requests; limits and 503s.
- `test_api.py`: endpoints, readiness, duplicate titles.
- `test_eval.py`: the dataset is valid, the original 20 cases still pass, and hybrid retrieval beats vector-only and keyword-only.
- `test_ollama.py`: live answers, readiness, a decision never credited to the wrong person, an injected instruction not followed.

**Docker and CI.** The image is a two-stage build: the Node UI, then Python 3.12 slim. It runs as a non-root user (uid 10001), and the code is root-owned, so only `/app/data` is writable. Compose pins the Ollama image, binds the app to localhost, drops all Linux capabilities, sets `no-new-privileges`, restarts on failure and retries the model pull. `scripts/smoke.sh` is what CI runs in place of a bare `docker build`. It builds and starts the stack, then:

- waits for `/api/ready`;
- checks Ollama and the model, the writable volume, seeded samples and the React page;
- indexes a transcript and asks the model about it;
- checks the container's user, capabilities, read-only code and Docker healthcheck;
- recreates the app container and checks that the meeting is still there, once.

CI uses `qwen3:0.6b` for the smoke test to keep the pull short. The live eval with `qwen3:4b` is a manual workflow: it caches the model, waits for Ollama before pulling, retries the pull and uploads the results.

## G. How AI tools were used

- I used Cursor as an AI coding assistant to speed up the development process, mainly for generating the initial project structure, FastAPI integration, frontend implementation, ChromaDB integration and test cases.
- I defined the application flow, technology choices and expected behaviour, including how transcripts should be indexed, how speech recognition modes should work and how answers should be retrieved and validated.
- Cursor also wrote the Ollama integration, the React and TypeScript port, the eval set, Docker and CI.
- How I checked the output: every change had to pass pytest. The LLM sits behind an interface, so most tests use a scripted model and the rest ask the real Qwen3. I tried each speech mode in the browser myself, which is how a broken Whisper dependency was found. I reverted changes I did not want.
- The eval set caught problems the unit tests missed: plural words not matching, one shared word ("today") letting off-topic questions through, and an answer quoting a timestamp it had not cited. Each was fixed in its own commit.
- After a review, Cursor wrote the concurrency changes, the claim checks, the larger eval with its harness, and the container smoke test. How they were checked and corrected:
  - The concurrency tests were run against the old handlers first and failed there (the event loop was blocked), then passed on the new ones.
  - The threshold sweep's best tuning configuration was checked on held-out cases, did worse there, and was not adopted.
  - The first live eval run showed both root-cause questions abstaining: the model had cited the line next to the one saying "Sunday migration". That led to moving such claims rather than dropping them.
  - A live test failed when the model cited Omar's reply instead of the line assigning him the email. That led to moving weakly supported claims.
  - One live test I had written asserted answer quality rather than the guarantee the checks give. It was rewritten to test the guarantee, and answer quality is reported by the eval instead.
  - A scoring phrase list that marked a correct answer wrong was widened, and that is disclosed in section D.

## H. What I would do differently with more time

- Streaming transcription using Whisper or evaluating whether Zipformer alone is sufficient.
- Distributed speech processing for longer recordings: the queue and inference workers in section C. Today Whisper runs inside the API process, one clip at a time.
- Cross-meeting questions are the weakest type (2 of 5 correct). A passage must hold half the question's words, but a two-part question splits its words across meetings. Gating each part of the question on its own would be the next thing to try.
- Questions that credit the wrong person (4 of 7). The checks stop the wrong name, but the model often declines instead of naming the right person.
- The claim checks compare words, so a flipped negation passes. A second model pass, or an entailment model, could check meaning.
- Faithfulness is measured with a word-overlap proxy. Human or LLM-judge ratings would be more convincing.
- A larger eval built from real meetings. 63 cases over 4 short meetings is enough to compare retrieval modes and catch regressions, but too small to tune thresholds with confidence: the sweep's best tuning configuration already overfit.
- One process only, until the catalogue and index move to a shared database (section C).