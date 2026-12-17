# Analyze Meeting

Upload a transcript or dictate a meeting note, then ask what the team discussed, what they decided and who took each action. You can search one meeting or the whole library. Each answer includes the transcript lines you can use to check it, with speakers and timestamps.

![Meeting library and a Qwen3 answer with transcript citations](docs/screenshots/quorum.png)

## A. Quick setup

Clone the project and run the commands below from the repository root.

```bash
git clone https://github.com/vichubenzene/browser-transcript.git
cd browser-transcript
```

### Docker Compose

With Docker and Compose installed, run

```bash
docker compose up --build
```

Compose starts the app and Ollama and downloads `qwen3:4b` on the first run. Open [the app](http://127.0.0.1:8000) once [the readiness check](http://127.0.0.1:8000/api/ready) returns HTTP 200. The first download can take a few minutes.

### Native setup

On my Mac, I prefer running Ollama directly because the Docker setup uses the CPU for inference. Install Python 3.10–3.13, Node.js 18 or newer and [Ollama](https://ollama.com/). Start Ollama, then run these commands in a macOS or Linux shell.

```bash
ollama pull qwen3:4b
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cd frontend
npm install
npm run build
cd ..
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open [localhost on port 8000](http://127.0.0.1:8000). Copy [.env.example](.env.example) to `.env` to change the model, Ollama URL, storage path or resource limits. The first launch downloads MiniLM. Each local speech engine downloads its own model on first use.

### Try a meeting

Save the following as a UTF-8 file called `planning.txt`, upload it and select the meeting.

```text
# Title: Planning
[00:01:12] Priya: We decided to use Postgres.
[00:02:02] Luis: I'll migrate the schema by Thursday.
[00:02:20] Mei: I will confirm the freeze by Wednesday.
```

Ask **“Who will migrate the schema, and by when?”** Check the answer against Luis’s line at 00:02:02. Then ask **“What budget was approved?”** The transcript gives no budget, so the assistant should decline to answer.

The title and date headers are optional. Uploading a second meeting with the same title preserves both records by adding a suffix such as `-2` to the new ID. For a voice note without speaker labels or timestamps, the defaults are `Speaker` and `00:00:00`. You can edit the text before indexing.

## B. Architecture overview

```mermaid
flowchart TD
    UI["React and TypeScript"] -->|Text or audio| API["FastAPI"]
    API -->|Audio| ASR["Zipformer or Faster-Whisper"]
    ASR -->|Editable transcript| UI
    API -->|Transcript| Parse["Parse speaker turns and tag decisions and actions"]
    Parse --> Store["Transcript files and JSON catalogue"]
    Parse --> Index["Overlapping chunks and MiniLM embeddings"]
    Index --> DB["Embedded ChromaDB"]
    API -->|Question| Search["Hybrid retrieval"]
    DB --> Search
    Store --> Search
    Search -->|Numbered lines| LLM["Qwen3 4B via Ollama"]
    LLM --> Check["Validate claims and attach source lines"]
    Check --> UI
```

Web Speech fills the transcript box through the browser. Zipformer streams partial text over a WebSocket. Faster-Whisper transcribes a completed clip after recording stops.

The API runs as **one process**. The catalogue lives on disk, Chroma runs inside the application and the ingestion lock lives in memory. Running more API processes against this setup would leave each process with its own lock and concurrency limits.

## C. What production would take

For a shared deployment on AWS, I’d move the meeting data first. A second API replica needs to see the same meetings and enforce the same access permissions as the first.

1. **Storage and access.** Store uploads in S3 and move the catalogue, ownership records and embeddings to PostgreSQL with pgvector. Authenticate users and restrict retrieval to meetings they can access. Add backups and test recovery by rebuilding the index from stored transcripts.
2. **API and frontend.** Serve the React build through CloudFront and run FastAPI containers on ECS behind an Application Load Balancer. Add per-user request limits and route traffic only to ready instances.
3. **Long recordings.** Return a job ID after upload and queue transcription through SQS. Workers would write results against that ID so retries can reuse completed work. Each live Zipformer connection would stay with the worker holding its decoder state.
4. **Inference and monitoring.** Scale model servers independently of API replicas. I’d trace retrieval and generation separately with OpenTelemetry, collect latency, queue depth, errors and saturation in Prometheus, and use Grafana to track p95 latency and failure rates. Keep transcript text out of telemetry.

The repository currently provides a local Compose deployment and CI checks. The AWS design is a proposal.

## D. RAG and LLM approach

### Model and storage choices

| Component | Choice | Reasoning |
|---|---|---|
| Answer generation | Qwen3 4B through Ollama | A hosted API would require credentials and sending meeting text to another service. Local generation lets me combine several lines into an answer while keeping the source quotes visible. |
| Embeddings | all-MiniLM-L6-v2 through ONNX | Chroma can run this model locally on the CPU. That keeps the embedding path small and avoids loading PyTorch just for retrieval. |
| Vector storage | Embedded ChromaDB | I needed persistence and filtering by meeting ID on a laptop. Chroma handles both without a separate database service. Shared PostgreSQL with pgvector would make sense once multiple replicas need the same index. |
| Orchestration | Plain Python | The retrieval and validation steps fit in [store.py](app/store.py) and [analyst.py](app/analyst.py). I could inspect the passages and rejected claims directly, so I skipped LangChain and LlamaIndex. |

### Chunking and retrieval

I group speaker turns into passages of about 700 characters and repeat one turn across adjacent passages. This keeps a short reply like “I’ll do it” close to the request that explains what “it” means. A small phrase list also tags likely decisions and action items.

For each question, the app merges up to eight vector matches with up to eight keyword matches. A passage qualifies when cosine similarity reaches **0.34** or it covers at least **half the question words**. A person’s name counts toward coverage only when there are no other question words. Keyword-only hits must qualify through word coverage.

```text
score = 0.75 × cosine similarity + 0.25 × question word coverage
```

An earlier version let a single shared word like “today” send unrelated questions to Qwen3. The keyword coverage check came from that failure.

I tried 160 combinations of similarity thresholds, word coverage and ranking weights. The original settings scored 0.933 on the tuning set against 0.935 for the best combination. The latter reduced held-out evidence recall from 0.95 to 0.84. I kept the original settings. Changing the ranking weight alone made no measurable difference on these four meetings.

### Prompt, context and citations

The prompt gives Qwen3 numbered transcript lines and asks for short claims, each citing one line. Tagged decisions and actions come first, followed by material from the six highest-ranked passages, with a cap of 30 lines overall. The model uses a JSON schema, temperature 0 and thinking disabled.

The server checks that the cited line exists, that names match the speaker, owner or text, and that numbers and day references appear in the evidence. A claim must also share a content word with its source. For some weak or mismatched citations, the validator can move the claim to a single better-supported line. It drops claims that fail validation and derives the displayed speaker and timestamp from the final source line.

The assistant can abstain when evidence is insufficient. These checks still miss changes in meaning. For example, dropping “not” from “we will not offer annual plans” can leave enough matching words to pass. Transcript instructions are treated as quoted material. In one injection test the model repeated the instruction as something a participant said.

### Evaluation

The [63 labelled questions](tests/eval/cases.json) cover four meetings. Each expected source turn has a meeting ID, speaker and timestamp. The 34 tuning cases include the first 20 questions used to set the thresholds. I saw the held-out misses while debugging, so the other 29 cases should be treated as a partially exposed evaluation set.

| Held-out retrieval | Recall@1 | Recall@3 | Recall@6 | MRR | Evidence recall |
|---|---:|---:|---:|---:|---:|
| Vector only | 0.57 | 0.57 | 0.57 | 0.59 | 0.61 |
| Keyword only | 0.82 | 0.82 | 0.82 | 0.86 | 0.82 |
| Hybrid | 0.82 | 0.95 | 0.95 | 0.93 | 0.95 |

Recall@K measures how much expected evidence appears in the first K passages. MRR measures how early the first relevant passage appears. Evidence recall measures what reaches the model after context selection. Hybrid search helped most when the first match missed part of the answer.

| Live Qwen3 4B results | Cases | Correct | Correct on answerable cases | Citation precision | Abstention precision | Abstention recall |
|---|---:|---:|---:|---:|---:|---:|
| Tuning | 34 | 0.94 | 0.91 | 0.71 | 1.00 | 1.00 |
| Held-out | 29 | 0.76 | 0.68 | 0.72 | 0.78 | 1.00 |
| Overall | 63 | 0.86 | 0.80 | 0.72 | 0.90 | 1.00 |

Correctness uses expected citations and required or forbidden phrases. For an unanswerable question, abstaining counts as correct. Citation precision counts cited lines marked as expected or acceptable. I added “not to offer” to one scoring rule after it rejected a valid paraphrase.

The model declined every unanswerable question, but it also declined some answerable ones. It answered **2 of 5 cross-meeting questions** and **4 of 7 wrong-person questions** correctly. Median response time was 2.4 seconds on my laptop. The slowest question took 20.7 seconds.

Across all cases, 97% of displayed claims shared at least half their content words with the cited line. That measures word overlap. A human still needs to judge whether the line supports the meaning of a claim. See the [recorded evaluation results](tests/eval/results-live.md).

## E. Key technical decisions

**Why return individual claims?** My first version returned a paragraph and a list of citations. I could verify that those lines existed, but it was hard to tell which line supported each statement. A citation per claim makes a wrong attribution easier to spot, at the cost of less fluent answers.

**Why three speech options?** Web Speech is the quickest way to try dictation and may use a browser provider’s service. Zipformer gives live local feedback while speaking. Faster-Whisper runs locally on the completed recording. For offline speech after model downloads, choose Zipformer or Faster-Whisper.

**Why limit concurrency?** A long transcription used to block unrelated requests. Upload indexing, Whisper and question answering now run in worker threads. By default, one process allows two questions, one Whisper job and four Zipformer streams at once. Questions and Whisper jobs wait up to 30 seconds for capacity, then receive HTTP 503 with `Retry-After`. Excess streaming connections are refused immediately.

## F. Engineering standards and observability

The model interface lets tests supply scripted responses for cases such as a fabricated deadline or incorrect speaker. The documented suite has 89 tests, including 22 that use live Qwen3. API tests cover duplicate titles and readiness. Concurrency tests check whether unrelated requests can still complete during slow work.

Run these from the repository root with the Python dependencies installed. The live commands require Ollama with `qwen3:4b`. The smoke test requires Docker Compose.

```bash
python -m pytest -m "not ollama"
python -m tests.eval.run
python -m pytest
python -m tests.eval.run --live
scripts/smoke.sh
```

[GitHub Actions](https://github.com/vichubenzene/browser-transcript/actions/workflows/ci.yml) runs the backend tests that exclude live Ollama, retrieval evaluation, TypeScript checks, frontend build and container smoke test on pushes. The smoke test uses `qwen3:0.6b` to keep the download small. It starts the stack, checks readiness and the UI, indexes a transcript, asks a question and verifies persistence after recreating the app container.

**The live Qwen3 4B evaluation appears as skipped on regular pushes.** It runs manually through GitHub Actions so each commit can be checked without downloading and running the larger model for the full evaluation.

| Operational check | What it tells you |
|---|---|
| `GET /api/health` | The process is responding and reports how many inference slots are busy. |
| `GET /api/ready` | HTTP 200 means the data directory is writable and Ollama has the configured model. HTTP 503 means a readiness check failed. |
| Evaluation report | Captures answer quality and timing for the labelled questions. Production traffic would need separate monitoring. |

The Docker image runs as a non-root user. Compose binds the app to localhost and drops Linux capabilities. The local deployment assumes a single trusted user. Authentication, per-meeting access control and distributed tracing remain production work.

## G. How I used AI tools

I used **Cursor for implementation** and **OpenAI Codex for code review**.
I defined the architecture, technology stack and expected behaviour of each feature.

To make AI-assisted development consistent and repeatable across sessions,
I added three project-specific skills under [`.agents/skills/`](.agents/skills/).

| Skill | Purpose |
|---|---|
| [Implementation](.agents/skills/meeting-implementation/SKILL.md) | Coding conventions, architectural constraints and testing requirements. |
| [Code Review](.agents/skills/meeting-code-review/SKILL.md) | Regression checks, concurrency, data integrity and maintainability. |
| [RAG Evaluation](.agents/skills/meeting-rag-eval/SKILL.md) | Retrieval accuracy, citation grounding, hallucination checks and abstention. |

I reviewed the generated changes and validated them through pytest, browser
testing and live Ollama evaluations. These checks helped identify blocking API
calls, incorrect speaker attribution and unrelated questions passing the
retrieval filter.

I prefer small, reviewable changes and avoid introducing unnecessary
dependencies or abstractions suggested by AI tools.


## H. What I’d do differently with more time

1. **Start with cross-meeting questions.** A two-part question can split its keywords across meetings. I’d retrieve evidence for each part separately and compare the result with the current 2/5 baseline.
2. **Test corrections and negations.** When a question credits the wrong person, the assistant sometimes refuses even when the transcript identifies the right person. I’d add human-reviewed examples that check ownership and changes in meaning.
3. **Collect a fresh evaluation set.** Four short meetings are useful for regression tests. I’d reserve longer, unseen meetings for a final run after fixing the thresholds and scoring rules.
4. **Measure longer recordings.** I’d compare Zipformer’s live transcript with Faster-Whisper’s completed output on the same audio before deciding whether to maintain both local speech engines.
