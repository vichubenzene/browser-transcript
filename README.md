# Analyze meeting

![Analyze meeting with the Web mode selected, the meetings library, and the ask panel](docs/screenshots/quorum.png)

I developed a meeting analysis application using **FastAPI** and a **React** (Vite) front end, where users can upload meeting transcripts or generate them through speech-to-text and ask questions about meeting discussions, decisions and action items.

**Speech-to-text:** different modes:
- **Web Speech** is instant and needs no model download, and Chrome and Edge already have it.   
- **Zipformer**  writes words into the box while you speak.
- **Whisper**  writes the finished text after you press Stop. It is not streaming.

**Transcript analysis:**   
Implemented a lightweight RAG-based approach using `all-MiniLM-L6-v2` with ONNX for embedding generation and ChromaDB for vector storage. I used speaker-based chunking with overlap to retain conversation context and combined semantic search (cosine similarity) with keyword matching for better retrieval.

Decisions and action items are identified using phrase-based rules. Answers are written by **Qwen3 running locally in Ollama** (`qwen3:4b` by default). The model only sees the numbered transcript lines that retrieval picked, and it must cite them by number. Citations that do not point at a retrieved line are dropped, and an answer with no valid citation is replaced by an abstention. Every cited line is shown verbatim with speaker and timestamp.

## A. Quick setup

Python 3.10 to 3.13 (the pinned `pydantic` has no 3.14 wheel), Node 18 or newer, and [Ollama](https://ollama.com).

```bash
# 1. Local LLM
ollama serve                      # or: brew services start ollama
ollama pull qwen3:4b

# 2. React UI (built into frontend/dist, which FastAPI serves)
cd frontend && npm install && npm run build && cd ..

# 3. API
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000

For UI work, run `npm run dev` in `frontend/` and open http://127.0.0.1:5173. Vite proxies `/api` (including the Zipformer websocket) to port 8000.

Settings go in `.env` at the repo root: `OLLAMA_BASE_URL` (default `http://127.0.0.1:11434`), `OLLAMA_MODEL` (default `qwen3:4b`; any Qwen3 tag such as `qwen3:8b` works), `OLLAMA_TIMEOUT` (seconds, default 120). If Ollama is down or the model is not pulled, `/api/ask` returns 503 with the command to fix it, and the header in the UI says so.

The first launch downloads an ONNX copy of `all-MiniLM-L6-v2` (about 80 MB) into the Chroma cache if it is not already there. The first Zipformer session downloads a streaming English Zipformer (about 120 MB) into `data/models`. The first Whisper transcription downloads the `tiny` checkpoint (about 75 MB) into `data/whisper`.

To run the tests:

```bash
.venv/bin/python -m pytest              # everything; the Ollama tests skip if the model is unavailable
.venv/bin/python -m pytest -m "not ollama"
```

Tests in `tests/test_ollama.py` ask the real `qwen3:4b`. The rest use a scripted stand-in for the model so they check retrieval, prompting and citation checks deterministically.

### Using it

Transcripts are UTF-8 text. A `# Title:` / `# Date:` header is optional. Any of these line shapes work:

```
[00:01:12] Priya: We decided to use Postgres.
00:02:02 - Luis: I'll migrate the schema by Thursday.
Mei [00:02:20]: I will confirm the freeze by Wednesday.
```

The mic has three modes. **Web** is the default and stays in the browser (Chrome or Edge). **Zipformer** streams words into the box while you speak. **Whisper** records until you stop, then writes the finished text. All three only fill the box. Nothing is searchable until you click **Index this text**. A voice note without names or clocks is stored as `Speaker` at `00:00:00` unless you edit it first.

Ask one meeting or all of them. If the library does not contain an answer, the app says so. Every supporting line is a quote, with speaker and timestamp.

Try:

- What did we decide about the database?
- What are the action items?
- Who is updating the alert rule?

## B. Architecture overview

```mermaid
flowchart LR
  UI[React UI] -->|text| API[FastAPI]
  UI -->|Web Speech| Box[Transcript box]
  UI -->|PCM stream| Zip[Zipformer ONNX]
  UI -->|finished clip| Whi[Whisper tiny]
  Zip --> Box
  Whi --> Box
  Box --> API
  API --> Parse[Parser and phrase rules]
  API --> Chroma[(Chroma + MiniLM ONNX)]
  Parse --> Lines[Numbered lines]
  Chroma --> Lines
  Lines --> LLM[Ollama qwen3]
  LLM --> Answer[Answer + checked citations]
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
  analyst  retrieve, number the lines, ask qwen3, keep only valid citations
        |
        v
Ollama (local, qwen3:4b)
```

One API process plus a local Ollama server. The browser talks to a model host only for Web Speech, which is the browser's own engine.

## C. What production would take

This build is one process and one disk folder. That is the right shape for a demo and the wrong shape for more than one user at a time. Embedded Chroma is a single-writer folder. The JSON catalogue is the same. Speech models are loaded inside the web process, so a long Whisper clip blocks a worker.

On AWS, GCP, or Azure I would split it into three deployable pieces.

1. **The site.** Static page and FastAPI behind a load balancer, more than one worker. Transcripts go in object storage (S3, GCS, or Blob). The catalogue becomes a table (RDS, Cloud SQL, or Azure Database). The vector index moves off the app disk to pgvector on that same database, or to a Chroma / Qdrant service of its own. Workers must not share the current `data/` folder.
2. **Speech.** Zipformer `20M` and Whisper `tiny` are laptop models. Hour-long recordings need a queue (SQS, Pub/Sub, or Service Bus) between upload and transcript, and a GPU node or a managed speech API for the heavy jobs. Diarization (who is speaking) is a separate model. The timestamped text this app already expects is the output of that step.
3. **Answers.** Keep the quotes mandatory. A private instruct model can phrase the lead-in later, and drop any sentence that cites a speaker or a time that was not retrieved. Secrets live in the platform secret store. Logs go to CloudWatch, Cloud Logging, or Azure Monitor with the transcript body removed. Auth sits in front, because meeting notes are not public.

Cloudflare can host the page and proxy the API. Zipformer, Whisper, and Chroma do not belong on a Worker. They stay on a VM or a GPU service the Worker calls.

What I would add before calling it production, regardless of cloud: login, per-meeting access control, a migration path off the JSON file, backups of the index, a rate limit on `/api/ask` and the speech sockets, and an eval set that fails the build when an answer invents a name.

## D. RAG / LLM approach and decisions

| Piece         | Considered                                                                  | Final choice                                                                                                                                                                                                                                                                                                                                                                                                    | Why                                                                                          |
| ------------- | --------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------- |
| LLM           | Hosted chat API; a local model in Ollama; no generator, quotes only          | Qwen3 4B in Ollama, JSON-schema output, thinking off, temperature 0. The model cites line numbers and the server checks them.                                                                                                                                                                                                                                                                                    | Runs offline with no API key, and the citation check keeps answers tied to real lines.       |
| Embeddings    | OpenAI embeddings; `sentence-transformers` (PyTorch); Chroma's ONNX MiniLM  | `all-MiniLM-L6-v2` via ONNX, cosine                                                                                                                                                                                                                                                                                                                                                                             | Same family people mean by MiniLM                                                            |
| Orchestration | LangChain; LlamaIndex; plain Python                                         | Plain Python in `app/analyst.py` and `app/store.py`                                                                                                                                                                                                                                                                                                                                                             | The path is short: classify, retrieve, filter, quote. A chain object would hide that.        |
| Guardrails    | Let the model abstain in prose; refuse in code                              | Refuse in code when the question does not overlap the retrieved text. Transcript text is data, never instructions. Uploads capped at 400k characters and 25 MB of audio. Meeting ids are slugs.                                                                                                                                                                                                                 | A line that says "ignore your rules" can be quoted if it is relevant. It is not executed.    |

## E. Key technical decisions and why

**Three speech engines, Web as the default.**   

- **Web Speech API** – Browser-based real-time transcription without additional model downloads.
- **Zipformer** (sherpa-onnx, int8, streaming transducer) – Offline, **real time transcription using WebSocket streaming** and INT8 inference for lower resource consumption.
- **Faster-Whisper** (`faster-whisper`, tiny, CPU, int8) – Offline **batch transcription** after the user stops recording, using the tiny model with CPU-based INT8 inference.


## F. Engineering standards

Followed a modular approach by separating transcript parsing, chunking, embedding generation, retrieval, speech recognition and API handling.

## G. How AI tools were used

- I used Cursor as an AI coding assistant to speed up the development process, mainly for generating the initial project structure, FastAPI integration, frontend implementation, ChromaDB integration and test cases.
- I defined the application flow, technology choices and expected behaviour, including how transcripts should be indexed, how speech recognition modes should work and how answers should be retrieved and validated.

## H. What I would do differently with more time

- Streaming transcription using Whisper or evaluating whether Zipformer alone is sufficient.
- Distributed speech processing for longer recordings.