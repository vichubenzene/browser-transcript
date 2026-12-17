# Analyze meeting

![Analyze meeting with the meetings library and a Qwen3 answer citing transcript lines](docs/screenshots/quorum.png)

I developed a meeting analysis application using **FastAPI** and **React** (TypeScript), where users can upload meeting transcripts or generate them through speech-to-text and ask questions about meeting discussions, decisions and action items.

**Speech-to-text:** different modes:

- **Web Speech** is instant and needs no model download, and Chrome and Edge already have it.   
- **Zipformer**  writes words into the box while you speak.
- **Whisper**  writes the finished text after you press Stop. It is not streaming.

**Transcript analysis:**  
Implemented a lightweight RAG-based approach using `all-MiniLM-L6-v2` with ONNX for embedding generation and ChromaDB for vector storage. I used speaker-based chunking with overlap to retain conversation context and combined semantic search (cosine similarity) with keyword matching for better retrieval.

Decisions and action items are identified using phrase-based rules. Answers are written by **Qwen3** running locally in **Ollama**. The model only sees the retrieved transcript lines and must cite them, so every answer comes with the quoted lines, speaker names and timestamps.

## A. Quick setup

Python 3.10 to 3.13, Node 18 or newer, and [Ollama](https://ollama.com).

```bash
ollama pull qwen3:4b
cd frontend && npm install && npm run build && cd ..
pip install -r requirements.txt
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000

Or with Docker: `docker compose up --build` starts the app and Ollama and pulls `qwen3:4b` on the first run. On a Mac, Ollama inside Docker runs on the CPU only, so the native install answers faster.

Settings (Ollama URL and model, Whisper model, data folder) are listed in `.env.example`. Copy it to `.env` to change them.

The first launch downloads an ONNX copy of `all-MiniLM-L6-v2` (about 80 MB) into the Chroma cache if it is not already there. The first Zipformer session downloads a streaming English Zipformer (about 120 MB) into `data/models`. The first Whisper transcription downloads the `tiny` checkpoint (about 75 MB) into `data/whisper`.

To run the tests:

```bash
pytest                  # includes tests that ask the real qwen3:4b
pytest -m "not ollama"  # what CI runs, no model needed
```

`tests/eval/cases.json` is a small labelled set: questions with the transcript lines that must be retrieved, and off-topic questions that must be refused. GitHub Actions runs the tests, the TypeScript build and a Docker build on every push.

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
  analyst  retrieve, number the lines, ask qwen3, keep only valid citations
        |
        v
Ollama (local, qwen3:4b)
```

One API process plus a local Ollama server. The browser talks to a model host only for Web Speech, which is the browser's own engine.

## C. What production would take

1. **The site.** Static page and FastAPI behind a load balancer, more than one worker. Transcripts go in object storage (S3, GCS, or Blob).

   The vector index moves off the app disk to pgvector on that same database, or to a Chroma / Qdrant service of its own.

2. **Speech.** Zipformer `20M` and Whisper `tiny` are laptop models. Hour-long recordings need a queue (SQS, Pub/Sub, or Service Bus) between upload and transcript.

3. **Packaging.** The repo has a Dockerfile, a docker-compose file (app + Ollama) and CI. Still missing before real users: login and per-meeting access, a rate limit on `/api/ask` and the speech socket, backups of the index, and the eval set run on every model or prompt change.

4. Cloudflare can host the page and proxy the API.
5. Zipformer, Whisper, and Chroma do not belong on a Worker. They stay on a VM or a GPU service the Worker calls.

## D. RAG / LLM approach and decisions

| Piece         | Considered                                                                  | Final choice                                                                                                                                                                                                                                                                                                                                                                                                    | Why                                                                                          |
| ------------- | --------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------- |
| LLM           | Hosted chat API; a local model in Ollama; no generator, quotes only          | Qwen3 4B in Ollama, JSON-schema output, thinking off, temperature 0. The model cites line numbers and the server checks them.                                                                                                                                                                                                                                                                                    | Runs offline with no API key, and the citation check keeps answers tied to real lines.       |
| Embeddings    | OpenAI embeddings; `sentence-transformers` (PyTorch); Chroma's ONNX MiniLM  | `all-MiniLM-L6-v2` via ONNX, cosine                                                                                                                                                                                                                                                                                                                                                                             | Same family people mean by MiniLM                                                            |
| Orchestration | LangChain; LlamaIndex; plain Python                                         | Plain Python in `app/analyst.py` and `app/store.py`                                                                                                                                                                                                                                                                                                                                                             | The path is short: classify, retrieve, filter, quote. A chain object would hide that.        |
| Guardrails    | Let the model abstain in prose; refuse in code                              | Refuse in code unless a passage is semantically close or holds half the question's words. Citations must point at retrieved lines, and timestamps the model did not cite are removed. Transcript text is data, never instructions. Uploads capped at 400k characters and 25 MB of audio. Meeting ids are slugs.                                                                                                                                                                                                                 | A line that says "ignore your rules" can be quoted if it is relevant. It is not executed.    |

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
- Cursor also wrote the Ollama integration, the React and TypeScript port, the eval set, Docker and CI.
- How I checked the output: every change had to pass pytest. The LLM sits behind an interface, so most tests use a scripted model and the rest ask the real Qwen3. I tried each speech mode in the browser myself, which is how a broken Whisper dependency was found. I reverted changes I did not want.
- The eval set caught problems the unit tests missed: plural words not matching, one shared word ("today") letting off-topic questions through, and an answer quoting a timestamp it had not cited. Each was fixed in its own commit.

## H. What I would do differently with more time

- Streaming transcription using Whisper or evaluating whether Zipformer alone is sufficient.
- Distributed speech processing for longer recordings.
- A larger eval set built from real meetings, and a check on speaker names in answers. Qwen3 4B sometimes credits the right line to the wrong person in its summary.