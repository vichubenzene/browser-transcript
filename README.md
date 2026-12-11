# Analyze meeting

![Analyze meeting with the Web mode selected, the meetings library, and the ask panel](docs/screenshots/quorum.png)

I developed a meeting analysis application using **FastAPI**, where users can upload meeting transcripts or generate them through speech-to-text and ask questions about meeting discussions, decisions and action items.

**Speech-to-text:** different modes:

- **Web Speech API** – Browser-based real-time transcription without additional model downloads.
- **Zipformer (Sherpa-ONNX)** – Offline**, real time transcription using WebSocket streaming** and INT8 inference for lower resource consumption.
- **Faster-Whisper** – Offline **batch transcription** after the user stops recording, using the tiny model with CPU-based INT8 inference.

**Transcript analysis:**   
Implemented a lightweight RAG-based approach using `all-MiniLM-L6-v2` with ONNX for embedding generation and ChromaDB for vector storage. I used speaker-based chunking with overlap to retain conversation context and combined semantic search (cosine similarity) with keyword matching for better retrieval.

Decisions and action items are identified using phrase-based rules. Instead of relying on an LLM to generate answers, I used an **extractive answering approach** that returns relevant transcript content with speaker names and timestamps to minimize hallucinations. Ollama is optionally supported for phrasing the response introduction.

## A. Quick setup

Python 3.10 or newer.

```powershell
py -3.10 -m pip install -r requirements.txt
py -3.10 -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000

The first launch downloads an ONNX copy of `all-MiniLM-L6-v2` (about 80 MB) into the Chroma cache if it is not already there. The first Zipformer session downloads a streaming English Zipformer (about 120 MB) into `data/models`. The first Whisper transcription downloads the `tiny` checkpoint (about 75 MB) into `data/whisper`.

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
  UI[Browser] -->|text| API[FastAPI]
  UI -->|Web Speech| Box[Transcript box]
  UI -->|PCM stream| Zip[Zipformer ONNX]
  UI -->|finished clip| Whi[Whisper tiny]
  Zip --> Box
  Whi --> Box
  Box --> API
  API --> Parse[Parser and phrase rules]
  API --> Chroma[(Chroma + MiniLM ONNX)]
  Parse --> Answer[Quoted answer]
  Chroma --> Answer
  Answer -.->|optional| Ollama[Local Ollama lead-in]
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
  analyst  retrieve, then quote. Ollama may rewrite only the lead-in
```

One process. The browser talks to a model host only for Web Speech, which is the browser's own engine.

## C. What production would take

On AWS, GCP, or Azure I would split it into three deployable pieces.

1. **The site.** Static page and FastAPI behind a load balancer, more than one worker. Transcripts go in object storage (S3, GCS, or Blob). The catalogue becomes a table (RDS, Cloud SQL, or Azure Database). The vector index moves off the app disk to pgvector on that same database, or to a Chroma / Qdrant service of its own.
2. **Speech.** Zipformer `20M` and Whisper `tiny` are laptop models. Hour long recordings need a queue (SQS, Pub/Sub, or Service Bus) between upload and transcript, and a GPU node or a managed speech

## D. RAG / LLM approach and decisions

| Piece         | Considered                                                                  | Final choice                                                                                                                                                                                                                                                                                                                                                                                                    | Why                                                                                          |
| ------------- | --------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------- |
| LLM           | Hosted chat API; a local 7B model as the default; no generator, quotes only | Quotes only.                                                                                                                                                                                                                                                                                                                                                                                                    | The demo has to run with no API key.                                                         |
| Embeddings    | OpenAI embeddings; `sentence-transformers` (PyTorch); Chroma's ONNX MiniLM  | `all-MiniLM-L6-v2` via ONNX, cosine                                                                                                                                                                                                                                                                                                                                                                             | Same family people mean by MiniLM                                                            |
| Orchestration | LangChain; LlamaIndex; plain Python                                         | Plain Python in `app/analyst.py` and `app/store.py`                                                                                                                                                                                                                                                                                                                                                             | The path is short: classify, retrieve, filter, quote. A chain object would hide that.        |
| Guardrails    | Let the model abstain in prose; refuse in code                              | Refuse in code when the question does not overlap the retrieved text. Transcript text is data, never instructions. Uploads capped at 400k characters and 25 MB of audio. Meeting ids are slugs.                                                                                                                                                                                                                 | A line that says "ignore your rules" can be quoted if it is relevant. It is not executed.    |

## E. Key technical decisions and why

**Three speech engines, Web as the default.**   

- Web Speech is instant and needs no model download, and Chrome and Edge already have it.   
- Zipformer (sherpa-onnx, int8, streaming transducer) is best for streaming Speach to text
- Whisper (`faster-whisper`, tiny, CPU, int8) is best for streaming Speach to text as one shot after pressing stop.

## F. Engineering standards

Followed a modular approach by separating transcript parsing, chunking, embedding generation, retrieval, speech recognition and API handling.

## How AI tools were used

- I used Cursor as an AI coding assistant to speed up the development process, mainly for generating the initial project structure, FastAPI integration, frontend implementation, ChromaDB integration and test cases.
- I defined the application flow, technology choices and expected behaviour, including how transcripts should be indexed, how speech recognition modes should work and how answers should be retrieved and validated.

## What I would do differently with more time

- Streaming transcription using Whisper or evaluating whether Zipformer alone is sufficient.
- A local LLM for better answer generation with evidence validation.
- Distributed speech processing for longer recordings.