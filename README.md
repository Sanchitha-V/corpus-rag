# CorpusRAG

[![CI](https://github.com/Sanchitha-V/corpus-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/Sanchitha-V/corpus-rag/actions)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A small Streamlit app that lets you index your own study notes, ask questions answered from the most relevant passages (retrieval-augmented generation), and generate a multiple-choice quiz tagged with Bloom's taxonomy levels.

## How it works

```mermaid
flowchart LR
    A[.txt / .md notes] --> B[Sliding-window chunking]
    B --> C[Sentence-Transformers embeddings]
    C --> D[(Cosine index: FAISS or NumPy)]
    Q[Question] --> E[Embed query] --> D
    D -->|top-k passages above threshold| F[Prompt + context]
    F --> G{GEMINI_API_KEY set?}
    G -->|yes| H[Gemini answer / quiz JSON]
    G -->|no| I[Offline: extractive answer, demo quiz]
```

- **Chunking** - words are split into windows of `chunk_size` with `overlap` words shared between neighbours.
- **Retrieval** - chunk and query vectors are L2-normalised, so the inner product is cosine similarity: `sim(q, c) = (q · c) / (‖q‖ ‖c‖)`. The top-k chunks scoring at least 0.20 are kept. FAISS `IndexFlatIP` is used when installed, otherwise an exact NumPy matrix product (same results).
- **Generation** - with a Gemini key, the retrieved passages go to Gemini. Without one the app still runs in *offline mode*.

### Offline mode (no API key)
- Answers are **extractive**: the app shows the most relevant passage rather than a generated answer.
- The quiz is a **fixed two-question demo** about the bundled distributed-systems notes. It is not generated from your document. Set `GEMINI_API_KEY` for real quiz generation.

## Quick start

```bash
git clone https://github.com/Sanchitha-V/corpus-rag.git
cd corpus-rag
python3 -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env        # optional: add GEMINI_API_KEY
streamlit run app.py
```

The first run downloads the embedding model (~90 MB). Click **Load sample notes** in the *Documents* tab, then use *Ask* and *Quiz*.

## Configuration

All settings are environment variables (see [`.env.example`](.env.example)): `GEMINI_API_KEY`, `GEMINI_MODEL`, `EMBEDDING_MODEL_NAME`, `OFFLINE_EMBEDDER`, `DEFAULT_CHUNK_SIZE`, `DEFAULT_CHUNK_OVERLAP`, `VECTOR_TOP_K`, `LOG_LEVEL`. `.env` is git-ignored. Set `OFFLINE_EMBEDDER=true` (or leave SentenceTransformer unreachable in air-gapped containers) to use the built-in deterministic `HashingEmbedder` without downloading HuggingFace weights.

## Docker / Production Deployment

```bash
docker build -t corpus-rag .
docker run --rm -p 8501:8501 -e GEMINI_API_KEY="$GEMINI_API_KEY" corpus-rag
```

The container defaults to `OFFLINE_EMBEDDER=true` for zero-download cold starts, exposes Streamlit's `/_stcore/health` check, binds `0.0.0.0:${PORT:-8501}` for cloud PaaS runtimes, and runs as non-root `appuser`. Override `-e OFFLINE_EMBEDDER=false` if you mount or cache SentenceTransformer weights.

## Tests

```bash
pip install -r requirements.txt -r requirements-dev.txt
pytest -q
```

Tests cover chunking, retrieval, `HashingEmbedder` offline fallback, the similarity threshold, quiz parsing/grading, and the offline LLM fallback (in CI, only `numpy`, `python-dotenv`, and `pytest` are installed).

## Design Trade-offs & Limitations

- **Word-window chunking vs. semantic splitting:** Fixed word windows with overlap are deterministic and fast, but can split a paragraph or list mid-thought.
- **Exact cosine index (FAISS `IndexFlatIP` with NumPy fallback):** Keeps small-to-medium note sets exact and easy to run without native FAISS wheels when testing, though it holds all vectors in memory per session (`reset()` or restart clears the index).
- **Plain text & Markdown only:** Avoids brittle PDF/OCR parsers; adding `pypdf` later only requires feeding extracted text into `RAGEngine.chunk_text`.
- **Single external LLM + deterministic offline mode:** Only Gemini is wired up; malformed JSON from the model is rejected with a clear error message in the UI.
- **Zero-download embedder fallback (`HashingEmbedder`):** When `OFFLINE_EMBEDDER=true` or model download fails, a deterministic 256-dim blake2b bag-of-words projection keeps indexing operational offline, trading semantic synonym recall for exact keyword matching.

## Project layout

```
app.py                 Streamlit UI
src/rag_engine.py      chunking, embeddings (ST / HashingEmbedder), retrieval
src/llm_client.py      Gemini client + offline fallback
src/quiz.py            quiz parsing and grading
sample_documents/      example notes
tests/                 pytest suite
pyproject.toml         package metadata + pytest config
Dockerfile             non-root container build (PORT-aware)
```

## License

MIT - see [LICENSE](LICENSE).
