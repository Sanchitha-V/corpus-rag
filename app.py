"""CorpusRAG - Streamlit app: semantic search over your notes, grounded Q&A, and a quiz."""

import logging
import os
from pathlib import Path

import streamlit as st

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

from src.llm_client import LLMProvider
from src.quiz import grade, parse_quiz
from src.rag_engine import RAGEngine

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"), format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name, str(default))
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be an integer, got {raw!r}") from exc


DEFAULT_CHUNK = _env_int("DEFAULT_CHUNK_SIZE", 400)
DEFAULT_OVERLAP = _env_int("DEFAULT_CHUNK_OVERLAP", 50)
DEFAULT_TOP_K = _env_int("VECTOR_TOP_K", 4)
MAX_UPLOAD_BYTES = 2 * 1024 * 1024
SAMPLE = Path(__file__).parent / "sample_documents" / "distributed_systems_notes.txt"

st.set_page_config(page_title="CorpusRAG", page_icon="🎓", layout="wide")

if "rag_engine" not in st.session_state:  # create heavy objects once per session, not on every rerun
    st.session_state.rag_engine = RAGEngine()
    st.session_state.llm_provider = LLMProvider()
    st.session_state.current_quiz = []
    st.session_state.user_answers = {}
rag: RAGEngine = st.session_state.rag_engine
llm: LLMProvider = st.session_state.llm_provider

st.title("CorpusRAG")
st.caption("Retrieval-augmented Q&A and quiz generation over your own notes")

with st.sidebar:
    st.header("Settings")
    st.write(f"LLM: `{llm.active_provider}`")
    st.write(f"Embedder: `{rag.embedder_backend}`")
    if llm.active_provider == "offline":
        st.info("No GEMINI_API_KEY set: answers are extractive and the quiz is a fixed demo quiz.")
    chunk_size = st.slider("Chunk size (words)", 150, 800, min(max(DEFAULT_CHUNK, 150), 800), 50)
    max_overlap = min(150, chunk_size - 10)
    overlap = st.slider("Overlap (words)", 0, max_overlap, min(max(DEFAULT_OVERLAP, 0), max_overlap), 10)
    top_k = st.slider("Passages to retrieve (top-k)", 1, 8, min(max(DEFAULT_TOP_K, 1), 8))


def _clear_quiz_answers() -> None:
    st.session_state.user_answers = {}
    for key in [k for k in st.session_state if k.startswith("q_")]:
        del st.session_state[key]


def ingest(text: str, source: str) -> None:
    rag.chunk_text(text, chunk_size, overlap, source_id=source)
    n = rag.build_index()
    st.success(f"Indexed {n} passages in total.")


tab_docs, tab_qa, tab_quiz = st.tabs(["📁 Documents", "💬 Ask", "📝 Quiz"])

with tab_docs:
    col1, col2 = st.columns(2)
    with col1:
        if st.button("Load sample notes (distributed systems)"):
            ingest(SAMPLE.read_text(encoding="utf-8"), SAMPLE.name)
    with col2:
        uploaded = st.file_uploader("Upload a .txt or .md file (max 2 MB)", type=["txt", "md"])
        if uploaded is not None and st.button("Index uploaded file"):
            raw_bytes = uploaded.read()
            if len(raw_bytes) > MAX_UPLOAD_BYTES:
                st.error(f"File exceeds {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit.")
            else:
                ingest(raw_bytes.decode("utf-8", errors="ignore"), Path(uploaded.name).name)
    if rag.chunks:
        st.info(f"{len(rag.chunks)} passages indexed.")
        if st.button("Clear index"):
            rag.reset()
            st.session_state.current_quiz = []
            _clear_quiz_answers()
            st.rerun()

with tab_qa:
    query = st.text_input("Ask a question about the indexed material")
    if st.button("Answer"):
        if not query.strip():
            st.warning("Enter a question first.")
        elif not rag.chunks:
            st.error("Index a document first.")
        else:
            contexts = rag.query(query, top_k=top_k)
            if not contexts:
                st.warning("No passage was similar enough to your question.")
            else:
                ctx_text = "\n\n".join(f"[{c['rank']}]: {c['text']}" for c in contexts)
                answer = llm.generate_completion(
                    "Answer using only the provided context. If the context is insufficient, say so.",
                    f"Context:\n{ctx_text}\n\nQuestion: {query}",
                )
                st.markdown("### Answer")
                st.write(answer)
                st.markdown("#### Retrieved passages")
                for c in contexts:
                    st.caption(f"Rank {c['rank']} | similarity {c['similarity_score']:.3f} | {c['metadata']['source']}")
                    st.text(c["text"])

with tab_quiz:
    if llm.active_provider == "offline":
        st.caption("Offline mode active: generates the bundled distributed-systems demo quiz.")
    if st.button("Generate quiz"):
        if not rag.chunks:
            st.error("Index a document first.")
        else:
            context = " ".join(rag.chunks[:6])[:2000]
            raw = llm.generate_completion(
                "Generate a quiz as a JSON array of multiple-choice questions with keys: "
                "question, options (strings starting 'A) ', 'B) ', ...), correct_answer (a letter), "
                "explanation, bloom_level.",
                f"Context:\n{context}",
            )
            try:
                st.session_state.current_quiz = parse_quiz(raw)
                _clear_quiz_answers()
            except ValueError as exc:
                st.error(f"Could not parse the quiz: {exc}")

    quiz = st.session_state.current_quiz
    for i, item in enumerate(quiz):
        st.markdown(f"**Q{i + 1}. {item['question']}** _(Bloom: {item['bloom_level']})_")
        choice = st.radio("Answer", item["options"], key=f"q_{i}", index=None, label_visibility="collapsed")
        if choice:
            st.session_state.user_answers[i] = choice.strip()[:1]
    if quiz and st.button("Submit & grade"):
        st.metric("Score", f"{grade(quiz, st.session_state.user_answers)} / {len(quiz)}")
        for i, item in enumerate(quiz):
            if item.get("explanation"):
                st.caption(f"Q{i + 1}: {item['explanation']}")
