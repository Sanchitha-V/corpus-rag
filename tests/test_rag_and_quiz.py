import hashlib
import json

import numpy as np
import pytest

from src.llm_client import LLMProvider
from src.quiz import grade, parse_quiz
from src.rag_engine import RAGEngine


class HashEmbedder:
    """Deterministic bag-of-words embedder so tests need no model download."""

    def encode(self, texts, **_):
        out = np.zeros((len(texts), 256), dtype="float32")
        for r, t in enumerate(texts):
            for w in t.lower().split():
                out[r, int(hashlib.md5(w.strip(".,?").encode()).hexdigest(), 16) % 256] += 1
        return out


def make_engine():
    e = RAGEngine(embedder=HashEmbedder())
    e.chunk_text("raft elects a leader using randomized election timeouts and majority quorum votes " * 3, 20, 5, "a.txt")
    e.chunk_text("vector clocks capture concurrency between events across many processes " * 3, 20, 5, "b.txt")
    assert e.build_index() == len(e.chunks)
    return e


def test_chunking_overlap_and_no_redundant_tail():
    e = RAGEngine(embedder=HashEmbedder())
    words = " ".join(f"w{i}" for i in range(420))
    chunks = e.chunk_text(words, 400, 50, "x")
    assert len(chunks) == 2  # 0-400 and 350-420
    assert chunks[1].split()[0] == "w350"
    # exactly chunk_size words -> a single chunk, no empty/duplicate tail
    assert len(RAGEngine(embedder=HashEmbedder()).chunk_text(" ".join(["a"] * 400), 400, 50)) == 1
    assert e.chunk_text("   ", 400, 50) == []


def test_retrieval_returns_relevant_source():
    hits = make_engine().query("how does raft elect a leader with election timeouts", top_k=2)
    assert hits and hits[0]["metadata"]["source"] == "a.txt"
    assert hits[0]["rank"] == 1
    assert hits[0]["similarity_score"] >= hits[-1]["similarity_score"]


def test_threshold_filters_irrelevant_query():
    assert make_engine().query("zebra pancake volcano", top_k=3) == []


def test_query_before_index_is_empty():
    assert RAGEngine(embedder=HashEmbedder()).query("anything") == []


def test_offline_quiz_roundtrip_matches_what_app_sends():
    llm = LLMProvider()
    llm.active_provider = "offline"
    raw = llm.generate_completion("Generate a quiz as a JSON array ...", "Context:\nsome text")
    quiz = parse_quiz(raw)
    assert len(quiz) >= 2
    answers = {i: q["correct_answer"] for i, q in enumerate(quiz)}
    assert grade(quiz, answers) == len(quiz)
    assert grade(quiz, {}) == 0


def test_offline_answer_is_extractive():
    llm = LLMProvider()
    llm.active_provider = "offline"
    out = llm.generate_completion("Answer using only context.", "Context:\n[1]: raft uses quorum\n\nQuestion: what?")
    assert "raft uses quorum" in out and "Offline" in out


def test_parse_quiz_rejects_garbage_and_filters_bad_items():
    with pytest.raises(ValueError):
        parse_quiz("sorry, I cannot do that")
    with pytest.raises(ValueError):
        parse_quiz(json.dumps([{"question": "q"}]))
    with pytest.raises(ValueError):
        parse_quiz(json.dumps([{"question": "q", "options": ["A) x", "B) y"], "correct_answer": ""}]))
    with pytest.raises(ValueError):
        parse_quiz(json.dumps([{"question": "q", "options": [1, 2], "correct_answer": "A"}]))
    good = {"question": "q", "options": ["A) x", "B) y"], "correct_answer": "A"}
    assert len(parse_quiz("```json\n" + json.dumps([good, {"bad": 1}]) + "\n```")) == 1


def test_reset_and_empty_build_index():
    e = make_engine()
    e.reset()
    assert e.chunks == [] and e.metadata == [] and e.query("raft") == []
    assert e.build_index() == 0


def test_grade_is_case_insensitive():
    quiz = [{"question": "q", "options": ["A) x", "B) y"], "correct_answer": "b"}]
    assert grade(quiz, {0: "B"}) == 1


def test_chunk_validation_and_blank_query():
    e = make_engine()
    with pytest.raises(ValueError):
        e.chunk_text("hello world", chunk_size=0)
    with pytest.raises(ValueError):
        e.chunk_text("hello world", chunk_size=10, chunk_overlap=-1)
    assert e.query("   ") == []
    assert e.query("raft", top_k=0) == []


def test_offline_qa_with_word_quiz_and_parse_with_trailing_brackets():
    llm = LLMProvider()
    llm.active_provider = "offline"
    out = llm.generate_completion(
        "Answer using only the provided context.",
        "Context:\n[1]: raft uses quorum\n\nQuestion: What might appear on a quiz?",
    )
    assert "Offline mode - extractive answer" in out and "raft uses quorum" in out

    good = {"question": "q", "options": ["A) x", "B) y"], "correct_answer": "a"}
    raw = f"Quiz:\n{json.dumps([good])}\nSources: [1]"
    parsed = parse_quiz(raw)
    assert len(parsed) == 1 and parsed[0]["correct_answer"] == "A"


def test_overlap_bounds_stale_index_and_placeholder_key(monkeypatch):
    e = make_engine()
    with pytest.raises(ValueError):
        e.chunk_text("hello world", chunk_size=10, chunk_overlap=10)

    e.chunk_text("paxos consensus guarantees safety across replicas " * 3, 20, 5, "c.txt")
    hits = e.query("paxos consensus safety", top_k=1)
    assert hits and hits[0]["metadata"]["source"] == "c.txt"

    monkeypatch.setenv("GEMINI_API_KEY", "your_api_key_here")
    assert LLMProvider().active_provider == "offline"


def test_reingest_same_source_replaces_without_duplicates_and_option_prefix():
    e = make_engine()
    before = len(e.chunks)
    e.chunk_text("raft leader election updated notes " * 3, 20, 5, "a.txt")
    assert len(e.chunks) < before + 2
    assert sum(1 for m in e.metadata if m["source"] == "a.txt") == 1

    q = parse_quiz(json.dumps([{"question": "q", "options": ["A) x", "B) y"], "correct_answer": "Option b"}]))
    assert q[0]["correct_answer"] == "B" and grade(q, {0: "B) y"}) == 1


def test_offline_hashing_embedder_fallback(monkeypatch):
    monkeypatch.setenv("OFFLINE_EMBEDDER", "true")
    e = RAGEngine()
    e.chunk_text("raft consensus uses leader election and quorum votes " * 2, 20, 5, "raft.txt")
    assert e.build_index() >= 1 and e.embedder_backend == "hashing-fallback"
    hits = e.query("raft leader election", top_k=1)
    assert hits and hits[0]["metadata"]["source"] == "raft.txt"


