"""Parsing and grading helpers for the quiz feature (no Streamlit dependency)."""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List

REQUIRED_KEYS = ("question", "options", "correct_answer")


def _extract_letter(value: Any) -> str:
    text = str(value or "").strip()
    m = re.match(r"^(?:option\s+)?([A-Za-z0-9])\b", text, flags=re.IGNORECASE)
    if m:
        return m.group(1).upper()
    return text[:1].upper()


def parse_quiz(raw: str) -> List[Dict[str, Any]]:
    """Extract and validate a JSON array of MCQs from an LLM response.

    Raises ``ValueError`` if no valid questions are found.
    """
    if not isinstance(raw, str) or "[" not in raw:
        raise ValueError("response contains no JSON array")
    decoder = json.JSONDecoder()
    items = None
    last_err: json.JSONDecodeError | None = None
    idx = raw.find("[")
    while idx != -1:
        try:
            candidate, _ = decoder.raw_decode(raw, idx)
            if isinstance(candidate, list):
                items = candidate
                break
        except json.JSONDecodeError as exc:
            last_err = exc
        idx = raw.find("[", idx + 1)
    if items is None:
        raise ValueError(f"invalid JSON: {last_err}" if last_err else "response contains no JSON array")

    valid = []
    for item in items if isinstance(items, list) else []:
        if (
            isinstance(item, dict)
            and all(k in item for k in REQUIRED_KEYS)
            and isinstance(item["question"], str)
            and item["question"].strip()
            and isinstance(item["options"], list)
            and len(item["options"]) >= 2
            and all(isinstance(opt, str) and opt.strip() for opt in item["options"])
            and isinstance(item["correct_answer"], str)
            and _extract_letter(item["correct_answer"])
        ):
            valid.append(
                {
                    **item,
                    "question": item["question"].strip(),
                    "correct_answer": _extract_letter(item["correct_answer"]),
                    "explanation": str(item.get("explanation") or ""),
                    "bloom_level": str(item.get("bloom_level") or "Unspecified"),
                }
            )
    if not valid:
        raise ValueError("no well-formed questions in response")
    return valid


def grade(quiz: List[Dict[str, Any]], answers: Dict[int, str]) -> int:
    """Number of questions whose chosen option letter matches ``correct_answer``."""
    return sum(
        1
        for i, q in enumerate(quiz)
        if _extract_letter(answers.get(i, "")) == _extract_letter(q["correct_answer"]) and _extract_letter(q["correct_answer"]) != ""
    )
