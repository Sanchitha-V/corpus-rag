"""LLM access with a graceful offline fallback.

Provider order:
1. Google Gemini (if ``GEMINI_API_KEY`` is set and the ``google-genai`` SDK works).
2. Offline mode: an extractive answer built from the retrieved context, and a
   small built-in demo quiz that is only relevant to the bundled sample corpus.

No keys are hard-coded; configuration comes from the environment / ``.env``.
"""

from __future__ import annotations

import json
import logging
import os

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # python-dotenv is optional at runtime
    pass

logger = logging.getLogger(__name__)

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

DEMO_QUIZ = [
    {
        "question": "In Raft, what is the primary role of randomized election timeouts?",
        "options": [
            "A) To encrypt AppendEntries messages",
            "B) To prevent split-vote deadlocks between competing candidates",
            "C) To synchronize physical clocks across replicas",
            "D) To bypass the CAP theorem",
        ],
        "correct_answer": "B",
        "explanation": "Randomized timeouts make it likely that one candidate times out first and wins a majority.",
        "bloom_level": "Analysis",
    },
    {
        "question": "Under PACELC, what trade-off applies when there is no network partition?",
        "options": [
            "A) Consistency vs. Availability",
            "B) Latency vs. Consistency",
            "C) Durability vs. Partition tolerance",
            "D) Throughput vs. Scalability",
        ],
        "correct_answer": "B",
        "explanation": "PACELC: if Partitioned choose A or C; Else choose Latency or Consistency.",
        "bloom_level": "Comprehension",
    },
]


def _is_placeholder(value: str) -> bool:
    return not value or value.startswith("your_") or value == "MY_GEMINI_API_KEY"


class LLMProvider:
    """Thin wrapper that picks Gemini when configured, otherwise offline mode."""

    def __init__(self, model_name: str | None = None) -> None:
        self.model_name = model_name or os.getenv("GEMINI_MODEL", GEMINI_MODEL)
        self.gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
        if _is_placeholder(self.gemini_key):
            self.gemini_key = ""
        self.gemini_client = None
        self.active_provider = "offline"
        self._init_clients()

    def _init_clients(self) -> None:
        if self.gemini_key:
            try:
                from google import genai

                self.gemini_client = genai.Client(api_key=self.gemini_key)
                self.active_provider = "google_gemini"
                logger.info("LLM provider: Google Gemini (%s)", self.model_name)
                return
            except Exception as exc:  # SDK missing or bad key format
                logger.warning("Gemini initialisation failed, using offline mode: %s", exc)
        logger.info("LLM provider: offline (no usable GEMINI_API_KEY)")

    def generate_completion(self, system_instruction: str, user_prompt: str, temperature: float = 0.3) -> str:
        if self.active_provider == "google_gemini":
            try:
                response = self.gemini_client.models.generate_content(
                    model=self.model_name,
                    contents=user_prompt,
                    config={"system_instruction": system_instruction, "temperature": temperature},
                )
                text = getattr(response, "text", None)
                if text and text.strip():
                    return text
                logger.warning("Gemini returned empty response; falling back to offline mode")
            except Exception as exc:
                logger.error("Gemini call failed, falling back to offline mode: %s", exc)
        return self._offline_generate(system_instruction, user_prompt)

    @staticmethod
    def _offline_generate(system_instruction: str, user_prompt: str) -> str:
        """Deterministic fallback. Uses ``system_instruction`` to route quiz vs Q&A."""
        sys_lower = system_instruction.lower()
        if "json array" in sys_lower or "quiz" in sys_lower or "mcq" in sys_lower:
            return json.dumps(DEMO_QUIZ, indent=2)

        context = user_prompt.split("Question:")[0].replace("Context:", "").strip()
        excerpt = " ".join(context.split())[:600]
        if not excerpt:
            return "Offline mode: no context available."
        return f"[Offline mode - extractive answer, no LLM configured] Most relevant passage: {excerpt}"
