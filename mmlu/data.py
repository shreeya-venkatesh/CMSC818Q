"""MMLU (HF) + MCQ prompt."""

from __future__ import annotations

import os
from collections.abc import Iterator
from typing import Any

from datasets import load_dataset

from common.phase1 import normalize_answer_letter
from settings import HF_HOME

MMLU_ID = "cais/mmlu"
MMLU_CONFIG = "all"
MMLU_SPLIT = "test"


def _ensure_hf_home() -> None:
    HF_HOME.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", str(HF_HOME))


def _as_letter(answer: Any) -> str:
    if isinstance(answer, int) and 0 <= answer < 4:
        return "ABCD"[answer]
    return normalize_answer_letter(str(answer))


def format_mc_prompt(row: dict[str, Any]) -> str:
    return (
        "Answer the multiple-choice question.\n"
        f"Question:\n{row.get('question', '').strip()}\n\n"
        f"Choices:\n"
        f"A) {row.get('choice_A', '')}\n"
        f"B) {row.get('choice_B', '')}\n"
        f"C) {row.get('choice_C', '')}\n"
        f"D) {row.get('choice_D', '')}"
    )


def iter_records(
    max_samples: int | None = None,
    split: str = MMLU_SPLIT,
    max_context_chars: int | None = 120_000,
) -> Iterator[dict[str, Any]]:
    _ensure_hf_home()
    ds = load_dataset(MMLU_ID, MMLU_CONFIG, split=split)
    n = 0
    for row in ds:
        if max_samples is not None and n >= max_samples:
            return
        choices = row.get("choices") or ["", "", "", ""]
        rec = {
            "_id": f"mmlu_{n}",
            "domain": str(row.get("subject", "mmlu")),
            "context": "",
            "question": str(row.get("question") or "").strip(),
            "choice_A": str(choices[0]) if len(choices) > 0 else "",
            "choice_B": str(choices[1]) if len(choices) > 1 else "",
            "choice_C": str(choices[2]) if len(choices) > 2 else "",
            "choice_D": str(choices[3]) if len(choices) > 3 else "",
            "answer": _as_letter(row.get("answer")),
        }
        rec["prompt"] = format_mc_prompt(rec)
        yield rec
        n += 1
