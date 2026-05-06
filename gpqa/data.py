"""GPQA (HF) + MCQ prompt."""

from __future__ import annotations

import os
from collections.abc import Iterator
from typing import Any

from datasets import load_dataset

from common.phase1 import normalize_answer_letter
from settings import HF_HOME

GPQA_ID = "math-ai/gpqa"
GPQA_CONFIG_CANDIDATES = ("default", "gpqa_extended", "gpqa_main", "gpqa_diamond")
GPQA_SPLIT = "test"


def _ensure_hf_home() -> None:
    HF_HOME.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", str(HF_HOME))


def _load_gpqa(split: str) -> Any:
    for config in GPQA_CONFIG_CANDIDATES:
        try:
            return load_dataset(GPQA_ID, config, split=split)
        except Exception:
            continue
    raise RuntimeError(f"Could not load {GPQA_ID} with any config in {GPQA_CONFIG_CANDIDATES}.")


def _pick_choice(row: dict[str, Any], idx: int, fallback_key: str) -> str:
    choices = row.get("choices")
    if isinstance(choices, list) and idx < len(choices):
        return str(choices[idx])
    return str(row.get(fallback_key, ""))


def _answer_letter(row: dict[str, Any]) -> str:
    ans = row.get("answer")
    if isinstance(ans, int) and 0 <= ans < 4:
        return "ABCD"[ans]
    if isinstance(ans, str) and ans.strip().upper() in ("A", "B", "C", "D"):
        return ans.strip().upper()
    correct = str(row.get("correct_answer", "")).strip()
    for letter in "ABCD":
        if row.get(f"choice_{letter}", "").strip() == correct:
            return letter
    return normalize_answer_letter(ans) if ans else "A"


def format_mc_prompt(row: dict[str, Any]) -> str:
    return (
        "Answer the multiple-choice question using scientific reasoning.\n"
        f"Question:\n{row.get('question', '').strip()}\n\n"
        f"Choices:\n"
        f"A) {row.get('choice_A', '')}\n"
        f"B) {row.get('choice_B', '')}\n"
        f"C) {row.get('choice_C', '')}\n"
        f"D) {row.get('choice_D', '')}"
    )


def iter_records(
    max_samples: int | None = None,
    split: str = GPQA_SPLIT,
    max_context_chars: int | None = 120_000,
) -> Iterator[dict[str, Any]]:
    _ensure_hf_home()
    ds = _load_gpqa(split)
    n = 0
    for row in ds:
        if max_samples is not None and n >= max_samples:
            return
        question = str(row.get("Question") or row.get("question") or "").strip()
        correct = str(row.get("Correct Answer") or row.get("correct_answer") or "").strip()
        wrong1 = str(row.get("Incorrect Answer 1") or _pick_choice(row, 1, "choice_B") or "").strip()
        wrong2 = str(row.get("Incorrect Answer 2") or _pick_choice(row, 2, "choice_C") or "").strip()
        wrong3 = str(row.get("Incorrect Answer 3") or _pick_choice(row, 3, "choice_D") or "").strip()
        rec = {
            "_id": str(row.get("id", f"gpqa_{n}")),
            "domain": "science",
            "context": "",
            "question": question,
            "choice_A": correct,
            "choice_B": wrong1,
            "choice_C": wrong2,
            "choice_D": wrong3,
            "answer": "A",
        }
        rec["prompt"] = format_mc_prompt(rec)
        yield rec
        n += 1
