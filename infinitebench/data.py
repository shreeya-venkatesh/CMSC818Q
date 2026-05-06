"""InfiniteBench adapters (HF parquet mirror)."""

from __future__ import annotations

import os
import re
from collections.abc import Iterator
from typing import Any

from datasets import load_dataset

from settings import HF_HOME

IB_ID = "MaxJeblick/InfiniteBench"
IB_SPLIT = "test"
IB_COUNTS = {"code_debug": 394, "math_find": 350}


def _ensure_hf_home() -> None:
    HF_HOME.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", str(HF_HOME))


def pbar_total_for(config: str, max_samples: int | None) -> int:
    base = IB_COUNTS.get(config, 0)
    if max_samples is not None and max_samples > 0:
        return min(base, max_samples)
    return base


def _extract_answer(a: Any) -> str:
    if isinstance(a, list):
        return str(a[0]) if a else ""
    return str(a).strip()


def _parse_code_debug_choices(question: str) -> tuple[str, dict[str, str]]:
    """Split 'Options:' block from question and return (clean_question, choices)."""
    choices: dict[str, str] = {}
    if "Options:" not in question:
        return question.strip(), choices
    parts = question.split("Options:", 1)
    q_part = parts[0].strip()
    opts_block = parts[1].strip()
    for line in opts_block.splitlines():
        m = re.match(r"\s*([ABCD])\.\s*(.*)\s*$", line)
        if m:
            choices[m.group(1)] = m.group(2).strip()
    return q_part, choices


def format_mc_prompt(row: dict[str, Any]) -> str:
    return (
        "Answer the multiple-choice question using only the context.\n"
        f"Context:\n{(row.get('context') or '').strip()}\n\n"
        f"Question:\n{(row.get('question') or '').strip()}\n\n"
        f"Choices:\n"
        f"A) {row.get('choice_A', '')}\n"
        f"B) {row.get('choice_B', '')}\n"
        f"C) {row.get('choice_C', '')}\n"
        f"D) {row.get('choice_D', '')}"
    )


def format_qa_prompt(row: dict[str, Any]) -> str:
    return (
        "Answer using only the context.\n"
        f"Context:\n{(row.get('context') or '').strip()}\n\n"
        f"Question:\n{(row.get('question') or '').strip()}\n"
    )


def iter_code_debug_records(
    max_samples: int | None = None,
    max_context_chars: int | None = 800_000,
) -> Iterator[dict[str, Any]]:
    _ensure_hf_home()
    ds = load_dataset(IB_ID, "code_debug", split=IB_SPLIT)
    n = 0
    for row in ds:
        if max_samples is not None and n >= max_samples:
            return
        context = (row.get("context") or "").strip()
        if max_context_chars is not None and len(context) > max_context_chars:
            context = context[:max_context_chars]
        question_raw = (row.get("question") or "").strip()
        q_text, choices = _parse_code_debug_choices(question_raw)
        answer_raw = _extract_answer(row.get("answer"))
        rec = {
            "_id": f"ib_code_debug_{n}",
            "domain": "infinitebench_code_debug",
            "context": context,
            "question": q_text,
            "choice_A": choices.get("A", ""),
            "choice_B": choices.get("B", ""),
            "choice_C": choices.get("C", ""),
            "choice_D": choices.get("D", ""),
            "answer": answer_raw,
            "split": IB_SPLIT,
        }
        rec["prompt"] = format_mc_prompt(rec)
        yield rec
        n += 1


def iter_math_find_records(
    max_samples: int | None = None,
    max_context_chars: int | None = 200_000,
) -> Iterator[dict[str, Any]]:
    _ensure_hf_home()
    ds = load_dataset(IB_ID, "math_find", split=IB_SPLIT)
    n = 0
    for row in ds:
        if max_samples is not None and n >= max_samples:
            return
        context = (row.get("context") or "").strip()
        if max_context_chars is not None and len(context) > max_context_chars:
            context = context[:max_context_chars]
        rec = {
            "_id": f"ib_math_find_{n}",
            "domain": "infinitebench_math_find",
            "context": context,
            "question": (row.get("question") or "").strip(),
            "answer_text": _extract_answer(row.get("answer")),
            "split": IB_SPLIT,
        }
        rec["prompt"] = format_qa_prompt(rec)
        yield rec
        n += 1
