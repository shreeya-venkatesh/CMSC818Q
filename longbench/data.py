"""LongBench v2 (HF) + MCQ prompt."""

from __future__ import annotations

import os
from collections.abc import Iterator
from typing import Any

from datasets import load_dataset

from settings import HF_HOME

LONGBENCH_V2_ID = "THUDM/LongBench-v2"
LONGBENCH_V2_SPLIT = "train"
LONGBENCH_V2_TRAIN_NUM_EXAMPLES = 503


def _ensure_hf_home() -> None:
    HF_HOME.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", str(HF_HOME))


def format_mc_prompt(row: dict[str, Any]) -> str:
    ctx = (row.get("context") or "").strip()
    question = (row.get("question") or "").strip()
    return (
        "Answer the multiple-choice question using only the context.\n"
        f"Context:\n{ctx}\n\n"
        f"Question:\n{question}\n\n"
        f"Choices:\n"
        f"A) {row.get('choice_A', '')}\n"
        f"B) {row.get('choice_B', '')}\n"
        f"C) {row.get('choice_C', '')}\n"
        f"D) {row.get('choice_D', '')}"
    )


def iter_records(
    max_samples: int | None = None,
    max_context_chars: int | None = 120_000,
) -> Iterator[dict[str, Any]]:
    _ensure_hf_home()
    ds = load_dataset(LONGBENCH_V2_ID, split=LONGBENCH_V2_SPLIT)
    n = 0
    for row in ds:
        if max_samples is not None and n >= max_samples:
            return
        context = (row.get("context") or "").strip()
        if max_context_chars is not None and len(context) > max_context_chars:
            context = context[:max_context_chars]
        rec = {
            "_id": str(row.get("_id", f"lb_{n}")),
            "domain": str(row.get("domain", "")),
            "sub_domain": str(row.get("sub_domain", "")),
            "difficulty": str(row.get("difficulty", "")),
            "length": str(row.get("length", "")),
            "context": context,
            "question": str(row.get("question") or "").strip(),
            "choice_A": str(row.get("choice_A") or ""),
            "choice_B": str(row.get("choice_B") or ""),
            "choice_C": str(row.get("choice_C") or ""),
            "choice_D": str(row.get("choice_D") or ""),
            "answer": str(row.get("answer") or "A").strip(),
        }
        rec["prompt"] = format_mc_prompt(rec)
        yield rec
        n += 1
