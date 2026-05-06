"""GSM8K (HF) + math prompt."""

from __future__ import annotations

import os
import re
from collections.abc import Iterator
from typing import Any

from datasets import load_dataset

from settings import HF_HOME

GSM8K_ID = "openai/gsm8k"
GSM8K_CONFIG = "main"
GSM8K_SPLIT = "train"
GSM8K_TRAIN_NUM_EXAMPLES = 7473


def _ensure_hf_home() -> None:
    HF_HOME.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", str(HF_HOME))


def extract_gsm8k_final_answer(raw_answer: str) -> str:
    m = re.search(r"####\s*([^\n]+)", raw_answer)
    if m:
        val = re.sub(r",", "", m.group(1).strip())
        num = re.search(r"-?\d+(?:\.\d+)?", val)
        return num.group(0) if num else val
    num = re.search(r"-?\d+(?:\.\d+)?", raw_answer)
    return num.group(0) if num else raw_answer.strip()


def format_qa_prompt(row: dict[str, Any]) -> str:
    ctx = (row.get("context") or "").strip()
    question = (row.get("question") or "").strip()
    base = "Solve the following math problem.\nShow concise reasoning, then give the final answer clearly.\n\n"
    if ctx:
        return base + f"Problem:\n{question}\n\nContext:\n{ctx}\n"
    return base + f"Problem:\n{question}\n"


def iter_records(
    max_samples: int | None = None,
    split: str = GSM8K_SPLIT,
    max_context_chars: int | None = 120_000,
) -> Iterator[dict[str, Any]]:
    _ensure_hf_home()
    ds = load_dataset(GSM8K_ID, GSM8K_CONFIG, split=split)
    n = 0
    for row in ds:
        if max_samples is not None and n >= max_samples:
            return
        question = (row.get("question") or "").strip()
        answer = (row.get("answer") or "").strip()
        rec = {
            "_id": f"gsm8k_{n}",
            "domain": "math",
            "context": "",
            "question": question,
            "answer_text": extract_gsm8k_final_answer(answer),
            "split": split,
        }
        rec["prompt"] = format_qa_prompt(rec)
        yield rec
        n += 1
