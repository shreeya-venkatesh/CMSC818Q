"""NarrativeQA from HuggingFace."""

from __future__ import annotations

import os
from collections.abc import Iterator
from typing import Any

from datasets import load_dataset

from settings import HF_HOME

NARRATIVEQA_ID = "testzin/narrativeqa"
NARRATIVEQA_SPLIT = "test"


def _ensure_hf_home() -> None:
    HF_HOME.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", str(HF_HOME))


def _get_context(row: dict[str, Any]) -> str:
    doc = row.get("document") or {}
    if isinstance(doc, dict):
        text = doc.get("text") or ""
        if isinstance(text, str) and len(text.split()) > 1000:
            return text.strip()
        summary = doc.get("summary") or ""
        if isinstance(summary, str) and summary.strip():
            return summary.strip()
        if isinstance(text, str) and text.strip():
            return text.strip()
    for key in ("context", "story", "passage", "text"):
        v = row.get(key)
        if isinstance(v, str) and v.strip():
            return v.strip()
    return ""


def _get_question(row: dict[str, Any]) -> str:
    q = row.get("question") or {}
    if isinstance(q, dict):
        return str(q.get("text") or "").strip()
    return str(q).strip()


def _get_answer_text(row: dict[str, Any]) -> str:
    ans = row.get("answers") or row.get("answer") or []
    if isinstance(ans, list) and ans:
        first = ans[0]
        if isinstance(first, dict):
            return str(first.get("text") or "").strip()
        return str(first).strip()
    if isinstance(ans, dict):
        return str(ans.get("text") or "").strip()
    return str(ans).strip()


def format_qa_prompt(row: dict[str, Any]) -> str:
    return (
        "Answer the question based on the narrative context.\n"
        f"Context:\n{(row.get('context') or '').strip()}\n\n"
        f"Question:\n{(row.get('question') or '').strip()}\n"
    )


def iter_records(
    max_samples: int | None = None,
    split: str = NARRATIVEQA_SPLIT,
    max_context_chars: int | None = 120_000,
) -> Iterator[dict[str, Any]]:
    _ensure_hf_home()
    ds = load_dataset(NARRATIVEQA_ID, split=split)
    n = 0
    for row in ds:
        if max_samples is not None and n >= max_samples:
            return
        context = _get_context(row)
        if not context:
            continue
        if max_context_chars is not None and len(context) > max_context_chars:
            context = context[:max_context_chars]
        question = _get_question(row)
        rec = {
            "_id": str(row.get("id", f"narrativeqa_{n}")),
            "domain": "narrative",
            "context": context,
            "question": question,
            "answer_text": _get_answer_text(row),
            "split": split,
        }
        rec["prompt"] = format_qa_prompt(rec)
        yield rec
        n += 1
