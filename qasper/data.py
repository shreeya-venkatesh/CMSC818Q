"""Qasper adapter (official allenai/qasper only)."""

from __future__ import annotations

import os
from collections.abc import Iterator
from typing import Any

from datasets import load_dataset

from settings import HF_HOME

QASPER_ID = "allenai/qasper"
QASPER_SPLIT = "all"
QASPER_PARQUET_REVISION = "refs/convert/parquet"


def _ensure_hf_home() -> None:
    HF_HOME.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", str(HF_HOME))


def _flatten_full_text(full_text: Any) -> str:
    if not isinstance(full_text, dict):
        return ""
    sections = full_text.get("section_name") or []
    paragraphs = full_text.get("paragraphs") or []
    blocks: list[str] = []
    for i, paras in enumerate(paragraphs):
        sec = str(sections[i]) if i < len(sections) else ""
        joined = "\n".join(str(p).strip() for p in (paras or []) if str(p).strip())
        if joined:
            blocks.append(f"{sec}\n{joined}" if sec else joined)
    return "\n\n".join(blocks).strip()


def _pick_question_and_answer(qas: Any, idx: int) -> tuple[str, str]:
    if not isinstance(qas, dict):
        return "", ""
    questions = qas.get("question") or []
    answers = qas.get("answers") or []
    q = str(questions[idx]).strip() if idx < len(questions) else ""
    a = ""
    if idx < len(answers) and isinstance(answers[idx], dict):
        ans_block = answers[idx].get("answer")
        if isinstance(ans_block, list) and ans_block and isinstance(ans_block[0], dict):
            a = str(ans_block[0].get("free_form_answer") or "").strip()
    return q, a


def format_qa_prompt(row: dict[str, Any]) -> str:
    return (
        "Answer the question using the scientific paper text.\n"
        f"Paper:\n{(row.get('context') or '').strip()}\n\n"
        f"Question:\n{(row.get('question') or '').strip()}\n"
    )


def _load_streams(split: str):
    try:
        if split == "all":
            ds_dict = load_dataset(QASPER_ID, revision=QASPER_PARQUET_REVISION)
            return [ds_dict[k] for k in ("train", "validation", "test") if k in ds_dict]
        return [load_dataset(QASPER_ID, split=split, revision=QASPER_PARQUET_REVISION)]
    except Exception:
        if split == "all":
            ds_dict = load_dataset(QASPER_ID)
            return [ds_dict[k] for k in ("train", "validation", "test") if k in ds_dict]
        return [load_dataset(QASPER_ID, split=split)]


def iter_records(
    max_samples: int | None = None,
    split: str = QASPER_SPLIT,
    max_context_chars: int | None = 120_000,
) -> Iterator[dict[str, Any]]:
    _ensure_hf_home()
    streams = _load_streams(split)

    n = 0
    for ds in streams:
        for row in ds:
            if max_samples is not None and n >= max_samples:
                return
            full = _flatten_full_text(row.get("full_text"))
            if max_context_chars is not None and len(full) > max_context_chars:
                full = full[:max_context_chars]
            qas = row.get("qas") or {}
            questions = qas.get("question") if isinstance(qas, dict) else []
            if not isinstance(questions, list) or len(questions) == 0:
                continue
            q, a = _pick_question_and_answer(qas, 0)
            rec = {
                "_id": str(row.get("id", f"qasper_{n}")),
                "domain": "qasper",
                "context": full,
                "question": q,
                "answer_text": a,
                "split": split,
            }
            rec["prompt"] = format_qa_prompt(rec)
            yield rec
            n += 1
