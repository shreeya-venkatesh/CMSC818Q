"""HotpotQA (HF) open-QA adapter."""

from __future__ import annotations

import os
from collections.abc import Iterator
from typing import Any

from datasets import load_dataset

from settings import HF_HOME

HOTPOT_ID = "hotpotqa/hotpot_qa"
HOTPOT_CONFIG = "distractor"
HOTPOT_SPLIT = "all"
HOTPOT_VALIDATION_EXAMPLES = 7405


def _ensure_hf_home() -> None:
    HF_HOME.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", str(HF_HOME))


def _flatten_context(ctx: dict[str, Any]) -> str:
    titles = ctx.get("title") or []
    sent_lists = ctx.get("sentences") or []
    parts: list[str] = []
    for i, sents in enumerate(sent_lists):
        title = str(titles[i]) if i < len(titles) else ""
        block = " ".join(str(s).strip() for s in (sents or []) if str(s).strip())
        if not block:
            continue
        parts.append(f"{title}: {block}" if title else block)
    return "\n\n".join(parts).strip()


def format_qa_prompt(row: dict[str, Any]) -> str:
    return (
        "Answer the question using the provided context.\n"
        f"Context:\n{(row.get('context') or '').strip()}\n\n"
        f"Question:\n{(row.get('question') or '').strip()}\n"
    )


def iter_records(
    max_samples: int | None = None,
    split: str = HOTPOT_SPLIT,
    max_context_chars: int | None = 120_000,
) -> Iterator[dict[str, Any]]:
    _ensure_hf_home()
    if split == "all":
        ds_dict = load_dataset(HOTPOT_ID, HOTPOT_CONFIG)
        streams = [ds_dict[k] for k in ("train", "validation") if k in ds_dict]
    else:
        streams = [load_dataset(HOTPOT_ID, HOTPOT_CONFIG, split=split)]

    n = 0
    for ds in streams:
        for row in ds:
            if max_samples is not None and n >= max_samples:
                return
            context = _flatten_context(row.get("context") or {})
            if max_context_chars is not None and len(context) > max_context_chars:
                context = context[:max_context_chars]
            question = (row.get("question") or "").strip()
            rec = {
                "_id": str(row.get("id", f"hotpotqa_{n}")),
                "domain": f"hotpotqa_{row.get('type', 'qa')}",
                "context": context,
                "question": question,
                "answer_text": (row.get("answer") or "").strip(),
                "split": split,
            }
            rec["prompt"] = format_qa_prompt(rec)
            yield rec
            n += 1
