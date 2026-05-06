"""UltraChat (HF) loader."""

from __future__ import annotations

import os
from collections.abc import Iterator
from typing import Any

from datasets import load_dataset

from settings import HF_HOME

ULTRACHAT_ID = "HuggingFaceH4/ultrachat_200k"
DEFAULT_SPLIT = "train_sft"
ULTRACHAT_TRAIN_SFT_NUM_EXAMPLES = 207_865


def _ensure_hf_home() -> None:
    HF_HOME.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", str(HF_HOME))


def format_messages_as_history(messages: list[dict[str, Any]]) -> str:
    parts = []
    for m in messages:
        role = m.get("role", "user")
        content = m.get("content", "")
        parts.append(f"{role}:\n{content}")
    return "\n".join(parts)


def truncate_messages_to_char_budget(
    messages: list[dict[str, Any]], max_chars: int | None
) -> list[dict[str, Any]]:
    if max_chars is None:
        return messages
    total = 0
    kept = []
    for m in messages:
        chunk = len(m.get("content", ""))
        if total + chunk > max_chars and kept:
            break
        kept.append(m)
        total += chunk
    return kept


def iter_records(
    max_samples: int | None = None,
    split: str = DEFAULT_SPLIT,
    max_history_chars: int | None = 120_000,
) -> Iterator[dict[str, Any]]:
    _ensure_hf_home()
    ds = load_dataset(ULTRACHAT_ID, split=split)
    n = 0
    for row in ds:
        if max_samples is not None and n >= max_samples:
            return
        messages = row.get("messages") or []
        messages = truncate_messages_to_char_budget(messages, max_history_chars)
        if len(messages) < 2:
            continue
        rec = {
            "prompt_id": str(row.get("prompt_id", f"uc_{n}")),
            "messages": messages,
            "split": split,
            "prompt": format_messages_as_history(messages),
        }
        yield rec
        n += 1
