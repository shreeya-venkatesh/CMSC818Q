"""Phase 2: U-shape head/tail + surprisal middle pruning (after phase 1)."""

from __future__ import annotations

import math
from typing import Any, Literal

from common.phase1 import split_text_into_sentences

MiddleFilter = Literal["surprisal"]

_gpt2_bundle: dict[str, Any] = {}


def _u_shaped_middle_indices(
    n: int, head_frac: float, tail_frac: float
) -> tuple[set[int], list[int]]:
    """Return (protected_indices, middle_indices) for positions 0..n-1."""
    if n <= 0:
        return set(), []
    n_h = max(1, math.ceil(n * head_frac))
    n_t = max(1, math.ceil(n * tail_frac))
    if n_h + n_t >= n:
        return set(range(n)), []
    protected = set(range(0, n_h)) | set(range(n - n_t, n))
    middle = [i for i in range(n) if i not in protected]
    return protected, middle


def _get_distilgpt2(device: str) -> tuple[Any, Any]:
    key = f"gpt2::{device}"
    if key not in _gpt2_bundle:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        import torch
        tok = AutoTokenizer.from_pretrained("distilgpt2")
        model = AutoModelForCausalLM.from_pretrained("distilgpt2")
        model.eval()
        model.to(device)
        _gpt2_bundle[key] = (model, tok)
    return _gpt2_bundle[key]


def _sentence_blandness_loss(sentence: str, device: str) -> float:
    """Average LM loss (lower = more predictable / 'bland')."""
    s = sentence.strip()
    if len(s) < 3:
        return 0.0
    import torch

    model, tok = _get_distilgpt2(device)
    enc = tok(s, return_tensors="pt", truncation=True, max_length=256)
    enc = {k: v.to(device) for k, v in enc.items()}
    with torch.no_grad():
        out = model(**enc, labels=enc["input_ids"])
    return float(out.loss.item())


def prune_middle_sentences(
    text: str,
    *,
    middle_filter: MiddleFilter,
    head_frac: float,
    tail_frac: float,
    middle_drop_quantile: float,
    lm_device: str,
) -> tuple[str, dict[str, int | float]]:
    """LongBench-style: operate on one context string."""
    sents = split_text_into_sentences(text)
    n = len(sents)
    if n <= 2:
        return " ".join(sents).strip(), {"n_units": n, "n_middle": 0, "n_middle_dropped": 0}

    protected, middle = _u_shaped_middle_indices(n, head_frac, tail_frac)
    if not middle:
        return " ".join(sents).strip(), {"n_units": n, "n_middle": 0, "n_middle_dropped": 0}

    drop_set: set[int] = set()
    losses = [_sentence_blandness_loss(sents[i], lm_device) for i in middle]
    order = sorted(range(len(middle)), key=lambda k: losses[k])
    n_drop = min(
        max(0, len(middle) - 1),
        int(math.ceil(len(middle) * middle_drop_quantile)),
    )
    for k in order[:n_drop]:
        drop_set.add(middle[k])

    kept = [s for i, s in enumerate(sents) if i not in drop_set]
    return " ".join(kept).strip(), {
        "n_units": n,
        "n_middle": len(middle),
        "n_middle_dropped": len(drop_set),
    }


def prune_prior_turns_phase2(
    messages: list[dict[str, Any]],
    *,
    middle_filter: MiddleFilter,
    head_frac: float,
    tail_frac: float,
    middle_drop_quantile: float,
    lm_device: str,
) -> tuple[list[dict[str, Any]], dict[str, int | float]]:
    """UltraChat: drop whole prior turns only in the U-shaped middle region."""
    prior = [m for m in messages if m.get("role") == "user"][:-1]
    n = len(prior)
    if n == 0:
        return messages, {"n_units": 0, "n_middle": 0, "n_middle_dropped": 0}

    protected, middle = _u_shaped_middle_indices(n, head_frac, tail_frac)
    if not middle:
        return messages, {"n_units": n, "n_middle": 0, "n_middle_dropped": 0}

    drop_set: set[int] = set()
    losses = [
        _sentence_blandness_loss(
            f"{prior[i].get('role', 'user')}: {prior[i].get('content', '')}",
            lm_device,
        )
        for i in middle
    ]
    order = sorted(range(len(middle)), key=lambda k: losses[k])
    n_drop = min(
        max(0, len(middle) - 1),
        int(math.ceil(len(middle) * middle_drop_quantile)),
    )
    for k in order[:n_drop]:
        drop_set.add(middle[k])

    drop_msgs = {prior[i] for i in drop_set}
    result = [m for m in messages if m not in drop_msgs]
    return result, {
        "n_units": n,
        "n_middle": len(middle),
        "n_middle_dropped": len(drop_set),
    }
