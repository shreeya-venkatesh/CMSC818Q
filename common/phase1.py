"""Phase 1: query-conditioned pruning + MCQ helpers."""

from __future__ import annotations

import re
from typing import Any

import numpy as np

_model_cache: dict[str, Any] = {}


def _resolve_device(model_device: str) -> str:
    if model_device != "auto":
        return model_device
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


def get_embedding_model(model_name: str, model_device: str) -> Any:
    key = f"{model_name}::{model_device}"
    if key not in _model_cache:
        from sentence_transformers import SentenceTransformer
        device = _resolve_device(model_device)
        _model_cache[key] = SentenceTransformer(model_name, device=device)
    return _model_cache[key]


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    denom = (np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)


def split_text_into_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+|\n+", text.strip())
    return [p.strip() for p in parts if p.strip()]


def prune_sentences_by_query(
    text: str,
    query: str,
    similarity_threshold: float = 0.35,
    keep_first_n: int = 1,
    keep_last_n: int = 1,
    model_name: str = "all-MiniLM-L6-v2",
    model_device: str = "auto",
) -> tuple[str, dict[str, int | float]]:
    sents = split_text_into_sentences(text)
    n = len(sents)
    if n == 0:
        return text, {"n_sentences": 0, "n_kept": 0}

    model = get_embedding_model(model_name, model_device)
    query_emb = model.encode(query, convert_to_numpy=True)
    sent_embs = model.encode(sents, convert_to_numpy=True)

    kept = []
    for i, (sent, emb) in enumerate(zip(sents, sent_embs)):
        if i < keep_first_n or i >= n - keep_last_n:
            kept.append(sent)
        elif cosine_similarity(query_emb, emb) >= similarity_threshold:
            kept.append(sent)

    pruned = " ".join(kept).strip()
    return pruned, {"n_sentences": n, "n_kept": len(kept)}


def prune_messages_by_query(
    messages: list[dict[str, Any]],
    similarity_threshold: float = 0.35,
    keep_first_prior: int = 1,
    model_name: str = "all-MiniLM-L6-v2",
    model_device: str = "auto",
) -> tuple[list[dict[str, Any]], dict[str, int | float]]:
    # Separate the final user message (query) from the prior turns.
    prior = [m for m in messages if m.get("role") == "user"][:-1]
    last_user = next(
        (m for m in reversed(messages) if m.get("role") == "user"), None
    )
    if not prior or last_user is None:
        return messages, {"n_turns": len(messages), "n_prior_dropped": 0}

    query_text = last_user.get("content", "")
    model = get_embedding_model(model_name, model_device)
    query_emb = model.encode(query_text, convert_to_numpy=True)

    kept_prior = []
    dropped = 0
    for i, msg in enumerate(prior):
        content = msg.get("content") or ""
        if not content.strip():
            content = f"EMPTY_{i}"
        emb = model.encode(f"{msg.get('role', 'user')}: {content}", convert_to_numpy=True)
        if i < keep_first_prior or cosine_similarity(query_emb, emb) >= similarity_threshold:
            kept_prior.append(msg)
        else:
            dropped += 1

    # Reassemble: kept prior turns + last user message
    other = [m for m in messages if m not in prior and m is not last_user]
    result = other + kept_prior + [last_user]
    return result, {"n_turns": len(messages), "n_prior_dropped": dropped}


def predict_mcq_letter_embedding(
    context: str,
    question: str,
    choices: dict[str, str],
    model_name: str = "all-MiniLM-L6-v2",
    model_device: str = "auto",
) -> str:
    """Pick the best MCQ choice using embedding similarity."""
    model = get_embedding_model(model_name, model_device)
    query = f"Question: {question}\nContext: {context}"
    query_emb = model.encode(query, convert_to_numpy=True)
    best_letter = "A"
    best_score = -1.0
    for letter in "ABCD":
        choice_text = choices.get(letter, "")
        if not choice_text:
            continue
        emb = model.encode(choice_text, convert_to_numpy=True)
        score = cosine_similarity(query_emb, emb)
        if score > best_score:
            best_score = score
            best_letter = letter
    return best_letter


def normalize_answer_letter(value: Any) -> str:
    s = str(value).strip().upper()
    if s in ("A", "B", "C", "D"):
        return s
    m = re.search(r"\b([ABCD])\b", s)
    return m.group(1) if m else "A"
