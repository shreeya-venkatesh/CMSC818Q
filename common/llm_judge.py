"""LLM generation + faithfulness judge (OpenAI / Gemini / Ollama / local HF)."""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from typing import Any

try:
    from ollama import Client as OllamaClient
except ImportError:
    OllamaClient = None  # type: ignore[assignment,misc]

_local_hf_cache: dict[str, tuple[Any, Any, Any]] = {}


def _local_hf_get_model(model_id: str) -> tuple[Any, Any, Any]:
    """Load HF causal LM once per model_id (uses CUDA if available)."""
    if model_id not in _local_hf_cache:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        device = "cuda" if torch.cuda.is_available() else "cpu"
        tok = AutoTokenizer.from_pretrained(model_id)
        model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype="auto")
        model.eval()
        model.to(device)
        _local_hf_cache[model_id] = (model, tok, device)
    return _local_hf_cache[model_id]


def _local_hf_chat_completion(
    model_id: str,
    messages: list[dict[str, str]],
    temperature: float = 0.2,
    max_tokens: int = 300,
    timeout_s: int = 120,
) -> str:
    """Local Hugging Face instruct model (Transformers); GPU if available."""
    model, tok, device = _local_hf_get_model(model_id)
    import torch

    prompt = _messages_to_prompt(messages)
    inputs = tok(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            do_sample=temperature > 0,
            temperature=temperature if temperature > 0 else 1.0,
        )
    generated = out[0][inputs["input_ids"].shape[1]:]
    return tok.decode(generated, skip_special_tokens=True).strip()


def _messages_to_prompt(messages: list[dict[str, str]]) -> str:
    parts = []
    for m in messages:
        role = m.get("role", "user")
        content = m.get("content", "")
        parts.append(f"{role}:\n{content}")
    return "\n".join(parts)


def _openai_chat_completion(
    model: str,
    messages: list[dict[str, str]],
    temperature: float = 0.2,
    max_tokens: int = 300,
    timeout_s: int = 120,
) -> str:
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set.")
    base_url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    url = base_url + "/chat/completions"
    payload = json.dumps(
        {"model": model, "messages": messages, "temperature": temperature, "max_tokens": max_tokens}
    ).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8", "ignore"))
        return data["choices"][0]["message"]["content"].strip()
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"LLM request failed ({e.code}): {e.read().decode('utf-8', 'ignore')}")
    except Exception as e:
        raise RuntimeError(f"LLM request failed: {e}")


def _gemini_generate(
    model: str,
    messages: list[dict[str, str]],
    temperature: float = 0.2,
    max_tokens: int = 300,
    timeout_s: int = 120,
) -> str:
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set.")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    parts = [{"text": m.get("content", "")} for m in messages if m.get("role") == "user"]
    payload = json.dumps({"contents": [{"role": "user", "parts": parts}]}).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8", "ignore"))
        candidates = data.get("candidates")
        if not candidates:
            raise RuntimeError(f"Gemini returned no candidates: {data}")
        parts_out = candidates[0].get("content", {}).get("parts", [])
        if not parts_out:
            raise RuntimeError(f"Gemini returned empty parts: {data}")
        return "".join(p.get("text", "") for p in parts_out).strip()
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"Gemini request failed ({e.code}): {e.read().decode('utf-8', 'ignore')}")
    except Exception as e:
        raise RuntimeError(f"Gemini request failed: {e}")


def _ollama_host() -> str:
    """Ollama server URL (Python client uses OLLAMA_HOST; we also honor OLLAMA_BASE_URL)."""
    host = os.environ.get("OLLAMA_HOST", "").rstrip("/")
    if not host:
        host = os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")
    return host


def _ollama_chat_via_library(
    model: str,
    messages: list[dict[str, str]],
    temperature: float = 0.2,
    max_tokens: int = 300,
) -> str:
    """Use the official `ollama` Python package (ollama.chat-style API)."""
    if OllamaClient is None:
        raise ImportError("ollama package not installed (pip install ollama).")
    client = OllamaClient(host=_ollama_host())
    resp = client.chat(model=model, messages=messages)
    content = resp.get("message", {}).get("content", "")
    if not content:
        raise RuntimeError(f"Ollama returned empty content: {resp}")
    return content.strip()


def _ollama_chat_via_http(
    model: str,
    messages: list[dict[str, str]],
    temperature: float = 0.2,
    max_tokens: int = 300,
    timeout_s: int = 120,
) -> str:
    url = _ollama_host() + "/api/chat"
    payload = json.dumps(
        {"model": model, "messages": messages, "stream": False,
         "options": {"temperature": temperature, "num_predict": max_tokens}}
    ).encode("utf-8")
    req = urllib.request.Request(
        url, data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8", "ignore"))
        content = data.get("message", {}).get("content", "")
        if not content:
            raise RuntimeError(f"Ollama returned empty content: {data}")
        return content.strip()
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"Ollama request failed ({e.code}): {e.read().decode('utf-8', 'ignore')}")
    except Exception as e:
        raise RuntimeError(f"Ollama request failed: {e}")


def _ollama_chat_completion(
    model: str,
    messages: list[dict[str, str]],
    temperature: float = 0.2,
    max_tokens: int = 300,
    timeout_s: int = 120,
) -> str:
    """
    Prefer the official `ollama` client (GPU is used by the Ollama server).

    Falls back to HTTP if the package is missing or the client call fails.
    """
    try:
        return _ollama_chat_via_library(model, messages, temperature, max_tokens)
    except Exception:
        return _ollama_chat_via_http(model, messages, temperature, max_tokens, timeout_s)


def _chat_completion(
    provider: str,
    model: str,
    messages: list[dict[str, str]],
    temperature: float = 0.2,
    max_tokens: int = 300,
    timeout_s: int = 120,
) -> str:
    if provider == "openai":
        return _openai_chat_completion(model, messages, temperature, max_tokens, timeout_s)
    if provider == "gemini":
        return _gemini_generate(model, messages, temperature, max_tokens, timeout_s)
    if provider == "ollama":
        return _ollama_chat_completion(model, messages, temperature, max_tokens, timeout_s)
    # Default: local HF
    return _local_hf_chat_completion(model, messages, temperature, max_tokens, timeout_s)


def build_generation_messages(messages: list[dict[str, Any]]) -> list[dict[str, str]]:
    """
    Keep conversation up to and including the last user message.
    The model should generate the assistant answer for that last query.
    """
    out = []
    for m in messages:
        role = m.get("role", "user")
        content = m.get("content", "")
        out.append({"role": role, "content": content})
        if role == "user":
            last_user_idx = len(out) - 1
    # Trim everything after the last user message
    out = out[: last_user_idx + 1]
    if not out or out[-1]["role"] != "user":
        out.append({"role": "user", "content": "Please provide a concise answer."})
    return out


def generate_answer_for_context(
    provider: str,
    model: str,
    messages: list[dict[str, str]],
) -> str:
    return _chat_completion(provider, model, messages)


def judge_faithfulness_1_to_5(
    judge_model: str,
    prompt_context: str,
    reference_answer: str,
    candidate_answer: str,
) -> tuple[int, str]:
    """
    Score how faithful candidate is to reference (1-5), where 5 is most faithful.
    Returns (score, raw_judge_text).
    """
    user_msg = (
        f"Reference answer:\n{reference_answer}"
        f"\n\nCandidate answer:\n{candidate_answer}"
        f"\n\nContext:\n{prompt_context[:2000]}"
        "\n\nRate the faithfulness of the candidate answer to the reference on a scale of 1 to 5."
        "\nRespond with 'Score: X' where X is 1-5."
    )
    messages = [
        {"role": "system", "content": "You are a strict evaluation judge."},
        {"role": "user", "content": user_msg},
    ]
    raw = _local_hf_chat_completion(judge_model, messages)
    m = re.search(r"score\s*:\s*([1-5])", raw, re.IGNORECASE)
    if not m:
        m = re.search(r"\b([1-5])\b", raw)
    score = int(m.group(1)) if m else 3
    return score, raw
