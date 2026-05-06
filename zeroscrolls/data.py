"""ZeroSCROLLS helper loaders."""

from __future__ import annotations

import json
import os
import zipfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from datasets import load_dataset
from huggingface_hub import hf_hub_download

from settings import HF_HOME

_REPO = "tau/zero_scrolls"
_DEFAULT_SPLIT = "all"
_GOVREPORT_ID = "ccdv/govreport-summarization"


def _ensure_hf_home() -> None:
    HF_HOME.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", str(HF_HOME))


def _iter_jsonl_from_zip(zip_name: str, inner_name: str) -> Iterator[dict[str, Any]]:
    path = hf_hub_download(repo_id=_REPO, filename=zip_name, repo_type="dataset")
    with zipfile.ZipFile(path) as zf:
        with zf.open(inner_name) as f:
            for line in f:
                obj = json.loads(line.decode("utf-8"))
                yield obj.get("dataset") or obj


def _split_input(item: dict[str, Any]) -> tuple[str, str]:
    raw = item.get("input", "")
    qs = item.get("query_start_index")
    qe = item.get("query_end_index")
    ds = item.get("document_start_index")
    de = item.get("document_end_index")
    if all(x is not None for x in (qs, qe, ds, de)):
        query = raw[qs:qe].strip()
        doc = raw[ds:de].strip()
    else:
        query = ""
        doc = raw.strip()
    return doc, query


def format_qa_prompt(row: dict[str, Any]) -> str:
    return (
        "Answer the query from the document.\n"
        f"Document:\n{(row.get('context') or '').strip()}\n\n"
        f"Query:\n{(row.get('question') or '').strip()}\n"
    )


def iter_govreport_records(
    max_samples: int | None = None,
    split: str = _DEFAULT_SPLIT,
    max_context_chars: int | None = 120_000,
) -> Iterator[dict[str, Any]]:
    _ensure_hf_home()
    if split == "all":
        ds_dict = load_dataset(_GOVREPORT_ID)
        streams = [ds_dict[k] for k in ("train", "validation", "test") if k in ds_dict]
    else:
        streams = [load_dataset(_GOVREPORT_ID, split=split)]

    n = 0
    for ds in streams:
        for row in ds:
            if max_samples is not None and n >= max_samples:
                return
            report = (row.get("report") or "").strip()
            if max_context_chars is not None and len(report) > max_context_chars:
                report = report[:max_context_chars]
            rec = {
                "_id": str(row.get("id", f"govreport_{n}")),
                "domain": "zero_scrolls_govreport",
                "context": report,
                "question": "Summarize the report.",
                "answer_text": (row.get("summary") or "").strip(),
                "split": split,
            }
            rec["prompt"] = format_qa_prompt(rec)
            yield rec
            n += 1


def iter_qasper_records(
    max_samples: int | None = None,
    split: str = _DEFAULT_SPLIT,
    max_context_chars: int | None = 120_000,
) -> Iterator[dict[str, Any]]:
    """ZeroSCROLLS Qasper subset (via zip download from HF Hub)."""
    _ensure_hf_home()
    if split == "all":
        sub_splits = ["validation"]
    else:
        sub_splits = [split]

    n = 0
    for sub in sub_splits:
        zip_name = "qasper.zip"
        inner_name = f"qasper/{sub}.jsonl"
        try:
            for item in _iter_jsonl_from_zip(zip_name, inner_name):
                if max_samples is not None and n >= max_samples:
                    return
                doc, query = _split_input(item)
                if max_context_chars is not None and len(doc) > max_context_chars:
                    doc = doc[:max_context_chars]
                rec = {
                    "_id": str(item.get("id", f"qasper_{n}")),
                    "domain": "zero_scrolls_qasper",
                    "context": doc,
                    "question": query or "Answer the question using the paper.",
                    "answer_text": str(item.get("output") or "").strip(),
                    "split": sub,
                }
                rec["prompt"] = format_qa_prompt(rec)
                yield rec
                n += 1
        except Exception:
            return
