"""Pipeline runner: baseline / phase1 / phase2 experiments across all datasets."""

from __future__ import annotations

import argparse
import math
import random
import re
import sys
import time
from datetime import datetime

import numpy as np
import pandas as pd
from tqdm import tqdm

from common.llm_judge import generate_answer_for_context, judge_faithfulness_1_to_5
from common.phase1 import (
    cosine_similarity,
    get_embedding_model,
    normalize_answer_letter,
    predict_mcq_letter_embedding,
    prune_messages_by_query,
    prune_sentences_by_query,
    split_text_into_sentences,
)
from common.phase2 import prune_middle_sentences, prune_prior_turns_phase2
from common.tokens import count_tokens

from longbench.data import (
    LONGBENCH_V2_TRAIN_NUM_EXAMPLES,
    format_mc_prompt as format_longbench_prompt,
    iter_records as iter_longbench,
)
from hotpotqa.data import (
    HOTPOT_VALIDATION_EXAMPLES,
    format_qa_prompt as format_hotpotqa_prompt,
    iter_records as iter_hotpotqa,
)
from infinitebench.data import (
    format_mc_prompt as format_infinitebench_mc_prompt,
    format_qa_prompt as format_infinitebench_qa_prompt,
    iter_code_debug_records,
    iter_math_find_records,
    pbar_total_for,
)
from qasper.data import (
    format_qa_prompt as format_qasper_prompt,
    iter_records as iter_qasper,
)
from zeroscrolls.data import (
    format_qa_prompt as format_zeroscrolls_prompt,
    iter_govreport_records,
)
from gpqa.data import (
    format_mc_prompt as format_gpqa_prompt,
    iter_records as iter_gpqa,
)
from gsm8k.data import (
    GSM8K_TRAIN_NUM_EXAMPLES,
    extract_gsm8k_final_answer,
    format_qa_prompt as format_gsm8k_prompt,
    iter_records as iter_gsm8k,
)
from mmlu.data import (
    format_mc_prompt as format_mmlu_prompt,
    iter_records as iter_mmlu,
)
from narrativeqa.data import (
    format_qa_prompt as format_narrativeqa_prompt,
    iter_records as iter_narrativeqa,
)
from ultrachat.data import (
    DEFAULT_SPLIT,
    ULTRACHAT_TRAIN_SFT_NUM_EXAMPLES,
    format_messages_as_history,
    iter_records as iter_ultrachat,
)
import settings
from settings import (
    ENCODING_NAME,
    GPQA_RESULTS_DIR,
    GSM8K_RESULTS_DIR,
    LONGBENCH_RESULTS_DIR,
    MMLU_RESULTS_DIR,
    NARRATIVEQA_RESULTS_DIR,
    HOTPOTQA_RESULTS_DIR,
    INFINITEBENCH_RESULTS_DIR,
    ZEROSCROLLS_RESULTS_DIR,
    QASPER_RESULTS_DIR,
    ULTRACHAT_RESULTS_DIR,
    USD_PER_MILLION_INPUT_TOKENS,
)


def _timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _effective_max_samples(n: int) -> int | None:
    """None = iterate entire dataset split (see --max-samples -1)."""
    return None if n <= 0 else n


def _pbar_total_ultrachat(split: str, max_samples: int) -> int | None:
    ms = _effective_max_samples(max_samples)
    if ms is not None:
        return ms
    if split == DEFAULT_SPLIT:
        return ULTRACHAT_TRAIN_SFT_NUM_EXAMPLES
    return None


def _pbar_total_longbench(max_samples: int) -> int | None:
    ms = _effective_max_samples(max_samples)
    return ms if ms is not None else LONGBENCH_V2_TRAIN_NUM_EXAMPLES


def _timed_generate_answer(
    *,
    provider: str,
    model: str,
    messages: list[dict[str, str]],
) -> tuple[str, float]:
    t0 = time.perf_counter()
    answer = generate_answer_for_context(provider=provider, model=model, messages=messages)
    return answer, (time.perf_counter() - t0)


def _extract_mcq_letter(text: str) -> str:
    m = re.search(r"\b(?:OPTION|ANSWER)\s*[:\-]?\s*([ABCD])\b", text, re.IGNORECASE)
    if m:
        return m.group(1).upper()
    m = re.search(r"\b([ABCD])\b", text)
    return m.group(1).upper() if m else ""


def _extract_numeric_answer(text: str) -> str:
    s = (text or "").strip()
    if not s:
        return ""
    boxed = re.search(r"\\boxed\{\s*([^}]+)\s*\}", s)
    if boxed:
        v = boxed.group(1).replace(",", "").strip()
        n = re.search(r"-?\d+(?:\.\d+)?", v)
        return n.group(0) if n else v
    tail = re.search(r"(-?\d+(?:\.\d+)?)\s*$", s)
    if tail:
        return tail.group(1)
    n = re.search(r"-?\d+(?:\.\d+)?", s.replace(",", ""))
    return n.group(0) if n else ""


def _random_prune_context(
    text: str,
    *,
    rng: random.Random,
    drop_min: float,
    drop_max: float,
) -> tuple[str, dict[str, int]]:
    sents = split_text_into_sentences(text)
    n = len(sents)
    if n <= 1:
        return text, {"n_sentences": n, "n_kept": n, "n_dropped": 0}
    drop_frac = rng.uniform(drop_min, drop_max)
    n_keep = max(1, int(math.ceil(n * (1.0 - drop_frac))))
    keep_idx = sorted(rng.sample(range(n), k=n_keep))
    kept = [sents[i] for i in keep_idx]
    return " ".join(kept).strip(), {
        "n_sentences": n,
        "n_kept": len(kept),
        "n_dropped": n - len(kept),
    }


def _random_prune_messages(
    messages: list[dict[str, str]],
    *,
    rng: random.Random,
    drop_min: float,
    drop_max: float,
) -> tuple[list[dict[str, str]], dict[str, int]]:
    if not messages:
        return messages, {"n_units": 0, "n_kept": 0, "n_dropped": 0}

    last_user_idx = None
    for i in range(len(messages) - 1, -1, -1):
        if messages[i].get("role") == "user":
            last_user_idx = i
            break
    if last_user_idx is None or last_user_idx == 0:
        return messages, {"n_units": len(messages), "n_kept": len(messages), "n_dropped": 0}

    prior = messages[:last_user_idx]
    target = messages[last_user_idx:]
    n = len(prior)
    if n <= 1:
        return messages, {"n_units": n, "n_kept": n, "n_dropped": 0}

    drop_frac = rng.uniform(drop_min, drop_max)
    n_keep = max(1, int(math.ceil(n * (1.0 - drop_frac))))
    keep_idx = sorted(rng.sample(range(n), k=n_keep))
    kept_prior = [prior[i] for i in keep_idx]
    pruned = kept_prior + target
    return pruned, {"n_units": n, "n_kept": len(kept_prior), "n_dropped": n - len(kept_prior)}


def _run_mcq_benchmark(
    args: argparse.Namespace,
    dataset_name: str,
    pbar_total: int | None,
) -> None:
    # Select dataset iterator and results directory
    if dataset_name in ("gpqa",):
        iter_fn = iter_gpqa
        results_dir = GPQA_RESULTS_DIR
        iter_kwargs: dict = {"max_samples": _effective_max_samples(args.max_samples), "split": args.split}
    elif dataset_name in ("mmlu",):
        iter_fn = iter_mmlu
        results_dir = MMLU_RESULTS_DIR
        iter_kwargs = {"max_samples": _effective_max_samples(args.max_samples), "split": args.split}
    elif dataset_name in ("infinitebench_code_debug", "code_debug"):
        iter_fn = iter_code_debug_records
        results_dir = INFINITEBENCH_RESULTS_DIR
        iter_kwargs = {"max_samples": _effective_max_samples(args.max_samples)}
    else:
        raise ValueError(f"Unknown MCQ dataset: {dataset_name}")

    results_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{dataset_name}/{args.run_tag}_{_timestamp()}" if args.run_tag else f"{dataset_name}/{_timestamp()}"
    out_csv = results_dir / f"{args.experiment}_{_timestamp()}.csv"
    out_txt = results_dir / f"{args.experiment}_{_timestamp()}.txt"

    rows = []
    model = get_embedding_model(args.embedding_model, args.embedding_device)

    rng = random.Random(args.random_seed)
    with tqdm(total=pbar_total, desc=f"{dataset_name}/{args.experiment}", disable=args.no_progress) as pbar:
        for ex in iter_fn(**iter_kwargs):
            context_full = ex.get("context", "")
            question = ex.get("question", "")
            choices = {
                "A": ex.get("choice_A", ""),
                "B": ex.get("choice_B", ""),
                "C": ex.get("choice_C", ""),
                "D": ex.get("choice_D", ""),
            }
            gold = str(ex.get("answer", "")).strip().upper()

            # Phase 1 pruning
            n_sentences = 0
            n_kept = 0
            n_middle_dropped = 0
            if args.experiment == "baseline" or not context_full.strip():
                context_used = context_full
            elif args.experiment == "random":
                context_used, rstats = _random_prune_context(
                    context_full,
                    rng=rng,
                    drop_min=args.random_drop_min,
                    drop_max=args.random_drop_max,
                )
                n_sentences = int(rstats["n_sentences"])
                n_kept = int(rstats["n_kept"])
                n_middle_dropped = int(rstats["n_dropped"])
            else:
                context_used, p1stats = prune_sentences_by_query(
                    context_full,
                    question,
                    similarity_threshold=args.similarity_threshold,
                    keep_first_n=args.keep_first,
                    keep_last_n=args.keep_last,
                    model_name=args.embedding_model,
                    model_device=args.embedding_device,
                )
                n_sentences = int(p1stats["n_sentences"])
                n_kept = int(p1stats["n_kept"])

                if args.experiment == "phase2":
                    context_used, p2stats = prune_middle_sentences(
                        context_used,
                        middle_filter=args.phase2_middle_filter,
                        head_frac=args.phase2_head_frac,
                        tail_frac=args.phase2_tail_frac,
                        middle_drop_quantile=args.phase2_middle_drop_quantile,
                        lm_device=args.phase2_lm_device,
                    )
                    n_middle_dropped = int(p2stats["n_middle_dropped"])

            tokens_before = count_tokens(context_full, ENCODING_NAME)
            tokens_after = count_tokens(context_used, ENCODING_NAME)
            saved_pct = 100.0 * (tokens_before - tokens_after) / max(tokens_before, 1)

            # Embedding-based MCQ prediction
            pred_full = predict_mcq_letter_embedding(
                context_full, question, choices,
                model_name=args.embedding_model, model_device=args.embedding_device,
            )
            pred_used = predict_mcq_letter_embedding(
                context_used, question, choices,
                model_name=args.embedding_model, model_device=args.embedding_device,
            )
            acc_full = 1 if pred_full == gold else 0
            acc_used = 1 if pred_used == gold else 0

            # LLM generation (optional)
            llm_full_answer = ""
            llm_pruned_answer = ""
            faithfulness_score = None
            inference_time_full_s = None
            inference_time_pruned_s = None
            llm_acc_full = None
            llm_acc_used = None

            if args.use_llm_judge or args.record_inference_latency:
                choice_text = " ".join(f"{k}) {v}" for k, v in choices.items() if v)
                msg_full = [{"role": "user", "content": (
                    f"Question: {question}\nChoices: {choice_text}"
                    "\n\nReturn ONLY the single best option letter (A, B, C, or D)."
                )}]
                msg_pruned = [{"role": "user", "content": (
                    f"Context: {context_used}\n\nQuestion: {question}\nChoices: {choice_text}"
                    "\n\nReturn ONLY the single best option letter (A, B, C, or D)."
                )}]
                llm_full_answer, inference_time_full_s = _timed_generate_answer(
                    provider=args.llm_provider, model=args.gen_model, messages=msg_full
                )
                llm_pruned_answer, inference_time_pruned_s = _timed_generate_answer(
                    provider=args.llm_provider, model=args.gen_model, messages=msg_pruned
                )
                llm_acc_full = 1 if _extract_mcq_letter(llm_full_answer) == gold else 0
                llm_acc_used = 1 if _extract_mcq_letter(llm_pruned_answer) == gold else 0

                if args.use_llm_judge:
                    score, _ = judge_faithfulness_1_to_5(
                        args.judge_model or args.gen_model,
                        context_full,
                        llm_full_answer,
                        llm_pruned_answer,
                    )
                    faithfulness_score = score

            rows.append({
                "dataset": dataset_name,
                "experiment": args.experiment,
                "_id": ex.get("_id", ""),
                "domain": ex.get("domain", ""),
                "tokens_before": tokens_before,
                "tokens_after": tokens_after,
                "tokens_saved_pct": round(saved_pct, 4),
                "sentences_total": n_sentences,
                "sentences_kept": n_kept,
                "phase2_middle_dropped": n_middle_dropped,
                "gold_answer": gold,
                "pred_full_proxy": pred_full,
                "pred_used_proxy": pred_used,
                "acc_full_proxy": acc_full,
                "acc_used_proxy": acc_used,
                "llm_full_answer": llm_full_answer,
                "llm_pruned_answer": llm_pruned_answer,
                "llm_acc_full": llm_acc_full,
                "llm_acc_used": llm_acc_used,
                "faithfulness_score_1_to_5": faithfulness_score,
                "inference_time_full_s": inference_time_full_s,
                "inference_time_pruned_s": inference_time_pruned_s,
            })
            pbar.update(1)

    if not rows:
        print("No rows loaded.")
        return

    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)

    # Summary stats
    n_rows = len(df)
    total_before = int(df["tokens_before"].sum())
    total_after = int(df["tokens_after"].sum())
    overall_pct = 100.0 * (total_before - total_after) / max(total_before, 1)
    mean_saved = float(df["tokens_saved_pct"].mean())
    acc_full = float(df["acc_full_proxy"].mean())
    acc_used = float(df["acc_used_proxy"].mean())
    acc_delta = acc_used - acc_full

    summary_lines = [
        f"dataset={dataset_name}",
        f"\nexperiment={args.experiment}",
        f"\nrows={n_rows}",
        f"\ntotal_tokens_before={total_before}",
        f"\ntotal_tokens_after={total_after}",
        f"\noverall_token_reduction_pct={overall_pct:.4f}",
        f"\nmean_tokens_saved_pct={mean_saved:.4f}",
        f"\nacc_full_proxy={acc_full:.4f}",
        f"\nacc_used_proxy={acc_used:.4f}",
        f"\nacc_proxy_delta={acc_delta:+.4f}",
        f"\nest_cost_before_usd={total_before * USD_PER_MILLION_INPUT_TOKENS / 1e6:.6f}",
        f"\nest_cost_after_usd={total_after * USD_PER_MILLION_INPUT_TOKENS / 1e6:.6f}",
    ]

    llm_acc_col = df["llm_acc_full"].dropna()
    if len(llm_acc_col) > 0:
        laf = float(llm_acc_col.mean())
        lau = float(df["llm_acc_used"].dropna().mean())
        summary_lines += [
            f"\nllm_acc_full={laf:.4f}",
            f"\nllm_acc_used={lau:.4f}",
            f"\nllm_acc_delta={lau - laf:+.4f}",
        ]

    faith_col = df["faithfulness_score_1_to_5"].dropna()
    if len(faith_col) > 0:
        summary_lines.append(f"\nmean_faithfulness_score_1_to_5={float(faith_col.mean()):.4f}")

    lat_full = df["inference_time_full_s"].dropna()
    lat_pruned = df["inference_time_pruned_s"].dropna()
    if len(lat_full) > 0 and len(lat_pruned) > 0:
        mf = float(lat_full.mean())
        mp = float(lat_pruned.mean())
        summary_lines += [
            f"\nmean_inference_time_full_s={mf:.4f}",
            f"\nmean_inference_time_pruned_s={mp:.4f}",
            f"\nlatency_speedup_full_over_pruned_x={mf / max(mp, 1e-9):.4f}",
        ]

    summary = "".join(summary_lines)
    out_txt.write_text(summary, encoding="utf-8")
    print(f"Wrote: {out_csv}")
    print(summary)


def _run_openqa_benchmark(
    args: argparse.Namespace,
    dataset_name: str,
    pbar_total: int | None,
) -> None:
    if dataset_name == "gsm8k":
        iter_fn = iter_gsm8k
        results_dir = GSM8K_RESULTS_DIR
        iter_kwargs: dict = {"max_samples": _effective_max_samples(args.max_samples), "split": args.split}
    elif dataset_name == "narrativeqa":
        iter_fn = iter_narrativeqa
        results_dir = NARRATIVEQA_RESULTS_DIR
        iter_kwargs = {"max_samples": _effective_max_samples(args.max_samples), "split": args.split}
    elif dataset_name == "hotpotqa":
        iter_fn = iter_hotpotqa
        results_dir = HOTPOTQA_RESULTS_DIR
        iter_kwargs = {"max_samples": _effective_max_samples(args.max_samples), "split": args.split}
    elif dataset_name in ("zero_scrolls_govreport", "zeroscrolls_govreport"):
        iter_fn = iter_govreport_records
        results_dir = ZEROSCROLLS_RESULTS_DIR
        iter_kwargs = {"max_samples": _effective_max_samples(args.max_samples), "split": args.split}
    elif dataset_name == "qasper":
        iter_fn = iter_qasper
        results_dir = QASPER_RESULTS_DIR
        iter_kwargs = {"max_samples": _effective_max_samples(args.max_samples), "split": args.split}
    elif dataset_name in ("infinitebench_math_find", "math_find"):
        iter_fn = iter_math_find_records
        results_dir = INFINITEBENCH_RESULTS_DIR
        iter_kwargs = {"max_samples": _effective_max_samples(args.max_samples)}
    else:
        raise ValueError(f"Unknown open-QA dataset: {dataset_name}")

    results_dir.mkdir(parents=True, exist_ok=True)
    out_csv = results_dir / f"{args.experiment}_{_timestamp()}.csv"
    out_txt = results_dir / f"{args.experiment}_{_timestamp()}.txt"

    rows = []
    emb_model = get_embedding_model(args.embedding_model, args.embedding_device)

    rng = random.Random(args.random_seed)
    with tqdm(total=pbar_total, desc=f"{dataset_name}/{args.experiment}", disable=args.no_progress) as pbar:
        for ex in iter_fn(**iter_kwargs):
            context_full = ex.get("context", "")
            question = ex.get("question", "")

            n_sentences = 0
            n_kept = 0
            n_middle_dropped = 0
            if args.experiment == "baseline" or not context_full.strip():
                context_used = context_full
            elif args.experiment == "random":
                context_used, rstats = _random_prune_context(
                    context_full,
                    rng=rng,
                    drop_min=args.random_drop_min,
                    drop_max=args.random_drop_max,
                )
                n_sentences = int(rstats["n_sentences"])
                n_kept = int(rstats["n_kept"])
                n_middle_dropped = int(rstats["n_dropped"])
            else:
                context_used, p1stats = prune_sentences_by_query(
                    context_full,
                    question,
                    similarity_threshold=args.similarity_threshold,
                    keep_first_n=args.keep_first,
                    keep_last_n=args.keep_last,
                    model_name=args.embedding_model,
                    model_device=args.embedding_device,
                )
                n_sentences = int(p1stats["n_sentences"])
                n_kept = int(p1stats["n_kept"])

                if args.experiment == "phase2":
                    context_used, p2stats = prune_middle_sentences(
                        context_used,
                        middle_filter=args.phase2_middle_filter,
                        head_frac=args.phase2_head_frac,
                        tail_frac=args.phase2_tail_frac,
                        middle_drop_quantile=args.phase2_middle_drop_quantile,
                        lm_device=args.phase2_lm_device,
                    )
                    n_middle_dropped = int(p2stats["n_middle_dropped"])

            tokens_before = count_tokens(context_full, ENCODING_NAME)
            tokens_after = count_tokens(context_used, ENCODING_NAME)
            saved_pct = 100.0 * (tokens_before - tokens_after) / max(tokens_before, 1)

            # Context similarity proxy (full vs pruned embedding)
            sims = []
            if context_full.strip() and context_used.strip():
                e1 = emb_model.encode(context_full[:2000], convert_to_numpy=True)
                e2 = emb_model.encode(context_used[:2000], convert_to_numpy=True)
                sims.append(cosine_similarity(e1, e2))
            ctx_sim = float(np.mean(sims)) if sims else 1.0

            # LLM generation (optional)
            llm_full_answer = ""
            llm_pruned_answer = ""
            faithfulness_score = None
            inference_time_full_s = None
            inference_time_pruned_s = None
            llm_pred_full = None
            llm_pred_pruned = None
            llm_acc_full = None
            llm_acc_pruned = None

            if args.use_llm_judge or args.record_inference_latency:
                msg_full = [{"role": "user", "content": f"Question: {question}\nContext: {context_full}"}]
                msg_pruned = [{"role": "user", "content": f"Question: {question}\nContext: {context_used}"}]
                llm_full_answer, inference_time_full_s = _timed_generate_answer(
                    provider=args.llm_provider, model=args.gen_model, messages=msg_full
                )
                llm_pruned_answer, inference_time_pruned_s = _timed_generate_answer(
                    provider=args.llm_provider, model=args.gen_model, messages=msg_pruned
                )

                # Deterministic grading (GSM8K)
                if dataset_name == "gsm8k":
                    gold = str(ex.get("answer_text", "")).strip()
                    llm_pred_full = extract_gsm8k_final_answer(llm_full_answer)
                    llm_pred_pruned = extract_gsm8k_final_answer(llm_pruned_answer)
                    llm_acc_full = 1 if gold and llm_pred_full == gold else 0
                    llm_acc_pruned = 1 if gold and llm_pred_pruned == gold else 0
                elif dataset_name in ("infinitebench_math_find", "math_find"):
                    gold = str(ex.get("answer_text", "")).strip().replace(",", "")
                    llm_pred_full = _extract_numeric_answer(llm_full_answer)
                    llm_pred_pruned = _extract_numeric_answer(llm_pruned_answer)
                    llm_acc_full = 1 if gold and llm_pred_full == gold else 0
                    llm_acc_pruned = 1 if gold and llm_pred_pruned == gold else 0

                if args.use_llm_judge and dataset_name != "gsm8k":
                    score, _ = judge_faithfulness_1_to_5(
                        args.judge_model or args.gen_model,
                        context_full,
                        llm_full_answer,
                        llm_pruned_answer,
                    )
                    faithfulness_score = score

            rows.append({
                "dataset": dataset_name,
                "experiment": args.experiment,
                "_id": ex.get("_id", ""),
                "domain": ex.get("domain", ""),
                "tokens_before": tokens_before,
                "tokens_after": tokens_after,
                "tokens_saved_pct": round(saved_pct, 4),
                "sentences_total": n_sentences,
                "sentences_kept": n_kept,
                "phase2_middle_dropped": n_middle_dropped,
                "context_similarity_proxy_cosine": round(ctx_sim, 6),
                "gold_answer_text": ex.get("answer_text", ""),
                "llm_full_answer": llm_full_answer,
                "llm_pruned_answer": llm_pruned_answer,
                "llm_pred_full_proxy": llm_pred_full,
                "llm_pred_pruned_proxy": llm_pred_pruned,
                "llm_acc_full_proxy": llm_acc_full,
                "llm_acc_pruned_proxy": llm_acc_pruned,
                "faithfulness_score_1_to_5": faithfulness_score,
                "inference_time_full_s": inference_time_full_s,
                "inference_time_pruned_s": inference_time_pruned_s,
            })
            pbar.update(1)

    if not rows:
        print("No rows loaded.")
        return

    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)

    n_rows = len(df)
    total_before = int(df["tokens_before"].sum())
    total_after = int(df["tokens_after"].sum())
    overall_pct = 100.0 * (total_before - total_after) / max(total_before, 1)
    mean_saved = float(df["tokens_saved_pct"].mean())
    mean_sim = float(df["context_similarity_proxy_cosine"].mean())

    summary_lines = [
        f"dataset={dataset_name}",
        f"\nexperiment={args.experiment}",
        f"\nrows={n_rows}",
        f"\ntotal_tokens_before={total_before}",
        f"\ntotal_tokens_after={total_after}",
        f"\noverall_token_reduction_pct={overall_pct:.4f}",
        f"\nmean_tokens_saved_pct={mean_saved:.4f}",
        f"\nmean_context_similarity_proxy_cosine={mean_sim:.4f}",
        f"\nest_cost_before_usd={total_before * USD_PER_MILLION_INPUT_TOKENS / 1e6:.6f}",
        f"\nest_cost_after_usd={total_after * USD_PER_MILLION_INPUT_TOKENS / 1e6:.6f}",
    ]

    acc_full_col = df["llm_acc_full_proxy"].dropna()
    if len(acc_full_col) > 0:
        laf = float(acc_full_col.mean())
        lap = float(df["llm_acc_pruned_proxy"].dropna().mean())
        summary_lines += [
            f"\nllm_acc_full_proxy={laf:.4f}",
            f"\nllm_acc_pruned_proxy={lap:.4f}",
            f"\nllm_acc_proxy_delta={lap - laf:+.4f}",
        ]

    faith_col = df["faithfulness_score_1_to_5"].dropna()
    if len(faith_col) > 0:
        summary_lines.append(f"\nmean_faithfulness_score_1_to_5={float(faith_col.mean()):.4f}")

    lat_full = df["inference_time_full_s"].dropna()
    lat_pruned = df["inference_time_pruned_s"].dropna()
    if len(lat_full) > 0 and len(lat_pruned) > 0:
        mf = float(lat_full.mean())
        mp = float(lat_pruned.mean())
        summary_lines += [
            f"\nmean_inference_time_full_s={mf:.4f}",
            f"\nmean_inference_time_pruned_s={mp:.4f}",
            f"\nlatency_speedup_full_over_pruned_x={mf / max(mp, 1e-9):.4f}",
        ]

    summary = "".join(summary_lines)
    out_txt.write_text(summary, encoding="utf-8")
    print(f"Wrote: {out_csv}")
    print(summary)


def run_ultrachat(args: argparse.Namespace) -> None:
    ULTRACHAT_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = ULTRACHAT_RESULTS_DIR / f"ultrachat_{args.experiment}_{_timestamp()}.csv"
    out_txt = ULTRACHAT_RESULTS_DIR / f"ultrachat_{args.experiment}_{_timestamp()}.txt"

    rows = []

    def _write_ultrachat_outputs(current_rows: list[dict]) -> None:
        if not current_rows:
            return
        df = pd.DataFrame(current_rows)
        df.to_csv(out_csv, index=False)

        n_rows = len(df)
        total_before = int(df["tokens_before"].sum())
        total_after = int(df["tokens_after"].sum())
        overall_pct = 100.0 * (total_before - total_after) / max(total_before, 1)
        mean_saved = float(df["tokens_saved_pct"].mean())
        mean_fidelity = float(df["fidelity_proxy_cosine"].mean())

        summary_lines = [
            f"dataset=ultrachat\nexperiment={args.experiment}",
            f"\nrows={n_rows}",
            f"\ntotal_tokens_before={total_before}",
            f"\ntotal_tokens_after={total_after}",
            f"\noverall_token_reduction_pct={overall_pct:.4f}",
            f"\nmean_tokens_saved_pct={mean_saved:.4f}",
            f"\nmean_fidelity_proxy_cosine={mean_fidelity:.4f}",
            f"\nest_cost_before_usd={total_before * USD_PER_MILLION_INPUT_TOKENS / 1e6:.6f}",
            f"\nest_cost_after_usd={total_after * USD_PER_MILLION_INPUT_TOKENS / 1e6:.6f}",
        ]

        faith_col = df["faithfulness_score_1_to_5"].dropna()
        if len(faith_col) > 0:
            summary_lines.append(f"\nmean_faithfulness_score_1_to_5={float(faith_col.mean()):.4f}")

        lat_full = df["inference_time_full_s"].dropna()
        lat_pruned = df["inference_time_pruned_s"].dropna()
        if len(lat_full) > 0 and len(lat_pruned) > 0:
            mf = float(lat_full.mean())
            mp = float(lat_pruned.mean())
            summary_lines += [
                f"\nmean_inference_time_full_s={mf:.4f}",
                f"\nmean_inference_time_pruned_s={mp:.4f}",
                f"\nlatency_speedup_full_over_pruned_x={mf / max(mp, 1e-9):.4f}",
            ]

        out_txt.write_text("".join(summary_lines), encoding="utf-8")
    emb_model = get_embedding_model(args.embedding_model, args.embedding_device)
    pbar_total = _pbar_total_ultrachat(args.split, args.max_samples)

    rng = random.Random(args.random_seed)
    with tqdm(total=pbar_total, desc=f"ultrachat/{args.experiment}", disable=args.no_progress) as pbar:
        for ex in iter_ultrachat(
            max_samples=_effective_max_samples(args.max_samples),
            split=args.split,
        ):
            messages = ex.get("messages", [])
            history_text = format_messages_as_history(messages)
            last_user = next((m for m in reversed(messages) if m.get("role") == "user"), None)
            query = last_user.get("content", "") if last_user else ""

            n_turns = len(messages)
            n_prior_dropped = 0
            n_middle_dropped = 0

            if args.experiment == "baseline":
                pruned_msgs = messages
            elif args.experiment == "random":
                pruned_msgs, rstats = _random_prune_messages(
                    messages,
                    rng=rng,
                    drop_min=args.random_drop_min,
                    drop_max=args.random_drop_max,
                )
                n_prior_dropped = int(rstats["n_dropped"])
                n_middle_dropped = int(rstats["n_dropped"])
            else:
                pruned_msgs, p1stats = prune_messages_by_query(
                    messages,
                    similarity_threshold=args.similarity_threshold,
                    keep_first_prior=args.keep_first,
                    model_name=args.embedding_model,
                    model_device=args.embedding_device,
                )
                n_prior_dropped = int(p1stats["n_prior_dropped"])

                if args.experiment == "phase2":
                    pruned_msgs, p2stats = prune_prior_turns_phase2(
                        pruned_msgs,
                        middle_filter=args.phase2_middle_filter,
                        head_frac=args.phase2_head_frac,
                        tail_frac=args.phase2_tail_frac,
                        middle_drop_quantile=args.phase2_middle_drop_quantile,
                        lm_device=args.phase2_lm_device,
                    )
                    n_middle_dropped = int(p2stats["n_middle_dropped"])

            pruned_text = format_messages_as_history(pruned_msgs)
            tokens_before = count_tokens(history_text, ENCODING_NAME)
            tokens_after = count_tokens(pruned_text, ENCODING_NAME)
            saved_pct = 100.0 * (tokens_before - tokens_after) / max(tokens_before, 1)

            e1 = emb_model.encode(history_text[:2000], convert_to_numpy=True)
            e2 = emb_model.encode(pruned_text[:2000], convert_to_numpy=True)
            fidelity = cosine_similarity(e1, e2)

            llm_full_answer = ""
            llm_pruned_answer = ""
            faithfulness_score = None
            faithfulness_reason = ""
            inference_time_full_s = None
            inference_time_pruned_s = None
            llm_acc_full = None
            llm_acc_pruned = None

            if args.use_llm_judge or args.record_inference_latency:
                from common.llm_judge import build_generation_messages
                full_gen_msgs = build_generation_messages(messages)
                pruned_gen_msgs = build_generation_messages(pruned_msgs)
                llm_full_answer, inference_time_full_s = _timed_generate_answer(
                    provider=args.llm_provider, model=args.gen_model, messages=full_gen_msgs
                )
                llm_pruned_answer, inference_time_pruned_s = _timed_generate_answer(
                    provider=args.llm_provider, model=args.gen_model, messages=pruned_gen_msgs
                )

                if args.use_llm_judge:
                    score, reason = judge_faithfulness_1_to_5(
                        args.judge_model or args.gen_model,
                        history_text,
                        llm_full_answer,
                        llm_pruned_answer,
                    )
                    faithfulness_score = score
                    faithfulness_reason = reason

            rows.append({
                "dataset": "ultrachat",
                "experiment": args.experiment,
                "prompt_id": ex.get("prompt_id", ""),
                "split": ex.get("split", args.split),
                "tokens_before": tokens_before,
                "tokens_after": tokens_after,
                "tokens_saved_pct": round(saved_pct, 4),
                "n_turns_before": n_turns,
                "n_turns_after": len(pruned_msgs),
                "phase2_middle_dropped": n_middle_dropped,
                "fidelity_proxy_cosine": round(fidelity, 6),
                "faithfulness_score_1_to_5": faithfulness_score,
                "faithfulness_judge_reason": faithfulness_reason,
                "llm_full_answer": llm_full_answer,
                "llm_pruned_answer": llm_pruned_answer,
                "llm_acc_full_proxy": llm_acc_full,
                "llm_acc_pruned_proxy": llm_acc_pruned,
                "inference_time_full_s": inference_time_full_s,
                "inference_time_pruned_s": inference_time_pruned_s,
            })
            if args.checkpoint_every > 0 and len(rows) % args.checkpoint_every == 0:
                _write_ultrachat_outputs(rows)
            pbar.update(1)

    if not rows:
        print("No rows loaded.")
        return

    _write_ultrachat_outputs(rows)
    summary = out_txt.read_text(encoding="utf-8")
    print(f"Wrote: {out_csv}")
    print(summary)


def run_longbench(args: argparse.Namespace) -> None:
    LONGBENCH_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = LONGBENCH_RESULTS_DIR / f"longbench_{args.experiment}_{_timestamp()}.csv"
    out_txt = LONGBENCH_RESULTS_DIR / f"longbench_{args.experiment}_{_timestamp()}.txt"

    rows = []
    pbar_total = _pbar_total_longbench(args.max_samples)

    rng = random.Random(args.random_seed)
    with tqdm(total=pbar_total, desc=f"longbench/{args.experiment}", disable=args.no_progress) as pbar:
        for ex in iter_longbench(max_samples=_effective_max_samples(args.max_samples)):
            context_full = ex.get("context", "")
            question = ex.get("question", "")
            choices = {
                "A": ex.get("choice_A", ""),
                "B": ex.get("choice_B", ""),
                "C": ex.get("choice_C", ""),
                "D": ex.get("choice_D", ""),
            }
            gold = str(ex.get("answer", "")).strip().upper()

            n_sentences = 0
            n_kept = 0
            n_middle_dropped = 0
            if args.experiment == "baseline" or not context_full.strip():
                context_used = context_full
            elif args.experiment == "random":
                context_used, rstats = _random_prune_context(
                    context_full,
                    rng=rng,
                    drop_min=args.random_drop_min,
                    drop_max=args.random_drop_max,
                )
                n_sentences = int(rstats["n_sentences"])
                n_kept = int(rstats["n_kept"])
                n_middle_dropped = int(rstats["n_dropped"])
            else:
                context_used, p1stats = prune_sentences_by_query(
                    context_full,
                    question,
                    similarity_threshold=args.similarity_threshold,
                    keep_first_n=args.keep_first,
                    keep_last_n=args.keep_last,
                    model_name=args.embedding_model,
                    model_device=args.embedding_device,
                )
                n_sentences = int(p1stats["n_sentences"])
                n_kept = int(p1stats["n_kept"])

                if args.experiment == "phase2":
                    context_used, p2stats = prune_middle_sentences(
                        context_used,
                        middle_filter=args.phase2_middle_filter,
                        head_frac=args.phase2_head_frac,
                        tail_frac=args.phase2_tail_frac,
                        middle_drop_quantile=args.phase2_middle_drop_quantile,
                        lm_device=args.phase2_lm_device,
                    )
                    n_middle_dropped = int(p2stats["n_middle_dropped"])

            tokens_before = count_tokens(context_full, ENCODING_NAME)
            tokens_after = count_tokens(context_used, ENCODING_NAME)
            saved_pct = 100.0 * (tokens_before - tokens_after) / max(tokens_before, 1)

            pred_full = predict_mcq_letter_embedding(
                context_full, question, choices,
                model_name=args.embedding_model, model_device=args.embedding_device,
            )
            pred_used = predict_mcq_letter_embedding(
                context_used, question, choices,
                model_name=args.embedding_model, model_device=args.embedding_device,
            )
            acc_full = 1 if pred_full == gold else 0
            acc_used = 1 if pred_used == gold else 0

            llm_full_answer = ""
            llm_pruned_answer = ""
            faithfulness_score = None
            inference_time_full_s = None
            inference_time_pruned_s = None
            llm_acc_full = None
            llm_acc_used = None

            if args.use_llm_judge or args.record_inference_latency:
                choice_text = " ".join(f"{k}) {v}" for k, v in choices.items() if v)
                msg_full = [{"role": "user", "content": (
                    f"Context: {context_full}\n\nQuestion: {question}\nChoices: {choice_text}"
                    "\n\nReturn ONLY the single best option letter (A, B, C, or D)."
                )}]
                msg_pruned = [{"role": "user", "content": (
                    f"Context: {context_used}\n\nQuestion: {question}\nChoices: {choice_text}"
                    "\n\nReturn ONLY the single best option letter (A, B, C, or D)."
                )}]
                llm_full_answer, inference_time_full_s = _timed_generate_answer(
                    provider=args.llm_provider, model=args.gen_model, messages=msg_full
                )
                llm_pruned_answer, inference_time_pruned_s = _timed_generate_answer(
                    provider=args.llm_provider, model=args.gen_model, messages=msg_pruned
                )
                llm_acc_full = 1 if _extract_mcq_letter(llm_full_answer) == gold else 0
                llm_acc_used = 1 if _extract_mcq_letter(llm_pruned_answer) == gold else 0

                if args.use_llm_judge:
                    score, _ = judge_faithfulness_1_to_5(
                        args.judge_model or args.gen_model,
                        context_full,
                        llm_full_answer,
                        llm_pruned_answer,
                    )
                    faithfulness_score = score

            rows.append({
                "dataset": "longbench",
                "experiment": args.experiment,
                "_id": ex.get("_id", ""),
                "domain": ex.get("domain", ""),
                "tokens_before": tokens_before,
                "tokens_after": tokens_after,
                "tokens_saved_pct": round(saved_pct, 4),
                "sentences_total": n_sentences,
                "sentences_kept": n_kept,
                "phase2_middle_dropped": n_middle_dropped,
                "gold_answer": gold,
                "pred_full_proxy": pred_full,
                "pred_used_proxy": pred_used,
                "acc_full_proxy": acc_full,
                "acc_used_proxy": acc_used,
                "llm_full_answer": llm_full_answer,
                "llm_pruned_answer": llm_pruned_answer,
                "llm_acc_full": llm_acc_full,
                "llm_acc_used": llm_acc_used,
                "faithfulness_score_1_to_5": faithfulness_score,
                "inference_time_full_s": inference_time_full_s,
                "inference_time_pruned_s": inference_time_pruned_s,
            })
            pbar.update(1)

    if not rows:
        print("No rows loaded.")
        return

    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)

    n_rows = len(df)
    total_before = int(df["tokens_before"].sum())
    total_after = int(df["tokens_after"].sum())
    overall_pct = 100.0 * (total_before - total_after) / max(total_before, 1)
    mean_saved = float(df["tokens_saved_pct"].mean())
    acc_full = float(df["acc_full_proxy"].mean())
    acc_used = float(df["acc_used_proxy"].mean())

    summary_lines = [
        f"dataset=longbench\nexperiment={args.experiment}",
        f"\nrows={n_rows}",
        f"\ntotal_tokens_before={total_before}",
        f"\ntotal_tokens_after={total_after}",
        f"\noverall_token_reduction_pct={overall_pct:.4f}",
        f"\nmean_tokens_saved_pct={mean_saved:.4f}",
        f"\nacc_full_proxy={acc_full:.4f}",
        f"\nacc_used_proxy={acc_used:.4f}",
        f"\nacc_proxy_delta={acc_used - acc_full:+.4f}",
        f"\nest_cost_before_usd={total_before * USD_PER_MILLION_INPUT_TOKENS / 1e6:.6f}",
        f"\nest_cost_after_usd={total_after * USD_PER_MILLION_INPUT_TOKENS / 1e6:.6f}",
    ]

    llm_acc_col = df["llm_acc_full"].dropna()
    if len(llm_acc_col) > 0:
        laf = float(llm_acc_col.mean())
        lau = float(df["llm_acc_used"].dropna().mean())
        summary_lines += [
            f"\nllm_acc_full={laf:.4f}",
            f"\nllm_acc_used={lau:.4f}",
            f"\nllm_acc_delta={lau - laf:+.4f}",
        ]

    faith_col = df["faithfulness_score_1_to_5"].dropna()
    if len(faith_col) > 0:
        summary_lines.append(f"\nmean_faithfulness_score_1_to_5={float(faith_col.mean()):.4f}")

    lat_full = df["inference_time_full_s"].dropna()
    lat_pruned = df["inference_time_pruned_s"].dropna()
    if len(lat_full) > 0 and len(lat_pruned) > 0:
        mf = float(lat_full.mean())
        mp = float(lat_pruned.mean())
        summary_lines += [
            f"\nmean_inference_time_full_s={mf:.4f}",
            f"\nmean_inference_time_pruned_s={mp:.4f}",
            f"\nlatency_speedup_full_over_pruned_x={mf / max(mp, 1e-9):.4f}",
        ]

    summary = "".join(summary_lines)
    out_txt.write_text(summary, encoding="utf-8")
    print(f"Wrote: {out_csv}")
    print(summary)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Context pruning pipeline runner.")
    p.add_argument("--dataset", required=True)
    p.add_argument(
        "--experiment",
        choices=("baseline", "phase1", "phase2", "random"),
        required=True,
        help="phase2 = phase1 + U-shaped middle filter; random = randomly drop ~85-90% of sentences/turns.",
    )
    p.add_argument("--max-samples", type=int, default=-1)
    p.add_argument("--max-chars", type=int, default=120_000)
    p.add_argument("--split", type=str, default="train")
    p.add_argument("--similarity-threshold", type=float, default=0.35)
    p.add_argument("--keep-first", type=int, default=1)
    p.add_argument("--keep-last", type=int, default=1)
    p.add_argument(
        "--phase2-middle-filter",
        type=str,
        choices=("surprisal",),
        default="surprisal",
    )
    p.add_argument("--phase2-head-frac", type=float, default=0.20)
    p.add_argument("--phase2-tail-frac", type=float, default=0.20)
    p.add_argument("--phase2-middle-drop-quantile", type=float, default=0.35)
    p.add_argument("--phase2-lm-device", type=str, default="cpu")
    p.add_argument("--random-drop-min", type=float, default=0.85)
    p.add_argument("--random-drop-max", type=float, default=0.90)
    p.add_argument("--random-seed", type=int, default=42)
    p.add_argument("--embedding-model", type=str, default="all-MiniLM-L6-v2")
    p.add_argument("--embedding-device", type=str, default="auto")
    p.add_argument("--use-llm-judge", action="store_true")
    p.add_argument(
        "--record-inference-latency",
        action="store_true",
        help="Time LLM full vs pruned generation even when not using --use-llm-judge.",
    )
    p.add_argument("--llm-provider", type=str, default="local-hf")
    p.add_argument("--gen-model", type=str, default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--judge-model", type=str, default=None)
    p.add_argument("--run-tag", type=str, default="")
    p.add_argument(
        "--checkpoint-every",
        type=int,
        default=0,
        help="If > 0, write partial CSV/TXT every N rows (useful for long runs).",
    )
    p.add_argument("--no-progress", action="store_true")
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)

    if args.experiment == "phase2" and args.phase2_middle_filter != "surprisal":
        print("Phase 2 requires --phase2-middle-filter surprisal.", file=sys.stderr)
        sys.exit(1)
    if not (0.0 <= args.random_drop_min <= args.random_drop_max < 1.0):
        print("Require 0 <= --random-drop-min <= --random-drop-max < 1.", file=sys.stderr)
        sys.exit(1)

    ds = args.dataset.lower()

    if ds == "ultrachat":
        run_ultrachat(args)
    elif ds == "longbench":
        run_longbench(args)
    elif ds == "gsm8k":
        _run_openqa_benchmark(args, "gsm8k", _effective_max_samples(args.max_samples))
    elif ds == "narrativeqa":
        _run_openqa_benchmark(args, "narrativeqa", _effective_max_samples(args.max_samples))
    elif ds == "gpqa":
        _run_mcq_benchmark(args, "gpqa", _effective_max_samples(args.max_samples))
    elif ds == "mmlu":
        _run_mcq_benchmark(args, "mmlu", _effective_max_samples(args.max_samples))
    elif ds == "hotpotqa":
        _run_openqa_benchmark(args, "hotpotqa", _effective_max_samples(args.max_samples))
    elif ds in ("infinitebench_code_debug", "code_debug"):
        _run_mcq_benchmark(
            args, "infinitebench_code_debug",
            pbar_total_for("code_debug", _effective_max_samples(args.max_samples)),
        )
    elif ds in ("infinitebench_math_find", "math_find"):
        _run_openqa_benchmark(
            args, "infinitebench_math_find",
            pbar_total_for("math_find", _effective_max_samples(args.max_samples)),
        )
    elif ds in ("zero_scrolls_govreport", "zeroscrolls_govreport"):
        _run_openqa_benchmark(args, "zero_scrolls_govreport", _effective_max_samples(args.max_samples))
    elif ds == "qasper":
        _run_openqa_benchmark(args, "qasper", _effective_max_samples(args.max_samples))
    else:
        print(f"Unsupported dataset: {ds}", file=sys.stderr)
        sys.exit(1)
