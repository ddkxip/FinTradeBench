#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
FinTradeBench native time-series reasoning with ChatTS-8B.

Evaluates Trading + Hybrid questions only.

Trading:
    Question + native PIT adjusted-close time series.

Hybrid:
    Question + native PIT adjusted-close time series + PIT SEC evidence.

No golden indicators, benchmark response prose, precomputed technical
indicators, or future observations are supplied to the tested model.

For queries resolving more than --max-series-per-prompt tickers, the runner
uses hierarchical native-TS processing:
  1) every ticker is analyzed in a native <ts> chunk;
  2) ChatTS synthesizes the chunk analyses into the final answer.
This is recorded explicitly in the output.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoProcessor

import fintradebench_core_conditions_vllm as core
from fintradebench_ts_ticker_resolution import resolve_timeseries_tickers


MODEL_DEFAULT = "bytedance-research/ChatTS-8B"
CONDITION = "native_ts_reasoning"


def norm(x: Any) -> str:
    return core.norm_text(x)


def append_csv(path: Path, rec: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists() and path.stat().st_size > 0
    cols = list(rec.keys())
    if exists:
        # Preserve header order from an existing resume file.
        with path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.reader(f)
            old_cols = next(reader)
        for c in old_cols:
            rec.setdefault(c, "")
        for c in rec:
            if c not in old_cols:
                # Schema evolution is intentionally disallowed mid-run.
                raise RuntimeError(
                    f"Existing output schema lacks new column {c!r}: {path}"
                )
        cols = old_cols

    with path.open("a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        if not exists:
            w.writeheader()
        w.writerow({c: rec.get(c, "") for c in cols})
        f.flush()


def successful_keys(path: Path) -> set[str]:
    if not path.exists():
        return set()
    try:
        df = pd.read_csv(path, low_memory=False)
    except Exception:
        return set()
    if "Run_Key" not in df:
        return set()
    final = df.get("Final_Answer", pd.Series([""] * len(df))).fillna("").astype(str).str.strip()
    err = df.get("Error", pd.Series([""] * len(df))).fillna("").astype(str).str.strip()
    return set(df.loc[final.ne("") & err.eq(""), "Run_Key"].astype(str))


def prepare_retry(path: Path) -> None:
    """Keep only successful rows, removing blank/error rows before resume."""
    if not path.exists():
        return
    df = pd.read_csv(path, low_memory=False)
    final = df.get("Final_Answer", pd.Series([""] * len(df))).fillna("").astype(str).str.strip()
    err = df.get("Error", pd.Series([""] * len(df))).fillna("").astype(str).str.strip()
    keep = final.ne("") & err.eq("")
    if keep.all():
        return
    backup = path.with_suffix(path.suffix + ".pre_retry_backup")
    if not backup.exists():
        path.replace(backup)
        df.loc[keep].to_csv(path, index=False)
    else:
        df.loc[keep].to_csv(path, index=False)
    print(f"[RETRY] kept {int(keep.sum())}/{len(df)} successful rows in {path}")


class ChatTSBackend:
    def __init__(self, model_name: str):
        self.model_name = model_name
        print(f"[ChatTS] Loading tokenizer: {model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name, trust_remote_code=True
        )
        print(f"[ChatTS] Loading processor: {model_name}")
        self.processor = AutoProcessor.from_pretrained(
            model_name,
            trust_remote_code=True,
            tokenizer=self.tokenizer,
        )
        print(f"[ChatTS] Loading model FP16 on CUDA: {model_name}")
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            trust_remote_code=True,
            torch_dtype=torch.float16,
            attn_implementation="sdpa",
        )
        self.model = self.model.to("cuda").eval()

    @staticmethod
    def format_prompt(user_text: str) -> str:
        return (
            "<|im_start|>system\n"
            "You are a careful financial time-series analyst. Use only the "
            "evidence supplied in this prompt. Never invent values, tickers, "
            "dates, or company facts. Distinguish observed historical evidence "
            "from inference. Answer the user's actual financial question "
            "directly and concisely.<|im_end|>\n"
            "<|im_start|>user\n"
            f"{user_text}<|im_end|>\n"
            "<|im_start|>assistant\n"
        )

    def generate(
        self,
        user_text: str,
        ts_list: Optional[List[np.ndarray]],
        max_new_tokens: int,
    ) -> Tuple[str, int, float]:
        prompt = self.format_prompt(user_text)
        kwargs = dict(
            text=[prompt],
            padding=True,
            return_tensors="pt",
        )
        if ts_list:
            kwargs["timeseries"] = ts_list

        inputs = self.processor(**kwargs)
        inputs = {
            k: (v.to("cuda") if hasattr(v, "to") else v)
            for k, v in inputs.items()
        }

        start = time.perf_counter()
        with torch.inference_mode():
            outputs = self.model.generate(
                **inputs,
                do_sample=False,
                max_new_tokens=int(max_new_tokens),
                pad_token_id=self.tokenizer.eos_token_id,
            )
        elapsed = time.perf_counter() - start

        prefix = inputs["input_ids"].shape[1]
        new_tokens = outputs[0, prefix:]
        n = int(new_tokens.numel())
        text = self.tokenizer.decode(
            new_tokens, skip_special_tokens=True
        ).strip()

        if not text:
            raise RuntimeError("ChatTS returned blank visible output.")
        if n >= int(max_new_tokens):
            raise RuntimeError(
                "TRUNCATED_COMPLETION: "
                f"generated_tokens={n}; max_new_tokens={max_new_tokens}"
            )
        return text, n, elapsed


def price_column(df: pd.DataFrame) -> Optional[str]:
    for c in ["Adj. Close", "Adj Close", "AdjClose", "Close"]:
        if c in df.columns:
            return c
    return None


def pit_series(
    store: core.CombinedSignalStore,
    ticker: str,
    cutoff: pd.Timestamp,
    history_points: int,
) -> Tuple[Optional[np.ndarray], Optional[pd.Timestamp], Optional[pd.Timestamp]]:
    df = store.load(ticker)
    if df is None or df.empty:
        return None, None, None
    col = price_column(df)
    if col is None:
        return None, None, None

    sub = (
        df.loc[df["Date"] <= cutoff, ["Date", col]]
        .dropna()
        .tail(history_points)
    )
    if sub.empty:
        return None, None, None

    arr = pd.to_numeric(sub[col], errors="coerce").dropna().to_numpy(dtype=np.float32)
    if len(arr) == 0:
        return None, None, None

    # Keep raw values. ChatTS applies its own value-preserved/scalar encoding.
    return (
        arr,
        pd.Timestamp(sub["Date"].iloc[0]).normalize(),
        pd.Timestamp(sub["Date"].iloc[-1]).normalize(),
    )


def compact_series_evidence(
    series_map: Dict[str, np.ndarray],
    meta: Dict[str, Dict[str, Any]],
) -> str:
    sections = [
        "NATIVE TIME-SERIES EVIDENCE USED BY ChatTS",
        "Values are daily adjusted-close (Close fallback if adjusted close is unavailable), "
        "ordered oldest -> newest, strictly at/before the PIT cutoff.",
    ]
    for ticker in sorted(series_map):
        vals = ",".join(f"{float(x):.6g}" for x in series_map[ticker])
        m = meta[ticker]
        sections.append(
            f"{ticker} | n={len(series_map[ticker])} | "
            f"first_date={m['first_date']} | last_date={m['last_date']} | "
            f"values=[{vals}]"
        )
    return "\n".join(sections)


def direct_prompt(
    question: str,
    tickers: Sequence[str],
    series_map: Dict[str, np.ndarray],
    start: pd.Timestamp,
    cutoff: pd.Timestamp,
    sec_context: str,
) -> Tuple[str, List[np.ndarray]]:
    lines = [
        f"Question: {question}",
        f"Point-in-time cutoff: {cutoff.date()}",
        f"Question target window begins: {start.date()}",
        "",
        "Each native time-series placeholder below is a daily adjusted-close "
        "history ending at or before the cutoff, ordered oldest to newest. "
        "The history can begin before the target window to provide trend context.",
        "Do not use future information.",
        "",
    ]

    ts_list: List[np.ndarray] = []
    for ticker in tickers:
        arr = series_map[ticker]
        lines.append(
            f"{ticker}: <ts><ts/>  ({len(arr)} daily observations)"
        )
        ts_list.append(arr)

    if sec_context:
        lines.extend([
            "",
            "POINT-IN-TIME SEC EVIDENCE:",
            sec_context,
        ])

    lines.extend([
        "",
        "Answer the question using the supplied native time series"
        + (" and SEC evidence." if sec_context else "."),
        "For screening/ranking questions, name only tickers that are actually supplied.",
        "If the evidence is insufficient for a confident conclusion, say so explicitly.",
    ])
    return "\n".join(lines), ts_list


def chunk_prompt(
    question: str,
    tickers: Sequence[str],
    series_map: Dict[str, np.ndarray],
    start: pd.Timestamp,
    cutoff: pd.Timestamp,
) -> Tuple[str, List[np.ndarray]]:
    lines = [
        "This is one chunk of a larger cross-sectional financial screening task.",
        f"Original question: {question}",
        f"Point-in-time cutoff: {cutoff.date()}",
        f"Question target window begins: {start.date()}",
        "",
        "Analyze ONLY the tickers in this chunk from their native daily "
        "adjusted-close histories. Histories are oldest to newest and contain "
        "no observations after the cutoff.",
        "",
    ]
    ts_list: List[np.ndarray] = []
    for ticker in tickers:
        lines.append(f"{ticker}: <ts><ts/> ({len(series_map[ticker])} observations)")
        ts_list.append(series_map[ticker])

    lines.extend([
        "",
        "Return a concise chunk analysis that can be used by a later synthesis "
        "step. Identify the strongest candidates relevant to the original "
        "question and briefly state the observed time-series reason. Do not "
        "mention tickers outside this chunk. Do not invent exact indicators "
        "that were not provided.",
    ])
    return "\n".join(lines), ts_list


def synthesis_prompt(
    question: str,
    start: pd.Timestamp,
    cutoff: pd.Timestamp,
    chunk_outputs: List[Dict[str, Any]],
    sec_context: str,
) -> str:
    lines = [
        f"Original question: {question}",
        f"Point-in-time cutoff: {cutoff.date()}",
        f"Question target window begins: {start.date()}",
        "",
        "The following analyses were produced by this same model after directly "
        "examining disjoint native time-series chunks. Every resolved ticker "
        "appears in exactly one chunk.",
    ]
    for item in chunk_outputs:
        lines.extend([
            "",
            f"--- Chunk {item['chunk_index']} tickers: {', '.join(item['tickers'])} ---",
            item["analysis"],
        ])

    if sec_context:
        lines.extend([
            "",
            "POINT-IN-TIME SEC EVIDENCE:",
            sec_context,
        ])

    lines.extend([
        "",
        "Synthesize a single final answer to the original question. Do not add "
        "a ticker that was not present in the chunk ticker lists. Treat chunk "
        "statements as intermediate analyses, not guaranteed facts; resolve "
        "obvious inconsistencies conservatively.",
    ])
    return "\n".join(lines)


def error_record(
    row: pd.Series,
    run_key: str,
    model: str,
    exc: Exception,
) -> Dict[str, Any]:
    rec = {k: row.get(k, "") for k in row.index if not str(k).startswith("_")}
    rec.update({
        "Run_Key": run_key,
        "Model": model,
        "Provider": "local_huggingface",
        "Condition": CONDITION,
        "Lane_Normalized": row.get("_lane_norm", ""),
        "Final_Answer": "",
        "Error": repr(exc),
        "Used_Final_Benchmark_Response_As_Input": False,
    })
    return rec


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=MODEL_DEFAULT)
    p.add_argument("--questions", type=Path, required=True)
    p.add_argument("--combined-dir", type=Path, required=True)
    p.add_argument("--rag-store", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--global-cutoff", required=True)
    p.add_argument(
        "--undated-policy",
        choices=["error", "global_cutoff", "data_max"],
        default="global_cutoff",
    )
    p.add_argument("--lanes", nargs="+", default=["Trading", "Hybrid"])
    p.add_argument("--history-points", type=int, default=128)
    p.add_argument("--min-series-points", type=int, default=64)
    p.add_argument("--max-series-per-prompt", type=int, default=25)
    p.add_argument("--max-new-tokens", type=int, default=2000)
    p.add_argument("--chunk-max-new-tokens", type=int, default=600)
    p.add_argument("--sec-top-k-per-ticker", type=int, default=4)
    p.add_argument("--max-sec-tickers", type=int, default=12)
    p.add_argument("--max-sec-context-chars", type=int, default=30000)
    p.add_argument("--allow-undated-sec", action="store_true")
    p.add_argument("--embed-model", default=core.EMBED_MODEL_NAME)
    p.add_argument("--rerank-model", default=core.RERANK_MODEL_NAME)
    p.add_argument("--retrieval-device", default="cpu", choices=["cpu", "cuda"])
    p.add_argument("--smoke-per-lane", type=int, default=None)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--retry-failed-only", action="store_true")
    return p


def main():
    args = parser().parse_args()

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    cutoff_global = pd.Timestamp(args.global_cutoff).normalize()

    qset = core.CoreQuestionSet(args.questions)
    qset.df = qset.df[qset.df["_lane_norm"].isin(args.lanes)].copy()

    if args.smoke_per_lane is not None:
        parts = []
        for lane in args.lanes:
            z = qset.df[qset.df["_lane_norm"] == lane].head(args.smoke_per_lane)
            if not z.empty:
                parts.append(z)
        qset.df = pd.concat(parts, axis=0).copy() if parts else qset.df.iloc[0:0]
        print(f"[SMOKE] {len(qset.df)} rows")
        print(qset.df["_lane_norm"].value_counts().to_string())
    elif args.limit is not None:
        qset.df = qset.df.head(args.limit).copy()

    signal_store = core.CombinedSignalStore(args.combined_dir)

    need_hybrid = bool((qset.df["_lane_norm"] == "Hybrid").any())
    sec_store = None
    if need_hybrid:
        sec_store = core.ExistingRAGSECStore(
            rag_store=args.rag_store,
            embed_model_name=args.embed_model,
            rerank_model_name=args.rerank_model,
            device=args.retrieval_device,
            top_k_per_ticker=args.sec_top_k_per_ticker,
            allow_undated_sec=args.allow_undated_sec,
        )

    backend = ChatTSBackend(args.model)

    safe = core.safe_model_name(args.model)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out = args.output_dir / f"{CONDITION}__{safe}.csv"

    if args.retry_failed_only:
        prepare_retry(out)
    done = successful_keys(out)
    print(f"[RESUME] {len(done)} successful rows already present")

    success = errors = 0

    for _, row in tqdm(qset.df.iterrows(), total=len(qset.df), desc="ChatTS"):
        run_key = str(row["_run_key"])
        if run_key in done:
            continue

        t0 = time.perf_counter()

        try:
            question = norm(row.get("question"))
            lane = norm(row.get("_lane_norm"))
            tickers, ticker_source = resolve_timeseries_tickers(
                row,
                signal_store,
            )
            if not tickers:
                raise RuntimeError("No ticker resolved.")

            start, cutoff, cutoff_source = core.resolve_question_window(
                row=row,
                global_cutoff=cutoff_global,
                undated_policy=args.undated_policy,
                data_store=signal_store,
                tickers=tickers,
            )

            series_map: Dict[str, np.ndarray] = {}
            series_meta: Dict[str, Dict[str, Any]] = {}
            missing = []

            for ticker in tickers:
                arr, first_date, last_date = pit_series(
                    signal_store, ticker, cutoff, args.history_points
                )
                if arr is None:
                    missing.append(ticker)
                    continue
                if len(arr) < args.min_series_points:
                    # We still use it, but record this diagnostic.
                    short = True
                else:
                    short = False
                series_map[ticker] = arr
                series_meta[ticker] = {
                    "first_date": str(first_date.date()),
                    "last_date": str(last_date.date()),
                    "n": len(arr),
                    "shorter_than_recommended": short,
                }

            usable = [t for t in tickers if t in series_map]
            if not usable:
                raise RuntimeError("No usable PIT price series.")

            sec_context = ""
            sec_sources: List[str] = []
            sec_ids: List[str] = []
            sec_omitted = 0

            if lane == "Hybrid":
                if sec_store is None:
                    raise RuntimeError("Hybrid row requires SEC store.")
                sec_context, sec_sources, sec_ids, sec_omitted = sec_store.retrieve(
                    query=question,
                    tickers=usable,
                    cutoff=cutoff,
                    max_tickers=args.max_sec_tickers,
                    max_chars=args.max_sec_context_chars,
                )

            total_generated = 0
            generation_sec = 0.0
            chunk_outputs: List[Dict[str, Any]] = []

            if len(usable) <= args.max_series_per_prompt:
                user_prompt, ts_list = direct_prompt(
                    question, usable, series_map, start, cutoff, sec_context
                )
                final, ntok, sec = backend.generate(
                    user_prompt, ts_list, args.max_new_tokens
                )
                total_generated += ntok
                generation_sec += sec
                hierarchical = False

            else:
                hierarchical = True
                for chunk_i, begin in enumerate(
                    range(0, len(usable), args.max_series_per_prompt), start=1
                ):
                    chunk = usable[begin: begin + args.max_series_per_prompt]
                    prompt, ts_list = chunk_prompt(
                        question, chunk, series_map, start, cutoff
                    )
                    analysis, ntok, sec = backend.generate(
                        prompt, ts_list, args.chunk_max_new_tokens
                    )
                    total_generated += ntok
                    generation_sec += sec
                    chunk_outputs.append({
                        "chunk_index": chunk_i,
                        "tickers": chunk,
                        "analysis": analysis,
                    })

                synth = synthesis_prompt(
                    question, start, cutoff, chunk_outputs, sec_context
                )
                final, ntok, sec = backend.generate(
                    synth, None, args.max_new_tokens
                )
                total_generated += ntok
                generation_sec += sec

            raw_series_evidence = compact_series_evidence(
                series_map, series_meta
            )
            actual_context = raw_series_evidence
            if chunk_outputs:
                actual_context += (
                    "\n\nHIERARCHICAL CHUNK ANALYSES:\n"
                    + json.dumps(chunk_outputs, ensure_ascii=False)
                )
            if sec_context:
                actual_context += "\n\nPOINT-IN-TIME SEC EVIDENCE:\n" + sec_context

            rec = {k: row.get(k, "") for k in row.index if not str(k).startswith("_")}
            rec.update({
                "Run_Key": run_key,
                "Model": args.model,
                "Provider": "local_huggingface",
                "Condition": CONDITION,
                "Lane_Normalized": lane,
                "Resolved_Tickers": " | ".join(usable),
                "Ticker_Resolution_Source": ticker_source,
                "Resolved_Ticker_Count": len(usable),
                "Missing_TS_Tickers": " | ".join(missing),
                "Context_Window_Start": str(start.date()),
                "Point_In_Time_Cutoff": str(cutoff.date()),
                "Cutoff_Source": cutoff_source,
                "Native_TS_History_Points_Target": args.history_points,
                "Native_TS_Series_Meta_JSON": json.dumps(series_meta, ensure_ascii=False),
                "Native_TS_Hierarchical": hierarchical,
                "Native_TS_Chunk_Count": len(chunk_outputs),
                "Native_TS_Chunk_Analyses_JSON": json.dumps(chunk_outputs, ensure_ascii=False),
                "SEC_Sources": " | ".join(sec_sources),
                "SEC_Context_IDs": " | ".join(sec_ids),
                "SEC_Tickers_Omitted": sec_omitted,
                "Context_Used": actual_context,
                "Final_Answer": final,
                "API_Calls": (len(chunk_outputs) + 1) if hierarchical else 1,
                "Completion_Tokens": total_generated,
                "Time_Generation_Sec": round(generation_sec, 3),
                "Time_Total_Sec": round(time.perf_counter() - t0, 3),
                "Used_Final_Benchmark_Response_As_Input": False,
                "Indicator_RAG_Used_Golden_Indicators": False,
                "Tool_Use_Used_Golden_Indicators": False,
                "Oracle_Used_Golden_Indicator_Selector": False,
                "Error": "",
            })

            append_csv(out, rec)
            done.add(run_key)
            success += 1

        except Exception as exc:
            print(f"\n[ERROR] {row.get('question_id')} | {repr(exc)}")
            rec = error_record(row, run_key, args.model, exc)
            append_csv(out, rec)
            errors += 1

    print("\n" + "=" * 96)
    print("ChatTS FINTRADEBENCH RUN COMPLETE")
    print("output:", out)
    print("success:", success)
    print("errors:", errors)
    print("=" * 96)


if __name__ == "__main__":
    main()
