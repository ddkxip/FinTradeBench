#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
FinTradeBench TimesFM 2.5 forecast-feature baseline with GPT-5.4-mini.

Trading:
    Question + compact TimesFM 2.5 zero-shot forecast features.

Hybrid:
    Same forecast features + PIT SEC evidence.

This is NOT described as TimesFM answering QA directly. It is a
forecast-augmented reasoning baseline.
"""

from __future__ import annotations

import argparse
import csv
import os
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from openai import OpenAI
from tqdm import tqdm

import fintradebench_core_conditions_vllm as core
from fintradebench_ts_ticker_resolution import resolve_timeseries_tickers


CONDITION = "timesfm25_features"
MODEL_LABEL = "gpt-5.4-mini+TimesFM2.5"


def append_csv(path: Path, rec: Dict[str, Any]):
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists() and path.stat().st_size > 0
    if exists:
        with path.open("r", encoding="utf-8", newline="") as f:
            cols = next(csv.reader(f))
        for c in cols:
            rec.setdefault(c, "")
        for c in rec:
            if c not in cols:
                raise RuntimeError(f"Existing schema lacks {c}: {path}")
    else:
        cols = list(rec.keys())

    with path.open("a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        if not exists:
            w.writeheader()
        w.writerow({c: rec.get(c, "") for c in cols})
        f.flush()


def prepare_retry(path: Path):
    if not path.exists():
        return
    df = pd.read_csv(path, low_memory=False)
    final = df.get("Final_Answer", pd.Series([""]*len(df))).fillna("").astype(str).str.strip()
    err = df.get("Error", pd.Series([""]*len(df))).fillna("").astype(str).str.strip()
    good = final.ne("") & err.eq("")
    if good.all():
        return
    backup = path.with_suffix(path.suffix + ".pre_retry_backup")
    if not backup.exists():
        path.replace(backup)
    df.loc[good].to_csv(path, index=False)


def successful(path: Path) -> set[str]:
    if not path.exists():
        return set()
    df = pd.read_csv(path, low_memory=False)
    final = df.get("Final_Answer", pd.Series([""]*len(df))).fillna("").astype(str).str.strip()
    err = df.get("Error", pd.Series([""]*len(df))).fillna("").astype(str).str.strip()
    return set(df.loc[final.ne("") & err.eq(""), "Run_Key"].astype(str))


class AzureGPT:
    def __init__(self, base_url: str, key: str, deployment: str):
        self.deployment = deployment
        self.client = OpenAI(
            base_url=base_url.rstrip("/") + "/",
            api_key=key,
            timeout=900,
            max_retries=0,
        )

    def generate(self, prompt: str, max_tokens: int) -> tuple[str,int,int,int,float]:
        t0 = time.perf_counter()
        last = None
        for attempt in range(1, 7):
            try:
                resp = self.client.chat.completions.create(
                    model=self.deployment,
                    messages=[{"role":"user","content":prompt}],
                    max_completion_tokens=max_tokens,
                    reasoning_effort="none",
                )
                choice = resp.choices[0]
                if str(choice.finish_reason or "").lower() == "length":
                    raise RuntimeError(
                        f"TRUNCATED_COMPLETION: max_completion_tokens={max_tokens}"
                    )
                text = core.norm_text(choice.message.content)
                if not text:
                    raise RuntimeError("Azure GPT returned blank content.")
                u = resp.usage
                return (
                    text,
                    int(getattr(u, "prompt_tokens", 0) or 0),
                    int(getattr(u, "completion_tokens", 0) or 0),
                    int(getattr(
                        getattr(u, "completion_tokens_details", None),
                        "reasoning_tokens", 0
                    ) or 0),
                    time.perf_counter() - t0,
                )
            except RuntimeError as exc:
                if "TRUNCATED_COMPLETION" in str(exc):
                    raise
                last = exc
            except Exception as exc:
                last = exc

            if attempt < 6:
                time.sleep(min(60, 2 ** (attempt-1) + random.random()))
        raise RuntimeError(f"Azure inference failed: {last}")


def feature_text(df: pd.DataFrame, tickers: List[str]) -> str:
    lines = [
        "TIMESFM 2.5 ZERO-SHOT FORECAST FEATURES",
        "Input to TimesFM: last 128 point-in-time daily adjusted-close observations.",
        "Forecast horizon: next 5 trading observations represented as consecutive steps.",
        "These are model forecasts, not observed future facts.",
        "",
        "Ticker | LastActual | F1 | F5 | Ret1 | Ret5 | ForecastSlope | PIWidth5",
    ]
    indexed = {str(r["ticker"]): r for _, r in df.iterrows()}
    for t in tickers:
        r = indexed.get(t)
        if r is None:
            lines.append(f"{t} | MISSING_TIMESFM_FEATURES")
            continue
        def f(name):
            x = pd.to_numeric(pd.Series([r.get(name)]), errors="coerce").iloc[0]
            return "NA" if pd.isna(x) else f"{float(x):.6g}"
        lines.append(
            f"{t} | {f('last_actual')} | {f('forecast_1')} | {f('forecast_h')} | "
            f"{f('forecast_return_1')} | {f('forecast_return_h')} | "
            f"{f('forecast_slope_per_step')} | {f('prediction_interval_width_h')}"
        )
    return "\n".join(lines)


def parser():
    p = argparse.ArgumentParser()
    p.add_argument("--questions", type=Path, required=True)
    p.add_argument("--combined-dir", type=Path, required=True)
    p.add_argument("--rag-store", type=Path, required=True)
    p.add_argument("--features", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--global-cutoff", default="2025-09-30")
    p.add_argument("--undated-policy", default="global_cutoff")
    p.add_argument("--deployment", default=os.getenv("AZURE_GPT54_DEPLOYMENT","ftb-gpt54mini"))
    p.add_argument("--azure-base-url", default=os.getenv("AZURE_OPENAI_BASE_URL",""))
    p.add_argument("--azure-api-key", default=os.getenv("AZURE_OPENAI_API_KEY",""))
    p.add_argument("--max-new-tokens", type=int, default=3000)
    p.add_argument("--sec-top-k-per-ticker", type=int, default=4)
    p.add_argument("--max-sec-tickers", type=int, default=12)
    p.add_argument("--max-sec-context-chars", type=int, default=30000)
    p.add_argument("--embed-model", default=core.EMBED_MODEL_NAME)
    p.add_argument("--rerank-model", default=core.RERANK_MODEL_NAME)
    p.add_argument("--retrieval-device", default="cpu")
    p.add_argument("--smoke-per-lane", type=int, default=None)
    p.add_argument("--retry-failed-only", action="store_true")
    return p


def main():
    args = parser().parse_args()
    if not args.azure_base_url or not args.azure_api_key:
        raise ValueError("Azure base URL/key missing.")

    qset = core.CoreQuestionSet(args.questions)
    qset.df = qset.df[qset.df["_lane_norm"].isin(["Trading","Hybrid"])].copy()
    if args.smoke_per_lane is not None:
        qset.df = pd.concat([
            qset.df[qset.df["_lane_norm"]=="Trading"].head(args.smoke_per_lane),
            qset.df[qset.df["_lane_norm"]=="Hybrid"].head(args.smoke_per_lane),
        ], axis=0).copy()

    store = core.CombinedSignalStore(args.combined_dir)
    features = pd.read_csv(args.features, low_memory=False)
    eligible_run_keys = set(
        features["row_uid"].astype(str)
    )
    
    before = len(qset.df)
    
    qset.df = qset.df[
        qset.df["_run_key"].astype(str).isin(eligible_run_keys)
    ].copy()
    
    print(
        f"[TSFM ELIGIBILITY] "
        f"{len(qset.df)}/{before} Trading+Hybrid questions "
        f"have TimesFM features"
    )
    sec_store = core.ExistingRAGSECStore(
        rag_store=args.rag_store,
        embed_model_name=args.embed_model,
        rerank_model_name=args.rerank_model,
        device=args.retrieval_device,
        top_k_per_ticker=args.sec_top_k_per_ticker,
        allow_undated_sec=False,
    )

    backend = AzureGPT(args.azure_base_url, args.azure_api_key, args.deployment)

    out = args.output_dir / f"{CONDITION}__gpt-5.4-mini_TimesFM2.5.csv"
    if args.retry_failed_only:
        prepare_retry(out)
    done = successful(out)

    global_cutoff = pd.Timestamp(args.global_cutoff).normalize()
    ok = bad = 0

    for _, row in tqdm(qset.df.iterrows(), total=len(qset.df), desc="GPT+TimesFM"):
        run_key = str(row["_run_key"])
        if run_key in done:
            continue

        t0 = time.perf_counter()
        try:
            question = core.norm_text(row.get("question"))
            lane = core.norm_text(row.get("_lane_norm"))
            tickers, ticker_source = resolve_timeseries_tickers(
                row,
                store,
            )
            start, cutoff, cutoff_source = core.resolve_question_window(
                row, global_cutoff, args.undated_policy, store, tickers
            )

            fsub = features[
                (features["row_uid"].astype(str) == run_key)
                & (features["ticker"].astype(str).isin(tickers))
            ].copy()
            if fsub.empty:
                raise RuntimeError("No TimesFM features for this question.")

            ts_context = feature_text(fsub, tickers)

            sec_context = ""
            sec_sources = []
            sec_ids = []
            sec_omitted = 0
            if lane == "Hybrid":
                sec_context, sec_sources, sec_ids, sec_omitted = sec_store.retrieve(
                    query=question,
                    tickers=tickers,
                    cutoff=cutoff,
                    max_tickers=args.max_sec_tickers,
                    max_chars=args.max_sec_context_chars,
                )

            prompt = f"""You are answering a point-in-time financial reasoning benchmark.

Question:
{question}

Question target window:
{start.date()} through {cutoff.date()}

{ts_context}
"""
            if sec_context:
                prompt += f"""

POINT-IN-TIME SEC EVIDENCE:
{sec_context}
"""

            prompt += """

Instructions:
- Answer the question directly.
- TimesFM values are forecasts produced only from historical observations at/before the cutoff; do not describe them as realized future prices.
- Use only supplied evidence and general financial reasoning.
- Do not invent unavailable fundamentals, indicators, dates, or tickers.
- For broad screening questions, consider all supplied tickers rather than cherry-picking examples.
- If evidence is insufficient, state the limitation.
"""

            answer, ptok, ctok, rtok, gen_sec = backend.generate(
                prompt, args.max_new_tokens
            )

            context_used = ts_context
            if sec_context:
                context_used += "\n\nPOINT-IN-TIME SEC EVIDENCE:\n" + sec_context

            rec = {k: row.get(k,"") for k in row.index if not str(k).startswith("_")}
            rec.update({
                "Run_Key": run_key,
                "Model": MODEL_LABEL,
                "Provider": "azure_gpt+bigquery_timesfm",
                "Deployment": args.deployment,
                "Condition": CONDITION,
                "Lane_Normalized": lane,
                "Resolved_Tickers": " | ".join(tickers),
                "Ticker_Resolution_Source": ticker_source,
                "Resolved_Ticker_Count": len(tickers),
                "Context_Window_Start": str(start.date()),
                "Point_In_Time_Cutoff": str(cutoff.date()),
                "Cutoff_Source": cutoff_source,
                "TimesFM_Model": "TimesFM 2.5",
                "TimesFM_History_Points": 128,
                "TimesFM_Horizon": 5,
                "TimesFM_Feature_Rows": len(fsub),
                "SEC_Sources": " | ".join(sec_sources),
                "SEC_Context_IDs": " | ".join(sec_ids),
                "SEC_Tickers_Omitted": sec_omitted,
                "Context_Used": context_used,
                "Final_Answer": answer,
                "API_Calls": 1,
                "Prompt_Tokens": ptok,
                "Completion_Tokens": ctok,
                "Reasoning_Tokens": rtok,
                "Reasoning_Effort": "none",
                "Time_Generation_Sec": round(gen_sec,3),
                "Time_Total_Sec": round(time.perf_counter()-t0,3),
                "Used_Final_Benchmark_Response_As_Input": False,
                "Indicator_RAG_Used_Golden_Indicators": False,
                "Tool_Use_Used_Golden_Indicators": False,
                "Oracle_Used_Golden_Indicator_Selector": False,
                "Error": "",
            })
            append_csv(out, rec)
            done.add(run_key)
            ok += 1

        except Exception as exc:
            rec = {k: row.get(k,"") for k in row.index if not str(k).startswith("_")}
            rec.update({
                "Run_Key": run_key,
                "Model": MODEL_LABEL,
                "Provider": "azure_gpt+bigquery_timesfm",
                "Deployment": args.deployment,
                "Condition": CONDITION,
                "Lane_Normalized": row.get("_lane_norm",""),
                "Final_Answer": "",
                "Used_Final_Benchmark_Response_As_Input": False,
                "Error": repr(exc),
            })
            append_csv(out, rec)
            print(f"\n[ERROR] {row.get('question_id')} | {repr(exc)}")
            bad += 1

    print("output:", out)
    print("success:", ok, "errors:", bad)


if __name__ == "__main__":
    main()
