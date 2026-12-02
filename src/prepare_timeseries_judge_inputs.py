#!/usr/bin/env python3
"""
Prepare a COMMON successful-row subset for the two FinTradeBench time-series
conditions before Claude Sonnet 4.5 judging.

Why:
- ChatTS and GPT+TimesFM should be compared on exactly the same row_uids.
- The frozen canonical market-data universe may make one Core question
  time-series-ineligible (currently FTB-0061 / Moderna if MRNA is absent).
- Failed/blank generation rows must not be sent to the judge.

This script never changes the generator outputs. It writes judge-only copies.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
from typing import Tuple

# Avoid login-node OpenBLAS thread explosions before importing pandas.
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["BLIS_NUM_THREADS"] = "1"

import pandas as pd


def text_series(df: pd.DataFrame, name: str) -> pd.Series:
    if name not in df.columns:
        return pd.Series([""] * len(df), index=df.index, dtype=str)
    return df[name].fillna("").astype(str).str.strip()


def key_column(df: pd.DataFrame) -> str:
    for c in ["Run_Key", "row_uid", "question_id"]:
        if c in df.columns:
            return c
    raise ValueError("No Run_Key / row_uid / question_id column found.")


def successful_latest(df: pd.DataFrame, label: str) -> Tuple[pd.DataFrame, str]:
    key = key_column(df)
    work = df.copy()
    work[key] = work[key].astype(str)

    answer = text_series(work, "Final_Answer")
    error = text_series(work, "Error")
    work["_valid"] = answer.ne("") & error.eq("")
    work["_order"] = range(len(work))

    # Prefer a valid row; within equal validity keep latest physical row.
    work = work.sort_values([key, "_valid", "_order"])
    work = work.drop_duplicates(key, keep="last")
    work = work.sort_values("_order")

    total_unique = work[key].nunique()
    invalid = int((~work["_valid"]).sum())
    valid = work[work["_valid"]].copy()

    print(
        f"[{label}] unique source keys={total_unique} | "
        f"successful={len(valid)} | invalid/failed={invalid}"
    )

    valid = valid.drop(columns=["_valid", "_order"])
    return valid, key


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--chatts", type=Path, required=True)
    p.add_argument("--timesfm-gpt", type=Path, required=True)
    p.add_argument("--output-root", type=Path, required=True)
    p.add_argument("--expected-common", type=int, default=259)
    args = p.parse_args()

    if not args.chatts.exists():
        raise FileNotFoundError(args.chatts)
    if not args.timesfm_gpt.exists():
        raise FileNotFoundError(args.timesfm_gpt)

    chat = pd.read_csv(args.chatts, low_memory=False)
    tfm = pd.read_csv(args.timesfm_gpt, low_memory=False)

    chat, chat_key = successful_latest(chat, "ChatTS")
    tfm, tfm_key = successful_latest(tfm, "GPT+TimesFM")

    chat_keys = set(chat[chat_key].astype(str))
    tfm_keys = set(tfm[tfm_key].astype(str))
    common = sorted(chat_keys & tfm_keys)

    only_chat = sorted(chat_keys - tfm_keys)
    only_tfm = sorted(tfm_keys - chat_keys)

    print()
    print("COMMON SUCCESSFUL KEYS:", len(common))
    print("ChatTS-only successful keys:", len(only_chat))
    print("GPT+TimesFM-only successful keys:", len(only_tfm))
    if only_chat:
        print("  ChatTS-only:", only_chat[:30])
    if only_tfm:
        print("  GPT+TimesFM-only:", only_tfm[:30])

    if args.expected_common is not None and len(common) != args.expected_common:
        raise SystemExit(
            f"Expected common subset={args.expected_common}, got {len(common)}. "
            "Do not launch the final judge until this is understood."
        )

    chat_sub = chat[chat[chat_key].astype(str).isin(common)].copy()
    tfm_sub = tfm[tfm[tfm_key].astype(str).isin(common)].copy()

    # Stable ordering makes audit/debug easier.
    chat_sub["_judge_common_key"] = chat_sub[chat_key].astype(str)
    tfm_sub["_judge_common_key"] = tfm_sub[tfm_key].astype(str)
    chat_sub = chat_sub.sort_values("_judge_common_key").drop(columns="_judge_common_key")
    tfm_sub = tfm_sub.sort_values("_judge_common_key").drop(columns="_judge_common_key")

    chat_out_dir = args.output_root / "bytedance-research_ChatTS-8B"
    tfm_out_dir = args.output_root / "gpt-5.4-mini_TimesFM2.5"
    chat_out_dir.mkdir(parents=True, exist_ok=True)
    tfm_out_dir.mkdir(parents=True, exist_ok=True)

    chat_out = chat_out_dir / "native_ts_reasoning__bytedance-research_ChatTS-8B.csv"
    tfm_out = tfm_out_dir / "timesfm25_features__gpt-5.4-mini_TimesFM2.5.csv"

    chat_sub.to_csv(chat_out, index=False)
    tfm_sub.to_csv(tfm_out, index=False)

    # Manifest based on ChatTS rows, with TimesFM lane/question cross-checks.
    manifest_rows = []
    tfm_by_key = {
        str(r[tfm_key]): r
        for _, r in tfm_sub.iterrows()
    }
    for _, r in chat_sub.iterrows():
        k = str(r[chat_key])
        t = tfm_by_key[k]
        manifest_rows.append({
            "Run_Key": k,
            "question_id": r.get("question_id", ""),
            "Lane": r.get("Lane_Normalized", r.get("lane", "")),
            "Origin": r.get("origin", ""),
            "ChatTS_Model": r.get("Model", ""),
            "ChatTS_Condition": r.get("Condition", ""),
            "TimesFM_Model": t.get("Model", ""),
            "TimesFM_Condition": t.get("Condition", ""),
        })

    manifest = pd.DataFrame(manifest_rows)
    manifest_path = args.output_root / "timeseries_common_subset_manifest.csv"
    manifest.to_csv(manifest_path, index=False)

    coverage = {
        "chatts_successful_unique": len(chat_keys),
        "timesfm_gpt_successful_unique": len(tfm_keys),
        "common_successful": len(common),
        "chatts_only": only_chat,
        "timesfm_gpt_only": only_tfm,
        "expected_common": args.expected_common,
    }
    (args.output_root / "timeseries_common_subset_coverage.json").write_text(
        json.dumps(coverage, indent=2),
        encoding="utf-8",
    )

    print()
    print("WROTE:", chat_out)
    print("WROTE:", tfm_out)
    print("WROTE:", manifest_path)
    if "Lane" in manifest:
        print("\nCOMMON LANE COUNTS:")
        print(manifest["Lane"].value_counts(dropna=False).to_string())
    print("\nFINTRADEBENCH_TS_JUDGE_INPUTS_OK")


if __name__ == "__main__":
    main()
