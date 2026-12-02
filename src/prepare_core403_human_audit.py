#!/usr/bin/env python3
"""
Prepare a blinded human quality-audit file for the FinTradeBench Core403 benchmark.

The audit is about BENCHMARK QUALITY, not model performance:
- question clarity/answerability
- reference answer correctness
- support by point-in-time evidence
- golden-indicator adequacy
- entity/time alignment
- overall accept/edit/adjudicate/exclude disposition

Claude Desktop should only create the interface; a human enters every rating.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Iterable

os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["OMP_NUM_THREADS"]="1"
os.environ["MKL_NUM_THREADS"]="1"
os.environ["NUMEXPR_NUM_THREADS"]="1"
os.environ["VECLIB_MAXIMUM_THREADS"]="1"
os.environ["BLIS_NUM_THREADS"]="1"

import pandas as pd

QUESTION_CANDIDATES = [
    "question", "Question", "Query", "query", "prompt", "Prompt"
]
ANSWER_CANDIDATES = [
    "Final_Benchmark_Response", "final_benchmark_response",
    "Benchmark_Response", "benchmark_response",
    "Gold_Answer", "gold_answer", "Golden_Answer", "golden_answer",
    "Reference_Answer", "reference_answer", "answer_conclusion_summary",
    "Answer", "answer"
]
GI_CANDIDATES = [
    "Golden_Indicators_JSON", "golden_indicators_json",
    "Golden_Indicators", "golden_indicators",
    "G.I.", "GI"
]
LANE_CANDIDATES = [
    "Lane", "lane", "Category", "category", "Question_Type", "question_type"
]
ROWUID_CANDIDATES = [
    "row_uid", "Row_UID", "Run_Key", "run_key", "Question_ID_Normalized",
    "question_id", "Question_ID"
]
ORIGIN_CANDIDATES = ["origin", "Origin", "Origin_Normalized", "source_origin"]
CUTOFF_CANDIDATES = [
    "Point_In_Time_Cutoff", "point_in_time_cutoff", "Cutoff", "cutoff",
    "as_of_period_end", "as_of_reference_text", "Date", "date"
]
TICKER_CANDIDATES = [
    "Resolved_Tickers", "resolved_tickers", "Ticker", "ticker", "Tickers", "tickers",
    "Company", "company", "Company_Name", "company_name"
]

def norm(v: Any) -> str:
    if v is None:
        return ""
    try:
        if pd.isna(v):
            return ""
    except Exception:
        pass
    return str(v).strip()

def first_col(df: pd.DataFrame, candidates: Iterable[str], required=False) -> str | None:
    for c in candidates:
        if c in df.columns:
            return c
    if required:
        raise KeyError(
            "Could not find a required column. Tried:\n  "
            + "\n  ".join(candidates)
            + "\n\nAvailable columns:\n  "
            + "\n  ".join(map(str, df.columns))
        )
    return None

def lane_norm(v: Any) -> str:
    s = norm(v).lower()
    if s.startswith("fund") or s == "f":
        return "Fundamental"
    if s.startswith("trad") or s in {"t","v"}:
        return "Trading"
    if s.startswith("hyb") or s in {"ft","f+t"}:
        return "Hybrid"
    return norm(v)

def build_id_series(df: pd.DataFrame) -> pd.Series:
    c = first_col(df, ROWUID_CANDIDATES, required=True)
    return df[c].fillna("").astype(str).str.strip()

def evidence_map(evidence_file: Path) -> dict[str, dict]:
    df = pd.read_csv(evidence_file, low_memory=False)
    ids = build_id_series(df)
    ctx_col = first_col(df, ["Context_Used","Indicator_Context","Canonical_Judge_Evidence","Retrieved_Context"])
    if ctx_col is None:
        raise KeyError(
            f"{evidence_file} has no Context_Used/Indicator_Context/Canonical_Judge_Evidence column."
        )

    lane_col = first_col(df, LANE_CANDIDATES)
    cutoff_col = first_col(df, CUTOFF_CANDIDATES)
    ticker_col = first_col(df, TICKER_CANDIDATES)

    out = {}
    for i, rid in ids.items():
        if not rid:
            continue
        row = df.loc[i]
        out[rid] = {
            "Canonical_Evidence": norm(row.get(ctx_col)),
            "Evidence_Lane": lane_norm(row.get(lane_col)) if lane_col else "",
            "Evidence_Cutoff": norm(row.get(cutoff_col)) if cutoff_col else "",
            "Evidence_Tickers": norm(row.get(ticker_col)) if ticker_col else "",
        }
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--core-csv", type=Path, required=True)
    ap.add_argument("--evidence-file", type=Path, required=True,
                    help="A deterministic PIT indicator-context CSV. Recommended: Qwen3.8 indicator_rag source file.")
    ap.add_argument("--output-dir", type=Path, required=True)
    args = ap.parse_args()

    core = pd.read_csv(args.core_csv, low_memory=False)
    if len(core) != 403:
        raise SystemExit(f"Expected 403 Core rows, found {len(core)} in {args.core_csv}")

    qcol = first_col(core, QUESTION_CANDIDATES, required=True)
    acol = first_col(core, ANSWER_CANDIDATES, required=True)
    gicol = first_col(core, GI_CANDIDATES)
    lcol = first_col(core, LANE_CANDIDATES, required=True)
    ocol = first_col(core, ORIGIN_CANDIDATES)
    ccol = first_col(core, CUTOFF_CANDIDATES)
    tcol = first_col(core, TICKER_CANDIDATES)
    idcol = first_col(core, ROWUID_CANDIDATES, required=True)

    emap = evidence_map(args.evidence_file)

    rows = []
    for _, r in core.iterrows():
        rid = norm(r.get(idcol))
        e = emap.get(rid, {})
        rows.append({
            "Audit_ID": rid,
            "Lane": lane_norm(r.get(lcol)),
            "Origin": norm(r.get(ocol)) if ocol else "",
            "Ticker_or_Company": norm(r.get(tcol)) if tcol else e.get("Evidence_Tickers",""),
            "Point_In_Time_Cutoff": norm(r.get(ccol)) if ccol else e.get("Evidence_Cutoff",""),
            "Question": norm(r.get(qcol)),
            "Reference_Answer": norm(r.get(acol)),
            "Golden_Indicators": norm(r.get(gicol)) if gicol else "",
            "Canonical_PIT_Evidence": e.get("Canonical_Evidence",""),
            "Evidence_Available": "Yes" if norm(e.get("Canonical_Evidence","")) else "No",

            # Human-entered fields
            "Question_Clarity": "",              # Pass / Minor issue / Major issue
            "Reference_Answer_Correctness": "", # Correct / Minor correction / Major incorrect / Unverifiable
            "Evidence_Support": "",              # Full / Partial / Unsupported / Evidence missing
            "Golden_Indicator_Adequacy": "",     # Adequate / Minor issue / Missing critical / Incorrect / N/A
            "Entity_Time_Alignment": "",         # Pass / Unclear / Fail
            "Fatal_Flaw": "",                    # No / Yes
            "Fatal_Flaw_Type": "",               # controlled vocabulary
            "Overall_Disposition": "",           # Accept / Accept minor edit / Needs adjudication / Exclude
            "Human_Notes": "",
        })

    audit = pd.DataFrame(rows)

    # Deterministic ordering: lane then Audit_ID. This is an audit, not a randomized judge study.
    lane_order = pd.Categorical(audit["Lane"], ["Fundamental","Trading","Hybrid"], ordered=True)
    audit = audit.assign(_lane_order=lane_order).sort_values(["_lane_order","Audit_ID"]).drop(columns="_lane_order")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    audit_path = args.output_dir / "core403_human_quality_audit.csv"
    audit.to_csv(audit_path, index=False)

    manifest = {
        "core_rows": int(len(audit)),
        "unique_ids": int(audit["Audit_ID"].nunique()),
        "lane_counts": audit["Lane"].value_counts().to_dict(),
        "origin_counts": audit["Origin"].value_counts(dropna=False).to_dict(),
        "evidence_available_counts": audit["Evidence_Available"].value_counts().to_dict(),
        "core_csv": str(args.core_csv),
        "evidence_file": str(args.evidence_file),
    }
    (args.output_dir/"core403_human_quality_audit_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )

    print(audit[["Lane","Origin","Evidence_Available"]].value_counts().sort_index())
    print("\nManifest:")
    print(json.dumps(manifest, indent=2))
    print("\nWROTE:", audit_path)
    print("CORE403_HUMAN_AUDIT_PREP_OK")

if __name__ == "__main__":
    main()
