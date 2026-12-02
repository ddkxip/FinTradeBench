#!/usr/bin/env python3
"""
FinTradeBench Claude-4.5 judge analysis
=======================================

Consumes the FINAL v2 judge CSV trees and writes reviewer/paper-ready descriptive,
paired, QC, and time-series-common-subset analyses.

Key principles
--------------
- Uses row_uid as the primary paired key.
- Keeps only Judge_Status == OK for quality summaries.
- Reports raw 1-5 Likert scores as primary; 0-100 is only a linear rescaling.
- Uses paired question-level deltas whenever two conditions are compared.
- Uses nonparametric bootstrap CIs over paired row_uids.
- Optionally reports Wilcoxon signed-rank p-values if scipy is installed.
- Applies Holm correction within each study.
- Never combines unlike protocols silently: every row carries a Study label.
"""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

# Must be set before NumPy / pandas import on this cluster.
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["BLIS_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd

try:
    from scipy.stats import wilcoxon
except Exception:
    wilcoxon = None


EXPECTED_JUDGE_VERSION = "ftb_claude45_evidence_v2"

DEFAULT_ROOTS = {
    "old_controlled": "judge_results_claude45/analysis_results_core403",
    "refresh_controlled": "judge_results_claude45/analysis_results_core403_refresh2026",
    "refresh_ragnorag": "judge_results_claude45/analysis_results_refresh2026_rag_norag",
    "timeseries": "judge_results_claude45/analysis_results_timeseries2026_common",
}

BOOL_COLS = [
    "Major_Factual_or_Numerical_Error",
    "Unsupported_Specific_Claims",
    "Wrong_Entity_or_Period",
    "Incomplete_or_Truncated",
    "Nonanswer_or_Refusal",
    "Judge_Evidence_Was_Truncated",
    "Source_Had_Error",
    "Source_Used_Final_Benchmark_Response_As_Input",
    "Deterministic_Suspicious_Ending",
]

NUMERIC_COLS = [
    "Accuracy",
    "Completeness",
    "Relevance",
    "Clarity",
    "Judge_Mean_Likert",
    "Judge_Normalized_Score_0_100",
    "Metric_Precision",
    "Metric_Recall",
    "Metric_F1",
    "Judge_Evidence_Chars",
    "Judge_Input_Tokens",
    "Judge_Output_Tokens",
    "Judge_Latency_Sec",
    "Judge_API_Attempts",
]


def norm(x) -> str:
    if x is None:
        return ""
    try:
        if pd.isna(x):
            return ""
    except Exception:
        pass
    return str(x).strip()


def to_bool_series(s: pd.Series) -> pd.Series:
    return (
        s.fillna("")
         .astype(str)
         .str.strip()
         .str.lower()
         .isin({"true", "1", "yes", "y"})
    )


def normalize_lane(x: str) -> str:
    s = norm(x).lower()
    if s.startswith("fund"):
        return "Fundamental"
    if s.startswith("trad") or s.startswith("vol"):
        return "Trading"
    if s.startswith("hyb") or s.startswith("ft"):
        return "Hybrid"
    return norm(x) or "Unknown"


def parse_study_specs(items: Sequence[str], base_dir: Path) -> Dict[str, Path]:
    if not items:
        return {k: base_dir / v for k, v in DEFAULT_ROOTS.items()}
    out: Dict[str, Path] = {}
    for item in items:
        if "=" not in item:
            raise ValueError("--study must be LABEL=PATH")
        label, raw = item.split("=", 1)
        p = Path(raw)
        if not p.is_absolute():
            p = base_dir / p
        out[label.strip()] = p
    return out


def load_one_judge_file(path: Path, study: str) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)
    if "Judge_Status" not in df.columns:
        raise ValueError("not a v2 judge file: missing Judge_Status")

    # Keep the latest record per source row. This handles resume/retry append files.
    if "Source_Row_Key" in df.columns:
        df = df.drop_duplicates("Source_Row_Key", keep="last")
    elif "Judge_Key" in df.columns:
        df = df.drop_duplicates("Judge_Key", keep="last")

    df = df.copy()
    df["Study"] = study
    df["Judge_File"] = str(path)

    if "Lane" in df.columns:
        df["Lane"] = df["Lane"].apply(normalize_lane)
    else:
        df["Lane"] = "Unknown"

    for c in NUMERIC_COLS:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    for c in BOOL_COLS:
        if c in df.columns:
            df[c] = to_bool_series(df[c])

    # Stable benchmark key.
    if "row_uid" in df.columns:
        df["Pair_Key"] = df["row_uid"].astype(str)
    elif "Run_Key" in df.columns:
        df["Pair_Key"] = df["Run_Key"].astype(str)
    else:
        df["Pair_Key"] = df["Source_Row_Key"].astype(str)

    return df


def load_all(studies: Dict[str, Path]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    frames = []
    root_rows = []

    for study, root in studies.items():
        if not root.exists():
            root_rows.append({
                "Study": study,
                "Root": str(root),
                "Exists": False,
                "Judge_Files": 0,
                "Rows": 0,
            })
            print(f"[WARN] Missing study root: {study}: {root}")
            continue

        files = sorted(root.rglob("*__claude45_judge.csv"))
        if not files:
            print(f"[WARN] No judge CSVs under: {root}")

        nrows = 0
        for path in files:
            try:
                df = load_one_judge_file(path, study)
            except Exception as exc:
                print(f"[WARN] Skipping {path}: {exc}")
                continue
            nrows += len(df)
            frames.append(df)

        root_rows.append({
            "Study": study,
            "Root": str(root),
            "Exists": True,
            "Judge_Files": len(files),
            "Rows": nrows,
        })

    if not frames:
        raise SystemExit("No judge data loaded.")

    return pd.concat(frames, ignore_index=True, sort=False), pd.DataFrame(root_rows)


def bootstrap_mean_ci(values: np.ndarray, n_boot: int, seed: int) -> Tuple[float, float]:
    vals = np.asarray(values, dtype=float)
    vals = vals[np.isfinite(vals)]
    if len(vals) == 0:
        return np.nan, np.nan
    if len(vals) == 1:
        return float(vals[0]), float(vals[0])
    rng = np.random.default_rng(seed)
    # Chunked bootstrap to avoid a giant allocation.
    means = np.empty(n_boot, dtype=float)
    chunk = 500
    pos = 0
    while pos < n_boot:
        m = min(chunk, n_boot - pos)
        idx = rng.integers(0, len(vals), size=(m, len(vals)))
        means[pos:pos+m] = vals[idx].mean(axis=1)
        pos += m
    lo, hi = np.quantile(means, [0.025, 0.975])
    return float(lo), float(hi)


def summarize_groups(ok: pd.DataFrame, group_cols: List[str], n_boot: int, seed: int) -> pd.DataFrame:
    rows = []
    for keys, g in ok.groupby(group_cols, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        rec = dict(zip(group_cols, keys))
        score = pd.to_numeric(g["Judge_Mean_Likert"], errors="coerce").dropna().to_numpy()
        lo, hi = bootstrap_mean_ci(score, n_boot=n_boot, seed=seed + len(rows))

        rec.update({
            "N": int(len(g)),
            "Unique_Row_UIDs": int(g["Pair_Key"].nunique()),
            "Judge_Mean_Likert": float(np.nanmean(score)) if len(score) else np.nan,
            "Judge_Mean_Likert_CI95_Low": lo,
            "Judge_Mean_Likert_CI95_High": hi,
            "Judge_Normalized_0_100": (
                float(np.nanmean(score) * 20.0) if len(score) else np.nan
            ),
        })

        for c in ["Accuracy", "Completeness", "Relevance", "Clarity",
                  "Metric_Precision", "Metric_Recall", "Metric_F1"]:
            if c in g.columns:
                rec[c] = pd.to_numeric(g[c], errors="coerce").mean()

        for c in [
            "Major_Factual_or_Numerical_Error",
            "Unsupported_Specific_Claims",
            "Wrong_Entity_or_Period",
            "Incomplete_or_Truncated",
            "Nonanswer_or_Refusal",
        ]:
            if c in g.columns:
                rec[c + "_Rate"] = g[c].astype(bool).mean()

        if "Judge_Evidence_Chars" in g.columns:
            ev = pd.to_numeric(g["Judge_Evidence_Chars"], errors="coerce")
            rec["Evidence_Chars_Median"] = ev.median()
            rec["Evidence_Chars_LT100_Rate"] = (ev < 100).mean()

        rows.append(rec)
    return pd.DataFrame(rows)


def holm_adjust(pvals: Sequence[float]) -> np.ndarray:
    p = np.asarray(pvals, dtype=float)
    out = np.full(len(p), np.nan)
    valid = np.where(np.isfinite(p))[0]
    if len(valid) == 0:
        return out

    order = valid[np.argsort(p[valid])]
    m = len(order)
    adjusted_sorted = []
    running = 0.0
    for rank, idx in enumerate(order):
        adj = min(1.0, (m - rank) * p[idx])
        running = max(running, adj)
        adjusted_sorted.append(running)
    for idx, adj in zip(order, adjusted_sorted):
        out[idx] = adj
    return out


def paired_effect(
    left: pd.DataFrame,
    right: pd.DataFrame,
    label: str,
    study: str,
    model_label: str,
    lane: str,
    n_boot: int,
    seed: int,
) -> Optional[dict]:
    cols = ["Pair_Key", "Judge_Mean_Likert"]
    a = left[cols].dropna().drop_duplicates("Pair_Key", keep="last")
    b = right[cols].dropna().drop_duplicates("Pair_Key", keep="last")

    pair = a.merge(b, on="Pair_Key", suffixes=("_Left", "_Right"), how="inner")
    if pair.empty:
        return None

    d = (
        pd.to_numeric(pair["Judge_Mean_Likert_Left"], errors="coerce")
        - pd.to_numeric(pair["Judge_Mean_Likert_Right"], errors="coerce")
    ).dropna().to_numpy()

    if len(d) == 0:
        return None

    lo, hi = bootstrap_mean_ci(d, n_boot=n_boot, seed=seed)
    p = np.nan
    if wilcoxon is not None and len(d) >= 2 and np.any(np.abs(d) > 1e-12):
        try:
            p = float(wilcoxon(d, zero_method="wilcox", alternative="two-sided").pvalue)
        except Exception:
            p = np.nan

    return {
        "Study": study,
        "Comparison": label,
        "Model_or_Pair": model_label,
        "Lane": lane,
        "N_Paired": len(d),
        "Mean_Delta_Likert": float(np.mean(d)),
        "Median_Delta_Likert": float(np.median(d)),
        "Mean_Delta_0_100": float(np.mean(d) * 20.0),
        "Bootstrap_CI95_Low_Likert": lo,
        "Bootstrap_CI95_High_Likert": hi,
        "Bootstrap_CI95_Low_0_100": lo * 20.0,
        "Bootstrap_CI95_High_0_100": hi * 20.0,
        "Win_Rate_Left": float(np.mean(d > 0)),
        "Tie_Rate": float(np.mean(np.isclose(d, 0))),
        "Loss_Rate_Left": float(np.mean(d < 0)),
        "Wilcoxon_p": p,
    }


def same_model_pairs(ok: pd.DataFrame, n_boot: int, seed: int) -> pd.DataFrame:
    specs = [
        ("rag", "no_rag", "RAG - No-RAG"),
        ("raw_rag", "closed_book", "Raw-RAG - Closed-book"),
        ("indicator_rag", "raw_rag", "Indicator - Raw-RAG"),
        ("tool_use", "raw_rag", "Tool - Raw-RAG"),
        ("tool_use", "indicator_rag", "Tool - Indicator"),
        ("oracle", "indicator_rag", "Oracle - Indicator"),
        ("oracle", "tool_use", "Oracle - Tool"),
    ]

    rows = []
    counter = 0
    for study, sg in ok.groupby("Study"):
        for model, mg in sg.groupby("Generator_Model"):
            present = set(mg["Condition"].astype(str))
            for lcond, rcond, label in specs:
                if lcond not in present or rcond not in present:
                    continue
                for lane in ["ALL", "Fundamental", "Trading", "Hybrid"]:
                    if lane == "ALL":
                        left = mg[mg["Condition"] == lcond]
                        right = mg[mg["Condition"] == rcond]
                    else:
                        left = mg[(mg["Condition"] == lcond) & (mg["Lane"] == lane)]
                        right = mg[(mg["Condition"] == rcond) & (mg["Lane"] == lane)]
                    rec = paired_effect(
                        left, right, label, study, model, lane,
                        n_boot=n_boot, seed=seed + counter,
                    )
                    counter += 1
                    if rec is not None:
                        rows.append(rec)

    out = pd.DataFrame(rows)
    if not out.empty:
        out["Wilcoxon_p_Holm_Within_Study"] = np.nan
        for study, idx in out.groupby("Study").groups.items():
            vals = out.loc[idx, "Wilcoxon_p"].to_numpy(dtype=float)
            out.loc[idx, "Wilcoxon_p_Holm_Within_Study"] = holm_adjust(vals)
    return out


def timeseries_pair(ok: pd.DataFrame, n_boot: int, seed: int) -> pd.DataFrame:
    ts = ok[ok["Study"] == "timeseries"].copy()
    if ts.empty:
        return pd.DataFrame()

    left = ts[ts["Condition"] == "timesfm25_features"]
    right = ts[ts["Condition"] == "native_ts_reasoning"]
    if left.empty or right.empty:
        return pd.DataFrame()

    left_model = ", ".join(sorted(set(left["Generator_Model"].astype(str))))
    right_model = ", ".join(sorted(set(right["Generator_Model"].astype(str))))
    model_label = f"{left_model} vs {right_model}"

    rows = []
    for i, lane in enumerate(["ALL", "Trading", "Hybrid"]):
        if lane == "ALL":
            a, b = left, right
        else:
            a = left[left["Lane"] == lane]
            b = right[right["Lane"] == lane]
        rec = paired_effect(
            a, b,
            "TimesFM+GPT - ChatTS",
            "timeseries",
            model_label,
            lane,
            n_boot=n_boot,
            seed=seed + i,
        )
        if rec:
            rows.append(rec)

    out = pd.DataFrame(rows)
    if not out.empty:
        out["Wilcoxon_p_Holm_Within_Study"] = holm_adjust(
            out["Wilcoxon_p"].to_numpy(dtype=float)
        )
    return out


def qc_tables(all_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    # File/model/condition status QC.
    rows = []
    for keys, g in all_df.groupby(
        ["Study", "Generator_Model", "Condition", "Judge_File"],
        dropna=False,
    ):
        study, model, cond, jf = keys
        status = g["Judge_Status"].fillna("").astype(str)
        rec = {
            "Study": study,
            "Generator_Model": model,
            "Condition": cond,
            "Judge_File": jf,
            "Rows": len(g),
            "Unique_Row_UIDs": g["Pair_Key"].nunique(),
            "OK": int((status == "OK").sum()),
            "JUDGE_ERROR": int((status == "JUDGE_ERROR").sum()),
            "SOURCE_INVALID": int((status == "SOURCE_INVALID").sum()),
        }
        if "Judge_Version" in g:
            rec["Judge_Versions"] = " | ".join(sorted(set(g["Judge_Version"].dropna().astype(str))))
        if "Judge_Evidence_Was_Truncated" in g:
            rec["Evidence_Truncated_Rate"] = g["Judge_Evidence_Was_Truncated"].astype(bool).mean()
        if "Source_Used_Final_Benchmark_Response_As_Input" in g:
            rec["Reference_Response_Input_True_Count"] = int(
                g["Source_Used_Final_Benchmark_Response_As_Input"].astype(bool).sum()
            )
        if "Judge_Output_Tokens" in g:
            tok = pd.to_numeric(g["Judge_Output_Tokens"], errors="coerce")
            rec["Judge_Output_Tokens_Max"] = tok.max()
            rec["Judge_Output_Tokens_GE1950_Rate"] = (tok >= 1950).mean()
        rows.append(rec)

    qc = pd.DataFrame(rows)

    # Evidence asymmetry diagnostic.
    ev_rows = []
    ok = all_df[all_df["Judge_Status"] == "OK"].copy()
    for keys, g in ok.groupby(["Study", "Condition"], dropna=False):
        study, cond = keys
        ev = pd.to_numeric(g.get("Judge_Evidence_Chars"), errors="coerce")
        ev_rows.append({
            "Study": study,
            "Condition": cond,
            "N": len(g),
            "Evidence_Chars_Median": ev.median(),
            "Evidence_Chars_Mean": ev.mean(),
            "Evidence_Chars_LT100_Rate": (ev < 100).mean(),
            "Evidence_Truncated_Rate": (
                g["Judge_Evidence_Was_Truncated"].astype(bool).mean()
                if "Judge_Evidence_Was_Truncated" in g else np.nan
            ),
        })
    evidence = pd.DataFrame(ev_rows)
    return qc, evidence


def timeseries_common_crossstudy(ok: pd.DataFrame) -> pd.DataFrame:
    ts = ok[ok["Study"] == "timeseries"]
    if ts.empty:
        return pd.DataFrame()

    # Intersection of the two specialized TS conditions.
    sets = []
    for cond in ["native_ts_reasoning", "timesfm25_features"]:
        s = set(ts.loc[ts["Condition"] == cond, "Pair_Key"].astype(str))
        if s:
            sets.append(s)
    if len(sets) < 2:
        return pd.DataFrame()

    common = set.intersection(*sets)
    work = ok[ok["Pair_Key"].astype(str).isin(common)].copy()

    # We only summarize groups with very high coverage on this common TS subset.
    rows = []
    for keys, g in work.groupby(["Study", "Generator_Model", "Condition"], dropna=False):
        study, model, cond = keys
        gg = g.drop_duplicates("Pair_Key", keep="last")
        n = gg["Pair_Key"].nunique()
        coverage = n / len(common) if common else np.nan
        if coverage < 0.95:
            continue
        rows.append({
            "Study": study,
            "Generator_Model": model,
            "Condition": cond,
            "N_on_TS_Common": n,
            "TS_Common_Coverage": coverage,
            "Judge_Mean_Likert": pd.to_numeric(
                gg["Judge_Mean_Likert"], errors="coerce"
            ).mean(),
            "Judge_Normalized_0_100": pd.to_numeric(
                gg["Judge_Mean_Likert"], errors="coerce"
            ).mean() * 20.0,
            "Accuracy": pd.to_numeric(gg["Accuracy"], errors="coerce").mean(),
            "Completeness": pd.to_numeric(gg["Completeness"], errors="coerce").mean(),
            "Relevance": pd.to_numeric(gg["Relevance"], errors="coerce").mean(),
            "Clarity": pd.to_numeric(gg["Clarity"], errors="coerce").mean(),
            "Metric_F1": pd.to_numeric(gg.get("Metric_F1"), errors="coerce").mean(),
        })

    return pd.DataFrame(rows)


def write_markdown_snapshot(
    outdir: Path,
    roots: pd.DataFrame,
    qc: pd.DataFrame,
    summary: pd.DataFrame,
    paired: pd.DataFrame,
    evidence: pd.DataFrame,
):
    lines = []
    lines.append("# FinTradeBench final judge analysis snapshot\n")
    lines.append("## Loaded roots\n")
    lines.append(roots.to_markdown(index=False) if not roots.empty else "(none)")
    lines.append("\n## QC flags to inspect\n")
    bad = qc[
        (qc["JUDGE_ERROR"] > 0)
        | (qc["SOURCE_INVALID"] > 0)
        | (qc.get("Reference_Response_Input_True_Count", 0) > 0)
    ] if not qc.empty else qc
    lines.append(
        bad.to_markdown(index=False)
        if not bad.empty
        else "No JUDGE_ERROR / SOURCE_INVALID / reference-input flags detected."
    )
    lines.append("\n## Overall mean judge score\n")
    overall = summary[summary.get("Lane", "ALL") == "ALL"] if "Lane" in summary else summary
    cols = [
        c for c in [
            "Study", "Generator_Model", "Condition", "N",
            "Judge_Mean_Likert", "Judge_Mean_Likert_CI95_Low",
            "Judge_Mean_Likert_CI95_High", "Judge_Normalized_0_100",
            "Accuracy", "Completeness", "Relevance", "Clarity", "Metric_F1"
        ] if c in overall.columns
    ]
    lines.append(overall[cols].to_markdown(index=False) if not overall.empty else "(none)")
    lines.append("\n## Paired effects\n")
    pcols = [
        c for c in [
            "Study", "Comparison", "Model_or_Pair", "Lane", "N_Paired",
            "Mean_Delta_Likert", "Bootstrap_CI95_Low_Likert",
            "Bootstrap_CI95_High_Likert", "Wilcoxon_p",
            "Wilcoxon_p_Holm_Within_Study"
        ] if c in paired.columns
    ]
    lines.append(paired[pcols].to_markdown(index=False) if not paired.empty else "(none)")
    lines.append("\n## Evidence asymmetry diagnostic\n")
    lines.append(evidence.to_markdown(index=False) if not evidence.empty else "(none)")
    lines.append(
        "\n**Interpretation warning:** if No-RAG has near-zero stored evidence while RAG "
        "has large Context_Used evidence, the evidence-aware judge is not using an "
        "identical factual anchor across those two conditions. Treat RAG–No-RAG "
        "accuracy deltas as provisional unless both were re-judged against the same "
        "independent canonical evidence."
    )
    (outdir / "analysis_snapshot.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--base-dir",
        type=Path,
        default=Path(
            os.environ.get("FINTRADEBENCH_ROOT", ".")
        ).resolve(),
    )
    p.add_argument(
        "--study",
        action="append",
        default=[],
        help="Repeat LABEL=PATH. If omitted, uses the four known final judge roots.",
    )
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--bootstrap-n", type=int, default=5000)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    outdir = args.output_dir or (
        args.base_dir / "final_analysis_2026" / "judge_analysis"
    )
    outdir.mkdir(parents=True, exist_ok=True)

    studies = parse_study_specs(args.study, args.base_dir)
    all_df, roots = load_all(studies)

    all_df.to_csv(outdir / "master_judge_all_statuses.csv", index=False)

    versions = sorted(
        set(all_df.get("Judge_Version", pd.Series(dtype=str)).dropna().astype(str))
    )
    print("Judge versions:", versions)
    if versions and versions != [EXPECTED_JUDGE_VERSION]:
        print(
            "[WARN] Expected only",
            EXPECTED_JUDGE_VERSION,
            "but found",
            versions,
        )

    qc, evidence = qc_tables(all_df)
    qc.to_csv(outdir / "judge_qc_by_file.csv", index=False)
    evidence.to_csv(outdir / "judge_evidence_asymmetry.csv", index=False)
    roots.to_csv(outdir / "loaded_study_roots.csv", index=False)

    ok = all_df[all_df["Judge_Status"] == "OK"].copy()
    ok.to_csv(outdir / "master_judge_ok.csv", index=False)

    # Overall summary has Lane=ALL; separate lane summary retains actual lanes.
    overall = summarize_groups(
        ok,
        ["Study", "Generator_Model", "Condition"],
        n_boot=args.bootstrap_n,
        seed=args.seed,
    )
    overall["Lane"] = "ALL"

    by_lane = summarize_groups(
        ok,
        ["Study", "Generator_Model", "Condition", "Lane"],
        n_boot=args.bootstrap_n,
        seed=args.seed + 10000,
    )

    summary = pd.concat([overall, by_lane], ignore_index=True, sort=False)
    summary.to_csv(outdir / "summary_model_condition_lane.csv", index=False)

    paired = same_model_pairs(
        ok, n_boot=args.bootstrap_n, seed=args.seed + 20000
    )
    ts_pair = timeseries_pair(
        ok, n_boot=args.bootstrap_n, seed=args.seed + 30000
    )
    paired_all = pd.concat([paired, ts_pair], ignore_index=True, sort=False)
    paired_all.to_csv(outdir / "paired_condition_effects.csv", index=False)

    ts_common = timeseries_common_crossstudy(ok)
    ts_common.to_csv(
        outdir / "timeseries_common_subset_crossstudy.csv",
        index=False,
    )

    # Dedicated paper-table extracts.
    for study in sorted(ok["Study"].unique()):
        part = summary[summary["Study"] == study].copy()
        part.to_csv(outdir / f"table_{study}_scores.csv", index=False)

    # Fatal/diagnostic rates are also embedded in summary; this is a compact extract.
    fail_cols = [
        c for c in summary.columns
        if c.endswith("_Rate") or c in [
            "Study", "Generator_Model", "Condition", "Lane", "N"
        ]
    ]
    summary[fail_cols].to_csv(
        outdir / "table_failure_rates.csv",
        index=False,
    )

    metric_cols = [
        c for c in [
            "Study", "Generator_Model", "Condition", "Lane", "N",
            "Metric_Precision", "Metric_Recall", "Metric_F1",
        ] if c in summary.columns
    ]
    summary[metric_cols].to_csv(
        outdir / "table_metric_alignment.csv",
        index=False,
    )

    write_markdown_snapshot(
        outdir, roots, qc, summary, paired_all, evidence
    )

    print("\n" + "=" * 100)
    print("FINTRADEBENCH FINAL JUDGE ANALYSIS COMPLETE")
    print("Output:", outdir)
    print("OK judgments:", len(ok))
    print("Judge files:", all_df["Judge_File"].nunique())
    print("=" * 100)

    print("\nCore outputs:")
    for name in [
        "judge_qc_by_file.csv",
        "judge_evidence_asymmetry.csv",
        "summary_model_condition_lane.csv",
        "paired_condition_effects.csv",
        "timeseries_common_subset_crossstudy.csv",
        "table_failure_rates.csv",
        "table_metric_alignment.csv",
        "analysis_snapshot.md",
    ]:
        print(" -", outdir / name)


if __name__ == "__main__":
    main()
