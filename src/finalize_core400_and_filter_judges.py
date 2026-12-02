#!/usr/bin/env python3
"""
Finalize FinTradeBench Core400 after the completed human audit and create
filtered judge-result roots for analysis WITHOUT regenerating model outputs
or re-running Claude.

This script:
1. Creates FinTradeBench_Core_HumanValidated_400.csv from Core403.
2. Writes the 3-row exclusion log.
3. Mirrors each final judge root while removing the excluded row_uids.
4. Prints exactly which excluded IDs were present in each judge file.

The original 403-result folders remain untouched.
"""
from __future__ import annotations
import argparse
import os
import shutil
from pathlib import Path
from typing import Iterable

os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["OMP_NUM_THREADS"]="1"
os.environ["MKL_NUM_THREADS"]="1"
os.environ["NUMEXPR_NUM_THREADS"]="1"
os.environ["VECLIB_MAXIMUM_THREADS"]="1"
os.environ["BLIS_NUM_THREADS"]="1"

import pandas as pd

JUDGE_ROOTS = {
    "old_controlled":
        "judge_results_claude45/analysis_results_core403",
    "refresh_controlled":
        "judge_results_claude45/analysis_results_core403_refresh2026",
    "refresh_ragnorag_common":
        "judge_results_claude45/analysis_results_refresh2026_rag_norag_common_evidence",
    "timeseries":
        "judge_results_claude45/analysis_results_timeseries2026_common",
}

OUT_ROOTS = {
    "old_controlled":
        "judge_results_claude45/analysis_results_core400",
    "refresh_controlled":
        "judge_results_claude45/analysis_results_core400_refresh2026",
    "refresh_ragnorag_common":
        "judge_results_claude45/analysis_results_refresh2026_rag_norag_common_evidence_core400",
    "timeseries":
        "judge_results_claude45/analysis_results_timeseries2026_common_core400",
}

ID_COLUMNS = [
    "row_uid","Row_UID","Run_Key","run_key","Question_ID_Normalized",
    "question_id","Question_ID","Audit_ID"
]

def norm(s):
    return s.fillna("").astype(str).str.strip()

def exclusion_mask(df: pd.DataFrame, excluded: set[str]) -> pd.Series:
    mask = pd.Series(False, index=df.index)

    for c in ID_COLUMNS:
        if c in df.columns:
            vals = norm(df[c])
            mask |= vals.isin(excluded)

    if "Source_Row_Key" in df.columns:
        vals = norm(df["Source_Row_Key"])
        for rid in excluded:
            mask |= vals.eq(rid) | vals.str.endswith("::" + rid)

    return mask

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--base-dir",type=Path,required=True)
    ap.add_argument("--core403",type=Path,required=True)
    ap.add_argument("--audit-csv",type=Path,required=True)
    ap.add_argument("--overwrite",action="store_true")
    args=ap.parse_args()

    audit=pd.read_csv(args.audit_csv,low_memory=False)
    if len(audit)!=403:
        raise SystemExit(f"Expected 403 audit rows, got {len(audit)}")

    accepted=set(
        audit.loc[audit["Overall_Disposition"]=="Accept","Audit_ID"]
        .fillna("").astype(str).str.strip()
    )
    excluded=set(
        audit.loc[audit["Overall_Disposition"]!="Accept","Audit_ID"]
        .fillna("").astype(str).str.strip()
    )

    print("Accepted IDs:",len(accepted))
    print("Excluded IDs:",sorted(excluded))
    if len(accepted)!=400 or len(excluded)!=3:
        raise SystemExit(
            "Expected 400 accepted + 3 excluded. Stop and inspect the audit."
        )

    # Final benchmark CSV
    core=pd.read_csv(args.core403,low_memory=False)
    if "row_uid" not in core.columns:
        raise SystemExit("Core403 CSV has no row_uid column.")
    final=core[core["row_uid"].fillna("").astype(str).str.strip().isin(accepted)].copy()
    if len(final)!=400 or final["row_uid"].nunique()!=400:
        raise SystemExit(
            f"Final Core mismatch: rows={len(final)}, unique={final['row_uid'].nunique()}"
        )

    questions_dir=args.base_dir/"Questions"
    final_path=questions_dir/"FinTradeBench_Core_HumanValidated_400.csv"
    exclusion_path=questions_dir/"FinTradeBench_Core403_HumanAudit_Excluded_3.csv"
    final.to_csv(final_path,index=False)
    audit[audit["Audit_ID"].astype(str).isin(excluded)].to_csv(exclusion_path,index=False)

    print("\nFinal Core400 lane counts:")
    lane_col="lane" if "lane" in final.columns else "Lane"
    if lane_col in final.columns:
        print(final[lane_col].value_counts().to_string())
    if "origin" in final.columns:
        print("\nOrigin counts:")
        print(final["origin"].value_counts().to_string())

    # Filter judge roots.
    audit_rows=[]
    for study, rel in JUDGE_ROOTS.items():
        src=args.base_dir/rel
        dst=args.base_dir/OUT_ROOTS[study]

        if not src.exists():
            raise SystemExit(f"Missing judge root: {src}")
        if dst.exists():
            if not args.overwrite:
                raise SystemExit(
                    f"Destination exists: {dst}\n"
                    "Re-run with --overwrite only if you intend to rebuild it."
                )
            shutil.rmtree(dst)

        csvs=sorted(src.rglob("*__claude45_judge.csv"))
        if not csvs:
            raise SystemExit(f"No judge CSVs under {src}")

        for p in csvs:
            relp=p.relative_to(src)
            q=dst/relp
            q.parent.mkdir(parents=True,exist_ok=True)

            df=pd.read_csv(p,low_memory=False)
            bad=exclusion_mask(df,excluded)
            removed=df.loc[bad].copy()
            kept=df.loc[~bad].copy()
            kept.to_csv(q,index=False)

            ids_found=[]
            for rid in sorted(excluded):
                rmask=exclusion_mask(df,{rid})
                if rmask.any():
                    ids_found.append(rid)

            audit_rows.append({
                "Study":study,
                "File":str(relp),
                "Rows_Before":len(df),
                "Rows_After":len(kept),
                "Rows_Removed":int(bad.sum()),
                "Excluded_IDs_Present":";".join(ids_found),
            })

    report=pd.DataFrame(audit_rows)
    report_path=args.base_dir/"final_analysis_2026"/"core400_filter_report.csv"
    report_path.parent.mkdir(parents=True,exist_ok=True)
    report.to_csv(report_path,index=False)

    print("\nJudge filtering summary:")
    print(report.groupby("Study")[["Rows_Before","Rows_After","Rows_Removed"]].sum().to_string())
    print("\nWROTE:",final_path)
    print("WROTE:",exclusion_path)
    print("WROTE:",report_path)
    print("\nFINAL_CORE400_FILTER_OK")

if __name__=="__main__":
    main()
