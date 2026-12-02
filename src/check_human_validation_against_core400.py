#!/usr/bin/env python3
"""
Check whether any of the held-out human-judge validation pairs use benchmark
items excluded by the Core403 human quality audit.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--audit-csv",type=Path,required=True)
    ap.add_argument("--answer-key",type=Path,required=True)
    ap.add_argument("--ratings-csv",type=Path,required=False)
    ap.add_argument("--output-dir",type=Path,required=True)
    args=ap.parse_args()

    audit=pd.read_csv(args.audit_csv,low_memory=False)
    excluded=set(
        audit.loc[audit["Overall_Disposition"]!="Accept","Audit_ID"]
        .fillna("").astype(str).str.strip()
    )
    key=pd.read_csv(args.answer_key,low_memory=False)
    key["row_uid"]=key["row_uid"].fillna("").astype(str).str.strip()
    hit=key[key["row_uid"].isin(excluded)].copy()

    args.output_dir.mkdir(parents=True,exist_ok=True)
    hit.to_csv(args.output_dir/"human_validation_pairs_excluded_by_core_audit.csv",index=False)

    print("Excluded Core IDs:",sorted(excluded))
    print("Human-validation pairs using excluded IDs:",len(hit))
    if len(hit):
        print(hit[["Pair_ID","row_uid","Pair_Type","Lane"]].to_string(index=False))
        print(
            "\nAction: do not silently retain these pairs in final judge-validation "
            "statistics. Either (a) report the reduced sample after excluding them, "
            "or (b) sample replacement pair(s) from Final Core400 and human-rate them."
        )
    else:
        print("\nNo overlap. Existing 48-response human-judge validation remains valid.")
    print("\nHUMAN_VALIDATION_CORE400_CHECK_OK")

if __name__=="__main__":
    main()
