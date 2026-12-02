#!/usr/bin/env python3
from pathlib import Path
import argparse
import os
# Login/compute nodes can have a tight per-user process/thread limit.
# Set these BEFORE importing NumPy/pandas.
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["BLIS_NUM_THREADS"] = "1"

import pandas as pd

def latest_per_source(df):
    if "Source_Row_Key" not in df.columns:
        return df
    return df.drop_duplicates("Source_Row_Key", keep="last")

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--judge-root", type=Path, required=True)
    p.add_argument("--expected-per-file", type=int, default=None)
    args = p.parse_args()

    files = sorted(args.judge_root.rglob("*__claude45_judge.csv"))
    if not files:
        raise SystemExit("No judge CSVs found.")

    overall = True
    total_ok = total_err = total_invalid = 0

    for f in files:
        df = latest_per_source(pd.read_csv(f, low_memory=False))
        status = df.get("Judge_Status", pd.Series([], dtype=str)).fillna("").astype(str)
        ok = int((status == "OK").sum())
        jerr = int((status == "JUDGE_ERROR").sum())
        invalid = int((status == "SOURCE_INVALID").sum())

        pass_file = jerr == 0 and invalid == 0
        if args.expected_per_file is not None:
            pass_file &= len(df) == args.expected_per_file
            pass_file &= ok == args.expected_per_file

        overall &= pass_file
        total_ok += ok
        total_err += jerr
        total_invalid += invalid

        print(
            f"{'PASS' if pass_file else 'CHECK':5s} "
            f"rows={len(df):4d} OK={ok:4d} "
            f"judge_err={jerr:3d} source_invalid={invalid:3d} "
            f"{f.relative_to(args.judge_root)}"
        )

    print()
    print("TOTAL OK:", total_ok)
    print("TOTAL JUDGE_ERROR:", total_err)
    print("TOTAL SOURCE_INVALID:", total_invalid)
    print("OVERALL:", "PASS" if overall else "CHECK REQUIRED")
    raise SystemExit(0 if overall else 2)

if __name__ == "__main__":
    main()
