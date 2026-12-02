#!/usr/bin/env python3
from pathlib import Path
import argparse, os
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["OMP_NUM_THREADS"]="1"
import pandas as pd

def audit(path: Path, expected=None):
    print("\n---", path, "---")
    if not path.exists():
        print("MISSING")
        return False
    df = pd.read_csv(path, low_memory=False)
    key = "Run_Key" if "Run_Key" in df else "row_uid"
    final = df.get("Final_Answer", pd.Series([""]*len(df))).fillna("").astype(str).str.strip()
    err = df.get("Error", pd.Series([""]*len(df))).fillna("").astype(str).str.strip()
    print("rows:", len(df))
    print("unique:", df[key].astype(str).nunique())
    print("nonempty final:", int(final.ne("").sum()))
    print("errors:", int(err.ne("").sum()))
    if "Lane_Normalized" in df:
        print(df["Lane_Normalized"].value_counts(dropna=False).to_string())
    ok = int(err.ne("").sum()) == 0 and int(final.ne("").sum()) == len(df)
    if expected is not None:
        ok &= len(df) == expected
        ok &= df[key].astype(str).nunique() == expected
    print("STATUS:", "PASS" if ok else "CHECK")
    return ok

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--file", type=Path, action="append", required=True)
    p.add_argument("--expected", type=int, default=None)
    a=p.parse_args()
    ok=True
    for f in a.file:
        ok &= audit(f, a.expected)
    raise SystemExit(0 if ok else 2)

if __name__=="__main__":
    main()
