#!/usr/bin/env python3
from __future__ import annotations
import argparse
from pathlib import Path
import os

os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["OMP_NUM_THREADS"]="1"
os.environ["MKL_NUM_THREADS"]="1"
os.environ["NUMEXPR_NUM_THREADS"]="1"

import pandas as pd

REQ = [
    "Question_Clarity",
    "Reference_Answer_Correctness",
    "Evidence_Support",
    "Golden_Indicator_Adequacy",
    "Entity_Time_Alignment",
    "Fatal_Flaw",
    "Overall_Disposition",
]

def pct(x): return 100.0 * x

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--ratings-csv", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    args=ap.parse_args()

    df=pd.read_csv(args.ratings_csv, low_memory=False)
    if len(df)!=403:
        raise SystemExit(f"Expected 403 rows, found {len(df)}")
    if df["Audit_ID"].nunique()!=403:
        raise SystemExit("Audit_ID is not unique across all 403 rows.")

    missing={}
    for c in REQ:
        if c not in df.columns:
            raise SystemExit(f"Missing required column {c}")
        n=int(df[c].fillna("").astype(str).str.strip().eq("").sum())
        if n: missing[c]=n
    if missing:
        raise SystemExit(f"Human audit is incomplete: {missing}")

    # Main audit metrics
    outrows=[]
    groups=[("ALL",df)] + [(lane,g) for lane,g in df.groupby("Lane")] + [(f"Origin={o}",g) for o,g in df.groupby("Origin")]
    for label,g in groups:
        outrows.append({
            "Group": label,
            "N": len(g),
            "Question_Pass_or_Minor_Rate": pct(g["Question_Clarity"].isin(["Pass","Minor issue"]).mean()),
            "Answer_Correct_or_Minor_Rate": pct(g["Reference_Answer_Correctness"].isin(["Correct","Minor correction"]).mean()),
            "Evidence_Full_or_Partial_Rate": pct(g["Evidence_Support"].isin(["Full","Partial"]).mean()),
            "Golden_Indicator_Adequate_or_Minor_Rate": pct(g["Golden_Indicator_Adequacy"].isin(["Adequate","Minor issue","N/A"]).mean()),
            "Entity_Time_Pass_Rate": pct((g["Entity_Time_Alignment"]=="Pass").mean()),
            "Fatal_Flaw_Rate": pct((g["Fatal_Flaw"]=="Yes").mean()),
            "Accept_Rate": pct((g["Overall_Disposition"]=="Accept").mean()),
            "Accept_or_Minor_Edit_Rate": pct(g["Overall_Disposition"].isin(["Accept","Accept minor edit"]).mean()),
            "Needs_Adjudication_Rate": pct((g["Overall_Disposition"]=="Needs adjudication").mean()),
            "Exclude_Rate": pct((g["Overall_Disposition"]=="Exclude").mean()),
        })

    summary=pd.DataFrame(outrows)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.output_dir/"core403_human_audit_summary.csv", index=False)

    # Detailed distributions
    detail=[]
    for field in REQ + ["Fatal_Flaw_Type"]:
        vc=df[field].fillna("").astype(str).value_counts(dropna=False)
        for value,n in vc.items():
            detail.append({
                "Field":field,
                "Value":value,
                "N":int(n),
                "Rate":n/len(df),
            })
    pd.DataFrame(detail).to_csv(args.output_dir/"core403_human_audit_distributions.csv",index=False)

    flagged=df[
        (df["Fatal_Flaw"]=="Yes") |
        df["Overall_Disposition"].isin(["Accept minor edit","Needs adjudication","Exclude"]) |
        df["Question_Clarity"].isin(["Minor issue","Major issue"]) |
        df["Reference_Answer_Correctness"].isin(["Minor correction","Major incorrect","Unverifiable"])
    ].copy()
    flagged.to_csv(args.output_dir/"core403_human_audit_flagged_items.csv",index=False)

    overall=summary.iloc[0]
    memo=f"""# Core403 human quality-audit summary

A human reviewer audited all {len(df)} Core403 benchmark items.

- Question clarity pass-or-minor: {overall['Question_Pass_or_Minor_Rate']:.1f}%
- Reference-answer correct-or-minor: {overall['Answer_Correct_or_Minor_Rate']:.1f}%
- Evidence fully/partially supports answer: {overall['Evidence_Full_or_Partial_Rate']:.1f}%
- Golden indicators adequate-or-minor: {overall['Golden_Indicator_Adequate_or_Minor_Rate']:.1f}%
- Entity/time alignment pass: {overall['Entity_Time_Pass_Rate']:.1f}%
- Fatal-flaw rate: {overall['Fatal_Flaw_Rate']:.1f}%
- Accepted without change: {overall['Accept_Rate']:.1f}%
- Accepted or accepted with minor edit: {overall['Accept_or_Minor_Edit_Rate']:.1f}%
- Needs adjudication: {overall['Needs_Adjudication_Rate']:.1f}%
- Excluded: {overall['Exclude_Rate']:.1f}%

Important reporting rule:
If items are corrected or excluded after this audit, report both the pre-audit
flag counts and the final post-adjudication Core size. Do not silently convert
flagged cases into a 100% pass rate.
"""
    (args.output_dir/"CORE403_HUMAN_AUDIT_RESULTS.md").write_text(memo,encoding="utf-8")

    # LaTeX main table by lane
    lane_summary=summary[summary["Group"].isin(["ALL","Fundamental","Trading","Hybrid"])].copy()
    tex=r"""\begin{table*}[t]
\centering
\small
\begin{tabular}{lrrrrrr}
\toprule
Subset & $N$ & Question quality & Answer quality & Evidence support & GI adequacy & Fatal flaw \\
\midrule
"""
    for _,r in lane_summary.iterrows():
        tex += (
            f"{r['Group']} & {int(r['N'])} & "
            f"{r['Question_Pass_or_Minor_Rate']:.1f}\\% & "
            f"{r['Answer_Correct_or_Minor_Rate']:.1f}\\% & "
            f"{r['Evidence_Full_or_Partial_Rate']:.1f}\\% & "
            f"{r['Golden_Indicator_Adequate_or_Minor_Rate']:.1f}\\% & "
            f"{r['Fatal_Flaw_Rate']:.1f}\\% \\\\\n"
        )
    tex += r"""\bottomrule
\end{tabular}
\caption{Human quality audit of the frozen FinTradeBench Core403 set. Question quality counts Pass/Minor issue; answer quality counts Correct/Minor correction; evidence support counts Full/Partial; and golden-indicator adequacy counts Adequate/Minor issue (or N/A). Fatal flaws are reported separately rather than folded into the quality percentages.}
\label{tab:core403-human-audit}
\end{table*}
"""
    (args.output_dir/"table_core403_human_audit.tex").write_text(tex,encoding="utf-8")

    print(summary.to_string(index=False))
    print("\nFlagged items:",len(flagged))
    print("\nCORE403_HUMAN_AUDIT_SUMMARY_OK")

if __name__=="__main__":
    main()
