#!/usr/bin/env python3
"""
Create a frozen held-out human-validation set for the FINAL FinTradeBench judge.

V2 fixes source-path reconstruction because judge outputs store Source_File as a basename.

Output design:
- 24 paired questions = 48 individual responses.
- A/B order randomized and model/condition hidden from the rater.
- Exact same evidence-building logic as the judge.
- Pair structure enables both score agreement and pairwise-preference agreement.
- Fixed seed for reproducibility.
- One benchmark row_uid is used in at most one pair.

Pair quotas (24 pairs total, balanced to 8 pairs per lane):
1) Common-evidence RAG vs No-RAG: 8 pairs
   F=3, T=2, FT=3
2) Oracle vs Indicator: 8 pairs
   F=3, T=3, FT=2
3) Tool vs Indicator: 4 pairs
   F=2, T=1, FT=1
4) TimesFM+GPT vs ChatTS: 4 pairs
   F=0, T=2, FT=2

Do NOT use the resulting human scores to tune the judge prompt. This is a
held-out validation set.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
from pathlib import Path
from typing import Dict, List, Tuple, Any

os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["OMP_NUM_THREADS"]="1"
os.environ["MKL_NUM_THREADS"]="1"
os.environ["NUMEXPR_NUM_THREADS"]="1"
os.environ["VECLIB_MAXIMUM_THREADS"]="1"
os.environ["BLIS_NUM_THREADS"]="1"

import pandas as pd

SEED = 20260918

ROOT_SPECS = {
    "old_controlled": "judge_results_claude45/analysis_results_core403",
    "refresh_controlled": "judge_results_claude45/analysis_results_core403_refresh2026",
    "refresh_ragnorag_common": "judge_results_claude45/analysis_results_refresh2026_rag_norag_common_evidence",
    "timeseries": "judge_results_claude45/analysis_results_timeseries2026_common",
}

PAIR_QUOTAS = {
    "rag_vs_norag": {"Fundamental":3, "Trading":2, "Hybrid":3},
    "oracle_vs_indicator": {"Fundamental":3, "Trading":3, "Hybrid":2},
    "tool_vs_indicator": {"Fundamental":2, "Trading":1, "Hybrid":1},
    "timesfm_vs_chatts": {"Trading":2, "Hybrid":2},
}

def norm(x: Any) -> str:
    if x is None:
        return ""
    try:
        if pd.isna(x):
            return ""
    except Exception:
        pass
    return str(x).strip()

def normalize_lane(x: Any) -> str:
    s=norm(x).lower()
    if s.startswith("fund"): return "Fundamental"
    if s.startswith("trad") or s.startswith("vol"): return "Trading"
    if s.startswith("hyb") or s.startswith("ft"): return "Hybrid"
    return norm(x)

def build_evidence(row: pd.Series) -> str:
    sections=[]
    for name in [
        "Context_Used",
        "Tool_Results",
        "Oracle_Golden_Mapping_JSON",
        "Oracle_Evidence",
        "Indicator_Context",
        "Retrieved_Context",
        "SEC_Context",
    ]:
        if name in row.index:
            v=norm(row.get(name))
            if v and all(v != prior for _,prior in sections):
                sections.append((name,v))
    if not sections:
        return "(no run evidence stored in this source row)"
    return "\n\n".join(f"--- {name} ---\n{text}" for name,text in sections)

def clip_middle(text: str, max_chars: int) -> Tuple[str,bool]:
    text=norm(text)
    if max_chars <= 0 or len(text) <= max_chars:
        return text,False
    head=max_chars//2
    tail=max_chars-head
    return (
        text[:head] +
        "\n\n[... JUDGE EVIDENCE CLIPPED FOR INPUT BUDGET ...]\n\n" +
        text[-tail:],
        True,
    )

def read_final_judges(base: Path) -> pd.DataFrame:
    frames=[]
    for study, rel in ROOT_SPECS.items():
        root=base/rel
        for p in sorted(root.rglob("*__claude45_judge.csv")):
            df=pd.read_csv(p,low_memory=False)
            if "Source_Row_Key" in df:
                df=df.drop_duplicates("Source_Row_Key",keep="last")
            df=df[df["Judge_Status"].fillna("").astype(str)=="OK"].copy()
            df["Study"]=study
            df["Judge_File"]=str(p)
            df["Lane"]=df["Lane"].apply(normalize_lane)
            frames.append(df)
    if not frames:
        raise SystemExit("No final OK judge records found.")
    return pd.concat(frames,ignore_index=True,sort=False)

def score_bin(delta: float) -> str:
    a=abs(float(delta))
    if a <= 0.5: return "small"
    if a <= 1.25: return "medium"
    return "large"

def pair_candidates(df: pd.DataFrame, kind: str) -> pd.DataFrame:
    rows=[]
    if kind=="rag_vs_norag":
        d=df[df.Study=="refresh_ragnorag_common"].copy()
        left_cond,right_cond="rag","no_rag"
        for (model,key),g in d.groupby(["Generator_Model","row_uid"]):
            a=g[g.Condition==left_cond]
            b=g[g.Condition==right_cond]
            if len(a)==1 and len(b)==1:
                A=a.iloc[0]; B=b.iloc[0]
                rows.append(make_pair(kind,A,B))
    elif kind in {"oracle_vs_indicator","tool_vs_indicator"}:
        d=df[df.Study.isin(["old_controlled","refresh_controlled"])].copy()
        left_cond = "oracle" if kind=="oracle_vs_indicator" else "tool_use"
        right_cond = "indicator_rag"
        # Qwen3.8 tool-use is incomplete; exclude it from held-out tool validation.
        if kind=="tool_vs_indicator":
            d=d[~((d.Study=="refresh_controlled") & (d.Generator_Model=="Qwen/Qwen3.8-27B"))]
        for (study,model,key),g in d.groupby(["Study","Generator_Model","row_uid"]):
            a=g[g.Condition==left_cond]
            b=g[g.Condition==right_cond]
            if len(a)==1 and len(b)==1:
                rows.append(make_pair(kind,a.iloc[0],b.iloc[0]))
    elif kind=="timesfm_vs_chatts":
        d=df[df.Study=="timeseries"].copy()
        for key,g in d.groupby("row_uid"):
            a=g[g.Condition=="timesfm25_features"]
            b=g[g.Condition=="native_ts_reasoning"]
            if len(a)==1 and len(b)==1:
                rows.append(make_pair(kind,a.iloc[0],b.iloc[0]))
    return pd.DataFrame(rows)

def make_pair(kind: str, left: pd.Series, right: pd.Series) -> Dict[str,Any]:
    return {
        "Pair_Type":kind,
        "row_uid":norm(left.get("row_uid")),
        "Lane":normalize_lane(left.get("Lane")),
        "Left_Study":norm(left.get("Study")),
        "Right_Study":norm(right.get("Study")),
        "Left_Judge_File":norm(left.get("Judge_File")),
        "Left_Source_File":norm(left.get("Source_File")),
        "Left_Source_Row_Key":norm(left.get("Source_Row_Key")),
        "Left_Source_Answer_SHA256":norm(left.get("Source_Answer_SHA256")),
        "Left_Run_Key":norm(left.get("Run_Key")),
        "Left_question_id":norm(left.get("question_id")),
        "Left_Model":norm(left.get("Generator_Model")),
        "Left_Condition":norm(left.get("Condition")),
        "Left_Score":float(left.get("Judge_Mean_Likert")),
        "Left_Accuracy":float(left.get("Accuracy")),
        "Left_Completeness":float(left.get("Completeness")),
        "Left_Relevance":float(left.get("Relevance")),
        "Left_Clarity":float(left.get("Clarity")),
        "Right_Judge_File":norm(right.get("Judge_File")),
        "Right_Source_File":norm(right.get("Source_File")),
        "Right_Source_Row_Key":norm(right.get("Source_Row_Key")),
        "Right_Source_Answer_SHA256":norm(right.get("Source_Answer_SHA256")),
        "Right_Run_Key":norm(right.get("Run_Key")),
        "Right_question_id":norm(right.get("question_id")),
        "Right_Model":norm(right.get("Generator_Model")),
        "Right_Condition":norm(right.get("Condition")),
        "Right_Score":float(right.get("Judge_Mean_Likert")),
        "Right_Accuracy":float(right.get("Accuracy")),
        "Right_Completeness":float(right.get("Completeness")),
        "Right_Relevance":float(right.get("Relevance")),
        "Right_Clarity":float(right.get("Clarity")),
        "Abs_Claude_Delta":abs(float(left.get("Judge_Mean_Likert"))-float(right.get("Judge_Mean_Likert"))),
        "Delta_Bin":score_bin(float(left.get("Judge_Mean_Likert"))-float(right.get("Judge_Mean_Likert"))),
        "Golden_Indicators_JSON":norm(left.get("Golden_Indicators_JSON")),
    }

def choose_pairs(candidates: pd.DataFrame, lane_quota: Dict[str,int], used_keys: set, rng: random.Random) -> List[dict]:
    chosen=[]
    model_counts={}
    # Within each lane, cycle desired Claude-difference bins to ensure score spread.
    bin_cycle=["small","medium","large","small","medium","large"]
    for lane,n in lane_quota.items():
        pool=candidates[(candidates.Lane==lane) & (~candidates.row_uid.isin(used_keys))].copy()
        pool=pool.sample(frac=1,random_state=rng.randrange(1,10**9))
        for j in range(n):
            if pool.empty:
                raise RuntimeError(f"Not enough candidates for lane={lane}")
            desired=bin_cycle[j % len(bin_cycle)]
            q=pool[pool.Delta_Bin==desired].copy()
            if q.empty:
                q=pool.copy()

            # Prefer models used least so far.
            q["_mc"]=q.Left_Model.map(lambda m:model_counts.get(m,0))
            minc=q["_mc"].min()
            q=q[q["_mc"]==minc]
            pick=q.sample(n=1,random_state=rng.randrange(1,10**9)).iloc[0].drop(labels=["_mc"]).to_dict()
            chosen.append(pick)
            used_keys.add(pick["row_uid"])
            model_counts[pick["Left_Model"]]=model_counts.get(pick["Left_Model"],0)+1
            pool=pool[pool.row_uid!=pick["row_uid"]]
    return chosen

SOURCE_CACHE: Dict[str,pd.DataFrame]={}

SOURCE_ROOTS = {
    "old_controlled": "analysis_results_core403",
    "refresh_controlled": "analysis_results_core403_refresh2026",
    # IMPORTANT: for RAG/No-RAG human validation we want the exact COMMON-EVIDENCE
    # staged inputs that Claude judged, not the original generation CSVs.
    "refresh_ragnorag_common": "analysis_results_refresh2026_rag_norag_common_judge_evidence",
    # Same principle for the time-series common-subset rejudge.
    "timeseries": "analysis_results_timeseries2026_judge_common",
}

def resolve_source_path(
    base_dir: Path,
    study: str,
    source_file: str,
    judge_file: str,
) -> Path:
    """Resolve judge `Source_File` back to the exact source CSV.

    The judge intentionally stores only `source_file.name` (a basename such as
    `rag__gpt-5.4-mini.csv`), not an absolute path.  Therefore treating
    `Source_File` as a directly openable path is incorrect.
    """
    raw = Path(source_file)
    if raw.is_absolute() and raw.exists():
        return raw

    if study not in SOURCE_ROOTS:
        raise KeyError(f"Unknown study for source resolution: {study}")

    # Judge outputs preserve the generator/staging model-directory name.
    model_dir = Path(judge_file).parent.name
    root = base_dir / SOURCE_ROOTS[study]
    candidate = root / model_dir / raw.name
    if candidate.exists():
        return candidate

    # Robust fallback: exact-basename search inside the correct study root.
    matches = sorted(root.rglob(raw.name)) if root.exists() else []
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise FileNotFoundError(
            f"Ambiguous source basename {raw.name!r} for study={study}: "
            + ", ".join(str(x) for x in matches[:10])
        )

    raise FileNotFoundError(
        "Could not resolve judge source file.\n"
        f"  study:      {study}\n"
        f"  Source_File:{source_file}\n"
        f"  Judge_File: {judge_file}\n"
        f"  source root:{root}\n"
        f"  tried:      {candidate}"
    )

def sha256_text_local(text: Any) -> str:
    import hashlib
    return hashlib.sha256(norm(text).encode("utf-8")).hexdigest()

def get_source_row(
    base_dir: Path,
    study: str,
    source_file: str,
    judge_file: str,
    source_row_key: str,
    source_answer_sha256: str = "",
    judge_run_key: str = "",
    judge_row_uid: str = "",
    judge_question_id: str = "",
) -> pd.Series:
    """
    Recover the exact source row that the frozen Claude judge evaluated.

    Recovery order:
      1. Match the Source_Row_Key suffix / judge IDs against common identifier
         columns in the current source CSV.
      2. If identifier schemas differ, match the judge's exact
         Source_Answer_SHA256 against the source Final_Answer hash.

    The hash fallback is especially useful for older controlled CSVs whose
    identifier columns are not schema-identical to the final judge output.
    """
    p = resolve_source_path(base_dir, study, source_file, judge_file)
    cache_key = str(p)
    if cache_key not in SOURCE_CACHE:
        SOURCE_CACHE[cache_key] = pd.read_csv(p, low_memory=False)
    df = SOURCE_CACHE[cache_key]

    # Candidate IDs from the judge output.
    source_key_suffix = norm(source_row_key).rsplit("::", 1)[-1]
    ids = []
    for v in [source_key_suffix, judge_run_key, judge_row_uid, judge_question_id]:
        v = norm(v)
        if v and v not in ids:
            ids.append(v)

    # Be tolerant to capitalization/schema variants.
    normalized_columns = {str(c).strip().lower(): c for c in df.columns}
    id_column_aliases = [
        "run_key", "row_uid", "row_id", "question_id", "questionid",
        "id", "source_row_key",
    ]
    id_columns = [normalized_columns[a] for a in id_column_aliases if a in normalized_columns]

    for wanted in ids:
        matches = pd.Series(False, index=df.index)
        for c in id_columns:
            vals = df[c].fillna("").astype(str).str.strip()
            matches = matches | (vals == wanted)
        if int(matches.sum()) == 1:
            return df.loc[matches].iloc[0]

    # Robust fallback: identify the exact generated answer that Claude judged.
    target_hash = norm(source_answer_sha256).lower()
    if target_hash:
        answer_cols = []
        for alias in ["final_answer", "answer"]:
            if alias in normalized_columns:
                answer_cols.append(normalized_columns[alias])

        for c in answer_cols:
            hashes = df[c].fillna("").map(sha256_text_local)
            m = hashes.str.lower() == target_hash
            if int(m.sum()) == 1:
                return df.loc[m].iloc[0]
            if int(m.sum()) > 1:
                # If identical answers occur more than once, try the known IDs
                # within the hash-matched subset.
                sub = df.loc[m]
                for wanted in ids:
                    sub_matches = pd.Series(False, index=sub.index)
                    for idc in id_columns:
                        vals = sub[idc].fillna("").astype(str).str.strip()
                        sub_matches = sub_matches | (vals == wanted)
                    if int(sub_matches.sum()) == 1:
                        return sub.loc[sub_matches].iloc[0]

    # Detailed diagnostic rather than silently taking the wrong row.
    sample_info = []
    for c in id_columns[:6]:
        try:
            sample_info.append(f"{c}: {df[c].dropna().astype(str).head(3).tolist()}")
        except Exception:
            pass

    raise KeyError(
        "Could not uniquely recover the exact judged source row.\n"
        f"  source: {p}\n"
        f"  Source_Row_Key: {source_row_key}\n"
        f"  candidate IDs: {ids}\n"
        f"  Source_Answer_SHA256: {source_answer_sha256}\n"
        f"  source ID columns: {id_columns}\n"
        f"  source answer columns: "
        f"{[c for c in df.columns if str(c).strip().lower() in ['final_answer','answer']]}\n"
        f"  ID samples: {' | '.join(sample_info)}"
    )

def first_value(row: pd.Series, names: List[str]) -> str:
    for n in names:
        if n in row.index:
            v=norm(row.get(n))
            if v:
                return v
    return ""

def source_payload(
    base_dir: Path,
    source_file: str,
    judge_file: str,
    source_row_key: str,
    study: str,
    source_answer_sha256: str = "",
    judge_run_key: str = "",
    judge_row_uid: str = "",
    judge_question_id: str = "",
) -> Dict[str,Any]:
    row=get_source_row(
        base_dir, study, source_file, judge_file, source_row_key,
        source_answer_sha256=source_answer_sha256,
        judge_run_key=judge_run_key,
        judge_row_uid=judge_row_uid,
        judge_question_id=judge_question_id,
    )
    question=first_value(row,["question","Question","Query"])
    answer=first_value(row,["Final_Answer","final_answer","answer"])
    evidence=build_evidence(row)
    # Controlled/common judges used 70k. Final TS rerun had no truncation,
    # so preserving full evidence is equivalent for the selected TS rows.
    if study!="timeseries":
        evidence,clipped=clip_middle(evidence,70000)
    else:
        clipped=False
    return {
        "Question":question,
        "Answer":answer,
        "Evidence":evidence,
        "Evidence_Clipped":clipped,
        "As_Of":first_value(row,["as_of_reference_text","as_of_period_end","Point_In_Time_Cutoff"]),
        "Resolved_Tickers":first_value(row,["Resolved_Tickers","Detected_Tickers"]),
    }

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--base-dir",type=Path,required=True)
    ap.add_argument("--output-dir",type=Path,required=True)
    args=ap.parse_args()
    args.output_dir.mkdir(parents=True,exist_ok=True)

    rng=random.Random(SEED)
    allj=read_final_judges(args.base_dir)

    candidate_map={}
    for kind in PAIR_QUOTAS:
        candidate_map[kind]=pair_candidates(allj,kind)
        print(kind,"candidate pairs:",len(candidate_map[kind]))

    used=set()
    selected=[]
    for kind,quota in PAIR_QUOTAS.items():
        selected.extend(choose_pairs(candidate_map[kind],quota,used,rng))

    sel=pd.DataFrame(selected)
    if len(sel)!=24 or sel.row_uid.nunique()!=24:
        raise RuntimeError("Expected 24 unique question pairs.")

    blind_rows=[]
    key_rows=[]
    for i,pair in sel.reset_index(drop=True).iterrows():
        pair_id=f"HV{i+1:02d}"
        # The judge's Source_File is only a basename, so study identity must
        # come from the judge record itself.  Never infer study from Source_File.
        left_study = norm(pair["Left_Study"])
        right_study = norm(pair["Right_Study"])

        if left_study not in SOURCE_ROOTS:
            raise RuntimeError(
                f"{pair_id}: invalid Left_Study={left_study!r}"
            )
        if right_study not in SOURCE_ROOTS:
            raise RuntimeError(
                f"{pair_id}: invalid Right_Study={right_study!r}"
            )

        L=source_payload(
            args.base_dir,
            pair["Left_Source_File"],
            pair["Left_Judge_File"],
            pair["Left_Source_Row_Key"],
            left_study,
            source_answer_sha256=pair["Left_Source_Answer_SHA256"],
            judge_run_key=pair["Left_Run_Key"],
            judge_row_uid=pair["row_uid"],
            judge_question_id=pair["Left_question_id"],
        )
        R=source_payload(
            args.base_dir,
            pair["Right_Source_File"],
            pair["Right_Judge_File"],
            pair["Right_Source_Row_Key"],
            right_study,
            source_answer_sha256=pair["Right_Source_Answer_SHA256"],
            judge_run_key=pair["Right_Run_Key"],
            judge_row_uid=pair["row_uid"],
            judge_question_id=pair["Right_question_id"],
        )

        # Randomize A/B position.
        swap=rng.random()<0.5
        sides=[
            ("A", R if swap else L, "Right" if swap else "Left"),
            ("B", L if swap else R, "Left" if swap else "Right"),
        ]

        # Shared question should match; preserve one copy.
        question=sides[0][1]["Question"]
        if sides[1][1]["Question"] and sides[1][1]["Question"]!=question:
            print("WARNING question mismatch:",pair_id)

        try:
            gi=json.loads(pair["Golden_Indicators_JSON"]) if pair["Golden_Indicators_JSON"] else []
        except Exception:
            gi=pair["Golden_Indicators_JSON"]

        blind={
            "Pair_ID":pair_id,
            "Lane":pair["Lane"],
            "Question":question,
            "Reference_Metrics_Not_Mandatory_Checklist":json.dumps(gi,ensure_ascii=False) if isinstance(gi,(list,dict)) else str(gi),
        }
        key={
            "Pair_ID":pair_id,
            "row_uid":pair["row_uid"],
            "Pair_Type":pair["Pair_Type"],
            "Lane":pair["Lane"],
            "Left_Study":left_study,
            "Right_Study":right_study,
            "Claude_Abs_Pair_Delta":pair["Abs_Claude_Delta"],
            "Claude_Delta_Bin":pair["Delta_Bin"],
        }

        for side,payload,origin_side in sides:
            blind[f"{side}_Evidence"]=payload["Evidence"]
            blind[f"{side}_Generated_Answer"]=payload["Answer"]
            blind[f"{side}_Human_Accuracy_1_5"]=""
            blind[f"{side}_Human_Completeness_1_5"]=""
            blind[f"{side}_Human_Relevance_1_5"]=""
            blind[f"{side}_Human_Clarity_1_5"]=""
            blind[f"{side}_Human_Notes"]=""

            prefix=origin_side
            key[f"{side}_Generator_Model"]=pair[f"{prefix}_Model"]
            key[f"{side}_Condition"]=pair[f"{prefix}_Condition"]
            key[f"{side}_Claude_Mean"]=pair[f"{prefix}_Score"]
            key[f"{side}_Claude_Accuracy"]=pair[f"{prefix}_Accuracy"]
            key[f"{side}_Claude_Completeness"]=pair[f"{prefix}_Completeness"]
            key[f"{side}_Claude_Relevance"]=pair[f"{prefix}_Relevance"]
            key[f"{side}_Claude_Clarity"]=pair[f"{prefix}_Clarity"]
            key[f"{side}_Source_File"]=pair[f"{prefix}_Source_File"]
            key[f"{side}_Source_Row_Key"]=pair[f"{prefix}_Source_Row_Key"]
            key[f"{side}_Source_Answer_SHA256"]=pair[f"{prefix}_Source_Answer_SHA256"]
            key[f"{side}_Evidence_Clipped_For_Human"]=payload["Evidence_Clipped"]

        blind["Human_Pairwise_Preference_A_B_Tie"]=""
        blind["Human_Pairwise_Confidence_1_5"]=""
        blind["Human_Pair_Notes"]=""
        blind_rows.append(blind)
        key_rows.append(key)

    blind_df=pd.DataFrame(blind_rows)
    key_df=pd.DataFrame(key_rows)

    blind_path=args.output_dir/"human_validation_blind_24pairs_48responses.csv"
    key_path=args.output_dir/"human_validation_answer_key_DO_NOT_OPEN_UNTIL_DONE.csv"
    blind_df.to_csv(blind_path,index=False)
    key_df.to_csv(key_path,index=False)

    manifest={
        "seed":SEED,
        "pairs":len(blind_df),
        "responses":len(blind_df)*2,
        "unique_row_uids":key_df.row_uid.nunique(),
        "lane_counts":key_df.Lane.value_counts().to_dict(),
        "pair_type_counts":key_df.Pair_Type.value_counts().to_dict(),
    }
    (args.output_dir/"human_validation_manifest.json").write_text(
        json.dumps(manifest,indent=2),encoding="utf-8"
    )

    print("\nWROTE:",blind_path)
    print("WROTE:",key_path)
    print(json.dumps(manifest,indent=2))
    print("\nHUMAN_VALIDATION_SAMPLE_OK")

if __name__=="__main__":
    main()
