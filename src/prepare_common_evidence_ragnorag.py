#!/usr/bin/env python3
"""Stage No-RAG and RAG outputs so BOTH are judged against the exact same
independent, point-in-time canonical evidence for each row_uid.

Canonical evidence is taken from the deterministic Indicator-RAG Context_Used
artifact, not from either answer being evaluated. It is used only by the judge;
generator answers are never changed.
"""
from __future__ import annotations
import argparse, hashlib, os, json, shutil
from pathlib import Path
import pandas as pd

for k in ["OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS","VECLIB_MAXIMUM_THREADS","BLIS_NUM_THREADS"]:
    os.environ[k] = "1"

EVIDENCE_FIELDS = [
    "Context_Used", "Tool_Results", "Oracle_Golden_Mapping_JSON",
    "Oracle_Evidence", "Indicator_Context", "Retrieved_Context", "SEC_Context",
]
CANON_META = [
    "Resolved_Tickers", "Resolved_Ticker_Count", "Ticker_Resolution_Source",
    "Context_Window_Start", "Point_In_Time_Cutoff", "Cutoff_Source",
    "SEC_Tickers_Omitted", "Missing_Combined_Tickers",
]

def norm(x):
    if x is None: return ""
    try:
        if pd.isna(x): return ""
    except Exception: pass
    return str(x).strip()

def bval(x):
    return norm(x).lower() in {"true","1","yes","y"}

def sha(s):
    return hashlib.sha256(str(s).encode('utf-8')).hexdigest()

def keycol(df):
    for c in ["row_uid","Run_Key","question_id"]:
        if c in df.columns: return c
    raise ValueError("No row_uid/Run_Key/question_id")

def choose_latest(df):
    k = keycol(df)
    x = df.copy(); x[k]=x[k].astype(str); x['_ord']=range(len(x))
    ans = x.get('Final_Answer', pd.Series(['']*len(x), index=x.index)).fillna('').astype(str).str.strip()
    err = x.get('Error', pd.Series(['']*len(x), index=x.index)).fillna('').astype(str).str.strip()
    x['_valid'] = ans.ne('') & err.eq('')
    x = x.sort_values([k,'_valid','_ord']).drop_duplicates(k, keep='last').sort_values('_ord')
    return x.drop(columns=['_ord','_valid']), k

def discover_canonical(root: Path) -> Path:
    preferred=[]; others=[]
    for p in sorted(root.rglob('indicator_rag__*.csv')):
        try:
            df=pd.read_csv(p, usecols=lambda c: c in {'row_uid','Run_Key','Context_Used'}, low_memory=False)
        except Exception:
            continue
        if 'Context_Used' not in df: continue
        nonempty=df['Context_Used'].fillna('').astype(str).str.strip().ne('').sum()
        if nonempty < 390: continue
        rec=(int(nonempty), p)
        if 'Qwen_Qwen3.8-27B' in str(p): preferred.append(rec)
        else: others.append(rec)
    pool=preferred or others
    if not pool:
        raise RuntimeError(f'No full indicator_rag canonical evidence CSV found under {root}')
    pool.sort(key=lambda z:(z[0], str(z[1])), reverse=True)
    return pool[0][1]

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--source-root', type=Path, required=True)
    ap.add_argument('--canonical-root', type=Path, required=True)
    ap.add_argument('--output-root', type=Path, required=True)
    ap.add_argument('--canonical-evidence-csv', type=Path, default=None)
    args=ap.parse_args()

    canon_path=args.canonical_evidence_csv or discover_canonical(args.canonical_root)
    print('[CANONICAL SOURCE]', canon_path)
    cdf=pd.read_csv(canon_path, low_memory=False)
    cdf, ck=choose_latest(cdf)
    cdf[ck]=cdf[ck].astype(str)

    # Leakage guards: canonical indicator context must not use golden selector or final benchmark answer.
    for col in ['Indicator_RAG_Used_Golden_Indicators','Indicator_RAG_Uses_Golden_Indicators']:
        if col in cdf and cdf[col].apply(bval).any():
            raise SystemExit(f'ABORT: canonical evidence source has {col}=True')
    if 'Used_Final_Benchmark_Response_As_Input' in cdf and cdf['Used_Final_Benchmark_Response_As_Input'].apply(bval).any():
        raise SystemExit('ABORT: canonical evidence source used final benchmark response as input')

    canon={}
    for _,r in cdf.iterrows():
        k=str(r[ck]); ev=norm(r.get('Context_Used'))
        canon[k]=(ev,r)
    print('[CANONICAL] keys=',len(canon),'nonempty evidence=',sum(bool(v[0]) for v in canon.values()))

    files=[]
    for p in sorted(args.source_root.rglob('*.csv')):
        cond=p.stem.split('__',1)[0]
        if cond in {'no_rag','rag'} and not any(s in p.name.lower() for s in ['backup','judge','summary']):
            files.append(p)
    if not files: raise SystemExit('No no_rag/rag source CSVs found')

    manifest=[]; missing_valid=[]
    for p in files:
        rel=p.relative_to(args.source_root)
        df=pd.read_csv(p, low_memory=False)
        df,k=choose_latest(df); df[k]=df[k].astype(str)
        cond=p.stem.split('__',1)[0]
        model=p.parent.name

        orig_context = df.get('Context_Used', pd.Series(['']*len(df), index=df.index)).fillna('').astype(str)
        # Blank every evidence-bearing source field first, then inject only canonical evidence.
        # Use object dtype explicitly: pandas 3.x rejects assigning strings into columns
        # that were inferred as float64 because the source CSV contained only blanks/NaNs.
        for c in EVIDENCE_FIELDS:
            df[c] = pd.Series([''] * len(df), index=df.index, dtype='object')

        # Canonical factual metadata must also be identical for RAG and No-RAG.
        # Re-create these columns as object dtype rather than retaining source dtypes.
        # This both prevents LossySetitemError and removes any condition-specific
        # metadata from the judge-only staging copies.
        for c in CANON_META:
            df[c] = pd.Series([''] * len(df), index=df.index, dtype='object')

        canon_evs=[]; canon_src=[]; canon_hash=[]; orig_hash=[]
        for idx,r in df.iterrows():
            rk=str(r[k]); ev,cr = canon.get(rk, ('',None))
            ans=norm(r.get('Final_Answer')); err=norm(r.get('Error'))
            valid=bool(ans) and not err
            if valid and not ev: missing_valid.append((str(rel),rk))
            df.at[idx,'Context_Used']=ev
            # Canonicalize factual metadata too, so only Model/Condition differ between answers.
            if cr is not None:
                for c in CANON_META:
                    if c in cr.index:
                        df.at[idx,c]=cr.get(c)
            canon_evs.append(ev); canon_src.append(str(canon_path)); canon_hash.append(sha(ev) if ev else '')
            orig_hash.append(sha(orig_context.loc[idx]) if norm(orig_context.loc[idx]) else '')

        df['Judge_Evidence_Protocol']='common_pit_indicator_context_v1'
        df['Canonical_Judge_Evidence_Source']=canon_src
        df['Canonical_Judge_Evidence_SHA256']=canon_hash
        df['Original_Run_Context_SHA256']=orig_hash
        df['Canonical_Judge_Evidence_Chars']=[len(x) for x in canon_evs]

        out=args.output_root/rel; out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out,index=False)
        validmask=(df.get('Final_Answer',pd.Series('',index=df.index)).fillna('').astype(str).str.strip().ne('') &
                   df.get('Error',pd.Series('',index=df.index)).fillna('').astype(str).str.strip().eq(''))
        manifest.append({
            'relative_file':str(rel),'model_folder':model,'condition':cond,'rows':len(df),
            'successful_source_rows':int(validmask.sum()),
            'successful_rows_with_canonical_evidence':int((validmask & df['Context_Used'].fillna('').astype(str).str.strip().ne('')).sum()),
            'canonical_evidence_median_chars':float(df.loc[validmask,'Canonical_Judge_Evidence_Chars'].median()) if validmask.any() else 0,
        })
        print('[STAGED]',rel,'rows=',len(df),'valid=',int(validmask.sum()))

    if missing_valid:
        print('\nMISSING CANONICAL EVIDENCE FOR VALID ANSWERS:')
        for x in missing_valid[:50]: print(' ',x)
        raise SystemExit(f'ABORT: {len(missing_valid)} valid source rows lack canonical judge evidence')

    man=pd.DataFrame(manifest)
    args.output_root.mkdir(parents=True, exist_ok=True)
    man.to_csv(args.output_root/'common_evidence_staging_manifest.csv',index=False)

    # Pair audit: for every model+row present in both conditions, evidence hashes must match exactly.
    staged=[]
    for p in files:
        rel=p.relative_to(args.source_root); q=args.output_root/rel
        d=pd.read_csv(q, low_memory=False); kk=keycol(d)
        d['_pair_key']=d[kk].astype(str); d['_condition']=q.stem.split('__',1)[0]; d['_model']=q.parent.name
        staged.append(d[['_model','_condition','_pair_key','Canonical_Judge_Evidence_SHA256','Canonical_Judge_Evidence_Chars']])
    z=pd.concat(staged,ignore_index=True)
    piv=z.pivot_table(index=['_model','_pair_key'],columns='_condition',values='Canonical_Judge_Evidence_SHA256',aggfunc='first')
    both=piv.dropna(subset=['no_rag','rag'])
    mism=both[both['no_rag']!=both['rag']]
    print('\n[PAIR AUDIT] paired keys=',len(both),'evidence hash mismatches=',len(mism))
    if len(mism): raise SystemExit('ABORT: RAG and No-RAG canonical evidence mismatch')
    print('FINTRADEBENCH_COMMON_EVIDENCE_STAGING_OK')

if __name__=='__main__': main()
