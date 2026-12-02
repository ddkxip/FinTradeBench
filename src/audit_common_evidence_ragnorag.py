#!/usr/bin/env python3
import argparse, os
from pathlib import Path
import pandas as pd
for k in ["OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"]: os.environ[k]="1"

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--stage-root',type=Path,required=True); ap.add_argument('--judge-root',type=Path,required=True); args=ap.parse_args()
    print('=== STAGED EVIDENCE PAIR AUDIT ===')
    fs=[]
    for p in sorted(args.stage_root.rglob('*.csv')):
        if p.name=='common_evidence_staging_manifest.csv': continue
        cond=p.stem.split('__',1)[0]
        if cond not in {'no_rag','rag'}: continue
        d=pd.read_csv(p,low_memory=False); k='row_uid' if 'row_uid' in d else 'Run_Key'
        d['_k']=d[k].astype(str); d['_m']=p.parent.name; d['_c']=cond
        fs.append(d[['_m','_c','_k','Canonical_Judge_Evidence_SHA256','Canonical_Judge_Evidence_Chars']])
    z=pd.concat(fs,ignore_index=True)
    piv=z.pivot_table(index=['_m','_k'],columns='_c',values='Canonical_Judge_Evidence_SHA256',aggfunc='first').dropna(subset=['no_rag','rag'])
    print('paired staged rows:',len(piv)); print('hash mismatches:',int((piv.no_rag!=piv.rag).sum()))

    print('\n=== JUDGE QC ===')
    rows=[]
    for p in sorted(args.judge_root.rglob('*__claude45_judge.csv')):
        d=pd.read_csv(p,low_memory=False)
        if 'Source_Row_Key' in d: d=d.drop_duplicates('Source_Row_Key',keep='last')
        rows.append({
          'file':str(p.relative_to(args.judge_root)), 'rows':len(d),
          'OK':int((d.Judge_Status=='OK').sum()),
          'SOURCE_INVALID':int((d.Judge_Status=='SOURCE_INVALID').sum()),
          'JUDGE_ERROR':int((d.Judge_Status=='JUDGE_ERROR').sum()),
          'version':' | '.join(sorted(set(d.Judge_Version.astype(str)))),
          'median_evidence_chars':pd.to_numeric(d.Judge_Evidence_Chars,errors='coerce').median(),
          'evidence_truncated_rate':d.Judge_Evidence_Was_Truncated.astype(str).str.lower().isin(['true','1','yes']).mean(),
        })
    q=pd.DataFrame(rows); print(q.to_string(index=False))
    if len(q):
        print('\nfiles:',len(q),'judge errors:',q.JUDGE_ERROR.sum())
        if not (q.version=='ftb_claude45_common_evidence_v3').all(): raise SystemExit('Unexpected judge version')
        if q.JUDGE_ERROR.sum()!=0: raise SystemExit('Judge errors present')
    print('\nFINTRADEBENCH_COMMON_EVIDENCE_JUDGE_AUDIT_OK')
if __name__=='__main__': main()
