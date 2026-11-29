"""One-time preparation from verified ZIP and Stage 3 manifest; outputs fail if present."""
from pathlib import Path
import hashlib, json, zipfile, platform, sys
import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import StratifiedGroupKFold
from preprocessing import class_weights

ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parent
ARCHIVE=ROOT/'archive.zip'
MANIFEST=ROOT/'data_validation'/'dataset_manifest.csv'
SEED=42
EXPECTED_ARCHIVE='d4aa1a1f075e6711a57788559a66a0e252563c5af20db7b9692a4685230b7bb2'

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1048576),b''): h.update(chunk)
    return h.hexdigest()

def main():
    names=['eligible_manifest.csv','excluded_manifest.csv','train.csv','validation.csv','internal_holdout.csv','split_audit.json']
    if any((OUT/n).exists() for n in names): raise FileExistsError('Output exists; use a new version directory')
    if digest(ARCHIVE)!=EXPECTED_ARCHIVE: raise ValueError('Unexpected archive hash')
    df=pd.read_csv(MANIFEST,dtype={'label':str,'dhash':str})
    if df.sample_id.duplicated().any() or df.archive_relative_path.duplicated().any(): raise ValueError('Duplicate manifest IDs or paths')
    with zipfile.ZipFile(ARCHIVE) as z:
        members=[x.filename for x in z.infolist() if not x.is_dir()]
        if len(members)!=len(set(members)) or set(members)!=set(df.archive_relative_path): raise ValueError('Archive/manifest members differ')
        for row in df.itertuples():
            if hashlib.sha256(row.archive_relative_path.encode()).hexdigest()!=row.sample_id: raise ValueError('Sample ID mismatch')
            if hashlib.sha256(z.read(row.archive_relative_path)).hexdigest()!=row.sha256: raise ValueError('Content hash mismatch')
            if row.archive_relative_path.split('/')[-2]!=row.label: raise ValueError('Label/path mismatch')
    excluded=df[df.review_status.eq('exclude_pending_cross_class_review')].copy()
    eligible=df[~df.review_status.eq('exclude_pending_cross_class_review')].copy().reset_index(drop=True)
    if set(excluded.duplicate_group_id)&set(eligible.duplicate_group_id): raise ValueError('Excluded group overlaps eligible')
    # Twenty stratified group folds are allocated in order: 14/3/3. Approximate only.
    splitter=StratifiedGroupKFold(n_splits=20,shuffle=True,random_state=SEED)
    folds=[val for _,val in splitter.split(eligible,eligible.label,eligible.duplicate_group_id)]
    parts={'train':eligible.iloc[np.concatenate(folds[:14])].copy(),
           'validation':eligible.iloc[np.concatenate(folds[14:17])].copy(),
           'internal_holdout':eligible.iloc[np.concatenate(folds[17:])].copy()}
    overlaps={}
    for i,a in enumerate(parts):
        for b in list(parts)[i+1:]:
            for col in ('sample_id','sha256','duplicate_group_id'):
                n=len(set(parts[a][col])&set(parts[b][col])); overlaps[f'{a} vs {b}: {col}']=n
                if n: raise ValueError('Split leakage: '+col)
    dev=pd.concat([parts['train'],parts['validation']],ignore_index=True)
    cv=StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=SEED)
    cv_counts=[]
    for tr,va in cv.split(dev,dev.label,dev.duplicate_group_id):
        if set(dev.iloc[tr].duplicate_group_id)&set(dev.iloc[va].duplicate_group_id): raise ValueError('CV overlap')
        cv_counts.append({'train':len(tr),'validation':len(va),'validation_class_counts':dev.iloc[va].label.value_counts().sort_index().to_dict()})
    audit={'version':'v1','archive_sha256':digest(ARCHIVE),'input_manifest_sha256':digest(MANIFEST),
           'seed':SEED,'algorithm':'StratifiedGroupKFold 20 shuffled folds; first 14 train, next 3 validation, final 3 internal holdout',
           'development_cv':'5-fold StratifiedGroupKFold on train+validation only; recompute class weights within each training fold',
           'development_cv_summary':cv_counts,'excluded_count':len(excluded),'eligible_count':len(eligible),
           'partitions':{k:{'count':len(v),'class_counts':v.label.value_counts().sort_index().to_dict()} for k,v in parts.items()},
           'overlaps':overlaps,'training_class_weights':class_weights(parts['train']),
           'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,'scikit_learn':sklearn.__version__,
           'limitation':'Patient IDs and clinical label provenance unknown; holdout is internal and exploratory.'}
    for name,frame in [('eligible_manifest',eligible),('excluded_manifest',excluded),*parts.items()]:
        with (OUT/(name+'.csv')).open('x',encoding='utf-8',newline='') as f: frame.to_csv(f,index=False)
    with (OUT/'split_audit.json').open('x',encoding='utf-8') as f: json.dump(audit,f,indent=2)
    print(json.dumps(audit,indent=2))

if __name__=='__main__': main()
