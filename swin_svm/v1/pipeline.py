"""Frozen torchvision Swin-Tiny features and grouped-CV classifiers; train/validation only."""
import argparse, hashlib, importlib.util, json, random, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torchvision
from torch.utils.data import DataLoader
from torchvision.models import swin_t, Swin_T_Weights
from sklearn.model_selection import StratifiedGroupKFold, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import roc_auc_score, f1_score, confusion_matrix, accuracy_score
import joblib

ROOT=Path(__file__).resolve().parents[2]
RUNS_ROOT=ROOT/'swin_svm/runs'
spec=importlib.util.spec_from_file_location('baseline',ROOT/'baseline_cnn/v1/train.py'); baseline=importlib.util.module_from_spec(spec); spec.loader.exec_module(baseline)
from preprocessing import ThyroidDataset
WEIGHTS=Swin_T_Weights.IMAGENET1K_V1
SEED=42

def config():
    return {'model':'torchvision.models.swin_t','weights':'Swin_T_Weights.IMAGENET1K_V1','weights_url':WEIGHTS.url,'torch':torch.__version__,'torchvision':torchvision.__version__,'preprocess':'grayscale replicated RGB; aspect-preserving 224x224 letterbox bilinear black; ImageNet mean/std; not the official center crop','seed':SEED,'batch_size':8,'pooling':'mean of normalized last spatial tokens; [B,7,7,768] -> [B,768]'}

def model_and_cache():
    model=swin_t(weights=WEIGHTS); model.eval()
    for p in model.parameters(): p.requires_grad=False
    p=Path(torch.hub.get_dir())/'checkpoints'/Path(WEIGHTS.url).name
    return model,baseline.sha(p)

def extract(model,x):
    z=model.features(x); z=model.norm(z)
    if z.ndim!=4 or z.shape[-1]!=768: raise ValueError('Unexpected feature dimensions')
    return z.mean(dim=(1,2))

def frames():
    train,val=baseline.load_data()
    return {'train':train,'validation':val}

def extract_partition(out,part,frame,model,device,meta):
    path=out/(part+'.npz')
    if path.exists():
        z=np.load(path,allow_pickle=False)
        if str(z['metadata'].item())!=json.dumps(meta,sort_keys=True): raise ValueError('Cached provenance mismatch')
        verify(z,frame); print(part,'already complete'); return
    data=ThyroidDataset(frame,archive=ROOT/'archive.zip',model='swin',resolution=224)
    loader=DataLoader(data,batch_size=8,shuffle=False,num_workers=0,pin_memory=device.type=='cuda'); features=[]; ids=[]; labels=[]
    if device.type=='cuda': torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        for b in loader:
            with torch.autocast(device_type=device.type,enabled=device.type=='cuda'): v=extract(model,b['pixel_values'].to(device))
            features.append(v.float().cpu().numpy()); ids.extend(b['sample_id']); labels.extend(b['labels'].tolist())
    array=np.concatenate(features).astype(np.float32,copy=False); payload={'features':array,'sample_id':np.asarray(ids,dtype=str),'labels':np.asarray(labels,dtype=np.int64),'sha256':np.asarray(frame.sha256.tolist(),dtype=str),'groups':np.asarray(frame.duplicate_group_id.tolist(),dtype=str),'metadata':np.array(json.dumps(meta,sort_keys=True))}
    verify(payload,frame)
    with path.open('xb') as f: np.savez_compressed(f,**payload)
    print(part,'features',array.shape,'peak allocated MiB',round(torch.cuda.max_memory_allocated()/1048576,1) if device.type=='cuda' else None,flush=True)

def verify(z,frame):
    a=z['features']; n=len(frame)
    if a.shape!=(n,768) or not np.isfinite(a).all(): raise ValueError('Invalid features')
    for key,col in [('sample_id','sample_id'),('labels','label'),('sha256','sha256'),('groups','duplicate_group_id')]:
        if not np.array_equal(z[key].astype(str),frame[col].astype(str).to_numpy()): raise ValueError('Misaligned '+key)

def fit(out,fs):
    tr=np.load(out/'train.npz',allow_pickle=False); va=np.load(out/'validation.npz',allow_pickle=False); verify(tr,fs['train']); verify(va,fs['validation'])
    if tr['metadata'].item()!=va['metadata'].item(): raise ValueError('Feature provenance differs')
    meta=json.loads(tr['metadata'].item())
    for key,path in [('archive_sha256',ROOT/'archive.zip'),('train_sha256',ROOT/'data_preparation/v1/train.csv'),('validation_sha256',ROOT/'data_preparation/v1/validation.csv')]:
        if meta[key]!=baseline.sha(path): raise ValueError('Feature provenance mismatch: '+key)
    if set(tr['groups']) & set(va['groups']): raise ValueError('Group overlap')
    cv=StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=SEED); splits=list(cv.split(tr['features'],tr['labels'],tr['groups']))
    for a,b in splits:
        if set(tr['groups'][a]) & set(tr['groups'][b]) or len(np.unique(tr['labels'][a]))!=2 or len(np.unique(tr['labels'][b]))!=2: raise ValueError('Invalid grouped fold')
    models={'logistic':(LogisticRegression(max_iter=3000,random_state=SEED),{'logisticregression__C':[.1,1,10]}), 'linear_svm':(SVC(kernel='linear',random_state=SEED),{'svc__C':[.1,1,10]}), 'rbf_svm':(SVC(kernel='rbf',random_state=SEED),{'svc__C':[.1,1,10],'svc__gamma':['scale',.001]})}
    results={}
    for name,(est,grid) in models.items():
        search=GridSearchCV(make_pipeline(StandardScaler(),est),grid,scoring='roc_auc',cv=splits,n_jobs=1,refit=True,error_score='raise'); search.fit(tr['features'],tr['labels']); scores=search.best_estimator_.decision_function(va['features']); y=va['labels']; candidates=np.unique(np.r_[scores,np.nextafter(scores.max(),np.inf)]); f,t=max((f1_score(y,scores>=t,zero_division=0),float(t)) for t in candidates); pred=(scores>=t).astype(int)
        results[name]={'params':search.best_params_,'train_group_cv_auc':float(search.best_score_),'validation_auc':float(roc_auc_score(y,scores)),'validation_selected_threshold':t,'score_type':'uncalibrated decision_function, not probability','validation_selected_f1':float(f),'validation_accuracy':float(accuracy_score(y,pred)),'confusion_matrix':confusion_matrix(y,pred,labels=[0,1]).tolist()}
        with (out/(name+'.joblib')).open('xb') as f: joblib.dump(search.best_estimator_,f)
    with (out/'classifier_results.json').open('x') as f: json.dump(results,f,indent=2)
    print(json.dumps(results,indent=2))

def main():
    p=argparse.ArgumentParser(); p.add_argument('action',choices=['extract','fit']); p.add_argument('--run',required=True,help='Unique directory under swin_svm/runs'); a=p.parse_args()
    if Path(a.run).name!=a.run or a.run in ('.','..'): raise ValueError('run must be a simple directory name')
    out=RUNS_ROOT/a.run; fs=frames()
    if a.action=='extract':
        out.mkdir(parents=True,exist_ok=True); model,weight_hash=model_and_cache(); device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); model.to(device)
        meta={**config(),'weights_sha256':weight_hash,'archive_sha256':baseline.sha(ROOT/'archive.zip'),'train_sha256':baseline.sha(ROOT/'data_preparation/v1/train.csv'),'validation_sha256':baseline.sha(ROOT/'data_preparation/v1/validation.csv')}
        for part,frame in fs.items(): extract_partition(out,part,frame,model,device,meta)
    else:
        if any((out/name).exists() for name in ['classifier_results.json','logistic.joblib','linear_svm.joblib','rbf_svm.joblib']): raise FileExistsError('Classifier results already exist; use a new run')
        fit(out,fs)

if __name__=='__main__': main()
