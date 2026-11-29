"""Bounded grouped-CV fusion, evaluate one selected configuration per feature set."""
import argparse,importlib.util,itertools,json,time
from pathlib import Path
import numpy as np
import joblib
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedGroupKFold,GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import roc_auc_score,f1_score,accuracy_score,balanced_accuracy_score,precision_score,recall_score,confusion_matrix
from block_transform import Blocks
ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('swin_base',ROOT/'swin_svm/v1/pipeline.py'); base=importlib.util.module_from_spec(spec); spec.loader.exec_module(base)
PATHS={'swin':ROOT/'swin_svm/runs/swin_v1','vit':ROOT/'vit_svm/runs/vit_v1','resnet':ROOT/'fusion/resnet_features/resnet_v1'}
DIMS={'swin':768,'vit':768,'resnet':2048}
MODELS={'swin':'torchvision.models.swin_t','vit':'torchvision.models.vit_b_16','resnet':'torchvision.models.resnet50'}
WEIGHT_HASHES={'swin':'704ceda373461b0a224fcdddd75cd2a5e9f8064512ed47adbddef7f343fd147b','vit':'c867db91d3e12c6cbadabb610d73c24a546bf82d8c03a9fea34f43a712ddb0e9','resnet':'11ad3fa62ca79e40addfd354a8ec4b7c75143b3038b8d2a807fbc68deab379ca'}

def load():
    frames=base.frames(); data={}
    for name,root in PATHS.items():
        data[name]={}
        for part,frame in frames.items():
            with np.load(root/(part+'.npz'),allow_pickle=False) as z:
                item={k:z[k] for k in z.files}
            if item['features'].shape!=(len(frame),DIMS[name]) or not np.isfinite(item['features']).all(): raise ValueError('Invalid feature shape or values')
            for k,col in [('sample_id','sample_id'),('labels','label'),('sha256','sha256'),('groups','duplicate_group_id')]:
                if not np.array_equal(item[k].astype(str),frame[col].astype(str).to_numpy()): raise ValueError('Feature alignment mismatch '+name+' '+k)
            meta=json.loads(item['metadata'].item())
            if meta['model']!=MODELS[name] or meta['weights_sha256']!=WEIGHT_HASHES[name]: raise ValueError('Unexpected encoder or weights')
            for key,p in [('archive_sha256',ROOT/'archive.zip'),('train_sha256',ROOT/'data_preparation/v1/train.csv'),('validation_sha256',ROOT/'data_preparation/v1/validation.csv')]:
                if meta[key]!=base.baseline.sha(p): raise ValueError('Provenance mismatch')
            data[name][part]=item
        if data[name]['train']['metadata'].item()!=data[name]['validation']['metadata'].item(): raise ValueError('Feature metadata differs')
    if set(data['vit']['train']['groups'])&set(data['vit']['validation']['groups']): raise ValueError('Known group overlap')
    return data

def group_auc_difference(y,a,b,groups,n=200):
    rng=np.random.default_rng(42); unique=np.unique(groups); vals=[]
    for _ in range(n):
        sample=rng.choice(unique,size=len(unique),replace=True); idx=np.concatenate([np.flatnonzero(groups==g) for g in sample])
        if len(np.unique(y[idx]))==2: vals.append(roc_auc_score(y[idx],a[idx])-roc_auc_score(y[idx],b[idx]))
    return {'interval_95_percent':np.quantile(vals,[.025,.975]).tolist() if vals else None,'replicates':len(vals),'unit':'known duplicate group, not patient'}

def main():
    p=argparse.ArgumentParser(); p.add_argument('--run',required=True); args=p.parse_args()
    if Path(args.run).name!=args.run or args.run in ('.','..'): raise ValueError('Simple run name required')
    data=load(); out=ROOT/'fusion/runs'/args.run; out.mkdir(parents=True,exist_ok=False); start=time.perf_counter(); result={}; scores={}
    y=data['vit']['train']['labels']; groups=data['vit']['train']['groups']; vy=data['vit']['validation']['labels']; vg=data['vit']['validation']['groups']
    cv=StratifiedGroupKFold(5,shuffle=True,random_state=42); splits=list(cv.split(data['vit']['train']['features'],y,groups))
    for a,b in splits:
        if set(groups[a])&set(groups[b]) or len(np.unique(y[a]))!=2 or len(np.unique(y[b]))!=2: raise ValueError('Invalid grouped CV')
    combinations=[('vit',),('swin',),('resnet',),('vit','swin'),('resnet','vit'),('resnet','swin'),('resnet','vit','swin')]
    for names in combinations:
        started=time.perf_counter(); name='+'.join(names); widths=[DIMS[n] for n in names]; X=np.concatenate([data[n]['train']['features'] for n in names],axis=1); V=np.concatenate([data[n]['validation']['features'] for n in names],axis=1)
        pipe=Pipeline([('blocks',Blocks(widths)),('clf',LogisticRegression(max_iter=3000,random_state=42))])
        grid=[{'blocks__mode':['direct','standard','block'],'clf':[LogisticRegression(max_iter=3000,random_state=42)],'clf__C':[.1,1.]}, {'blocks__mode':['direct','standard','block'],'clf':[SVC(kernel='rbf')],'clf__C':[.1,1.],'clf__gamma':['scale']}]
        search=GridSearchCV(pipe,grid,scoring='roc_auc',cv=splits,n_jobs=1,error_score='raise'); search.fit(X,y); s=search.decision_function(V); scores[name]=s
        threshold=max((f1_score(vy,s>=t,zero_division=0),float(t)) for t in np.unique(np.r_[s,np.nextafter(s.max(),np.inf)]))[1]; pred=s>=threshold; tn,fp,fn,tp=confusion_matrix(vy,pred,labels=[0,1]).ravel()
        result[name]={'dimensions':X.shape[1],'grouped_cv_auc':float(search.best_score_),'selection':{k:str(v) for k,v in search.best_params_.items()},'validation_auc':float(roc_auc_score(vy,s)),'validation_threshold':threshold,'threshold_note':'F1 selected on this validation set; optimistic; score uncalibrated','accuracy':float(accuracy_score(vy,pred)),'balanced_accuracy':float(balanced_accuracy_score(vy,pred)),'precision':float(precision_score(vy,pred,zero_division=0)),'recall_sensitivity':float(recall_score(vy,pred,zero_division=0)),'specificity':float(tn/(tn+fp)),'f1':float(f1_score(vy,pred,zero_division=0)),'confusion_matrix':[[int(tn),int(fp)],[int(fn),int(tp)]],'runtime_seconds':round(time.perf_counter()-started,2),'gpu_memory':'CPU classifier; see extraction log'}
        with (out/(name.replace('+','_')+'.joblib')).open('xb') as f: joblib.dump(search.best_estimator_,f)
        print(name,json.dumps(result[name]),flush=True)
    for names in combinations[3:]:
        name='+'.join(names); ref=max(names,key=lambda n:result[n]['grouped_cv_auc']); result[name]['paired_auc_difference_vs_training_cv_best_component']={'reference':ref,**group_auc_difference(vy,scores[name],scores[ref],vg)}
    performance={}
    for part in ('train','validation'):
        path=PATHS['resnet']/(part+'_performance.json')
        performance[part]=json.loads(path.read_text()) if path.is_file() else None
    with (out/'results.json').open('x') as f: json.dump({'results':result,'runtime_seconds':time.perf_counter()-start,'resnet_extraction_performance':performance,'warning':'Validation used for threshold and comparison; duplicate-group bootstrap is not patient-level.','inputs':{n:{p:base.baseline.sha(PATHS[n]/(p+'.npz')) for p in ('train','validation')} for n in PATHS}},f,indent=2)
if __name__=='__main__': main()
