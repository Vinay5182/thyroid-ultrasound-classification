"""Local research inference for trusted project artifacts; never train or read holdout images."""
import hashlib,importlib.util,io,json,sys,time
from pathlib import Path
import numpy as np,pandas as pd,joblib,torch
from PIL import Image,ImageOps
from torchvision.models import resnet50,ResNet50_Weights,efficientnet_b0,EfficientNet_B0_Weights,swin_t,vit_b_16
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'fusion/v1')); sys.path.insert(0,str(ROOT/'baseline_cnn/v1'))
from train import CNN
from block_transform import Blocks
from sklearn.metrics import accuracy_score,balanced_accuracy_score,precision_score,recall_score,f1_score,confusion_matrix,roc_auc_score
sys.path.insert(0,str(ROOT/'efficientnet/v1'))
spec=importlib.util.spec_from_file_location('efficient_testing',ROOT/'efficientnet/v1/train.py'); efficient=importlib.util.module_from_spec(spec); spec.loader.exec_module(efficient)
FUSION=json.loads((ROOT/'fusion/runs/fusion_v1/results.json').read_text())['results']
REG={}
def add_nn(name,path,kind,threshold,auc,accuracy): REG[name]={'kind':kind,'path':ROOT/path,'threshold':threshold,'auc':auc,'accuracy':accuracy,'blocks':[]}
add_nn('Unweighted CNN','baseline_cnn/runs/20261128_230619/best.pt','cnn',.559229850769043,.7896225669,.7164502165)
add_nn('Weighted CNN','baseline_cnn/runs/20261128_232924/best.pt','cnn',.5293090343475342,.7870113942,.6688311688)
add_nn('ResNet50 head-only','resnet50/runs/20261128_235302/best.pt','resnet_nn',.5292519927024841,.7839551353,.7186147186)
add_nn('ResNet50 partial','resnet50/runs/20261129_000648/best.pt','resnet_nn',.4701283872127533,.8058929419,.7229437229)
add_nn('EfficientNet-B0 head-only','efficientnet/runs/20261129_003517/best.pt','efficient_nn',.5060421824455261,.770394841,.7207792208)
add_nn('EfficientNet-B0 partial','efficientnet/runs/20261129_004452/best.pt','efficient_nn',.5437037944793701,.7863981643,.7424242424)
for family,label in [('swin','Swin'),('vit','ViT')]:
    path=ROOT/(family+'_svm/runs/'+family+'_v1'); results=json.loads((path/'classifier_results.json').read_text())
    for key,title in [('logistic','Logistic Regression'),('linear_svm','Linear SVM'),('rbf_svm','RBF SVM')]:
        r=results[key]; REG[label+' + '+title]={'kind':'feature','path':path/(key+'.joblib'),'blocks':[family],'threshold':r['validation_selected_threshold'],'auc':r['validation_auc'],'accuracy':r['validation_accuracy']}
for key,name in [('vit','Block-normalized ViT classifier'),('swin','Block-normalized Swin classifier'),('resnet','Frozen ResNet50 classifier'),('vit+swin','ViT + Swin fusion'),('resnet+vit','ResNet50 + ViT fusion'),('resnet+swin','ResNet50 + Swin fusion'),('resnet+vit+swin','ResNet50 + ViT + Swin fusion')]:
    r=FUSION[key]; REG[name]={'kind':'feature','path':ROOT/'fusion/runs/fusion_v1'/(key.replace('+','_')+'.joblib'),'blocks':key.split('+'),'threshold':r['validation_threshold'],'auc':r['validation_auc'],'accuracy':r['accuracy']}

WEIGHTS={'swin':('swin_t-704ceda3.pth','704ceda373461b0a224fcdddd75cd2a5e9f8064512ed47adbddef7f343fd147b'), 'vit':('vit_b_16-c867db91.pth','c867db91d3e12c6cbadabb610d73c24a546bf82d8c03a9fea34f43a712ddb0e9'), 'resnet':('resnet50-11ad3fa6.pth','11ad3fa62ca79e40addfd354a8ec4b7c75143b3038b8d2a807fbc68deab379ca')}
def filehash(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1048576),b''): h.update(b)
    return h.hexdigest()
def pretrain(name,device):
    fn,expected=WEIGHTS[name]; p=Path(torch.hub.get_dir())/'checkpoints'/fn
    if not p.is_file() or filehash(p)!=expected: raise FileNotFoundError('Required verified local weights unavailable: '+fn)
    model={'swin':swin_t,'vit':vit_b_16,'resnet':resnet50}[name](weights=None); model.load_state_dict(torch.load(p,map_location='cpu',weights_only=True)); return model.eval().to(device)
def partitions():
    # Reading holdout manifest hashes solely to prevent its images being evaluated; never open holdout images.
    result={}
    for part in ('train','validation','internal_holdout'):
        df=pd.read_csv(ROOT/'data_preparation/v1'/(part+'.csv'))
        for h in df.sha256: result.setdefault(str(h),set()).add(part)
    return result
PARTITIONS=partitions()
def decode(data):
    if len(data)>20*1024*1024: raise ValueError('Image exceeds 20 MB')
    digest=hashlib.sha256(data).hexdigest(); found=PARTITIONS.get(digest,set())
    if 'internal_holdout' in found: raise ValueError('Reserved holdout image: prediction blocked')
    try:
        with Image.open(io.BytesIO(data)) as im: im.load(); image=im.convert('RGB')
    except Exception as e: raise ValueError('Invalid or unreadable image') from e
    return image,digest,','.join(sorted(found)) if found else 'external_or_unknown'
def input_tensor(image,kind):
    if kind=='cnn':
        im=ImageOps.pad(image.convert('L'),(224,224),method=Image.Resampling.BILINEAR,color=0); a=np.asarray(im,dtype=np.float32)[None]/255.; return torch.from_numpy((a-.5)/.5)
    if kind=='resnet_nn': return ResNet50_Weights.IMAGENET1K_V2.transforms()(image)
    if kind=='efficient_nn': return EfficientNet_B0_Weights.IMAGENET1K_V1.transforms()(image)
    # Feature extractors duplicate grayscale before 224 letterboxing.
    im=ImageOps.pad(image.convert('RGB'),(224,224),method=Image.Resampling.BILINEAR,color=0)
    a=np.asarray(im,dtype=np.float32).transpose(2,0,1)/255.; return torch.from_numpy((a-np.array([.485,.456,.406],dtype=np.float32)[:,None,None])/np.array([.229,.224,.225],dtype=np.float32)[:,None,None])
def feature(model,name,x):
    if name=='swin':
        z=model.norm(model.features(x)); return z.mean(dim=(1,2))
    if name=='vit':
        z=model._process_input(x); return model.encoder(torch.cat([model.class_token.expand(z.size(0),-1,-1),z],dim=1))[:,0]
    z=model.conv1(x); z=model.bn1(z); z=model.relu(z); z=model.maxpool(z); z=model.layer1(z); z=model.layer2(z); z=model.layer3(z); z=model.layer4(z); return model.avgpool(z).flatten(1)
def predict(images,name,device=None):
    if name not in REG: raise ValueError('Unknown model')
    info=REG[name]; dev=torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu')); t=time.perf_counter()
    if dev.type=='cuda': torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        if info['kind']=='feature':
            chunks=[]
            for block in info['blocks']:
                model=pretrain(block,dev); tensors=torch.stack([input_tensor(im,'feature') for im in images]).to(dev)
                with torch.autocast(device_type=dev.type,enabled=dev.type=='cuda'): v=feature(model,block,tensors)
                expected={'swin':768,'vit':768,'resnet':2048}[block]
                if v.shape!=(len(images),expected) or not torch.isfinite(v).all(): raise ValueError('Invalid features')
                chunks.append(v.float().cpu().numpy()); del model,tensors,v
                if dev.type=='cuda': torch.cuda.empty_cache()
            classifier=joblib.load(info['path']); scores=classifier.decision_function(np.concatenate(chunks,axis=1)); del classifier,chunks
        else:
            ck=torch.load(info['path'],map_location='cpu',weights_only=False)
            if info['kind']=='cnn': model=CNN()
            elif info['kind']=='resnet_nn': model=resnet50(weights=None); model.fc=torch.nn.Linear(model.fc.in_features,2)
            else:
                # Construct without requesting pretrained weights; checkpoint includes the full trained model.
                efficient.efficientnet_b0=lambda weights=None: efficientnet_b0(weights=None)
                model=efficient.build(ck['provenance']['config']['mode'])
            model.load_state_dict(ck['model']); model.eval().to(dev); x=torch.stack([input_tensor(im,info['kind']) for im in images]).to(dev)
            with torch.autocast(device_type=dev.type,enabled=dev.type=='cuda'): logits=model(x)
            scores=torch.softmax(logits.float(),dim=1)[:,1].cpu().numpy(); del model,ck,x,logits
    if dev.type=='cuda': torch.cuda.synchronize(); peak=torch.cuda.max_memory_allocated()/1048576; torch.cuda.empty_cache()
    else: peak=None
    return [{'model':name,'class':int(s>=info['threshold']),'score':float(s),'threshold':float(info['threshold']),'score_type':'uncalibrated model score','elapsed_seconds':(time.perf_counter()-t)/len(images),'gpu_peak_mib':peak,'validation_auc':info['auc'],'validation_accuracy':info['accuracy']} for s in scores]
def calculate(rows):
    labeled=[r for r in rows if r.get('truth') in (0,1)]
    if not labeled: return None
    y=[r['truth'] for r in labeled]; pred=[r['class'] for r in labeled]; scores=[r['score'] for r in labeled]; tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return {'n':len(y),'accuracy':accuracy_score(y,pred),'balanced_accuracy':balanced_accuracy_score(y,pred) if len(set(y))==2 else None,'precision':precision_score(y,pred,zero_division=0),'sensitivity':recall_score(y,pred,zero_division=0) if tp+fn else None,'specificity':float(tn/(tn+fp)) if tn+fp else None,'f1':f1_score(y,pred,zero_division=0),'roc_auc':roc_auc_score(y,scores) if len(set(y))==2 else None,'confusion_matrix':[[int(tn),int(fp)],[int(fn),int(tp)]],'correct':sum(a==b for a,b in zip(y,pred)),'incorrect':sum(a!=b for a,b in zip(y,pred))}
