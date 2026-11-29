"""Exploratory ResNet50; torchvision ImageNet V2 preprocessing and weights."""
import argparse, hashlib, importlib.util, io, json, random, sys, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import resnet50, ResNet50_Weights
from PIL import Image
import zipfile

ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('baseline_train',ROOT/'baseline_cnn'/'v1'/'train.py')
baseline=importlib.util.module_from_spec(spec); spec.loader.exec_module(baseline)
load_data,sha,metrics=baseline.load_data,baseline.sha,baseline.metrics
WEIGHTS=ResNet50_Weights.IMAGENET1K_V2

class Images(Dataset):
    def __init__(self, frame, train=False, degrees=5):
        self.frame=frame.reset_index(drop=True); self.train=train
        self.rotate=transforms.RandomRotation(degrees,fill=0); self.transform=WEIGHTS.transforms()
    def __len__(self): return len(self.frame)
    def __getitem__(self,i):
        row=self.frame.iloc[i]
        with zipfile.ZipFile(ROOT/'archive.zip') as z: data=z.read(row.archive_relative_path)
        with Image.open(io.BytesIO(data)) as im:
            im=im.convert('RGB')
            if self.train: im=self.rotate(im)
            x=self.transform(im)
        return x,int(row.label)

def build_model(mode):
    if mode not in ('head','partial'): raise ValueError('mode must be head or partial')
    model=resnet50(weights=WEIGHTS)
    for p in model.parameters(): p.requires_grad=False
    model.fc=nn.Linear(model.fc.in_features,2)
    if mode=='partial':
        for p in model.layer4.parameters(): p.requires_grad=True
    return model

def set_train_mode(model,mode):
    model.eval()  # Freeze backbone BatchNorm running statistics, including layer4.
    model.fc.train()

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--config',default=str(Path(__file__).with_name('config.json'))); args=ap.parse_args()
    c=json.loads(Path(args.config).read_text()); random.seed(c['seed']); np.random.seed(c['seed']); torch.manual_seed(c['seed']); torch.cuda.manual_seed_all(c['seed']); torch.use_deterministic_algorithms(True,warn_only=True)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); amp=c['amp'] and device.type=='cuda'
    train,val=load_data(); tl=DataLoader(Images(train,True,c['augmentation_degrees']),batch_size=c['batch_size'],shuffle=True,num_workers=c['num_workers'],generator=torch.Generator().manual_seed(c['seed']),pin_memory=device.type=='cuda'); vl=DataLoader(Images(val),batch_size=c['batch_size'],shuffle=False,num_workers=c['num_workers'],pin_memory=device.type=='cuda')
    model=build_model(c['mode']).to(device); groups=[{'params':model.fc.parameters(),'lr':c['learning_rate']}]
    if c['mode']=='partial': groups.append({'params':model.layer4.parameters(),'lr':c['backbone_learning_rate']})
    opt=torch.optim.AdamW(groups,weight_decay=c['weight_decay']); scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode='max',factor=.5,patience=2); scaler=torch.amp.GradScaler('cuda',enabled=amp)
    run=ROOT/'resnet50'/'runs'/time.strftime('%Y%m%d_%H%M%S'); run.mkdir(parents=True,exist_ok=False)
    cache=Path(torch.hub.get_dir())/'checkpoints'/Path(WEIGHTS.url).name
    provenance={'config':c,'weight_name':'ResNet50_Weights.IMAGENET1K_V2','weights_url':WEIGHTS.url,'weights_sha256':sha(cache),'transform':str(WEIGHTS.transforms()),'archive_sha256':sha(ROOT/'archive.zip'),'train_sha256':sha(ROOT/'data_preparation/v1/train.csv'),'validation_sha256':sha(ROOT/'data_preparation/v1/validation.csv'),'torch':torch.__version__,'cuda':torch.version.cuda}
    (run/'provenance.json').write_text(json.dumps(provenance,indent=2)); best=-1; stale=0; history=[]; print('Run:',run,'device:',device,flush=True)
    try:
        for epoch in range(1,c['epochs']+1):
            set_train_mode(model,c['mode']); total=0; count=0
            if device.type=='cuda': torch.cuda.reset_peak_memory_stats()
            for x,y in tl:
                x=x.to(device); y=y.to(device); opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type,enabled=amp): logits=model(x); loss=nn.functional.cross_entropy(logits,y)
                scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); total+=loss.item()*len(y); count+=len(y)
            model.eval(); ys=[]; probs=[]; vloss=0
            with torch.no_grad():
                for x,y in vl:
                    x=x.to(device); y=y.to(device)
                    with torch.autocast(device_type=device.type,enabled=amp): logits=model(x); loss=nn.functional.cross_entropy(logits,y,reduction='sum')
                    vloss+=loss.item(); ys.extend(y.cpu().tolist()); probs.extend(torch.softmax(logits.float(),dim=1)[:,1].cpu().tolist())
            m=metrics(ys,probs); auc=m['roc_auc']; scheduler.step(auc); improved=auc>best
            if improved: best=auc; stale=0
            else: stale+=1
            row={'epoch':epoch,'train_loss':total/count,'validation_loss':vloss/len(val),'validation':m,'gpu_peak_mib':round(torch.cuda.max_memory_allocated()/1048576,1) if device.type=='cuda' else None}; history.append(row); print(json.dumps(row),flush=True)
            state={'epoch':epoch,'model':model.state_dict(),'optimizer':opt.state_dict(),'scheduler':scheduler.state_dict(),'scaler':scaler.state_dict(),'provenance':provenance,'history':history}; torch.save(state,run/'last.pt')
            if improved: torch.save(state,run/'best.pt')
            (run/'history.json').write_text(json.dumps(history,indent=2))
            if stale>=c['patience']: break
    except torch.cuda.OutOfMemoryError:
        print('Out of memory: reduce batch size and restart in a new run.',flush=True); raise

if __name__=='__main__': main()
