"""EfficientNet-B0 adapter reusing the ResNet training loop and validation safeguards."""
import argparse,importlib.util,json,random,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights

ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('resnet_base',ROOT/'resnet50/v1/train.py'); base=importlib.util.module_from_spec(spec); spec.loader.exec_module(base)
base.WEIGHTS=EfficientNet_B0_Weights.IMAGENET1K_V1

def build(mode):
    if mode not in ('head','partial'): raise ValueError('Invalid mode')
    model=efficientnet_b0(weights=base.WEIGHTS)
    for p in model.parameters(): p.requires_grad=False
    # Expose the same head/layer4 interface as the existing training loop.
    model.classifier[1]=nn.Identity()
    model.fc=nn.Linear(1280,2)
    if mode=='partial':
        for p in model.features[7:].parameters(): p.requires_grad=True
    return Adapter(model)

class Adapter(nn.Module):
    def __init__(self,model):
        super().__init__(); self.model=model
    @property
    def fc(self): return self.model.fc
    @property
    def layer4(self): return self.model.features[7:]
    def forward(self,x): return self.model.fc(self.model(x))

def run():
    p=argparse.ArgumentParser(); p.add_argument('--config',default=str(Path(__file__).with_name('config.json'))); c=json.loads(Path(p.parse_args().config).read_text())
    random.seed(c['seed']); np.random.seed(c['seed']); torch.manual_seed(c['seed']); torch.cuda.manual_seed_all(c['seed']); torch.use_deterministic_algorithms(True,warn_only=True)
    dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); amp=bool(c['amp'] and dev.type=='cuda'); train,val=base.load_data()
    tl=DataLoader(base.Images(train,True,c['augmentation_degrees']),batch_size=c['batch_size'],shuffle=True,num_workers=c['num_workers'],generator=torch.Generator().manual_seed(c['seed'])); vl=DataLoader(base.Images(val),batch_size=c['batch_size'],shuffle=False,num_workers=c['num_workers'])
    model=build(c['mode']).to(dev); groups=[{'params':model.fc.parameters(),'lr':c['learning_rate']}]
    if c['mode']=='partial': groups.append({'params':model.layer4.parameters(),'lr':c['backbone_learning_rate']})
    opt=torch.optim.AdamW(groups,weight_decay=c['weight_decay']); scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode='max',factor=.5,patience=2); scaler=torch.amp.GradScaler('cuda',enabled=amp)
    out=ROOT/'efficientnet/runs'/time.strftime('%Y%m%d_%H%M%S'); out.mkdir(parents=True,exist_ok=False)
    cache=Path(torch.hub.get_dir())/'checkpoints'/Path(base.WEIGHTS.url).name
    meta={'config':c,'weight_name':'EfficientNet_B0_Weights.IMAGENET1K_V1','weights_url':base.WEIGHTS.url,'weights_sha256':base.sha(cache),'transform':str(base.WEIGHTS.transforms()),'archive_sha256':base.sha(ROOT/'archive.zip'),'train_sha256':base.sha(ROOT/'data_preparation/v1/train.csv'),'validation_sha256':base.sha(ROOT/'data_preparation/v1/validation.csv'),'torch':torch.__version__,'cuda':torch.version.cuda}
    (out/'provenance.json').write_text(json.dumps(meta,indent=2)); best=-1; stale=0; history=[]; print('Run:',out,flush=True)
    for epoch in range(1,c['epochs']+1):
        model.eval(); model.model.classifier.train(); model.fc.train(); total=0; n=0
        if dev.type=='cuda': torch.cuda.reset_peak_memory_stats()
        for x,y in tl:
            x=x.to(dev); y=y.to(dev); opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=dev.type,enabled=amp): logits=model(x); loss=nn.functional.cross_entropy(logits,y)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); total+=loss.item()*len(y); n+=len(y)
        model.eval(); ys=[]; probs=[]; vloss=0
        with torch.no_grad():
            for x,y in vl:
                x=x.to(dev); y=y.to(dev)
                with torch.autocast(device_type=dev.type,enabled=amp): logits=model(x); loss=nn.functional.cross_entropy(logits,y,reduction='sum')
                vloss+=loss.item(); ys.extend(y.cpu().tolist()); probs.extend(torch.softmax(logits.float(),dim=1)[:,1].cpu().tolist())
        m=base.metrics(ys,probs); auc=m['roc_auc']; scheduler.step(auc); improved=auc>best
        if improved: best=auc; stale=0
        else: stale+=1
        row={'epoch':epoch,'train_loss':total/n,'validation_loss':vloss/len(val),'validation':m,'gpu_peak_mib':round(torch.cuda.max_memory_allocated()/1048576,1) if dev.type=='cuda' else None}; history.append(row); print(json.dumps(row),flush=True)
        state={'epoch':epoch,'model':model.state_dict(),'optimizer':opt.state_dict(),'scheduler':scheduler.state_dict(),'scaler':scaler.state_dict(),'provenance':meta,'history':history}; torch.save(state,out/'last.pt')
        if improved: torch.save(state,out/'best.pt')
        (out/'history.json').write_text(json.dumps(history,indent=2))
        if stale>=c['patience']: break

if __name__=='__main__': run()
