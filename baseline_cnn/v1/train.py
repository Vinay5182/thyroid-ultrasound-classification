"""Exploratory CNN training using train/validation only; checkpoints are trusted-local only."""
import argparse, hashlib, json, random, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'data_preparation'/'v1'))
sys.path.insert(0,str(ROOT))
from preprocessing import ThyroidDataset, class_weights
from thyroid_evaluation import metrics

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        def block(a,b): return nn.Sequential(nn.Conv2d(a,b,3,padding=1,bias=False),nn.BatchNorm2d(b),nn.ReLU(),nn.MaxPool2d(2))
        self.features=nn.Sequential(block(1,16),block(16,32),block(32,64),block(64,128),nn.AdaptiveAvgPool2d(1))
        self.head=nn.Sequential(nn.Flatten(),nn.Dropout(0.3),nn.Linear(128,2))
    def forward(self,x): return self.head(self.features(x))

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1048576),b''): h.update(chunk)
    return h.hexdigest()

def load_data():
    base=ROOT/'data_preparation'/'v1'; audit=json.loads((base/'split_audit.json').read_text())
    if sha(ROOT/'archive.zip')!=audit['archive_sha256']: raise ValueError('Archive hash mismatch')
    frames=[pd.read_csv(base/(x+'.csv')) for x in ('train','validation')]
    eligible=pd.read_csv(base/'eligible_manifest.csv').set_index('sample_id')
    if not eligible.index.is_unique: raise ValueError('Duplicate eligible IDs')
    for frame in frames:
        if frame.sample_id.duplicated().any() or frame.review_status.eq('exclude_pending_cross_class_review').any(): raise ValueError('Invalid split')
        for row in frame.itertuples():
            if row.sample_id not in eligible.index: raise ValueError('Unknown split sample')
            original=eligible.loc[row.sample_id]
            if any(str(getattr(row,c))!=str(original[c]) for c in ('archive_relative_path','label','sha256','duplicate_group_id','review_status')): raise ValueError('Split/eligible mismatch')
    for col in ('sample_id','sha256','duplicate_group_id'):
        if set(frames[0][col])&set(frames[1][col]): raise ValueError('Train/validation overlap: '+col)
    return frames

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--config',default=str(Path(__file__).with_name('config.json'))); ap.add_argument('--resume'); args=ap.parse_args()
    cfg=json.loads(Path(args.config).read_text()); seed=cfg['seed']
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True,warn_only=True)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); print('device:',device,flush=True)
    train,val=load_data(); base=ROOT/'data_preparation'/'v1'; archive=ROOT/'archive.zip'
    train_hash=sha(base/'train.csv'); val_hash=sha(base/'validation.csv'); archive_hash=sha(archive)
    td=ThyroidDataset(train,archive=archive,model='cnn',resolution=cfg['resolution'],training=True,augment=cfg['augment_train'])
    vd=ThyroidDataset(val,archive=archive,model='cnn',resolution=cfg['resolution'])
    generator=torch.Generator().manual_seed(seed)
    tl=DataLoader(td,batch_size=cfg['batch_size'],shuffle=True,num_workers=cfg['num_workers'],generator=generator,pin_memory=device.type=='cuda')
    vl=DataLoader(vd,batch_size=cfg['batch_size'],shuffle=False,num_workers=cfg['num_workers'],pin_memory=device.type=='cuda')
    model=CNN().to(device); opt=torch.optim.AdamW(model.parameters(),lr=cfg['learning_rate'],weight_decay=cfg['weight_decay'])
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode='max',factor=0.5,patience=2)
    amp=bool(cfg['amp'] and device.type=='cuda'); scaler=torch.amp.GradScaler('cuda',enabled=amp)
    weights=class_weights(train); weight=torch.tensor([weights[0],weights[1]],device=device) if cfg['class_weighted'] else None
    criterion=nn.CrossEntropyLoss(weight=weight,reduction='sum')
    best=-1.; stale=0; start=1; history=[]
    provenance={'config':cfg,'train_sha256':train_hash,'validation_sha256':val_hash,'archive_sha256':archive_hash,'torch':torch.__version__,'cuda':torch.version.cuda,'seed':seed}
    if args.resume:
        checkpoint=Path(args.resume); run=checkpoint.parent
        state=torch.load(checkpoint,map_location=device,weights_only=False)
        if state['provenance']!=provenance: raise ValueError('Checkpoint provenance/config mismatch; resume in matching environment')
        model.load_state_dict(state['model']); opt.load_state_dict(state['optimizer']); scheduler.load_state_dict(state['scheduler']); scaler.load_state_dict(state['scaler'])
        start=state['epoch']+1; best=state['best']; stale=state['stale']; history=state['history']; random.setstate(state['python_rng']); np.random.set_state(state['numpy_rng']); torch.set_rng_state(state['torch_rng'].cpu()); generator.set_state(state['loader_rng'].cpu())
        if device.type=='cuda' and state['cuda_rng'] is not None: torch.cuda.set_rng_state_all([x.cpu() for x in state['cuda_rng']])
    else:
        run=ROOT/'baseline_cnn'/'runs'/time.strftime('%Y%m%d_%H%M%S'); run.mkdir(parents=True,exist_ok=False)
        (run/'provenance.json').write_text(json.dumps(provenance,indent=2),encoding='utf-8')
    print('run:',run,'AMP:',amp,flush=True)
    try:
        for epoch in range(start,cfg['epochs']+1):
            model.train(); opt.zero_grad(set_to_none=True); loss_sum=0.; n=0; accumulated=0; correct=0
            if device.type=='cuda': torch.cuda.reset_peak_memory_stats()
            for step,b in enumerate(tl,1):
                x=b['pixel_values'].to(device); y=b['labels'].to(device)
                with torch.autocast(device_type=device.type,enabled=amp): logits=model(x); loss=criterion(logits,y)
                correct+=(logits.argmax(dim=1)==y).sum().item()
                scaler.scale(loss).backward(); accumulated+=len(y); n+=len(y); loss_sum+=loss.item()
                if step%cfg['gradient_accumulation']==0 or step==len(tl):
                    scaler.unscale_(opt)
                    for p in model.parameters():
                        if p.grad is not None: p.grad.div_(accumulated)
                    scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); accumulated=0
            model.eval(); labels=[]; probs=[]; val_loss=0.
            with torch.no_grad():
                for b in vl:
                    x=b['pixel_values'].to(device); y=b['labels'].to(device)
                    with torch.autocast(device_type=device.type,enabled=amp): logits=model(x); loss=nn.functional.cross_entropy(logits,y,reduction='sum')
                    val_loss+=loss.item(); labels.extend(y.cpu().tolist()); probs.extend(torch.softmax(logits.float(),dim=1)[:,1].cpu().tolist())
            m=metrics(labels,probs); auc=m['roc_auc']; scheduler.step(auc); improved=auc>best
            if improved: best=auc; stale=0
            else: stale+=1
            row={'epoch':epoch,'train_loss':loss_sum/n,'train_accuracy':correct/n,'validation_loss':val_loss/len(val),'validation':m,'lr':opt.param_groups[0]['lr'],'gpu_peak_mib':round(torch.cuda.max_memory_allocated()/1048576,1) if device.type=='cuda' else None}
            history.append(row); print(json.dumps(row),flush=True)
            state={'model':model.state_dict(),'optimizer':opt.state_dict(),'scheduler':scheduler.state_dict(),'scaler':scaler.state_dict(),'epoch':epoch,'best':best,'stale':stale,'history':history,'provenance':provenance,'python_rng':random.getstate(),'numpy_rng':np.random.get_state(),'torch_rng':torch.get_rng_state(),'loader_rng':generator.get_state(),'cuda_rng':torch.cuda.get_rng_state_all() if device.type=='cuda' else None}
            torch.save(state,run/'last.pt')
            if improved: torch.save(state,run/'best.pt')
            (run/'history.json').write_text(json.dumps(history,indent=2),encoding='utf-8')
            try:
                import matplotlib.pyplot as plt
                fig,ax=plt.subplots(); ax.plot([r['epoch'] for r in history],[r['train_loss'] for r in history],label='train'); ax.plot([r['epoch'] for r in history],[r['validation_loss'] for r in history],label='validation'); ax.legend(); fig.savefig(run/'loss.png'); plt.close(fig)
            except ImportError: pass
            if stale>=cfg['patience']: break
    except torch.cuda.OutOfMemoryError:
        print('CUDA out of memory: reduce batch_size to 8 or 4 and increase accumulation; restart as a new run.',flush=True); raise

if __name__=='__main__': main()
