"""Threshold exploration on validation only. Load only trusted local checkpoints."""
import argparse, json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from train import CNN, ROOT, ThyroidDataset, load_data, metrics, sha
from thyroid_evaluation import choose_validation_threshold

def main():
    p=argparse.ArgumentParser(); p.add_argument('--checkpoint',required=True); p.add_argument('--objective',choices=['f1','balanced_accuracy'],default='f1'); args=p.parse_args()
    state=torch.load(args.checkpoint,map_location='cpu',weights_only=False)
    cfg=state['provenance']['config']; _,val=load_data(); prov=state['provenance']
    if sha(ROOT/'archive.zip')!=prov['archive_sha256'] or sha(ROOT/'data_preparation/v1/validation.csv')!=prov['validation_sha256'] or sha(ROOT/'data_preparation/v1/train.csv')!=prov['train_sha256']:
        raise ValueError('Checkpoint data provenance mismatch')
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); model=CNN().to(device); model.load_state_dict(state['model']); model.eval()
    data=ThyroidDataset(val,archive=ROOT/'archive.zip',resolution=cfg['resolution'],model='cnn')
    loader=DataLoader(data,batch_size=cfg['batch_size'],shuffle=False,num_workers=0); y=[]; probs=[]
    with torch.no_grad():
        for batch in loader:
            with torch.autocast(device_type=device.type,enabled=bool(cfg['amp'] and device.type=='cuda')):
                logits=model(batch['pixel_values'].to(device))
            y.extend(batch['labels'].tolist()); probs.extend(torch.softmax(logits.float(),dim=1)[:,1].cpu().tolist())
    selection=choose_validation_threshold(y,probs,args.objective)
    print(json.dumps({'checkpoint':str(Path(args.checkpoint)),'epoch':state['epoch'],'selection':selection,'metrics':metrics(y,probs,selection['threshold']), 'warning':'Validation-selected metrics are optimistic; no holdout evaluation.'},indent=2))

if __name__=='__main__': main()
