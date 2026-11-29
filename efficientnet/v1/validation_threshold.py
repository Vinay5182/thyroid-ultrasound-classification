"""Select an F1 threshold on validation only for a trusted EfficientNet checkpoint."""
import argparse,json
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from train import base,build,ROOT
from thyroid_evaluation import choose_validation_threshold

def main():
    p=argparse.ArgumentParser(); p.add_argument('--checkpoint',required=True); args=p.parse_args()
    s=torch.load(args.checkpoint,map_location='cpu',weights_only=False); meta=s['provenance']; c=meta['config']
    for k,path in [('archive_sha256',ROOT/'archive.zip'),('train_sha256',ROOT/'data_preparation/v1/train.csv'),('validation_sha256',ROOT/'data_preparation/v1/validation.csv')]:
        if base.sha(path)!=meta[k]: raise ValueError('Checkpoint provenance mismatch: '+k)
    _,val=base.load_data(); dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); model=build(c['mode']).to(dev); model.load_state_dict(s['model']); model.eval(); ys=[]; scores=[]
    with torch.no_grad():
        for x,y in DataLoader(base.Images(val),batch_size=c['batch_size'],shuffle=False,num_workers=0):
            with torch.autocast(device_type=dev.type,enabled=bool(c['amp'] and dev.type=='cuda')): logits=model(x.to(dev))
            ys.extend(y.tolist()); scores.extend(torch.softmax(logits.float(),dim=1)[:,1].cpu().tolist())
    selected=choose_validation_threshold(ys,scores,'f1'); print(json.dumps({'epoch':s['epoch'],'selection':selected,'metrics':base.metrics(ys,scores,selected['threshold']),'note':'Validation-selected metrics are optimistic'},indent=2))
if __name__=='__main__': main()
