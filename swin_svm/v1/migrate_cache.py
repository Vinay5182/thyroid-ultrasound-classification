"""Migrate known locally generated caches without unpickling object arrays."""
import io, json, os, shutil, sys, zipfile
from pathlib import Path
import numpy as np
from pipeline import ROOT, baseline, frames, verify

def main():
    if len(sys.argv)!=2 or Path(sys.argv[1]).name!=sys.argv[1]: raise ValueError('Provide a simple run name')
    out=ROOT/'swin_svm/runs'/sys.argv[1]; fs=frames(); prepared=[]; metadata=[]
    for part,frame in fs.items():
        path=out/(part+'.npz'); backup=out/(part+'.npz.original'); temp=out/(part+'.npz.migrating')
        if backup.exists() or temp.exists(): raise FileExistsError('Backup or temporary path already exists')
        with np.load(path,allow_pickle=False) as z:
            payload={k:z[k] for k in ('features','sample_id','labels','metadata')}
        meta=json.loads(payload['metadata'].item()); metadata.append(meta)
        for k,p in [('archive_sha256',ROOT/'archive.zip'),('train_sha256',ROOT/'data_preparation/v1/train.csv'),('validation_sha256',ROOT/'data_preparation/v1/validation.csv')]:
            if meta[k]!=baseline.sha(p): raise ValueError('Provenance mismatch: '+k)
        if meta['weights_sha256']!='704ceda373461b0a224fcdddd75cd2a5e9f8064512ed47adbddef7f343fd147b': raise ValueError('Unexpected weight provenance')
        with zipfile.ZipFile(path) as z:
            if z.testzip() is not None: raise ValueError('ZIP CRC check failed')
            for key,col in [('sha256','sha256'),('groups','duplicate_group_id')]:
                expected=frame[col].astype(str).to_numpy(); buf=io.BytesIO(); np.lib.format.write_array(buf,expected,allow_pickle=True)
                if buf.getvalue()!=z.read(key+'.npy'): raise ValueError('Legacy serialized field does not match manifest: '+key)
                payload[key]=np.asarray(expected.tolist(),dtype=str)
        if payload['features'].dtype!=np.float32 or payload['labels'].dtype.kind not in 'iu': raise ValueError('Unexpected numerical dtype')
        verify(payload,frame)
        prepared.append((path,backup,temp,payload))
    if metadata[0]!=metadata[1]: raise ValueError('Partition provenance mismatch')
    if set(fs['train'].duplicate_group_id)&set(fs['validation'].duplicate_group_id): raise ValueError('Group overlap')
    for path,backup,temp,payload in prepared:
        with path.open('rb') as src,backup.open('xb') as dst: shutil.copyfileobj(src,dst)
        if baseline.sha(path)!=baseline.sha(backup): raise ValueError('Backup verification failed')
        with temp.open('xb') as f: np.savez_compressed(f,**payload)
        with np.load(temp,allow_pickle=False) as z: verify(z,fs[path.stem])
        os.replace(temp,path)
        print(path.name,'verified rows',len(payload['labels']),'backup SHA-256',baseline.sha(backup),'new SHA-256',baseline.sha(path))

if __name__=='__main__': main()
