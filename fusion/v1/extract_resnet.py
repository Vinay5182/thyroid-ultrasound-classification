"""Frozen ImageNet ResNet50 pooled features, using existing feature cache infrastructure."""
import importlib.util,json,time
from pathlib import Path
import torch,torchvision
from torchvision.models import resnet50,ResNet50_Weights
ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('swin_pipeline',ROOT/'swin_svm/v1/pipeline.py'); base=importlib.util.module_from_spec(spec); spec.loader.exec_module(base)
WEIGHTS=ResNet50_Weights.IMAGENET1K_V2
base.RUNS_ROOT=ROOT/'fusion/resnet_features'
def model_and_cache():
    m=resnet50(weights=WEIGHTS).eval()
    for p in m.parameters(): p.requires_grad=False
    return m,base.baseline.sha(Path(torch.hub.get_dir())/'checkpoints'/Path(WEIGHTS.url).name)
def extract(m,x):
    x=m.conv1(x); x=m.bn1(x); x=m.relu(x); x=m.maxpool(x); x=m.layer1(x); x=m.layer2(x); x=m.layer3(x); x=m.layer4(x)
    x=m.avgpool(x).flatten(1)
    if x.ndim!=2 or x.shape[1]!=2048: raise ValueError('Unexpected ResNet feature dimensions')
    return x
def verify(z,frame):
    import numpy as np
    if z['features'].shape!=(len(frame),2048) or not np.isfinite(z['features']).all(): raise ValueError('Invalid features')
    for key,col in [('sample_id','sample_id'),('labels','label'),('sha256','sha256'),('groups','duplicate_group_id')]:
        if not np.array_equal(z[key].astype(str),frame[col].astype(str).to_numpy()): raise ValueError('Misaligned '+key)
def config():
    return {'model':'torchvision.models.resnet50','weights':'ResNet50_Weights.IMAGENET1K_V2','weights_url':WEIGHTS.url,'torch':torch.__version__,'torchvision':torchvision.__version__,'preprocess':'RGB replicated grayscale; aspect-preserving bilinear 224 black letterbox; ImageNet mean/std; differs from official resize 232 center crop','seed':42,'batch_size':8,'pooling':'global average pooled frozen ImageNet features [B,2048]'}
base.model_and_cache=model_and_cache; base.extract=extract; base.verify=verify; base.config=config
original_partition=base.extract_partition
def measured(out,part,frame,model,device,meta):
    existed=(out/(part+'.npz')).exists(); start=time.perf_counter()
    original_partition(out,part,frame,model,device,meta)
    if not existed:
        record={'runtime_seconds':time.perf_counter()-start,'gpu_peak_allocated_mib':torch.cuda.max_memory_allocated()/1048576 if device.type=='cuda' else None,'gpu_peak_reserved_mib':torch.cuda.max_memory_reserved()/1048576 if device.type=='cuda' else None,'device':str(device)}
        with (out/(part+'_performance.json')).open('x') as f: json.dump(record,f,indent=2)
base.extract_partition=measured
if __name__=='__main__': base.main()
