"""ViT-B/16 CLS embeddings using the verified Swin cache/classifier infrastructure."""
import importlib.util
from pathlib import Path
import torch
import torchvision
from torchvision.models import vit_b_16, ViT_B_16_Weights

ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('swin_pipeline',ROOT/'swin_svm/v1/pipeline.py'); base=importlib.util.module_from_spec(spec); spec.loader.exec_module(base)
WEIGHTS=ViT_B_16_Weights.IMAGENET1K_V1
base.RUNS_ROOT=ROOT/'vit_svm/runs'

def load_model():
    model=vit_b_16(weights=WEIGHTS); model.eval()
    for p in model.parameters(): p.requires_grad=False
    path=Path(torch.hub.get_dir())/'checkpoints'/Path(WEIGHTS.url).name
    return model,base.baseline.sha(path)

def features(model,x):
    tokens=model._process_input(x); cls=model.class_token.expand(tokens.shape[0],-1,-1)
    z=model.encoder(torch.cat([cls,tokens],dim=1)); out=z[:,0]
    if out.ndim!=2 or out.shape[-1]!=768: raise ValueError('Unexpected ViT feature dimensions')
    return out

def config():
    return {'model':'torchvision.models.vit_b_16','weights':'ViT_B_16_Weights.IMAGENET1K_V1','weights_url':WEIGHTS.url,'torch':torch.__version__,'torchvision':torchvision.__version__,'preprocess':'grayscale replicated RGB; aspect-preserving 224x224 bilinear letterbox black; ImageNet mean/std; differs from official center crop','seed':42,'batch_size':8,'pooling':'final normalized CLS token [B,768]'}

base.model_and_cache=load_model; base.extract=features; base.config=config
if __name__=='__main__': base.main()
