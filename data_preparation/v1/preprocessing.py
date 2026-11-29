"""Exploratory image loading and preprocessing; no model downloads."""
from pathlib import Path
from io import BytesIO
import random
import zipfile
import numpy as np
from PIL import Image, ImageOps

DEFAULTS = {
    'cnn': {'channels': 1, 'mean': [0.5], 'std': [0.5]},
    'vit': {'channels': 3, 'mean': [0.5]*3, 'std': [0.5]*3},
    'swin': {'channels': 3, 'mean': [0.485, 0.456, 0.406], 'std': [0.229, 0.224, 0.225]},
}

class ThyroidDataset:
    def __init__(self, frame, *, archive=None, extracted_root=None, model='cnn', resolution=224,
                 training=False, augment=False, normalization=None):
        if (archive is None) == (extracted_root is None):
            raise ValueError('Provide exactly one of archive or extracted_root')
        if model not in DEFAULTS or resolution < 1:
            raise ValueError('Invalid model or resolution')
        self.frame = frame.reset_index(drop=True).copy()
        if not {'sample_id','archive_relative_path','label'}.issubset(self.frame.columns):
            raise ValueError('Missing manifest fields')
        if not set(self.frame.label.astype(int)).issubset({0,1}):
            raise ValueError('Labels must be 0 or 1')
        if 'review_status' in self.frame and self.frame.review_status.eq('exclude_pending_cross_class_review').any():
            raise ValueError('Excluded records must not be loaded')
        self.archive = Path(archive) if archive is not None else None
        self.root = Path(extracted_root).resolve() if extracted_root is not None else None
        self.config = dict(DEFAULTS[model]); self.config.update(normalization or {})
        self.resolution, self.training, self.augment = resolution, training, augment

    def __len__(self): return len(self.frame)

    def __getitem__(self, index):
        import torch
        row = self.frame.iloc[index]; path = str(row.archive_relative_path)
        try:
            if self.archive is not None:
                with zipfile.ZipFile(self.archive) as z: data = z.read(path)
                source = BytesIO(data)
            else:
                source = (self.root / path).resolve()
                if not source.is_relative_to(self.root): raise ValueError('Path outside extracted root')
            with Image.open(source) as im:
                im = im.convert('L' if self.config['channels']==1 else 'RGB')
                im = ImageOps.pad(im, (self.resolution,self.resolution), method=Image.Resampling.BILINEAR, color=0)
                if self.training and self.augment:
                    im = im.rotate(random.uniform(-5,5), resample=Image.Resampling.BILINEAR, fillcolor=0)
                a = np.asarray(im, dtype=np.float32) / 255.0
        except (OSError, KeyError) as e:
            raise FileNotFoundError(f'Cannot load sample {row.sample_id}') from e
        if a.ndim==2: a=a[:,:,None]
        a=a.transpose(2,0,1).copy()
        mean=np.asarray(self.config['mean'],dtype=np.float32)[:,None,None]
        std=np.asarray(self.config['std'],dtype=np.float32)[:,None,None]
        if len(mean)!=a.shape[0] or len(std)!=a.shape[0] or np.any(std<=0): raise ValueError('Invalid normalization')
        return {'pixel_values':torch.from_numpy((a-mean)/std), 'labels':int(row.label), 'sample_id':str(row.sample_id)}

def class_weights(train_frame):
    counts=train_frame.label.astype(int).value_counts().reindex([0,1],fill_value=0)
    if (counts==0).any(): raise ValueError('Both classes required')
    return {int(k): float(len(train_frame)/(2*v)) for k,v in counts.items()}

def weighted_sampler(train_frame, seed=42):
    """Use instead of loss weighting when justified; never before splitting."""
    import torch
    from torch.utils.data import WeightedRandomSampler
    weights=class_weights(train_frame)
    return WeightedRandomSampler([weights[int(y)] for y in train_frame.label],len(train_frame),replacement=True,
                                 generator=torch.Generator().manual_seed(seed))
