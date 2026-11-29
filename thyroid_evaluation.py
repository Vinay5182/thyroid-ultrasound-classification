"""Development metrics and explicitly guarded evaluation; no project data at import."""
from __future__ import annotations
import json
import os
from pathlib import Path


def metrics(labels, probabilities, threshold=0.5):
    import numpy as np
    from sklearn.metrics import (accuracy_score, balanced_accuracy_score, precision_score,
        recall_score, f1_score, roc_auc_score, average_precision_score, confusion_matrix)
    y = np.asarray(labels).reshape(-1)
    p = np.asarray(probabilities, dtype=float).reshape(-1)
    if not len(y) or len(y) != len(p) or not set(np.unique(y)).issubset({0, 1}):
        raise ValueError('Labels must be nonempty binary values aligned with probabilities')
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any() or not 0 <= threshold <= 1:
        raise ValueError('Invalid probability or threshold')
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    both = len(np.unique(y)) == 2
    return {'n': len(y), 'threshold': float(threshold), 'accuracy': float(accuracy_score(y,pred)),
            'balanced_accuracy': float(balanced_accuracy_score(y,pred)) if both else None,
            'precision': float(precision_score(y,pred,zero_division=0)),
            'recall_sensitivity': float(recall_score(y,pred,zero_division=0)),
            'specificity': float(tn/(tn+fp)) if tn+fp else None,
            'f1': float(f1_score(y,pred,zero_division=0)),
            'roc_auc': float(roc_auc_score(y,p)) if both else None,
            'average_precision': float(average_precision_score(y,p)) if both else None,
            'confusion_matrix': [[int(tn),int(fp)],[int(fn),int(tp)]]}


def choose_validation_threshold(labels, probabilities, objective='f1'):
    import numpy as np
    from sklearn.metrics import f1_score, balanced_accuracy_score
    y=np.asarray(labels).reshape(-1); p=np.asarray(probabilities,dtype=float).reshape(-1)
    if len(y)!=len(p) or set(np.unique(y))!={0,1} or not np.isfinite(p).all() or ((p<0)|(p>1)).any():
        raise ValueError('Validation labels must include both classes and match valid probabilities')
    if objective not in ('f1','balanced_accuracy'): raise ValueError('Unknown objective')
    score=lambda t: f1_score(y,p>=t,zero_division=0) if objective=='f1' else balanced_accuracy_score(y,p>=t)
    # Probabilities are in [0,1]; threshold 1 includes possible p=1 predictions.
    threshold=max((float(score(t)),float(t)) for t in np.unique(np.r_[0.,p,1.]))[1]
    return {'threshold':threshold,'objective':objective,'validation_score':float(score(threshold))}


def group_bootstrap_ci(labels, probabilities, groups, threshold, metric='accuracy', n_boot=1000, seed=42):
    """Resample independent groups; None when fewer than two groups exist."""
    import numpy as np
    y=np.asarray(labels); p=np.asarray(probabilities); g=np.asarray(groups)
    if len(y)!=len(p) or len(y)!=len(g): raise ValueError('Length mismatch')
    unique=np.unique(g)
    if len(unique)<2 or n_boot<1: return None
    rng=np.random.default_rng(seed); values=[]
    for _ in range(n_boot):
        selected=rng.choice(unique,size=len(unique),replace=True)
        indices=np.concatenate([np.flatnonzero(g==group) for group in selected])
        value=metrics(y[indices],p[indices],threshold).get(metric)
        if value is not None: values.append(value)
    return {'metric':metric,'confidence_level':0.95,'interval':np.quantile(values,[.025,.975]).tolist(),
            'valid_replicates':len(values),'total_replicates':n_boot,'unit':'group'} if values else None


def plot_curves(labels, probabilities, history=None):
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve, precision_recall_curve
    fpr,tpr,_=roc_curve(labels,probabilities); precision,recall,_=precision_recall_curve(labels,probabilities)
    fig,axes=plt.subplots(1,3 if history else 2,figsize=(13 if history else 9,4))
    axes[0].plot(fpr,tpr); axes[0].plot([0,1],[0,1],'--'); axes[0].set(xlabel='False positive rate',ylabel='Sensitivity',title='ROC')
    axes[1].plot(recall,precision); axes[1].set(xlabel='Recall',ylabel='Precision',title='Precision–recall')
    if history:
        axes[2].plot([r['epoch'] for r in history],[r['train_loss'] for r in history],label='Train')
        axes[2].plot([r['epoch'] for r in history],[r['validation_loss'] for r in history],label='Validation')
        axes[2].set(xlabel='Epoch',ylabel='Loss'); axes[2].legend()
    fig.tight_layout(); return fig


def locked_test_once(labels, probabilities, threshold, marker_path, *, explicitly_approved=False):
    """Require explicit approval; exclusive marker reduces accidental repeat use.

    Marker is not a security boundary: a truly independent cohort and frozen
    model/threshold must be verified separately. A failed run leaves the marker.
    """
    if not explicitly_approved: raise PermissionError('Final test evaluation requires explicit approval')
    marker=Path(marker_path)
    if not marker.parent.is_dir(): raise FileNotFoundError('Create a dedicated run directory first')
    fd=os.open(marker,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
    with os.fdopen(fd,'w',encoding='utf-8') as f:
        json.dump({'status':'evaluation attempted','threshold':threshold},f)
    return metrics(labels,probabilities,threshold)
