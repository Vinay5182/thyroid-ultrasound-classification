"""Fold-fitted scaling followed by optional per-block L2 normalization."""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler,normalize
class Blocks(BaseEstimator,TransformerMixin):
    def __init__(self,widths,mode='standard'): self.widths=widths; self.mode=mode
    def fit(self,X,y=None):
        if self.mode not in ('direct','standard','block'): raise ValueError('Unknown scaling')
        self.scaler_=StandardScaler().fit(X) if self.mode!='direct' else None
        return self
    def transform(self,X):
        if self.mode=='direct': return np.asarray(X)
        v=self.scaler_.transform(X)
        if self.mode=='standard': return v
        return np.concatenate([normalize(b,norm='l2') for b in np.split(v,np.cumsum(self.widths)[:-1],axis=1)],axis=1)
