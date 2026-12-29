"""Inlier-only residual Egger regression and funnel coordinates."""
from dataclasses import dataclass
import numpy as np
from scipy.stats import t


@dataclass
class Egger:
    intercept: float
    slope: float
    se_intercept: float
    p: float
    n: int
    n_groups: int
    funnel: dict


def egger(residual, se, weights=None, groups=None, cutoff=.5):
    """Regression of r on (SE, 1), precision-weighted by w/SE².
    Equivalently regress r/SE on (1, 1/SE) with retained weights w.
    Optional family labels request a CR1 sandwich and t_(G-1) test.
    """
    r, s = np.asarray(residual,float), np.asarray(se,float)
    w = np.ones_like(r) if weights is None else np.asarray(weights,float)
    if (r.ndim != 1 or r.shape != s.shape or w.shape != r.shape or
        not np.isfinite([r,s,w]).all() or (s<=0).any() or
        (w < -1e-12).any() or (w > 1.+1e-12).any() or not 0 <= cutoff <= 1):
        raise ValueError("invalid Egger inputs")
    m = (w>=cutoff) & (w>0)
    W = np.sqrt(w[m])
    n = len(W)
    X = np.column_stack([W,W/s[m]])
    if n <= 2 or np.linalg.matrix_rank(X) != 2:
        raise ValueError("Egger requires >=3 inliers and varying precision")
    Y = W*r[m]/s[m]
    inv = np.linalg.inv(X.T@X)
    b = inv @ X.T @ Y
    e = Y-X@b
    if groups is None:
        ng, df = n, n-2
        cov = (e@e/df)*inv
    else:
        g = np.asarray(groups)[m]
        ids = np.unique(g)
        ng, df = len(ids),len(ids)-1
        if ng<3: raise ValueError("too few independent families")
        scores = np.asarray([X[g==v].T @ e[g==v] for v in ids])
        cov = (ng/df)*(n-1)/(n-2)*inv @ (scores.T@scores) @ inv
    sd = float(np.sqrt(max(cov[0,0],0.)))
    if sd <= 0: raise ValueError("degenerate Egger uncertainty")
    coords = dict(row=np.flatnonzero(m),residual=r[m],se=s[m],precision=1/s[m],
                  standardized=r[m]/s[m],weight=w[m],lower=-1.96*s[m],upper=1.96*s[m])
    return Egger(float(b[0]),float(b[1]),sd,float(2*t.sf(abs(b[0])/sd,df)),n,ng,coords)

