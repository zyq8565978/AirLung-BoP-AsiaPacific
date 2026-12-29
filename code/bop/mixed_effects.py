"""One random slope per cohort family. Effects and Gaussian errors on log scale."""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import minimize_scalar


@dataclass
class MixedFit:
    beta: np.ndarray
    cov_beta: np.ndarray
    gamma: float
    sigma_gamma: float
    fisher: float
    method: str
    n_groups: int
    fitted: np.ndarray
    residual: np.ndarray
    blup: dict
    nll: float


def fit_mixed(signal, y, se, groups, bias=None, weights=None, method="REML", *,
              prior_sd=None):
    """Marginal ML or REML via the matrix determinant lemma and Woodbury.

    bias is a binary n-by-k matrix, NOT already multiplied by signal.
    Zero trimming weight deletes the observation. Fractional w uses the
    LimeTr transformed design, response and sampling variance.
    Optional normal prior SD applies to bias coefficients only. The
    penalized model is equivalent to augmenting with noisy zero contrasts.
    """
    sig, y, se = [np.asarray(v, float) for v in (signal, y, se)]
    groups = np.asarray(groups)
    n = len(sig)
    w = np.ones(n) if weights is None else np.asarray(weights, float)
    bias = np.empty((n, 0)) if bias is None else np.asarray(bias, float)
    if bias.ndim == 1: bias = bias[:, None]
    if (any(v.shape != (n,) for v in [sig, y, se, groups, w]) or
        not np.isfinite([sig,y,se,w]).all() or (se <= 0).any() or
        (w < -1e-12).any() or (w > 1+1e-12).any() or
        bias.ndim != 2 or len(bias) != n or not np.isin(bias, [0.,1.]).all() or
        any(str(g).strip().lower() in ("", "none", "nan", "<na>") for g in groups)):
        raise ValueError("invalid or missing study ID, signal, data, SE, weight or covariate")
    if method not in ("ML", "REML"):
        raise ValueError("expected ML or REML")
    w = w.clip(0,1)
    m = w > 0
    names, idx = np.unique(groups[m], return_inverse=True)
    ng = len(names)
    design = sig[:, None]*np.column_stack([np.ones(n), bias])
    p = design.shape[1]
    if (ng <= p or np.linalg.matrix_rank(design[m]) < p or
            np.unique(groups[m & (sig != 0)]).size <= p):
        raise ValueError("insufficient independent families or rank-deficient design")
    prior = np.zeros((p,p))
    if prior_sd is not None:
        if not 0 < prior_sd < np.inf:
            raise ValueError("positive finite prior SD required")
        prior[1:,1:] = np.eye(p-1)/prior_sd**2
    # Whitened sufficient statistics for each group, including the response.
    scale = np.sqrt(w[m])/se[m]**w[m]
    z = sig[m]*scale
    T = np.column_stack([design[m], y[m]])*scale[:, None]
    A = T.T@T
    A[:p, :p] += prior
    c = np.bincount(idx, z*z, minlength=ng)
    B = np.zeros((ng, p+1))
    np.add.at(B, idx, T*z[:,None])
    const = (2*w[m]@np.log(se[m]) + (m.sum() - (p if method == "REML" else 0))*np.log(2*np.pi))

    def solve(gamma):
        r = 1./(1.+gamma*c)
        K = A-B.T@((gamma*r)[:, None]*B)
        xx, xy = K[:p,:p], K[:p,-1]
        beta = np.linalg.solve(xx, xy)
        # Evaluate the squared norm directly to avoid cancellation near zero.
        err = T[:,-1] - T[:,:p]@beta
        proj = np.bincount(idx, z*err, minlength=ng)
        quadratic = err@err - (gamma*r)@(proj**2) + beta@prior@beta
        loss = const + np.log1p(gamma*c).sum() + quadratic
        if method == "REML":
            sign, ld = np.linalg.slogdet(xx)
            if sign != 1: raise ArithmeticError("nonpositive GLS information")
            loss += ld
        return .5*loss, beta, xx, r, gamma*r*proj

    # Include the exact boundary, and bracket adaptive to the data scale.
    nonzero = c > 0
    upper = max(1., 4.*np.max((B[nonzero,-1]/c[nonzero])**2))
    opt = minimize_scalar(lambda g: solve(g)[0], bounds=(0., upper),
                          method="bounded", options={"xatol":1e-13})
    if not opt.success or opt.x > .999999*upper:
        raise RuntimeError("unresolved variance profile")
    gamma = float(opt.x) if opt.fun < solve(0.)[0]-1e-12 else 0.
    nll, beta, xx, r, u = solve(gamma)
    cov = np.linalg.inv(xx)
    # Expected information I = tr((Z'PZ)^2)/2. ML uses P=V^-1.
    # REML uses P=V^-1 - V^-1 X cov(beta) X' V^-1.
    # Evaluate without constructing n*n or ng*ng matrices.
    d = c*r
    info2 = d@d
    if method == "REML":
        L = B[:,:p]*r[:,None]
        G = L.T@L@cov
        info2 += np.trace(G@G)-2*np.sum(d*np.sum((L@cov)*L, axis=1))
    fisher = .5*info2
    if not np.isfinite(fisher) or fisher <= 0:
        raise ArithmeticError("unidentified variance")
    fitted = design@beta
    return MixedFit(beta,cov,gamma,float(1/np.sqrt(fisher)),float(fisher),method,ng,
                    fitted,y-fitted,dict(zip(names,u)),float(nll))


@dataclass
class Posterior:
    grid: np.ndarray
    mean_rr: np.ndarray
    bprf: np.ndarray
    inner: np.ndarray
    outer: np.ndarray
    draws_no_het: np.ndarray
    draws_with_het: np.ndarray
    beta_draws: np.ndarray
    gamma_draws: np.ndarray
    u_draws: np.ndarray


def posterior(mixed, grid, f, x_ref=1., n_draws=2000, seed=2026, *, signal_draws=None):
    """Reference design (all bias indicators zero), pointwise log quantiles.
    Same sampled slope and heterogeneity perturbation at every exposure.
    Mean RR here means exp(fitted mean log RR), not a lognormal moment.
    Optional signal_draws are WHOLE grid curves on the log scale and must
    include the reference grid point if no callable anchor is available.
    """
    x = np.asarray(grid, float)
    if (x.ndim != 1 or len(x) < 2 or not np.isfinite(x).all() or not (np.diff(x) > 0).all()
        or not x[0] <= x_ref <= x[-1] or n_draws < 2):
        raise ValueError("strictly increasing finite grid spanning the reference required")
    ff = np.asarray(f(x) if callable(f) else f, float)
    if ff.shape != x.shape or not np.isfinite(ff).all():
        raise ValueError("invalid fitted curve")
    tau = ff-(float(f(x_ref)) if callable(f) else np.interp(x_ref, x, ff))
    if signal_draws is None:
        sf = tau[None,:]
    else:
        sf = np.asarray(signal_draws, float)
        if sf.shape != (n_draws, len(x)) or not np.isfinite(sf).all() or x_ref not in x:
            raise ValueError("signal draws must span the exact reference and match shape")
        sf = sf-sf[:,x==x_ref]
    rng = np.random.default_rng(seed)
    beta = rng.multivariate_normal(mixed.beta, mixed.cov_beta, n_draws)
    # Truncate normal variance draws at zero for non-negative heterogeneity.
    gamma = np.maximum(0.,rng.normal(mixed.gamma, mixed.sigma_gamma, n_draws))
    u = rng.normal(size=n_draws)*np.sqrt(gamma)
    inner = beta[:, :1]*sf
    outer = inner+u[:,None]*sf
    with np.errstate(over="raise", under="raise"):
        oi = np.exp(np.quantile(outer, [.025,.05,.975], axis=0))
        ii = np.exp(np.quantile(inner, [.025,.975], axis=0))
        return Posterior(x,np.exp(mixed.beta[0]*tau),oi[1],ii,oi[[0,2]],
                         np.exp(inner),np.exp(outer),beta,gamma,u)


def support_domain(exposure, groups=None, mode="family"):
    """Supply exposure locations in common units. Row mode uses empirical
    quantiles. Family mode uses each family's median as its one location.
    """
    x = np.asarray(exposure, float)
    if x.ndim != 1 or not np.isfinite(x).all():
        raise ValueError("finite exposure vector required")
    if mode == "family":
        g = np.asarray(groups)
        if g.shape != x.shape:
            raise ValueError("family IDs required")
        x = np.array([np.median(x[g==v]) for v in np.unique(g)])
    elif mode != "row":
        raise ValueError("mode must be family or row")
    if len(x)<2 or not np.ptp(x)>0:
        raise ValueError("insufficient exposure variation")
    return tuple(np.quantile(x, [.15,.85]))


def stars(ros, significant=True):
    """Thresholds apply to unrounded ROS. Significance is supplied separately."""
    if not np.isfinite(ros):
        raise ValueError("finite ROS required")
    return 1+int(np.searchsorted([0.,.14,.41,.62], ros, side="left")) if significant else 0


def score(grid, bprf, domain, significant=True):
    """Exact integral of linearly interpolated log BPRF over the given bounds."""
    x, rr = np.asarray(grid,float), np.asarray(bprf,float)
    lo, hi = domain
    if (x.ndim != 1 or rr.shape != x.shape or not np.isfinite([x,rr]).all() or
        not (rr>0).all() or not (np.diff(x)>0).all() or not x[0]<=lo<hi<=x[-1]):
        raise ValueError("positive BPRF and supported nonempty domain required")
    xx = np.r_[lo, x[(lo<x)&(x<hi)], hi]
    ros = float(np.trapezoid(np.interp(xx,x,np.log(rr)),xx)/(hi-lo))
    return dict(ros=ros, average_bprf=float(np.exp(ros)), stars=stars(ros, significant))

