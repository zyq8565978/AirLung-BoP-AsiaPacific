"""Signal-by-design interactions: L1 entry path and forward Gaussian checks."""
from dataclasses import dataclass
import numpy as np
from scipy.stats import norm
from .mixed_effects import fit_mixed


@dataclass
class Selection:
    selected: list
    design: np.ndarray
    model: object
    log: list
    path: list


def _path(X, y, labels, n_path=64):
    """Standardized coordinate-descent Lasso without an intercept.
    The mandatory signal column has already been projected out.
    """
    norms = np.linalg.norm(X, axis=0)
    X = X/norms
    lam_max = np.max(np.abs(X.T@y))
    if lam_max == 0: return [], []
    b = np.zeros(X.shape[1])
    order, trace = [], []
    for penalty in lam_max*np.geomspace(1.,1.e-4,n_path):
        for _ in range(10000):
            old = b.copy()
            for j in range(len(b)):
                rho = X[:,j]@(y-X@b)+b[j]
                b[j] = np.sign(rho)*max(0.,abs(rho)-penalty)
            if np.max(np.abs(old-b)) < 1e-9*(1.+np.max(np.abs(b))):
                break
        else:
            raise RuntimeError("L1 path failed to converge")
        current = np.argsort(-np.abs(b), kind="stable")
        for j in current:
            if abs(b[j]) > 1e-8 and labels[j] not in order:
                order.append(labels[j])
        trace.append(dict(penalty=float(penalty), coefficients=dict(zip(labels, (b/norms).tolist()))))
    return order, trace


def cov_finder(signal, y, se, groups, candidates, *, weights=None, prior_sd=1.,
               alpha=.05, min_groups=2, method="ML", screen_mode="official_laplace",
               seed=202607, num_samples=2000, literal=False):
    """candidates: mapping from label to complete binary vectors.

    Default: fixed-effect Laplace and Gaussian screens. In reml_wald mode,
    Lasso ranking uses the mandatory-only model's working covariance.
    Forward trials refit the clustered random-slope variance with a zero-
    centered Gaussian prior on each interaction and use two-sided Wald
    intervals. These are screening decisions, not confirmatory p values.
    """
    if not 0 < alpha < 1 or not prior_sd > 0 or min_groups < 2:
        raise ValueError("invalid screening settings")
    signal, y, se = map(lambda v:np.asarray(v,float), (signal,y,se))
    groups = np.asarray(groups)
    w = np.ones(len(y)) if weights is None else np.asarray(weights,float)
    if screen_mode not in ("reml_wald","official_laplace"):
        raise ValueError("invalid screen mode")
    base = fit_mixed(signal,y,se,groups,weights=w,method=method) if screen_mode=="reml_wald" else None
    mask = (w > 0) & (abs(signal) > (1.e-12 if screen_mode=="official_laplace" else 0.))
    informative_groups = len(np.unique(groups[mask]))
    design = np.empty((len(signal),0))
    records, usable = [], {}
    M = signal[mask,None]
    for key, values in candidates.items():
        x = np.asarray(values,float)
        if x.shape != y.shape or not np.isin(x,[0.,1.]).all():
            raise ValueError("missing or nonbinary covariate "+key)
        counts = [len(np.unique(groups[mask & (x==v)])) for v in (0,1)]
        row = dict(name=key, n0=counts[0], n1=counts[1])
        updated = np.column_stack([M,signal[mask]*x[mask]])
        if min(counts)<min_groups:
            row["status"]="insufficient_family_variation"
        elif np.linalg.matrix_rank(updated)<updated.shape[1]:
            row["status"]="collinear"
        elif screen_mode=="official_laplace" and updated.shape[1] >= informative_groups:
            row["status"]="insufficient_residual_df"
        else:
            row["status"]="eligible"
            usable[key]=x
            M = updated
        records.append(row)
    if not usable:
        return Selection([],design,base,records,[])
    if screen_mode=="official_laplace":
        return _official(signal,y,se,groups,w,usable,records,prior_sd,alpha,seed,num_samples,literal)
    # Cholesky whitening, separately within each independent family.
    a = np.column_stack([M,y[mask]])*np.sqrt(w[mask,None])
    for grp in np.unique(groups[mask]):
        j = groups[mask]==grp
        V = np.diag(se[mask][j]**(2*w[mask][j])) + base.gamma*np.outer(a[j,0],a[j,0])
        a[j] = np.linalg.solve(np.linalg.cholesky(V),a[j])
    q = a[:,0]/np.linalg.norm(a[:,0])
    R = a[:,1:]-np.outer(q,q@a[:,1:])
    order, trace = _path(R[:,:-1],R[:,-1],list(usable))
    selected, model = [], base
    for rank,key in enumerate(order,1):
        if base.n_groups <= len(selected)+2:
            records.append(dict(name=key,rank=rank,status="insufficient_residual_df"))
            continue
        trial = np.column_stack([design,usable[key]])
        fit = fit_mixed(signal,y,se,groups,trial,w,method,prior_sd=prior_sd)
        p = 2*norm.sf(np.abs(fit.beta[1:])/np.sqrt(np.diag(fit.cov_beta)[1:]))
        keep = bool(np.all(p < alpha))
        records.append(dict(name=key,rank=rank,beta=float(fit.beta[-1]),
                          p=float(p[-1]),p_joint_screen=p.tolist(),
                          status="selected" if keep else "failed_gaussian_screen"))
        if keep:
            selected.append(key)
            design, model = trial, fit
    records.extend(dict(name=k,status="no_lasso_entry") for k in usable if k not in order)
    return Selection(selected, design, model, records, trace)



def _laplace(gram, rhs, selected, penalty):
    """Solve the convex L1 problem by enumerating active sets (at most 6 flags)."""
    from itertools import combinations, product
    free = sorted(selected)
    rest = [i for i in range(len(rhs)) if i not in selected]
    bound = 1.e-10*max(1., np.max(abs(rhs)))
    for size in range(len(rest)+1):
        for extra in combinations(rest, size):
            active = free+list(extra)
            sub = gram[np.ix_(active, active)]
            for signs in product((-1, 1), repeat=size):
                target = np.zeros_like(rhs)
                target[list(extra)] = np.array(signs)*penalty
                b = np.zeros_like(rhs)
                b[active] = np.linalg.solve(sub, (rhs-target)[active])
                if np.any(b[list(extra)]*signs <= 0.):
                    continue
                err = abs(gram@b-rhs+target)
                residual = np.maximum(0., err-penalty)
                residual[active] = err[active]
                if np.max(residual) <= bound:
                    return b, float(np.max(residual))
    raise ArithmeticError("Fixed-effect Laplace KKT check failed")


def _official(signal, y, se, groups, w, usable, records, prior_sd, alpha,
              seed, num_samples, literal=False):
    """Fixed gamma=0. Only the candidate interactions are rescaled.

    The installed mrtool 0.2.2 uses max absolute scaling and pre-fits the
    mandatory covariate. LimeTr 0.0.8 converts Laplace SD to sqrt(2)/SD.
    literal=True provides the separate RMS, unpenalized signal, 1/SD check.
    """
    idx = w > 0
    sw = np.sqrt(w[idx])
    err = se[idx]**w[idx]
    X = np.column_stack([np.ones(len(signal)), *usable.values()])[idx]*(signal[idx]*sw)[:,None]
    labels = ["signal", *usable]
    scale = np.sqrt(np.mean(X*X,axis=0)) if literal else abs(X).max(axis=0)
    scale[0] = 1.
    for row in records:
        if row["status"] == "eligible":
            row["scale"] = float(scale[labels.index(row["name"])])
    X /= scale*err[:,None]
    target = y[idx]*sw/err
    gram, rhs = X.T@X, X.T@target
    prior, mu = np.zeros_like(rhs), np.zeros_like(rhs)
    rng = np.random.RandomState(seed)
    def gaussian(cols):
        H = gram[np.ix_(cols,cols)]+np.diag(prior[cols])
        cov = np.linalg.inv(H)
        beta = np.linalg.solve(H,(rhs+prior*mu)[cols])
        draws = rng.multivariate_normal(beta,cov,size=num_samples)
        intervals = np.quantile(draws,(alpha/2,1-alpha/2),axis=0)
        return beta, intervals, intervals.prod(axis=0)>0
    selected, path = [0], []
    if not literal:
        mu[0] = gaussian(selected)[0][0]
        prior[0] = 1./prior_sd**2
    for power in np.arange(-5., 2., .5):
        std = 10.**power
        penalty = (1. if literal else np.sqrt(2.))/std
        b, err = _laplace(gram+np.diag(prior), rhs+prior*mu, selected, penalty)
        added = [i for i,v in enumerate(b) if abs(v)>1.e-5 and i not in selected]
        step = dict(power=power,laplace_std=std,penalty=penalty,kkt_error=err,
                    coefficients=dict(zip(labels,b.tolist())),
                    gaussian_priors={labels[i]: [float(mu[i]),prior_sd] for i in selected if prior[i]},
                    trial=[labels[i] for i in added])
        path.append(step)
        if added:
            trial = selected + added
            beta, ci, passed = gaussian(trial)
            step.update(gaussian={labels[i]: dict(beta=beta[j],interval=ci[:,j].tolist(),
                       passed=bool(passed[j])) for j,i in enumerate(trial)})
            for j in range(len(selected),len(trial)):
                i = trial[j]
                if passed[j]:
                    selected.append(i)
                    mu[i] = beta[j]
                    prior[i] = 1./prior_sd**2
                records.append(dict(name=labels[i],power=power,**step["gaussian"][labels[i]],
                     status="selected" if passed[j] else "failed_gaussian_screen"))
            if not all(passed) or len(selected)==len(labels):
                step["stop"] = True
                break
    entered = {k for step in path for k in step["trial"]}
    records.extend(dict(name=k,status="no_lasso_entry") for k in usable if k not in entered)
    names = [labels[i] for i in selected[1:]]
    design = np.column_stack([usable[k] for k in names]) if names else np.empty((len(signal),0))
    return Selection(names,design,None,records,path)
