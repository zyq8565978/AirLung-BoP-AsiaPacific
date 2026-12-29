"""Constrained spline ensemble on log RR contrasts.

References: Zheng et al., JCGS doi:10.1080/10618600.2020.1868303,
mrtool 0.2.2 MRBeRT and limetr 0.0.8. This is the no-random-effect
signal step. Family-specific random slopes enter in the second fit.
"""
from dataclasses import dataclass
import warnings
import numpy as np
from scipy.optimize import minimize, nnls
from .spline_basis import IntervalBSpline, intervals, check_scale


def project_inliers(v, h):
    """Euclidean projection onto [0,1]^n with sum w = h."""
    if h == len(v):
        return np.ones(len(v))
    left, right = v.min()-1., v.max()
    for _ in range(70):
        mu = (left+right)/2
        if np.clip(v-mu, 0, 1).sum() > h:
            left = mu
        else:
            right = mu
    w = np.clip(v-mu, 0, 1)
    w[w < 1e-12] = 0.
    w[w > 1.-1e-12] = 1.
    if abs(w.sum()-h) > 1e-8:
        raise ArithmeticError("trimming projection failed")
    return w


def transform(score, slope, q=.4):
    """MRBeRT's normalized two-sided exponential transform. Handle ties
    (constant score) and boundary joins by continuity.
    """
    x = np.asarray(score, float)
    if np.ptp(x) == 0:
        return np.ones_like(x)
    x = (x-x.min())/np.ptp(x)
    c = np.sort(x)[int(.8*len(x))]
    out = x.copy()
    left, right = (0 < x) & (x < c), (c <= x) & (x < 1) & (x > 0)
    out[left] = q*np.exp(slope*c*(x[left]-c)/(q*x[left]))
    out[right] = 1.-(1.-q)*np.exp(slope*(1.-c)*(c-x[right])/((1.-q)*(1.-x[right])))
    return out


@dataclass
class Member:
    basis: IntervalBSpline
    beta: np.ndarray
    weights: np.ndarray
    signal: np.ndarray
    nll: float
    roughness: float
    iterations: int
    projected_error: float

    def __call__(self, x, derivative=0):
        return self.basis.design(x, derivative) @ self.beta


@dataclass
class Signal:
    models: list
    model_weights: np.ndarray
    signal: np.ndarray
    weights: np.ndarray

    def __call__(self, x, derivative=0):
        return np.tensordot(self.model_weights,
                            [m(x, derivative) for m in self.models], axes=1)

    def sample(self, grid, n_draws=2000, seed=2026):
        """Resample whole fitted splines, preserving covariance across grid.
        Captures knot-choice uncertainty conditional on each member's fit.
        """
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(self.models), n_draws, p=self.model_weights)
        return np.stack([m(grid) for m in self.models])[idx]


def _fit(basis, a, b, y, s, h, slope_sd, curvature_sd, concave, max_iter, tol, step):
    X = basis.contrast(a, b)
    reg = basis.prior(slope_sd, curvature_sd)
    w = np.full(len(y), h/len(y))
    logV = 2*np.log(s)
    C = basis.shape_matrix(concave=concave)
    if concave:
        # beta = inv(C*) z, z>=0 gives the exact monotone-concave cone.
        H = np.linalg.inv(basis.cone())

    def solve(w):
        # The no-RE LimeTr likelihood uses sqrt(w) r and V**w.
        scale = np.sqrt(w*np.exp(-w*logV))
        A = np.vstack([X*scale[:, None], reg])
        v = np.r_[y*scale, np.zeros(len(reg))]
        if concave:
            T = A@H
            norm = np.linalg.norm(T, axis=0)
            # Avoid magnifying roundoff in unobserved spline directions.
            empty = norm <= np.finfo(float).eps*max(T.shape)*max(norm.max(),1.)
            T[:,empty] = 0.
            norm[empty] = 1.
            z = nnls(T/norm, v, maxiter=100*len(norm))[0]
            beta = H@(z/norm)
        else:
            # Non-concave variant only imposes grid monotonicity.
            scale2 = max(np.trace(A.T@A)/len(basis.knots), 1.)
            def loss(beta):
                r = A@beta-v
                return .5*r@r/scale2, A.T@r/scale2
            fit = minimize(loss, np.zeros(A.shape[1]), jac=True, method="SLSQP",
                           constraints={"type":"ineq", "fun":lambda z:C@z, "jac":lambda z:C},
                           options={"maxiter":1000, "ftol":1e-14})
            if not fit.success:
                # Positive-definite constrained least squares has an exact
                # nonnegative dual. This avoids SLSQP's false infeasibility
                # at a flat face of the same grid monotonicity constraints.
                import warnings
                warnings.warn("SLSQP: "+fit.message+"; solved the same QP by dual NNLS")
                L = np.linalg.cholesky(A.T@A)
                D = np.linalg.solve(L,C.T)
                q = np.linalg.solve(L,A.T@v)
                multipliers = nnls(D,-q,maxiter=100*len(C))[0]
                beta = np.linalg.solve(L.T,q+D@multipliers)
                if np.linalg.norm(multipliers*(C@beta),np.inf)>1.e-7:
                    raise ArithmeticError("monotonicity dual KKT violation")
            else:
                beta = fit.x
        if (C@beta).min() < -1e-8:
            raise ArithmeticError("shape constraint failure")
        return beta

    err = 0.
    for it in range(1, max_iter+1):
        beta = solve(w)
        if h == len(y): break
        # LimeTr outer projected step, gradient of its trimming surrogate.
        grad = .5*((y-X@beta)**2/s**2+logV)
        w_next = project_inliers(w-step*grad, h)
        err = np.linalg.norm(w_next-w)/step
        w = w_next
        if err < tol: break
    if h < len(y):
        beta = solve(w)  # synchronize parameters with final projected weights
    resid = y-X@beta
    loss = .5*(len(y)*np.log(2*np.pi) + w@logV +
               np.sum(w*resid**2*np.exp(-w*logV)) + np.sum((reg@beta)**2))
    grid = np.linspace(basis.left, basis.knots[-1], 201)
    # Cubic: variation of curvature (3rd derivative), as in MRBeRT.
    # Quadratic: curvature itself, since 3rd derivative vanishes a.e.
    var = np.mean(np.abs(basis.design(grid, basis.degree) @ beta))
    return Member(basis, beta, w, X@beta, loss, var, it, err)


def fit_signal(a, b, y, se, *, x_ref=1., degree=3, n_models=50, n_internal=3,
               inlier_pct=.9, r_linear=True, concave=True, domain=None,
               last_knot=None, min_spacing=.04, slope_sd=None, curvature_sd=None,
               max_iter=100, tol=1e-6, step=1., seed=2026, provenance=None):
    """Original log estimates and reported SE, accompanied by paired intervals.

    min_spacing is a fraction of the domain. A supplied last_knot sets the
    common start of the linear tail. For continuous observations provide
    provenance=dict(delta_ugm3=...,effect=...,lower=...,upper=...) for a
    second independent scale check. Use check_scale on the continuous subset
    before passing mixed categorical/point data.
    """
    a, b = intervals(a), intervals(b)
    y, s = np.asarray(y, float), np.asarray(se, float)
    if (a.shape != b.shape or y.shape != (len(a),) or s.shape != y.shape or
        not np.isfinite([y, s]).all() or (s <= 0).any() or len(y) < 2):
        raise ValueError("invalid contrasts or standard errors")
    if provenance is not None:
        check_scale(a, b, y=y, se=s, **provenance)
    h = round(inlier_pct * len(y))
    if not 0 < inlier_pct <= 1 or h < 2 or step <= 0 or max_iter < 1 or tol <= 0:
        raise ValueError("invalid trimming configuration")
    if domain is None:
        domain = (min(a.min(), b.min(), x_ref), max(a.max(), b.max(), x_ref))
    left, right = domain
    gap = min_spacing*(right-left)
    n = n_internal-int(last_knot is not None)
    stop = right if last_knot is None else last_knot
    slack = stop-left-(n+1)*gap
    if (n < 0 or n_models < 1 or n_internal < 1 or gap <= 0 or slack < 0 or
        (last_knot is not None and right-stop < gap)):
        raise ValueError("infeasible knot count, minimum spacing or tail")
    rng = np.random.default_rng(seed)
    models = []
    for _ in range(n_models):
        internal = left+gap*np.arange(1,n+1)+np.sort(rng.uniform(0,slack,size=n))
        if last_knot is not None:
            internal = np.r_[internal, last_knot]
        basis = IntervalBSpline(np.r_[left, internal, right], degree, x_ref, r_linear)
        models.append(_fit(basis, a,b,y,s,h, slope_sd,curvature_sd,concave,max_iter,tol,step))
    pending = sum(m.projected_error >= tol for m in models)
    if pending:
        warnings.warn(f"{pending}/{n_models} spline members reached max_iter without trim convergence",
                      RuntimeWarning, stacklevel=2)
    fits = transform([-m.nll for m in models], 2.)
    smooth = transform([-m.roughness for m in models], 10.)
    weights = fits*smooth
    if weights.sum() == 0:
        # Degenerate pair of rankings, e.g. M=2 opposite order.
        weights = (fits+np.finfo(float).eps)*(smooth+np.finfo(float).eps)
    weights /= weights.sum()
    return Signal(models, weights, weights @ np.stack([m.signal for m in models]),
                  weights @ np.stack([m.weights for m in models]))


