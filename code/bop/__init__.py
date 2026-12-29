"""Two-step Burden of Proof meta-regression modules."""
import numpy as np
from .spline_basis import IntervalBSpline, check_scale, intervals
from .trimmed_signal import fit_signal
from .cov_finder import cov_finder
from .mixed_effects import fit_mixed, posterior, stars, score, support_domain
from .publication_bias import egger


def fit_bop(a, b, effect, lower, upper, delta_ugm3, groups, candidates, grid, *,
            is_continuous, exposure, x_ref=1., method="REML", seed=2026,
            n_draws=2000, sample_knots=False, support_mode="family", **spline_options):
    """Fit constrained spline ensemble, screen covariates, and draw posterior risk curves."""
    a, b = intervals(a), intervals(b)
    continuous = np.asarray(is_continuous)
    e, l, u, d = [np.asarray(x, float) for x in (effect, lower, upper, delta_ugm3)]
    if (a.shape != b.shape or any(x.shape != (len(a),) for x in [continuous, e, l, u, d])
        or continuous.dtype != bool or not np.isfinite([e, l, u]).all() or
        not np.all((l > 0) & (l <= e) & (e <= u) & (l < u))):
        raise ValueError("Invalid effect estimates or interval bounds.")
    y, s = np.log(e), (np.log(u) - np.log(l)) / 3.92
    if continuous.any():
        check_scale(a[continuous], b[continuous], d[continuous],
                    y=y[continuous], se=s[continuous], effect=e[continuous],
                    lower=l[continuous], upper=u[continuous])
    if (~continuous).any():
        if (np.any(~np.isnan(d[~continuous])) or np.any(a[~continuous] <= 0) or
                np.any(b[~continuous] <= 0)):
            raise ValueError("Categorical contrasts require positive interval bounds and NaN continuous increment.")
    sig = fit_signal(a, b, y, s, seed=seed, x_ref=x_ref, **spline_options)
    unconverged = [j for j, m in enumerate(sig.models) if m.projected_error >= spline_options.get("tol", 1e-6)]
    if unconverged:
        raise RuntimeError(f"Trimming projection did not converge for spline members {unconverged}")
    selection = cov_finder(sig.signal, y, s, groups, candidates, weights=sig.weights, method=method)
    mixed = fit_mixed(sig.signal, y, s, groups, selection.design, sig.weights, method)
    try:
        funnel = egger(mixed.residual, s, sig.weights, groups)
        reason = ""
    except ValueError as exc:
        funnel, reason = None, str(exc)
    extra = sig.sample(grid, n_draws, seed + 1) if sample_knots else None
    post = posterior(mixed, grid, sig, x_ref, n_draws, seed + 2, signal_draws=extra)
    domain = support_domain(exposure, groups, support_mode)
    significant = abs(mixed.beta[0]) > 1.96 * np.sqrt(mixed.cov_beta[0, 0])
    return dict(signal=sig, selection=selection, mixed=mixed, egger=funnel,
                egger_unavailable=reason, posterior=post, domain=domain,
                score=score(grid, post.bprf, domain, significant=significant))
