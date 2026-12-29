"""Stage 1: Two-step Burden of Proof exposure-response synthesis for incident lung cancer.

Usage:
    python code/01_run_bop_synthesis.py
"""
import os
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_var] = "1"

import argparse
import json
import re
import warnings
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
from bop import intervals, check_scale, fit_signal, cov_finder, fit_mixed, egger, posterior, score, support_domain

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA_XLSX = ROOT / "data" / "stage1_cohort_data.xlsx"
RESULTS_DIR = ROOT / "results"
WORK_DIR = RESULTS_DIR / "intermediate" / "stage1"

SEED = 202607
N_DRAWS = 2000
PRIMARY_COL = "primary_model"
SUBTYPE_COL = "subtype_model"
CLUSTERED_COL = "clustered_model"
FAMILY = "cohort_family_id"
BIAS_COVS = [
    "cv_smoking_incomplete",
    "cv_exposure_coarse",
    "cv_exposure_fixed",
    "cv_outcome_ascertainment",
    "cv_subpopulation",
    "cv_effect_measure_non_hr",
]
POLLUTANTS = ["PM2.5", "NO2", "PM10", "NOx"]
SUBTYPES = ["adeno", "squamous", "small", "large", "other", "nsclc"]
REGIONS = ["Asia-Pacific", "Europe", "North America"]
AB_COLS = ["a0_ugm3", "a1_ugm3", "b0_ugm3", "b1_ugm3"]
SUMMARY_FIELDS = ["mean_rr", "ui_no_het_low", "ui_no_het_high", "ui_with_het_low", "ui_with_het_high", "bprf"]


def write_json(path: Path, obj):
    def cast(x):
        if isinstance(x, np.ndarray):
            return x.tolist()
        if isinstance(x, np.generic):
            return x.item()
        raise TypeError(type(x))
    path.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2, default=cast), encoding="utf-8", newline="\n")


def load_dataset():
    data = pd.read_excel(DATA_XLSX, sheet_name="Contrasts")
    data["contrast_id"] = data["contrast_id"].astype(int)
    data = data.sort_values("contrast_id").reset_index(drop=True)
    for col in (PRIMARY_COL, SUBTYPE_COL, CLUSTERED_COL):
        data[col] = data[col].astype(bool)
    return data


def prepare_inputs(d):
    a, b = (intervals(d[cols].to_numpy(float)) for cols in (AB_COLS[:2], AB_COLS[2:]))
    cont = d.contrast_kind.eq("continuous").to_numpy()
    delta, e, lo, hi, y, se = (
        d[k].to_numpy(float)
        for k in ("delta_ugm3", "orig_effect", "orig_ci_lower", "orig_ci_upper", "y_log", "s_log")
    )
    if cont.any():
        check_scale(a[cont], b[cont], delta[cont], y=y[cont], se=se[cont], effect=e[cont], lower=lo[cont], upper=hi[cont])
    groups = d[FAMILY].to_numpy(str)
    candidates = {c: d[c].to_numpy(float) for c in BIAS_COVS}
    return a, b, y, se, groups, candidates


def active_set_path(X, y, labels, n_path=64):
    """Exact L1 active-set solver fallback for up to six binary bias interactions."""
    from itertools import product
    scales = np.linalg.norm(X, axis=0)
    X = X / scales
    bound = np.max(np.abs(X.T @ y))
    if bound == 0:
        return [], []
    signs = sorted(product((0, 1, -1), repeat=X.shape[1]), key=lambda s: sum(v != 0 for v in s))
    gram, rhs = X.T @ X, X.T @ y
    order, trace = [], []
    for lam in bound * np.geomspace(1.0, 1.0e-4, n_path):
        for pattern in signs:
            s = np.asarray(pattern)
            active = s != 0
            coef = np.zeros(X.shape[1])
            if active.any():
                coef[active] = np.linalg.solve(gram[np.ix_(active, active)], (rhs - lam * s)[active])
                if (coef[active] * s[active] <= 0).any():
                    continue
            g = X.T @ (y - X @ coef)
            error = np.max(np.where(active, np.abs(g - lam * s), np.maximum(0.0, np.abs(g) - lam)))
            if error < 1.0e-10 * max(1.0, bound):
                break
        else:
            raise ArithmeticError("Lasso active-set solver did not converge.")
        for j in np.argsort(-np.abs(coef), kind="stable"):
            if abs(coef[j]) > 1.0e-8 and labels[j] not in order:
                order.append(labels[j])
        trace.append(dict(penalty=lam, coefficients=dict(zip(labels, (coef / scales).tolist())), kkt_error=error))
    return order, trace


def screen_covariates(signal, y, se, groups, candidates, w, method, screen_mode):
    kw = dict(weights=w, method=method, screen_mode=screen_mode, seed=SEED, num_samples=N_DRAWS)
    try:
        return cov_finder(signal, y, se, groups, candidates, **kw)
    except RuntimeError as exc:
        if str(exc) != "L1 path failed to converge":
            raise
        from types import FunctionType
        alt = FunctionType(cov_finder.__code__, {**cov_finder.__globals__, "_path": active_set_path})
        alt.__kwdefaults__ = cov_finder.__kwdefaults__
        return alt(signal, y, se, groups, candidates, **kw)


def grid_frame(post):
    return pd.DataFrame(
        np.column_stack([post.grid, post.mean_rr, post.inner.T, post.outer.T, post.bprf]),
        columns=["x", *SUMMARY_FIELDS],
    )


def summarize_metrics(mixed, post, bounds):
    l, r = bounds
    sig = abs(mixed.beta[0]) > 1.96 * np.sqrt(mixed.cov_beta[0, 0])
    points = grid_frame(post)
    at85 = points.loc[points.x.eq(r), SUMMARY_FIELDS].iloc[0].to_dict()
    return dict(
        p15=l,
        p85=r,
        **at85,
        beta=mixed.beta[0],
        sigma_beta=np.sqrt(mixed.cov_beta[0, 0]),
        gamma=mixed.gamma,
        sigma_gamma=mixed.sigma_gamma,
        fisher=mixed.fisher,
        significant=bool(sig),
        **score(post.grid, post.bprf, bounds, significant=sig),
    )


class InsufficientFamiliesError(Exception):
    pass


def fit_pollutant_model(d, pol, *, mode="family", linear=False, method="ML",
                        screen_mode="official_laplace", sample_knots=False, **opts):
    a, b, y, se, groups, candidates = prepare_inputs(d)
    ng = len(set(groups))
    ref = 1.0 if pol.startswith("PM") else 5.0
    bounds = support_domain(b.mean(1), groups, mode)
    xmax = float(b.max())
    grid = np.unique(np.r_[np.linspace(0, max(80.0, np.ceil(xmax)), 401), 80.0, 5.0, ref, bounds, xmax])
    settings = dict(
        degree=3 if ng >= 6 else 2,
        n_internal=3 if ng >= 6 else 2,
        n_models=50,
        concave=True,
        inlier_pct=0.90 if ng >= 8 else 1.0,
        r_linear=True,
        curvature_sd=0.08 if ng >= 6 else 0.05,
        domain=(0.0, xmax),
    )
    settings.update(opts)

    if linear:
        z = (b.mean(1) - a.mean(1)) / 10.0
        sig = SimpleNamespace(signal=z, weights=np.ones(len(y)), models=[])
        f = lambda x: (np.asarray(x) - ref) / 10.0
        settings.update(degree=1, n_internal=0, n_models=0, inlier_pct=1.0, curvature_sd=None, concave=False)
    else:
        for step in (1.0, 0.25, 0.05):
            sig = fit_signal(a, b, y, se, seed=SEED, x_ref=ref, max_iter=500, tol=1.0e-6, step=step, **settings)
            if not [j for j, m in enumerate(sig.models) if m.projected_error >= 1.0e-6]:
                break
        else:
            raise RuntimeError("Trimming projection failed to converge.")
        f = sig

    active = (sig.weights > 0) & (abs(sig.signal) > 1.0e-12)
    if len(set(groups[active])) < 2:
        raise InsufficientFamiliesError("Constrained signal has fewer than two informative cohort families")

    selection = screen_covariates(sig.signal, y, se, groups, candidates, sig.weights, method, screen_mode)
    mixed = fit_mixed(sig.signal, y, se, groups, selection.design, sig.weights, method)
    try:
        funnel = egger(mixed.residual, se, sig.weights, groups)
        reason = ""
    except ValueError as exc:
        funnel, reason = None, str(exc)

    extra = sig.sample(grid, N_DRAWS, SEED + 1) if sample_knots else None
    post = posterior(mixed, grid, f, ref, N_DRAWS, SEED + 2, signal_draws=extra)
    p = summarize_metrics(mixed, post, bounds)
    summary = dict(
        **p,
        selected="|".join(selection.selected) or "None",
        egger_p=funnel.p if funnel else None,
        egger_intercept=funnel.intercept if funnel else None,
        egger_se=funnel.se_intercept if funnel else None,
        egger_slope=funnel.slope if funnel else None,
        egger_unavailable=reason,
        egger_G=funnel.n_groups if funnel else None,
        inliers=int(np.sum(sig.weights >= 0.5)),
        G_fit=mixed.n_groups,
        x_ref=ref,
        method=method,
        screen_mode=screen_mode,
        support_mode=mode,
        sample_knots=sample_knots,
        min_x=a.min(),
        max_x=xmax,
        **{k: v for k, v in settings.items() if k != "domain"},
    )
    obs = d[[
        "contrast_id", "first_author_year", "pmid", "pollutant", FAMILY, "region",
        "outcome", "contrast_kind", "delta_ugm3", *AB_COLS, *BIAS_COVS
    ]].copy()
    obs = obs.assign(
        a=a.mean(1), b=b.mean(1), y=y, se=se, weight=sig.weights,
        residual=mixed.residual, inlier=sig.weights >= 0.5,
        signal=sig.signal, fitted=mixed.fitted,
    )
    return SimpleNamespace(
        summary=summary, frame=grid_frame(post), obs=obs, post=post,
        signal=sig, mixed=mixed, selection=selection, settings=settings,
    )


def iter_sensitivity_specifications(d, pol):
    primary = d[d[PRIMARY_COL]]
    sub_pool = d[d[SUBTYPE_COL] & d.contrast_id.ne(62)]
    clu_pool = d[d[CLUSTERED_COL] & ~d.contrast_id.isin([96, 97])]
    if {16, 92} <= set(clu_pool.contrast_id):
        clu_pool = clu_pool[clu_pool.contrast_id.ne(93)]

    for subtype in SUBTYPES:
        s = sub_pool[sub_pool.outcome.eq(subtype)]
        yield "Histologic subtype", subtype, s, {}
        if pol == "PM10" and subtype == "adeno":
            yield "Histologic subtype stratum", "adeno with Moon male current smokers", pd.concat([s, d[d.contrast_id.eq(62)]]), {}

    for region in REGIONS:
        s = primary[primary.region.eq(region)]
        yield "Region", region, s, {}
        if 2 <= len(s) <= 4:
            yield "Region linear", region, s, dict(linear=True)

    for trim in (0, 10, 15):
        yield "Sensitivity", ("Trim 10% (round)" if trim == 10 else f"Trim {trim}%"), primary, dict(inlier_pct=1.0 - trim / 100.0)
    yield "Sensitivity", "Quadratic, two interior knots", primary, dict(degree=2, n_internal=2)
    yield "Sensitivity", "Monotonicity only", primary, dict(concave=False)
    yield "Sensitivity", "Log-linear random slope", primary, dict(linear=True)
    yield "Sensitivity", "Row-weighted support", primary, dict(mode="row")
    yield "Sensitivity", "Adequate smoking control", primary[primary.cv_smoking_incomplete.eq(0)], {}
    if pol == "PM2.5":
        yield "Sensitivity", "Never smokers only", d[d.contrast_id.isin([16, 34])], {}
        smoking = primary[primary.cv_smoking_incomplete.eq(0) & primary.s_log.notna() & primary.contrast_id.ne(93)]
        yield "Sensitivity", "Adequate control with Huang never smokers", pd.concat([smoking, d[d.contrast_id.eq(16)]]), {}
    if primary.orig_unit.eq("ppb").any():
        for factor in (1.88, 1.91):
            adj = primary.copy()
            mask = adj.orig_unit.eq("ppb")
            adj.loc[mask, AB_COLS + ["delta_ugm3"]] *= factor / 1.88
            adj.loc[mask, "conversion_factor"] = factor
            yield "Sensitivity", f"ppb factor {factor}", adj, {}
    yield "Sensitivity", "REML variance estimator", primary, dict(method="REML")
    yield "Sensitivity", "REML + random-slope CovFinder screen", primary, dict(method="REML", screen_mode="reml_wald", inlier_pct=0.90 if len(primary) > 4 else 1.0)
    yield "Sensitivity", "Resample ensemble members", primary, dict(sample_knots=True)
    yield "Sensitivity", "Alternative knot spacing", primary, dict(min_spacing=0.08)

    swaps = {
        "PM2.5": [(2, 76, "ELAPSE to ESCAPE"), (20, 32, "Park to Yang 2021"),
                  (33, 18, "UKB Yang to Liang"), (33, 28, "UKB Yang to Wang")],
        "NO2": [(36, 77, "ELAPSE to ESCAPE"), (82, 84, "Park to Yang 2021"), (49, 47, "UKB Yang to Liang")],
        "PM10": [(81, 83, "Park to Yang 2021")],
    }
    for old, new, label in swaps.get(pol, []):
        s = pd.concat([primary[primary.contrast_id.ne(old)], d[d.contrast_id.eq(new)]])
        yield "Cohort swap", label, s, {}
    if pol in ("PM2.5", "NO2"):
        extra = d[d.contrast_id.isin((96, 97))]
        yield "Cohort swap", "ELAPSE plus non-overlapping ESCAPE subset", pd.concat([primary, extra]), {}

    yield "Multi-report clustered", "All reports, clustered", clu_pool, {}
    yield "Multi-report clustered", "Row-weighted support", clu_pool, dict(mode="row")
    if pol == "PM2.5":
        for cid, x0, x1, label in [(31, 35.0, 65.0, "Wang"), (17, 19.0, 30.0, "Lee")]:
            extra = d[d.contrast_id.eq(cid)].copy()
            extra[AB_COLS] = [x0, x0, x1, x1]
            extra["contrast_kind"] = "assumed_category"
            yield "Multi-report clustered", f"Hypothetical {label} {x0:g} to {x1:g} ug/m3", pd.concat([clu_pool, extra]), {}

    for family in sorted(primary[FAMILY].unique()):
        yield "Leave-one-family-out", family, primary[primary[FAMILY].ne(family)], {}


def run_single(pol, analysis, label, d, opts):
    d = d.sort_values("contrast_id").reset_index(drop=True)
    is_main = analysis == "Primary"
    slug = pol.replace(".", "")
    if not is_main:
        slug = "models/" + slug + "_" + re.sub("[^a-zA-Z0-9]+", "_", analysis + " " + label).strip("_")
    stem = WORK_DIR / slug
    row = dict(
        pollutant=pol,
        analysis=analysis,
        scenario=label,
        G=d[FAMILY].nunique(),
        n=len(d),
        contrast_ids="|".join(map(str, d.contrast_id)),
        status="NE",
        reason="",
        grid_file="",
    )
    model = None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            minimum = 3 if analysis.startswith("Histologic subtype") else 2
            if row["G"] < minimum:
                raise InsufficientFamiliesError(f"Fewer than {minimum} independent cohort families")
            model = fit_pollutant_model(d, pol, **opts)
            model.frame.to_csv(str(stem) + "_grid.csv", index=False)
            model.obs.to_csv(str(stem) + "_observations.csv", index=False)
            row.update(**model.summary, status="OK", grid_file=slug + "_grid.csv")
            if pol == "PM2.5" and label == "REML + random-slope CovFinder screen":
                np.savez_compressed(WORK_DIR / "REML_PM25_posterior.npz", **vars(model.post), p15=row["p15"], p85=row["p85"])
            if is_main:
                np.savez_compressed(str(stem) + "_posterior.npz", **vars(model.post), p15=row["p15"], p85=row["p85"])
                write_json(WORK_DIR / (slug + "_covfinder.json"), dict(
                    selected=model.selection.selected,
                    candidates=BIAS_COVS,
                    screen_mode=row["screen_mode"],
                    seed=SEED,
                    num_samples=N_DRAWS,
                    screening=model.selection.log,
                ))
        except InsufficientFamiliesError as ex:
            row.update(reason=str(ex))
    print(f"[{pol:5s}] {analysis:26s} | {label:42s} | G={row['G']:2d} | {row['status']}", flush=True)
    return row, model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--main-only", action="store_true", help="Fit only the four primary pollutant models.")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (WORK_DIR / "models").mkdir(parents=True, exist_ok=True)
    data = load_dataset()

    main_rows = []
    for pol in POLLUTANTS:
        d = data[data[PRIMARY_COL] & data.pollutant.eq(pol)]
        row, _ = run_single(pol, "Primary", "Primary", d, {})
        main_rows.append(row)
    main_df = pd.DataFrame(main_rows)
    main_df.drop(columns=["grid_file"]).to_csv(RESULTS_DIR / "stage1_primary_summary.csv", index=False)
    main_df.to_csv(WORK_DIR / "main_summary.csv", index=False)

    if not args.main_only:
        sens_rows = []
        for pol in POLLUTANTS:
            for analysis, label, d, opts in iter_sensitivity_specifications(data[data.pollutant.eq(pol)], pol):
                row, _ = run_single(pol, analysis, label, d, opts)
                sens_rows.append(row)
        sens_df = pd.DataFrame(sens_rows)
        sens_df.drop(columns=["grid_file"]).to_csv(RESULTS_DIR / "stage1_sensitivity_summary.csv", index=False)
        sens_df.to_csv(WORK_DIR / "sensitivity.csv", index=False)


if __name__ == "__main__":
    main()
