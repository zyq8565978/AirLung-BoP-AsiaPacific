"""Optional cross-validation of primary Stage-1 fits against IHME mrtool (0.2.2) and limetr (0.0.8).

Usage:
    python code/02_crosscheck_mrtool.py
"""
import os
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_var] = "1"

from contextlib import redirect_stdout
from importlib.metadata import version
import io
from pathlib import Path
import sys
from types import SimpleNamespace
import warnings
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

from bop import fit_mixed, posterior
import importlib.util
_spec = importlib.util.spec_from_file_location("s1", HERE / "01_run_bop_synthesis.py")
s1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(s1)


def crosscheck_pollutant(local):
    from mrtool import MRBRT, MRBeRT, MRData, LinearCovModel
    from mrtool.cov_selection.covfinder import CovFinder
    from limetr.utils import proj_capped_simplex

    df = local.obs.reset_index(drop=True)
    pol = str(df.pollutant.iloc[0])
    n = len(df)
    a, b, y, se = [df[k].to_numpy(float) for k in ("a", "b", "y", "se")]
    xref = local.summary["x_ref"]
    grid = local.post.grid
    limits = (local.summary["p15"], local.summary["p85"])
    breaks = np.stack([m.basis.knots for m in local.signal.models])
    normalized = breaks / breaks[:, -1:]
    n_constraints = 41
    scale = float(b.max())
    breaks = breaks / scale
    h = round(local.settings["inlier_pct"] * n)
    pct = np.nextafter(h / n, 1.0)

    cov = LinearCovModel(
        "b", ref_cov="a", use_spline=True,
        spline_degree=local.settings["degree"],
        spline_r_linear=True,
        spline_knots=normalized[0],
        spline_knots_type="domain",
        prior_spline_monotonicity="increasing",
        prior_spline_convexity="concave",
        prior_spline_num_constraint_points=n_constraints,
        prior_spline_der2val_gaussian=np.array([0.0, local.settings["curvature_sd"] * scale ** 2 * np.sqrt(n_constraints)]),
    )
    data = MRData(obs=y, obs_se=se, covs=dict(b=b / scale, a=a / scale), study_id=np.arange(n))
    ensemble = MRBeRT(data, cov, normalized, inlier_pct=pct)
    for sub, knots in zip(ensemble.sub_models, breaks):
        cm = sub.cov_models[0]
        cm.spline_knots = knots.copy()
        cm.prior_spline_der2val_gaussian_domain_template = np.array([0.0, knots[-2] / knots[-1]])
        sub.attach_data()

    with warnings.catch_warnings(), redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        ensemble.fit_model(
            inner_options=dict(gtol=1.0e-10, maxiter=3000, initial_constr_penalty=10.0,
                               initial_tr_radius=0.05, initial_barrier_parameter=1.0e-4,
                               initial_barrier_tolerance=1.0e-4),
            outer_max_iter=300,
        )
        if any(not s.lt.info.success for s in ensemble.sub_models):
            for sub in ensemble.sub_models:
                if not sub.lt.info.success:
                    sub.fit_model(
                        inner_options=dict(gtol=1.0e-10, maxiter=3000, xtol=1.0e-12,
                                           initial_constr_penalty=100.0, initial_tr_radius=0.01,
                                           initial_barrier_parameter=1.0e-5, initial_barrier_tolerance=1.0e-5,
                                           barrier_tol=1.0e-12, factorization_method="SVDFactorization"),
                        outer_max_iter=300,
                    )
            ensemble.score_model()
            ensemble.w_soln = np.vstack([s.w_soln for s in ensemble.sub_models]).T.dot(ensemble.weights)

        pred = MRData(covs={"a": np.full(len(grid), xref / scale), "b": grid / scale}, study_id=np.arange(len(grid)))
        signal = ensemble.predict(data)
        curve = ensemble.predict(pred)
        weights = ensemble.w_soln.clip(0.0, 1.0)
        weights[weights < 1.0e-12] = 0.0
        weights[weights > 1.0 - 1.0e-12] = 1.0

        def model_data(z, w, names):
            mask = w > 0
            sw = np.sqrt(w[mask])
            z1 = sw * z[mask]
            covs = {"signal": z1, **{k: z1 * df[k].to_numpy(float)[mask] for k in names}}
            return MRData(obs=y[mask] * sw, obs_se=se[mask] ** w[mask], covs=covs, study_id=np.arange(n)[mask])

        def fit_mrbrt(z, w, names, shape):
            x = model_data(z, w, names)
            mr = MRBRT(x, [LinearCovModel("signal", use_re=True), *[LinearCovModel(k) for k in names]])
            mr.fit_model(inner_options=dict(gtol=1e-12, maxiter=3000, xtol=1e-13, barrier_tol=1e-14,
                                            initial_barrier_parameter=1e-12, initial_barrier_tolerance=1e-12))
            gamma = float(mr.gamma_soln[0])
            fisher = float(mr.lt.get_gamma_fisher(mr.gamma_soln)[0, 0])
            fixed = np.column_stack([x.covs[k] for k in ["signal", *names]])
            v = x.obs_se ** 2 + gamma * x.covs["signal"] ** 2
            vbeta = np.linalg.inv(fixed.T @ (fixed / v[:, None]))
            mixed = SimpleNamespace(beta=mr.beta_soln, cov_beta=vbeta, gamma=gamma, sigma_gamma=fisher ** (-0.5), fisher=fisher)
            post = posterior(mixed, grid, shape, xref, s1.N_DRAWS, s1.SEED + 2)
            return s1.summarize_metrics(mixed, post, limits), post

        eligible = [r["name"] for r in local.selection.log if r["status"] == "eligible"]
        if eligible:
            state = np.random.get_state()
            try:
                np.random.seed(s1.SEED)
                finder = CovFinder(model_data(signal, weights, eligible), eligible, ["signal"],
                                   power_range=(-5.0, 2.0), use_re={"signal": False}, num_samples=s1.N_DRAWS)
                finder.select_covs()
                official_selected = [k for k in finder.selected_covs if k != "signal"]
            finally:
                np.random.set_state(state)
        else:
            official_selected = []

        off_stats, off_post = fit_mrbrt(signal, weights, official_selected, curve)
        common_stats, common_post = fit_mrbrt(local.signal.signal, local.signal.weights, local.selection.selected, local.signal)

    if pol == "PM2.5":
        s1.WORK_DIR.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(s1.WORK_DIR / "official_PM25_posterior.npz", **vars(off_post), p15=limits[0], p85=limits[1])

    return dict(
        pollutant=pol,
        mrtool_version=version("mrtool"),
        limetr_version=version("limetr"),
        local_mean_rr_p85=local.summary["mean_rr"],
        mrtool_mean_rr_p85=off_stats["mean_rr"],
        local_bprf_p85=local.summary["bprf"],
        mrtool_bprf_p85=off_stats["bprf"],
        local_gamma=local.summary["gamma"],
        mrtool_gamma=off_stats["gamma"],
        local_ros=local.summary["ros"],
        mrtool_ros=off_stats["ros"],
        local_stars=local.summary["stars"],
        mrtool_stars=off_stats["stars"],
        stars_identical=bool(local.summary["stars"] == off_stats["stars"]),
        local_selected="|".join(local.selection.selected) or "None",
        mrtool_selected="|".join(official_selected) or "None",
        shared_signal_max_rr_diff=float(np.max(np.abs(common_post.mean_rr - local.post.mean_rr))),
    )


def main():
    extra_lib = os.environ.get("MRTOOL_PYTHONPATH")
    if extra_lib and Path(extra_lib).is_dir():
        sys.path.insert(0, extra_lib)
    data = s1.load_dataset()
    rows = []
    for pol in s1.POLLUTANTS:
        d = data[data[s1.PRIMARY_COL] & data.pollutant.eq(pol)].reset_index(drop=True)
        local = s1.fit_pollutant_model(d, pol)
        res = crosscheck_pollutant(local)
        rows.append(res)
        print(f"[{pol:5s}] local stars={res['local_stars']} | mrtool stars={res['mrtool_stars']} | selected={res['mrtool_selected']}", flush=True)
    s1.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(s1.RESULTS_DIR / "stage1_mrtool_crosscheck.csv", index=False)


if __name__ == "__main__":
    main()
