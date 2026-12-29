"""Stage 2: Asia-Pacific PM2.5 lung cancer risk-signal inequality and WHO target scenarios (2010-2019).

Usage:
    python code/03_run_inequality_analysis.py
"""
import os
for _var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"

from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
from inequality.propagation import translate, TARGETS
from inequality.metrics import annual as point_check, FOCAL

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PANEL_CSV = ROOT / "data" / "asia_pacific_pm25_2010_2019.csv"
RESULTS_DIR = ROOT / "results"
STAGE1_WORK = RESULTS_DIR / "intermediate" / "stage1"
WORK_DIR = RESULTS_DIR / "intermediate" / "stage2"
POST_NPZ = STAGE1_WORK / "PM25_posterior.npz"

REGIONAL_DRAWS = 1000
REGIONAL_SEED = 202607
MC_OPTS = dict(n=REGIONAL_DRAWS, seed=REGIONAL_SEED, exposure="point")


def read_posterior(path=None):
    with np.load(POST_NPZ if path is None else path, allow_pickle=False) as data:
        post = SimpleNamespace(**{
            k: data[k] for k in ("grid", "mean_rr", "bprf", "draws_no_het", "draws_with_het", "beta_draws", "gamma_draws")
        })
        return post, float(data["p85"].item())


def load_panel():
    return pd.read_csv(PANEL_CSV, float_precision="round_trip")


def save_work(df, name):
    df.to_csv(WORK_DIR / (name + ".csv"), index=False)


def _init_worker():
    global _panel, _post, _p85
    _panel = pd.read_csv(WORK_DIR / "country_year.csv", float_precision="round_trip")
    _post, _p85 = read_posterior()


def _run_omission(code):
    a, t, _ = translate(_panel, _post, _p85, exclude=[code], scenarios=["observed"], **MC_OPTS)
    return a.assign(excluded=code), t.assign(excluded=code)


def derive_panels(df, post, p85):
    def interp(rr, x):
        return np.expm1(np.interp(x, post.grid, np.log(rr)))

    frame = df.sort_values(["year", "gdp_per_capita"], kind="stable").copy()
    byyear = frame.groupby("year").population
    frame["ridit_full"] = (byyear.cumsum() - frame.population / 2) / byyear.transform("sum")
    frame["above_p85"] = frame.pm25 > p85
    records = []
    for k, track, rr in [("ers_mean", "Mean RR", post.mean_rr), ("ers_bprf", "BPRF", post.bprf)]:
        frame[k] = interp(rr, frame.pm25)
        for sc, cut in dict(**TARGETS, uniform5=5.0).items():
            x = np.full(len(frame), cut) if sc == "uniform5" else np.minimum(frame.pm25, cut)
            c = frame[["year", "iso3"]].copy()
            c["scenario"] = sc
            c["track"] = track
            c["national_drop"] = frame[k] - interp(rr, x)
            c["contribution"] = c.national_drop * frame.population / byyear.transform("sum")
            tot = c.groupby("year").contribution.transform("sum")
            c["share_pct"] = 100 * c.contribution / tot.where(tot.abs() > 1e-14)
            records.append(c)
    save_work(frame, "panel")

    sub = []
    for (yr, region), g in frame.groupby(["year", "subregion"]):
        sub.append(dict(
            year=yr,
            subregion=region,
            population=g.population.sum(),
            n=len(g),
            n_above=int(g.above_p85.sum()),
            **{k: np.average(g[k], weights=g.population) for k in ("pm25", "ers_mean", "ers_bprf")},
        ))
    sub_df = pd.DataFrame(sub)
    save_work(sub_df, "subregions")
    sub_df.to_csv(RESULTS_DIR / "stage2_subregion_summary.csv", index=False)

    contrib_df = pd.concat(records, ignore_index=True)
    save_work(contrib_df, "contributions")
    return frame, contrib_df


def run_alternative_posterior(df, path: Path, prefix: str):
    if not path.exists():
        return
    alt, p85 = read_posterior(path)
    av, tv, meta = translate(df, alt, p85, **MC_OPTS)
    av["conditional_width"] = av.conditional_high - av.conditional_low
    av["propagated_width"] = av.total_high - av.total_low
    save_work(av, prefix + "_annual")
    save_work(tv, prefix + "_trends")
    (WORK_DIR / (prefix + "_summary.json")).write_text(json.dumps(meta, indent=2), encoding="utf-8", newline="\n")
    print(f"Completed {prefix} sensitivity translation.", flush=True)


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    df = load_panel()
    save_work(df, "country_year")

    post, p85 = read_posterior()
    frame, _ = derive_panels(df, post, p85)
    print(f"Translating regional scenarios (Stage-1 PM2.5 p85 = {p85:.3f} ug/m3)...", flush=True)

    annual, trends, meta = translate(df, post, p85, **MC_OPTS)
    annual["conditional_width"] = annual.conditional_high - annual.conditional_low
    annual["propagated_width"] = annual.total_high - annual.total_low
    save_work(annual, "annual")
    save_work(trends, "trends")
    annual.to_csv(RESULTS_DIR / "stage2_annual_inequality.csv", index=False)
    trends.to_csv(RESULTS_DIR / "stage2_trend_tests.csv", index=False)

    with ProcessPoolExecutor(max_workers=min(5, os.cpu_count() or 1), initializer=_init_worker) as pool:
        omission_results = list(pool.map(_run_omission, sorted(df.iso3.unique())))
        rolling = df.sort_values(["iso3", "year"]).copy()
        rolling["pm25"] = rolling.groupby("iso3").pm25.transform(lambda g: g.rolling(3, min_periods=3).mean())
        rolling = rolling.dropna(subset=["pm25"])
        save_work(rolling, "rolling_panel")
        for name, inp, kwargs in [
            ("rolling", rolling, {}),
            ("no_GDP", df, {"exclude_imputed": True}),
            ("predictive", df, {"heterogeneity": True}),
        ]:
            v, w, _ = translate(inp, post, p85, scenarios=["observed"], **kwargs, **MC_OPTS)
            save_work(v, name + "_annual")
            save_work(w, name + "_trends")
            print(f"Completed {name} sensitivity check.", flush=True)

    exc, et = map(pd.concat, zip(*omission_results))
    save_work(exc, "exclusions")
    save_work(et, "exclusions_trends")
    save_work(exc[exc.excluded == "CHN"], "without_china")

    run_alternative_posterior(df, STAGE1_WORK / "REML_PM25_posterior.npz", "reml_sensitivity")
    run_alternative_posterior(df, STAGE1_WORK / "official_PM25_posterior.npz", "official")
    (WORK_DIR / "summary.json").write_text(json.dumps(meta, indent=2), encoding="utf-8", newline="\n")
    print("Stage 2 regional inequality analysis complete.", flush=True)


if __name__ == "__main__":
    main()
