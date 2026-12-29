"""Population-weighted risk-signal dispersion, socioeconomic gradient, and trend metrics."""
import numpy as np
import pandas as pd
from scipy import stats
PW = "population_weighted_mean_excess_risk_signal"
MAIN = "main_mean_RR_excess"
FOCAL = [PW, "D_weighted", "R_weighted", "SII", "RII", "CI", "CI_disadvantage"]
KEY = ["iso3", "year"]
YEARS = list(range(2010, 2020))
ATOL = 1e-10


def require(condition, why):
    if not condition:
        raise ValueError(why)


def div(a, b):
    """Explicitly suppress undefined ratios, including the R and RII denominators."""
    x = np.broadcast_arrays(a, b)
    return np.divide(*x, out=np.full(x[0].shape, np.nan), where=x[1] > 0)


def evaluate(y, population, gdp, full=False, fixed_rank=None):
    """One row per year/replicate, one column per sampled country (duplicates kept)."""
    y, pop, gdp = [np.atleast_2d(np.asarray(v, dtype=float)) for v in (y, population, gdp)]
    def sort(x, idx):
        return np.take_along_axis(x, idx, axis=1)

    w = pop / pop.sum(axis=1, keepdims=True)
    mu = (w * y).sum(axis=1)
    order_y = y.argsort(axis=1, kind="stable")
    w_y = sort(w, order_y)
    cdf = w_y.cumsum(axis=1) - w_y * 0.5
    q10, q50, q90 = np.array([np.interp([.1, .5, .9], cx, sy)
                               for cx, sy in zip(cdf, sort(y, order_y))]).T
    order_g = gdp.argsort(axis=1, kind="stable")
    wg, yg = sort(w, order_g), sort(y, order_g)
    # Fixed ranks retain each country's position in the full annual panel.
    # When units are resampled, ranks are always recalculated in each draw.
    rank = (wg.cumsum(axis=1) - wg * 0.5 if fixed_rank is None else
            sort(np.atleast_2d(np.asarray(fixed_rank, dtype=float)), order_g))
    centered = rank - (wg * rank).sum(axis=1, keepdims=True)
    cov = (wg * (yg - mu[:, None]) * centered).sum(axis=1)
    beta = div(cov, (wg * centered**2).sum(axis=1))
    alpha = mu - beta * (wg * rank).sum(axis=1)
    ci = div(2 * cov, mu)
    ans = {PW: mu, "D_weighted": q90-q10, "R_weighted": div(q90, q10),
           "SII": -beta, "RII": div(alpha, alpha + beta), "CI": ci, "CI_disadvantage": -ci}
    if full:
        u10, u50, u90 = np.quantile(y, [.1, .5, .9], axis=1)
        ans.update(unweighted_mean_excess_risk_signal=y.mean(axis=1),
                   P10_unweighted=u10, P50_unweighted=u50, P90_unweighted=u90,
                   D_unweighted=u90-u10, R_unweighted=div(u90, u10),
                   P10_weighted=q10, P50_weighted=q50, P90_weighted=q90,
                   R_RR_weighted=div(1+q90, 1+q10), PAR=mu-q10, PAF=div(mu-q10, mu),
                   predicted_ERS_poorest=alpha, predicted_ERS_richest=alpha+beta)
    return ans


def annual(panel, column, fixed=False):
    output = []
    for yr, a in panel.groupby("year", sort=True):
        vals = evaluate(a[column], a.population, a.gdp_per_capita, full=True,
                        fixed_rank=a.ridit_full if fixed else None)
        output.append(dict(year=yr, n_country_year=len(a), n_countries=a.iso3.nunique(),
                           population_total=a.population.sum(), **{k:v[0] for k,v in vals.items()}))
    return pd.DataFrame(output)


def fit_trend(years, values):
    """OLS P, nonparametric two-sided Kendall test and median pairwise slope."""
    y = np.asarray(values)
    x = np.asarray(years) - 2010
    require(np.all(np.isfinite(y)), "nonfinite trend data")
    model = stats.linregress(x, y)
    tau, pk = stats.kendalltau(x, y, alternative="two-sided", method="auto")
    sen = stats.theilslopes(y, x).slope
    return dict(start_year=int(x[0]+2010), end_year=int(x[-1]+2010),
                start=y[0], end=y[-1], change=y[-1]-y[0],
                proportional_change=(y[-1]-y[0])/y[0] if y[0] else np.nan,
                slope=model.slope, p_ols=model.pvalue,
                Kendall_tau=tau, p_kendall=pk, Sen_slope=sen)


