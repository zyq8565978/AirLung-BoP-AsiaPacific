# Ambient Air Pollution and Incident Lung Cancer Risk in the Asia-Pacific Region

Analysis code and aggregate datasets accompanying the study:

> **Big-picture thinking on ambient air pollution-related lung cancer risk in the Asia-Pacific region: Burden of Proof evidence, spatiotemporal inequalities, and risk-equity translation**  
> PROSPERO registration: `CRD420261453902`

## Overview

The analysis consists of two linked stages:

1. **Burden of Proof exposure–response synthesis (`code/01_run_bop_synthesis.py`):** Two-step meta-regression—Bayesian, regularized, trimmed (`MR-BRT`) spline ensembles estimating nonlinear exposure–response curves, cohort-family random-slope heterogeneity (`γ`), conservative Burden of Proof risk functions (`BPRFs`), risk–outcome scores (`ROS`), and star ratings across `PM2.5`, `NO2`, `PM10`, and `NOx` from 27 longitudinal cohort reports (18 independent cohort families). An optional cross-check script (`code/02_crosscheck_mrtool.py`) compares the four primary pollutant models against IHME's `mrtool` and `limetr` packages.
2. **Asia-Pacific spatiotemporal risk-signal inequality assessment (`code/03_run_inequality_analysis.py`):** Parallel translation of the fitted `PM2.5` mean relative risk (`Mean RR`) curve and conservative `BPRF` across 62 Asia-Pacific economies (`2010–2019`, 620 country–years), computing population-weighted excess risk signals (`ERS = RR − 1`), interpercentile dispersion (`D`, `R`), socioeconomic gradients (`SII`, `RII`, `CI_disadvantage`), joint Monte Carlo uncertainty intervals, upper-tail (`p85`) sensitivity models, and counterfactual WHO air-quality target scenarios (`IT-1` to `AQG`).

## Directory Structure

- `data/`
  - `stage1_cohort_data.xlsx` — Extracted longitudinal cohort metadata (`Studies`) and native-scale exposure contrasts with binary study-design covariates (`Contrasts`).
  - `asia_pacific_pm25_2010_2019.csv` — Harmonized 62-economy `2010–2019` PM2.5, population, and GDP per capita panel compiled from the WHO Health Inequality Data Repository, World Bank World Development Indicators, and UNData.
  - `geodata/ne_50m_admin_0_countries.zip` — Natural Earth 1:50m administrative boundaries (public domain) used for regional mapping.
- `code/`
  - `bop/` — Spline basis, trimmed ensemble, regularized covariate screening, mixed-effects variance estimation, and residual funnel modules.
  - `inequality/` — Population-weighted inequality indices, trend tests, and paired Monte Carlo propagation modules.
  - `01_run_bop_synthesis.py` — Runs primary and sensitivity Burden of Proof models.
  - `02_crosscheck_mrtool.py` — Optional verification against `mrtool` (`0.2.2`) and `limetr` (`0.0.8`).
  - `03_run_inequality_analysis.py` — Runs Asia-Pacific inequality trajectories, propagation draws, and WHO target scenarios.
  - `04_plot_figures.py` — Generates `Figures 1–4` and `Supplementary Figures S1–S10`.
- `results/` — Summary CSV outputs for Stage 1 and Stage 2.

## Usage

Install the Python dependencies (Python 3.11+ recommended):

```bash
pip install -r requirements.txt
```

Run the analytical pipeline from the repository root:

```bash
python code/01_run_bop_synthesis.py
python code/02_crosscheck_mrtool.py   # optional; requires mrtool 0.2.2 and limetr 0.0.8
python code/03_run_inequality_analysis.py
python code/04_plot_figures.py
```

Generated figures are saved to `figures/` in PDF, PNG, and JPEG formats.

## License

Data summaries are derived from published peer-reviewed studies and public international repositories (WHO, World Bank, UNData, and Natural Earth); no individual-level participant data are included. Code is provided under the MIT License (`LICENSE`).
