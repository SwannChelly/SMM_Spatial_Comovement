# SMM Spatial Comovement

Structural calibration of a spatial production-network model, from the paper
*"Spatial Comovements."*

The model explains how a demand shock in one region spreads to others through
**supply chains**: downstream firms buy intermediate inputs from upstream suppliers
in different regions, and shared suppliers create *spatial comovement*. This
repository calibrates the model's parameters to sourcing and comovement data and
delivers standard errors and over-identification tests.

The estimator is a three-step efficient SMM (`main.jl`). The previous
multi-specification code, including the analytical GMM, is kept in `old_version/`.

> **New here?** Read [`documentation/model.md`](documentation/model.md) for the
> economics and the equations, and [`documentation/optimizer.md`](documentation/optimizer.md)
> for how the parameter search works. This README covers how to *run* the code.

---

## Project structure

```
SMM_Spatial_Comovement/
├── run.sh               # launcher (start here)
├── pkg.jl               # one-off: installs the Julia packages
├── main.jl              # Steps 1–4 + post-hoc
├── load_parameters.jl   # data → constants, moment vector, masks, T starting value
├── model_CP.jl          # simulated model, cell-level Poisson (block 5), N_s bisection, moments
├── profiling.jl         # closed-form prices, GE-Sinkhorn inversion T*(α, κ, χ, A)
├── optimizer.jl         # global search over (α, κ): Sobol pre-test, then local searches (TikTak)
├── reporting.jl         # stage reports, run summaries, granular diagnostics, post-hoc economy
├── inference.jl         # fake worlds: W from Cov(β_world − β_sim), parametric-bootstrap inference
│
├── utils.py, report_lib.py, diffusion_lib.py, granular_lib.py   # Python reporting
├── model_report.ipynb, tests_counterfactuals.ipynb, tests_counterfactuals_local.ipynb, gates.ipynb
│
├── test/                # Python gates for the reporting (Julia tests are in old_version/test/)
├── documentation/       # conceptual docs (written for the multi-specification code)
├── old_version/         # the previous multi-specification Julia code, frozen; reporting_2026_12/: the
│                        #   Python sections the paper does not use (frozen libraries, notebooks, gates)
└── CLAUDE.md            # implementation reference, invariants, changelog
```

The Julia code estimates one specification: finite varieties `N_s` per sector,
comparative advantage `T_ls = T_{a(l)s} · n_ls^κ` at the attraction-area level, the
cell-level Poisson regression of the number of suppliers (block 5; the cloglog of their presence is
the robustness, `--regression=cloglog`), and T profiled out of the search. GMM, the continuum
and ZE-level models, other optimizers and the diagnostic scripts live in `old_version/`.

---

## Requirements

**Julia packages** (one-off):

```bash
julia pkg.jl
```

**Python** (for the reporting notebooks): each notebook installs its own dependencies
in its first cell — just open and run it, no separate setup needed.

Two notebooks report a granular / attraction-area run, and they split by what they
answer. `model_report.ipynb` displays the FIT of the model to its targets — the moment
and parameter tables (block 5 = `[beta_d ; beta_kappa]`), the search over `(alpha, kappa)`
(`search_history.npz`) with the over-identification test, the extensive margin and the
zero-supplier share with their 95% fake-world bands, two untargeted moments (the count curve
and the share of purchases by distance category), the parameters
`(alpha, kappa, N_s)` with their fake-world intervals, and the fake-world weighting of
block 5. It reads `step2/world_residuals.npz`, `step2/Omega_world.npy` and
`<step>/inference_world/` (no data covariance), the truth test and the identification
profiles of `(alpha, kappa)` (`step3/sensitivity/identification_*.npz`).
`tests_counterfactuals.ipynb` interrogates the model one test at a time and runs the
counterfactuals the paper uses (amplification, sourcing distance, concentration, local share).
The one-parameter profiles, the Jacobian and the other counterfactual tests are archived in
`old_version/reporting_2026_12/` with a frozen copy of the libraries they need (Julia still
writes the profiles and the Jacobian). Set `MU = 1` or `MU = 2` in the Constants cell to read the step-1 or
the step-3 estimate.

Neither notebook holds a function definition. Everything they call is in `utils.py`,
`report_lib.py`, `diffusion_lib.py` or `granular_lib.py`, so a section is edited in a
file and the gates under `test/` import the same code rather than executing the
notebook's JSON. What several figures share is defined once, in `utils.py`: `save_figure`,
`legend_below_xaxis`, `plot_zone_rows` (one named row per commuting zone), `run_title`,
`zone_names`, `sector_spending`.

**Every economy is simulated in Python** from the extended parameter set
`theta+ = (chi_L, chi_s, A, alpha, T, N)` — the estimated one and both
counterfactuals, by one forward map (`utils.simulate_economy`). `suppliers.parquet` is
not read by the reporting: it is the input to `utils.check_against_julia`, which compares
the Python port against `solve_network` to the bit given Julia's own draws. That is the
only exact check on the port, so run it after any change to either implementation:

```python
import utils
d = utils.load_granular_data("aero", mu=2, base="..", profile_T=True, ca_level="aa",
                             granular=True, relax_n_lo=True, optimizer="pso",
                             parts=("core", "firm"))
utils.check_against_julia(d)          # needs suppliers.parquet AND post_hoc_u.npy
```

**The gates.** `gates.ipynb` runs the whole suite one file at a time with its verdict in
view, and then renders the objects the gates reason about — the planted economy, the
identities the forward map closes, the three regimes and the channel decomposition — so a
number in an assertion can be read against the thing it constrains. The `.py` files under
`test/` remain the source of truth; the notebook runs them in a subprocess rather than
restating them, so a gate lives in exactly one place. 259 numbered gates across 10 files,
all against synthetic fixtures — no run tree, no Julia, no real data.

**Input data.** Each industry needs `baseline_<industry>/` (next to the repository)
with `stats.csv` (`epsilon`, `labor_share`), `distances.npy`, `filter_N_upstream.{npy,csv}`,
`w_rs.npy`, `regional_wages.npy`, `N_downstream_per_region.npy`, `input_share.npy`,
`domestic_share.npy`, `emp_gamma_ls.npy`, `X_dr.csv`, `attraction_area_linkages.npy`,
`G_K.csv`, `cells_ls.csv`, `beta_d_<n>.npy`, `beta_kappa_<n>.npy`, optionally `beta_d_ppml_<n>.npy`, `beta_kappa_ppml_<n>.npy` (only compared with the Poisson target computed from `cells_ls.csv`) (and `beta_d_1.npy`,
the α prior) and the foreign block of `build_moments.ipynb`: `foreign_parameters.csv`
(`theta_alpha_foreign`, θα*), `foreign_countries.csv` (column `PYOD`, the country order),
`gamma_ps.npy` (S × P, the country shares γ*_ps of each sector's imports),
`foreign_geography_sector.npy` (S, 1 = imports by country) and `entry_distance.npy`
(R × S × P, the domestic distance from the entry zone e(r, s, p) to buyer r; NaN outside the
downstream zones and where γ*_ps = 0). Sectors in the order of `input_share.npy`, zones in
that of `N_downstream_per_region.npy`, countries in that of `foreign_countries.csv`. No data covariance is needed: Steps 2–4 draw their uncertainty from fake
worlds simulated by the model.

---

## How to run

From the directory containing the repository and the `baseline_<industry>/` folders:

```bash
./SMM_Spatial_Comovement/run.sh aero                                   # n_coef=4, n_tau=1 (three distance coefficients, one α)
./SMM_Spatial_Comovement/run.sh aero --n_coef=1 --n_rho_inf=20000
./SMM_Spatial_Comovement/run.sh aero --relax_n_lo=false                # impose the lower bound on N_s
./SMM_Spatial_Comovement/run.sh both
```

| Option | Values | Default | Meaning |
|--------|--------|---------|---------|
| `<industry>` | `aero`, `auto`, `car`, `both` | — | economy (`both` runs auto, then aero once auto has finished, in one background chain; one `logs.log` per industry) |
| `--n_coef` | `1`, `4` | `4` | block-5 specification and file suffix: `1` = ln d; `4` = three distance categories, ]0,50], ]50,100], >100 km, against the downstream ZE of the area |
| `--n_tau` | `1` or `n_coef` | `1` | trade costs (`1` = τ = d^α; `n_coef` = one distance elasticity per segment between the category knots, 3 α's, increasing, nesting d^α) |
| `--n_rho_inf` | integer | `10000` | unused (inference now from fake worlds, at the estimation's `N_rho`); kept so old calls parse |
| `--regression` | `ppml`, `cloglog` | `ppml` | regression targeted by (α, κ) on cells (sector × zone), sector × area fixed effects: `ppml` = Poisson of the number of suppliers `K_ls` (target computed from `cells_ls.csv`); `cloglog` = presence of a supplier (target read from `beta_d_<n>.npy`, `beta_kappa_<n>.npy`), the robustness |
| `--relax_n_lo` | `true`, `false` | `true` | `true`: no lower bound on N_s (N_LO = 1); `false`: N_s ≥ N^obs_s/(R_d q_s) |

Outputs go to `reporting_<industry>_profiled_aa_gran_kappa[_nlo1][_ppml]_pso/` (`_ppml` with the Poisson, no suffix with the cloglog; log in `logs.log`;
stop with `pkill -f 'julia.*main'`). Worker count: `N_WORKERS` (default 50), heap per
worker: `WORKER_HEAP_HINT` (default 2G).

## What it computes

**Imports.** An importing sector (`f̂_s = 1 − domestic_share[s] > 0`) takes ONE of two
branches. With a foreign geography (`foreign_geography_sector = 1`: goods with group imports)
it has one foreign supplier per country p with γ*_ps > 0, of Fréchet scale T_ps, whose goods
enter France at zone e(r, s, p) and travel to buyer r at the cost d^{α*}:
`Φ_rs = Σ_l T_ls (w τ)^{−θ} + Σ_p T_ps K_rps`, `K_rps = d_{e(r,s,p),r}^{−θα*}`. α* = θα*/θ
comes from `foreign_parameters.csv` (a PPML elasticity of imports to the domestic distance)
and is held fixed everywhere, independent of the domestic α. T_ps (T column
`FOREIGN_COL + p`) is profiled with the areas' T on the country's share of the sector's
purchases, `f̂_s γ*_ps` (moment `gamma_F[s-p]`, parameter `TF[s-p]`), by the same damped
Sinkhorn update. The other importing sectors (services, goods without group imports) keep
one global supplier, common to every buyer: `Φ_rs = … + Φ^F_s`, Φ^F_s in `FOREIGN_COL`
profiled on f̂_s (`f_foreign[s]`, `PhiF[s]`). Each supplier draws one bid per variety; the
cheapest delivered bid competes with the best French cell for each buyer, so a buyer's
import share varies with its distance to the entry points and with its domestic supplier
pool. γ, the sector shares (block 2)
and the labour share are all shares of TOTAL purchases, imports included, as in the data.
Imported varieties enter the within-sector split but create no French linkage.

**Two layers in every simulated economy** (`solve_network`, Python `simulate_economy`).
Sector-level decisions are taken at the EXPECTED EK indices `P_sr = Γ_s Φ_rs^{−1/θ}`
(Φ_rs = Φ^dom_rs + Φ^F_rs): P_r, c_r, the sector spending and the downstream sales are the
closed forms of `compute_prices_analytical`, the same in every draw. Only the split of a
sector's spending across the network's varieties uses the realised prices,
`v_ρ = p_ρ^{1−ν_s} / Σ_ρ' p_ρ'^{1−ν_s}` (domestic and imported varieties). The simulated
blocks 1–3 therefore equal their profile exactly, and in a fake world only γ_b, β_b and Ḡ_b
are random. The upper bound
of the N_s bisection becomes `N^obs_s / q_s` (q_s = share of varieties France wins for at
least one buyer), and the draw count is sized by `N^obs_s / (1 − f̂_s)` (capped at 2000).
`--n_max=N` (ENV `N_MAX`) replaces the data bound itself: the bisection searches up to
N in every sector (N_s q_s may then exceed N^obs_s, i.e. an observed supplier stands for
several varieties) and the model is simulated on N draws. A sector with
`domestic_share = 1` has no foreign competitor.

**Ḡ_s(0) counts French regions only.** No foreign supplier is observed at the firm level, so
the count moment is the share of the sector's L_s French cells without a supplier, in the
model `Ḡ_s = Σ_l (1 − p_l)^{N_s} / L_s` and in the data `Ĝ_s(0)` of `G_K.csv` as is
(`G_TARGET`). Foreign competition still shapes it: each cell's win probability p_l is
computed against every competitor, foreign suppliers included. The fake worlds measure
Ḡ_s(0) the same way, and the count curve Ḡ_s(K) is on the same cells.

**Buyers' import shares.** The buyers' import shares are neither targeted nor reported by
the Julia code (the customs shares are no longer read); they follow from the foreign
geography and the domestic supplier pool (the Python reporting computes them, with the
domestic amplification D_r, in `diffusion_lib`). The counterfactuals hold every buyer's import share at its estimate, so they move the domestic
network only; α* stays fixed in them.

1. **Step 1** — identity-weighted search over `[α ; κ]` on block 5 (γ and Ḡ_s(0) are matched inside, by the profile and N_s). At each (α, κ), T and
   the aggregates (χ^L, χ^s, A) are profiled jointly (`profile_ge`): they reproduce the
   area-level sourcing shares and blocks 1–3 (labour share, sector shares, sales shares)
   exactly. N_s by integer bisection on the zero-supplier share. The search scores 200 Sobol points of
   the box, then runs a Nelder–Mead from the 10 best (`optimizer.jl`) → θ̂₁ (`step1/`).
2. **Step 2** — `WORLD_B_W` (1000) fake worlds at θ̂₁: one network of N̂_s varieties with
   i.i.d. draws, its own β, γ, G, π, labour and sector shares; T and the aggregates
   re-profiled on them, N calibrated, β
   simulated with the world's seed; `W = Cov(β_world − β_sim)^{-1}` on block 5 (`step2/`).
   With `--inference_theta1=true` only, then the Step-4 inference at θ̂₁ with Step 1's weighting
   W = I (`step2/inference_world/`); no later step uses it.
3. **Step 3** — `[α ; κ]` re-estimated under W on block 5 by the same search (T and the aggregates re-profiled) → θ̂₂ (`step3/`).
4. **Step 4** — `WORLD_B_INF` (500) fake worlds at θ̂₂, the whole chain (profile of T and the aggregates, N, local
   search over α, κ) re-run in each (`step3/inference_world/`): sd, 2.5/97.5% quantiles and
   bias for every parameter, the dispersion of log T, and closed-form counterfactuals (mean sourcing distance, local share at 100/200 km
   under the estimate, equal T, no trade cost).

Steps 2 and 4 end with the **moment sensitivity** (`sensitivity.jl`, `<step>/sensitivity/`):
one-parameter profiles of α, κ and N_s (T and the aggregates re-profiled at each point) and a
Jacobian over the aggregates, α, κ, T and N_s by central differences with common random numbers, on the
estimation draws and `SENS_K` (10) independent draw sets. `SENS=0` skips it.
After Step 4 it adds the **identification profiles** (`identification_*.npz`): α swept with κ at the bounds of
its Step-4 interval and at its estimate, and κ swept with α at the same three values, to show that each
elasticity is pinned by its own moment whatever the other within its interval (plotted by `model_report.ipynb`).
For a run finished before: `julia SMM_Spatial_Comovement/main_identification_profiles.jl auto` (ENV `N_WORKERS`, `IDENT_G`).

**After the run**, `main_truth_test.jl` gives a confidence interval for each elasticity. A value is
imposed and the other elasticity is re-estimated on the data; `LR` is the loss of fit this costs. `TRUTH_B`
(199) networks are drawn from the model there, and the same loss of fit is computed on each. The value is
rejected when fewer than 5% of the networks lose as much as the data (`step3/truth_test/`, plotted by
`model_report.ipynb`). From the parent directory:
`nohup julia SMM_Spatial_Comovement/main_truth_test.jl auto > truth_test_auto.log 2>&1 &`
(ENV `N_WORKERS`, `TRUTH_B`, `TRUTH_GRID`). `run.sh` stops every Julia process, this one included.

**Intervals of the moments.** After Step 4, `main.jl` computes each moment at the parameters re-estimated on each
network: the 2.5/97.5% quantiles are the interval of the simulated moment
(`step3/inference_world/moment_intervals.npz`, plotted by `model_report.ipynb`). For a run finished before
this step existed, from the parent directory: `julia SMM_Spatial_Comovement/main_moment_intervals.jl auto`.

Post-hoc: the firm-level economy at θ̂₁ and θ̂₂ (`suppliers.parquet` etc.), the input of
the Python `check_against_julia`.

---

## Further reading

- [`documentation/model.md`](documentation/model.md), [`optimizer.md`](documentation/optimizer.md), [`inference.md`](documentation/inference.md) — written for the multi-specification code (`old_version/`); the model and the PSO are unchanged, the inference is described in `CLAUDE.md`.
- [`CLAUDE.md`](CLAUDE.md) — implementation reference, invariants, and changelog.
