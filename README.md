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
├── model_CP.jl          # simulated model, cell-level cloglog (block 4), N_s bisection, moments
├── profiling.jl         # closed-form prices, GE-Sinkhorn inversion T*(α, κ, χ, A)
├── optimizer.jl         # PSO over (α, κ), in stages of narrowing boxes
├── reporting.jl         # stage reports, run summaries, granular diagnostics, post-hoc economy
├── inference.jl         # fake worlds: W from Cov(β_world − β_sim), parametric-bootstrap inference
│
├── utils.py, report_lib.py, diffusion_lib.py, granular_lib.py   # Python reporting
├── model_report.ipynb, tests_counterfactuals.ipynb, gates.ipynb
├── analysis.ipynb       # LEGACY notebook (continuum ZE model)
│
├── test/                # Python gates for the reporting (Julia tests are in old_version/test/)
├── documentation/       # conceptual docs (written for the multi-specification code)
├── old_version/         # the previous multi-specification Julia code, frozen
└── CLAUDE.md            # implementation reference, invariants, changelog
```

The Julia code estimates one specification: finite varieties `N_s` per sector,
comparative advantage `T_ls = T_{a(l)s} · n_ls^κ` at the attraction-area level, the
cell-level cloglog extensive margin, and T profiled out of the search. GMM, the continuum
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
and parameter tables (block 4 = `[beta_d ; beta_kappa]`), the extensive margin and the
zero-supplier share with their 95% fake-world bands, the count curve, the parameters
`(alpha, kappa, N_s)` with their fake-world intervals, and the fake-world weighting of
block 4. It reads `step2/world_residuals.npz`, `step2/Omega_world.npy` and
`<step>/inference_world/` (no data covariance), and the moment sensitivity of
`<step>/sensitivity/`: one-parameter profiles in the form of Catherine et al.'s Figure
D.1 and a common-random-numbers Jacobian over every parameter.
`tests_counterfactuals.ipynb` interrogates the model one test at a time and runs the
counterfactuals. Set `MU = 1` or `MU = 2` in the Constants cell to read the step-1 or
the step-3 estimate.

Neither notebook holds a function definition. Everything they call is in `utils.py`,
`report_lib.py`, `diffusion_lib.py` or `granular_lib.py`, so a section is edited in a
file and the gates under `test/` import the same code rather than executing the
notebook's JSON.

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
`G_K.csv`, `cells_ls.csv`, `beta_d_<n>.npy`, `beta_kappa_<n>.npy` (and `beta_d_1.npy`,
the α prior) and `import_share_customs_per_region.npy` (raw customs import share of each
downstream zone, imports over raw-material purchases, strictly inside (0, 1) on the downstream
zones and zero elsewhere; the model reads only these raw shares and sets their level itself;
required with `--import_access=true`, optional and only reported otherwise). No data covariance is needed: Steps 2–4 draw their uncertainty from fake
worlds simulated by the model.

---

## How to run

From the directory containing the repository and the `baseline_<industry>/` folders:

```bash
./SMM_Spatial_Comovement/run.sh aero                                   # n_coef=4, n_tau=4 (one α per segment)
./SMM_Spatial_Comovement/run.sh aero --n_coef=1 --n_rho_inf=20000
./SMM_Spatial_Comovement/run.sh aero --relax_n_lo=true                 # diagnostic
./SMM_Spatial_Comovement/run.sh aero --import_access=true              # ψ_r on the customs shares
./SMM_Spatial_Comovement/run.sh both
```

| Option | Values | Default | Meaning |
|--------|--------|---------|---------|
| `<industry>` | `aero`, `auto`, `car`, `both` | — | economy (`both` runs auto, then aero once auto has finished, in one background chain; one `logs.log` per industry) |
| `--n_coef` | `1`, `4` | `4` | block-4 specification and file suffix: `1` = ln d; `4` = three distance categories, ]0,50], ]50,100], >100 km, against the downstream ZE of the area |
| `--n_tau` | `1` or `n_coef` | `n_coef` | trade costs (`1` = τ = d^α; `n_coef` = one distance elasticity per segment between the category knots, 3 α's, increasing, nesting d^α) |
| `--n_rho_inf` | integer | `10000` | unused (inference now from fake worlds, at the estimation's `N_rho`); kept so old calls parse |
| `--relax_n_lo` | `true`, `false` | `false` | DIAGNOSTIC: N_LO forced to 1 (drops the model's bound) |
| `--import_access` | `true`, `false` | `false` | `false`: ψ ≡ 1, one foreign competitor common to all buyers (the paper's model); the buyers' import shares are a prediction of the domestic supplier pool, compared with the customs shares (untargeted). `true`: ψ_r profiled on the customs shares; outputs in `..._psi_pso/` |

Outputs go to `reporting_<industry>_profiled_aa_gran_kappa[_nlo1][_psi]_pso/` (log in `logs.log`;
stop with `pkill -f 'julia.*main'`). Worker count: `N_WORKERS` (default 50), heap per
worker: `WORKER_HEAP_HINT` (default 2G).

## What it computes

**Imports.** Each upstream sector has one foreign competitor, with a cost common to all
buyers and Fréchet scale Φ^F_s: `Φ_rs = Σ_l T_ls (w τ)^{−θ} + Φ^F_s`. Φ^F_s is the last
column of T (`FOREIGN_COL`) and is profiled with it on the import share
`f̂_s = 1 − domestic_share[s]`, the foreign row of the γ block. γ, the sector shares (block 2)
and the labour share are all shares of TOTAL purchases, imports included, as in the data.
Imported varieties enter the price indices but create no French linkage. The upper bound
of the N_s bisection becomes `N^obs_s / q_s` (q_s = share of varieties France wins for at
least one buyer), and the draw count is sized by `N^obs_s / (1 − f̂_s)` (capped at 2000).
`--n_max=N` (ENV `N_MAX`) replaces the data bound itself: the bisection searches up to
N in every sector (N_s q_s may then exceed N^obs_s, i.e. an observed supplier stands for
several varieties) and the model is simulated on N draws. A sector with
`domestic_share = 1` has no foreign competitor.

**The rest of the world in Ḡ_s(0).** In an importing sector the rest of the world is region
L_s + 1 of the count moment (L_s the sector's French cells). Model:
`Ḡ_s = [Σ_l (1 − q_l)^{N_s} + (1 − q^F_s)^{N_s}] / (L_s + 1)`, q^F_s the share of varieties
the RoW wins for at least one buyer. Data: the IO import share f̂_s > 0 says the RoW
supplies, so the target is `L_s/(L_s + 1) · Ĝ_s(0)` (`G_TARGET`; the French-cell share of
`G_K.csv` is `G_TARGET_FRANCE`). The fake worlds measure Ḡ_s(0) the same way. The count
curve Ḡ_s(K) stays on French cells, as `G_K.csv`.

**Buyers' access to foreign suppliers (`--import_access=true`; default off, ψ ≡ 1).** With
ψ ≡ 1 only Φ^F_s is calibrated (on f̂_s, always solvable) and a buyer's import odds are
`log Φ^F_s − log Φ^dom_rs`: a buyer close to good French suppliers imports less and has a
larger D_r; the customs shares are then an untargeted moment (`report.txt`, `granular_diagnostics`:
correlation and slope of the log-odds). With ψ on, buyer r sees the foreign competitor at scale
`ψ_r Φ^F_s` (its delivered price is `ψ_r^{−1/θ}` times the common foreign bid, from the same
draws), so `Φ_rs = Φ^dom_rs + ψ_r Φ^F_s` and `f_rs = ψ_r Φ^F_s / Φ_rs`. ψ (R_d, last block of
the parameter vector, ψ = 1 for the buyer with the largest sales share) is profiled with
T and Φ^F on each buyer's import share WITHIN ITS PURCHASES FROM IMPORTING SECTORS,
`g_r = Σ_{s: f̂_s>0} ω_sr f_sr / Σ_{s: f̂_s>0} ω_sr` (over total purchases the share is
hump-shaped in ψ_r when a sector does not import, because with ν < 1 cheaper imports move
spending to the non-importing sectors; g_r rises from 0 to 1). The targets are
`Λ(logit IS_r^customs + b)`, Λ the logistic function, with one shift b of the log-odds
re-solved at every Sinkhorn pass so that the buyers' imports add up to the sectors' imports,
`Σ_r X_r^𝓘 g_r^target = Σ_s X_s f̂_s` (X_r^𝓘 the buyer's purchases from importing sectors at
the model's weights); (Φ^F, ψ) are solved exactly at every pass. Only the odds ratios of the customs shares are used;
the targets always lie in (0, 1) (≈ `e^b · IS_r` for small shares, a rescaling of the domestic
share near one). Margins the buyers' and sectors' import shares cannot satisfy jointly make the
profile fail. It is matched exactly, like γ, and
is not in the criterion (the per-buyer fit is in `report.txt` and `granular_diagnostics`).
ψ does not move a buyer's domestic geography conditional on buying in France; it moves the
amplification `D_r = 1 + (1 − ℓ_r) Σ_s s_rs (1 − f_rs)`, the sales of French suppliers per
euro of final demand for r. `test/compare_import_access.jl` tabulates a run against one
without ψ (read with ψ ≡ 1, which is that model exactly).

1. **Step 1** — identity-weighted PSO over `[α ; κ]` on blocks 4–6. At each (α, κ), T and
   the aggregates (χ^L, χ^s, A) are profiled jointly (`profile_ge`): they reproduce the
   area-level sourcing shares and blocks 1–3 (labour share, sector shares, sales shares)
   exactly. N_s by integer bisection on the zero-supplier share. A first stage on the whole
   box, then stages in narrowing boxes → θ̂₁ (`step1/`).
2. **Step 2** — `WORLD_B_W` (1000) fake worlds at θ̂₁: one network of N̂_s varieties with
   i.i.d. draws, its own β, γ, G, π, labour and sector shares; T and the aggregates
   re-profiled on them, N calibrated, β
   simulated with the world's seed; `W = Cov(β_world − β_sim)^{-1}` on block 4 (`step2/`).
   Then the Step-4 inference at θ̂₁ with Step 1's weighting W = I (`step2/inference_world/`).
3. **Step 3** — `[α ; κ]` re-estimated under W on block 4, starting at θ̂₁ (T and the aggregates re-profiled) → θ̂₂ (`step3/`).
4. **Step 4** — `WORLD_B_INF` (500) fake worlds at θ̂₂, the whole chain (profile of T and the aggregates, N, local
   search over α, κ) re-run in each (`step3/inference_world/`): sd, 2.5/97.5% quantiles and
   bias for every parameter, the dispersion of log T, and closed-form counterfactuals (mean sourcing distance, local share at 100/200 km
   under the estimate, equal T, no trade cost).

Steps 2 and 4 end with the **moment sensitivity** (`sensitivity.jl`, `<step>/sensitivity/`):
one-parameter profiles of α, κ and N_s (T and the aggregates re-profiled at each point) and a
Jacobian over the aggregates, α, κ, T and N_s by central differences with common random numbers, on the
estimation draws and `SENS_K` (10) independent draw sets. `SENS=0` skips it.

Post-hoc: the firm-level economy at θ̂₁ and θ̂₂ (`suppliers.parquet` etc.), the input of
the Python `check_against_julia`.

---

## Further reading

- [`documentation/model.md`](documentation/model.md), [`optimizer.md`](documentation/optimizer.md), [`inference.md`](documentation/inference.md) — written for the multi-specification code (`old_version/`); the model and the PSO are unchanged, the inference is described in `CLAUDE.md`.
- [`CLAUDE.md`](CLAUDE.md) — implementation reference, invariants, and changelog.
