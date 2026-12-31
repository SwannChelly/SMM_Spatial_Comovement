# Python reporting archived on 2026-12-31

What the current paper does not use, taken out of the root reporting (branch
`restructuration_decembre`) and kept here so it can still be run.

| File | Content |
|------|---------|
| `tests_counterfactuals_archived.ipynb` | The tests of `tests_counterfactuals.ipynb` whose outputs the paper does not use: 3 bis (alignment covariance), 4 (which force keeps the euro close), 5 (where the response lands: barycentre, incidence), 7 (finite variety count against the continuum), 8 (suppliers' customer portfolios) and the whole comparative-advantage section (tests 1–6 and the summary table). The setup cells are those of the root notebook. Stored outputs kept. |
| `model_report_sensitivity_archived.ipynb` | The "Moment sensitivity" section of `model_report.ipynb`: the one-parameter profiles (Figure D.1 at the estimate) and the common-random-numbers Jacobian (triptych, identification map, channel elasticities). The identification profiles of (α, κ) at three values of the other elasticity stay in `model_report.ipynb`. |
| `analysis.ipynb` | The legacy notebook of the continuum ZE model (Jacobian and variance-covariance analysis), moved from the root. Not maintained. |
| `utils.py`, `report_lib.py`, `diffusion_lib.py`, `granular_lib.py` | The four libraries frozen at commit `27f57e5` (main, 2026-12-31). The root copies no longer carry the functions these notebooks call. One change: `utils._theta_from_julia` reads `load_parameters.jl` two folders up (the root one), not `old_version/load_parameters.jl`. |
| `test/` | The Python gates that exercise the archived functions, run against the frozen libraries: `test_alignment_covariance.py`, `test_portfolio_similarity.py`, and the full versions (as of `27f57e5`) of `test_analysis_granular.py`, `test_analysis_granular_sections.py`, `test_binned_tau.py`, `test_concentration_identity.py`, `test_modules.py`. All pass (`python3 test/<file>` from this folder). |

**Running a notebook.** Open it from this folder: `import utils` then finds the frozen
copy, and the run trees and `reporting_combined/` are three levels up (`base="../../.."`,
`out_folder = "../../../reporting_combined"`, set in the Constants cell).

**Julia** still writes what the archived sensitivity section reads
(`<step>/sensitivity/jacobian.npz`, `profile_<p>.npz`, `profiles_index.txt`); the root
loader now reads only the identification profiles there.

**To restore a function** in the root libraries, copy it from the frozen file together
with the helpers it calls (all of them are in the same four files).
