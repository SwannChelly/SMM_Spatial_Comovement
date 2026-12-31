"""A minimal but REAL run tree, written to a temporary directory.

It carries exactly the files `parts=("core", "geography")` reads and nothing else -- no
`best_simulated_moments.npy`, no `Sigma_*`, no `jacobian_*`, no `suppliers.parquet` --
which is what makes the specialised loader and the parquet-free reporting path testable
without a run.
"""
import os, tempfile
import numpy as np
import pandas as pd


KAPPA = 0.3          # the density elasticity planted in theta_hat (after alpha)


# Distance of each non-downstream ZE (4..7) to the downstream ZE of its area under
# `category_geometry`: categories ]0,50], ]50,100], >100, ]0,50]; downstream ZE at 12 km.
CATEGORY_DISTANCE = {4: 30.0, 5: 70.0, 6: 160.0, 7: 40.0}
INTERNAL_DISTANCE = 12.0


COUNTRIES = ["BE", "DE"]     # the foreign countries of the fixture (foreign_countries.csv)
THETA_ALPHA_FOREIGN = 0.5    # theta alpha*, the elasticity of the foreign kernel


def build(seed=11, alpha=(0.4,), category_geometry=False, foreign_geography=False):
    """`alpha` is the trade-cost block: one entry (the power law) or 3 segment elasticities
    (binned tau, block-5 specification 4); it is the only thing that sets N_TAU.

    `category_geometry` gives every distance category of block 5 a cell of the estimation
    sample (needed by the knots of binned tau): all 8 ZE are simulated cells, ZE 4..7 are
    controls at CATEGORY_DISTANCE of their area's downstream ZE, the downstream ZE are at
    INTERNAL_DISTANCE of themselves and every other pair at least 250 km apart. The RNG
    stream, the T layout and the observed suppliers are those of the default tree.

    `foreign_geography` gives sector 0 a foreign geography (two countries, COUNTRIES, entering
    at ZE 2 and ZE 3, gamma* = (0.6, 0.4)): its global Phi^F is replaced by T_ps per country.
    Default: every sector imports through ONE global supplier Phi^F_s, as before."""
    alpha = tuple(float(a) for a in alpha)
    S, R, R_D, coef_spec = 3, 8, 4, 4
    n_distance_coef = 3                      # ]0,50], ]50,100], >100 against the downstream ZE
    rng = np.random.default_rng(seed)
    TMP = tempfile.mkdtemp(prefix="parts_gate_")
    inp = os.path.join(TMP, "baseline_test")
    run = os.path.join(TMP, "reporting_test_profiled_aa_gran_kappa_nlo1_pso")
    os.makedirs(inp); os.makedirs(os.path.join(run, "step3"))

    filt = np.zeros((S, R), dtype=int); filt[:, :6] = 1
    rng.uniform(1, 5, (S, 4))   # kept so every later draw of the stream is unchanged
    AA = np.zeros((R, R_D), dtype=int)
    for r in range(R):
        AA[r, r % R_D] = 1
    emp_gamma = np.zeros((S, R)); emp_gamma[:, :6] = rng.uniform(0.05, 0.5, (S, 6))
    emp_gamma[:, 4:6] = 0.0     # columns 4-5: control cells (filter == 1, no observed supplier)
    np.save(f"{inp}/attraction_area_linkages.npy", AA)
    np.save(f"{inp}/emp_gamma_ls.npy", emp_gamma)
    np.save(f"{inp}/input_share.npy", rng.dirichlet(np.ones(S)))
    np.save(f"{inp}/domestic_share.npy", np.full(S, 0.8))
    np.save(f"{inp}/N_downstream_per_region.npy",
            np.array([3, 4, 2, 5] + [0] * (R - R_D), dtype=float))
    # block 5 = [beta_d ; beta_kappa] (the draw is kept so the RNG stream is unchanged)
    # four draws, as when the specification had four bins, so the stream is unchanged
    np.save(f"{inp}/beta_d_{coef_spec}.npy", rng.normal(0, 1, 4)[:n_distance_coef])
    np.save(f"{inp}/beta_kappa_{coef_spec}.npy", np.array([0.4]))
    _D = np.abs(rng.normal(300, 80, (R, R))) + 10.0
    _D = (_D + _D.T) / 2
    if category_geometry:
        _D = np.maximum(_D, 250.0)
        np.fill_diagonal(_D, INTERNAL_DISTANCE)
        for r, distance in CATEGORY_DISTANCE.items():
            _D[r, r % R_D] = _D[r % R_D, r] = distance
        filt[:, :] = 1
    np.save(f"{inp}/distances.npy", _D)            # read by `sourcing_geometry`
    np.save(f"{inp}/filter_N_upstream.npy", filt)
    np.save(f"{inp}/regional_wages.npy", np.ones(R))  # read by the loader's geography part
    pd.DataFrame({"stats": ["epsilon", "labor_share", "reg_coef_cloglog_1"],
                  "value": [-16.0, 0.3, 0.23]}).to_csv(
        f"{inp}/stats.csv", index=False)
    pd.DataFrame({"ze2010": [f"{1000 + r}" for r in range(R)],
                  "X_dr": rng.uniform(1, 9, R),
                  "downstream": [r < R_D for r in range(R)]}).to_csv(f"{inp}/X_dr.csv",
                                                                     index=False)
    pd.DataFrame({"A129": np.repeat(["A", "B", "C"], R),
                  "ze2010": list(range(1000, 1000 + R)) * S}).to_csv(
        f"{inp}/filter_N_upstream.csv", index=False)
    pd.DataFrame({"group": 1, "A129": np.repeat(["A", "B", "C"], 4),
                  "K": list(range(4)) * S, "G": np.tile([0.4, 0.3, 0.2, 0.1], S),
                  "N_supplier_s": np.repeat([20, 24, 30], 4)}).to_csv(f"{inp}/G_K.csv",
                                                                     index=False)
    # cells_ls.csv: n_ls on every simulated cell (T_ls = T_a n_ls^kappa), no RNG draw
    pd.DataFrame([{"A129": "ABC"[s], "ze2010": 1000 + r, "n_ls": 1 + (s + r) % 5,
                   "has_sup": int(emp_gamma[s, r] > 0)}
                  for s in range(S) for r in range(R if category_geometry else 6)]).to_csv(f"{inp}/cells_ls.csv",
                                                               index=False)
    # The foreign block (build_moments): theta alpha*, the countries, gamma*_ps, which sectors
    # have a foreign geography and the entry distances (R, S, P; NaN where gamma* = 0).
    P = len(COUNTRIES)
    pd.DataFrame({"stats": ["theta_alpha_foreign"], "value": [THETA_ALPHA_FOREIGN]}).to_csv(
        f"{inp}/foreign_parameters.csv", index=False)
    pd.DataFrame({"PYOD": COUNTRIES}).to_csv(f"{inp}/foreign_countries.csv", index=False)
    gamma_star = np.zeros((S, P)); geography = np.zeros(S, dtype=int)
    entry_distance = np.full((R, S, P), np.nan)
    if foreign_geography:
        gamma_star[0] = [0.6, 0.4]; geography[0] = 1
        for p, entry_zone in enumerate((2, 3)):
            entry_distance[:, 0, p] = _D[entry_zone, :]
    np.save(f"{inp}/gamma_ps.npy", gamma_star)
    np.save(f"{inp}/foreign_geography_sector.npy", geography)
    np.save(f"{inp}/entry_distance.npy", entry_distance)
    np.save(f"{run}/n_reg_coef.npy", np.array(coef_spec))
    np.save(f"{run}/n_tau.npy", np.array(len(alpha)))

    n_T = 0
    aa_of_ze = AA.argmax(axis=1)
    sup_cells = (filt == 1) & (emp_gamma > 0)
    AA_ACTIVE = np.zeros((S, R_D), dtype=bool)
    for s in range(S):
        AA_ACTIVE[s, aa_of_ze[sup_cells[s]]] = True
    # T block in Julia's layout: per sector its active areas, then Phi^F_s (every sector
    # imports here, domestic_share = 0.8) or, with a foreign geography, T_ps per country,
    # s-major. The area values are drawn exactly as before the foreign column existed and
    # the foreign scales from their own streams.
    n_T = int(AA_ACTIVE.sum())
    head = np.concatenate([[0.31], rng.uniform(.2, .5, S), rng.uniform(.8, 1.2, R_D),
                           list(alpha), [KAPPA]])
    T_area = np.zeros((S, R_D)); T_area[AA_ACTIVE] = rng.lognormal(0, .3, n_T)
    phi_f = np.random.default_rng(99).lognormal(-1, .3, S)
    T_country = np.random.default_rng(98).lognormal(-1, .3, (S, P))
    T_blk = [np.append(T_area[s, AA_ACTIVE[s]], T_country[s, gamma_star[s] > 0] if geography[s] else [phi_f[s]])
             for s in range(S) if AA_ACTIVE[s].any()]
    theta_hat = np.concatenate([head] + T_blk)
    np.save(f"{run}/step3/best_parameters_list.npy", theta_hat[:, None])
    np.save(f"{run}/step3/post_hoc_N_hat.npy", np.array([4, 7, 5]))

    KW = dict(base=TMP, regression="cloglog", profile_T=True, ca_level="aa", granular=True,
              relax_n_lo=True, optimizer="pso")
    return TMP, KW


KW_TEMPLATE = dict(profile_T=True, ca_level="aa", granular=True,
                   relax_n_lo=True, optimizer="pso")
