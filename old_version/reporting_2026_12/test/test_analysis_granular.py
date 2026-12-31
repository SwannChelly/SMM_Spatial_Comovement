"""
Gate for the granular / attraction-area Python reporting (`utils.py` + `report_lib.py`,
the library behind `model_report.ipynb`).

Standalone and data-free: it writes a SYNTHETIC baseline + reporting tree with the
exact file layout `main.jl --granular=true --ca_level=aa` produces, then executes the
NOTEBOOK'S OWN code cells against it and checks the objects the reporting depends on —
the attraction-area mapping and names, the AA-level gamma aggregation and its s-major
flattening, MOMENT_MASK, the block split of `best_simulated_moments.npy`, the mu_1 /
mu_2 folder routing, the beta -> gamma -> G standard-error split, the search table
and the over-identification test, and the LaTeX table's contents.

    python3 test/test_analysis_granular.py

Runs every gate, prints PASS/FAIL per gate and exits non-zero if any failed.
Print-only otherwise; nothing in the estimation pipeline is touched.
"""
import contextlib, io, json, os, shutil, sys, tempfile, warnings

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
import statsmodels.api as sm
import pyfixest as pf

RNG = np.random.default_rng(20260805)



S, R, R_D = 4, 12, 3          # sectors, ZE, downstream regions (= n_AA)
N_REG = 3          # distance coefficients: ]0,50], ]50,100], >100 against the downstream ZE
COEF_SPEC = 4      # block-5 specification, the suffix of the input files
N_STAGES = 3


def build_synthetic_tree(ROOT):
    """
    Write TWO synthetic industries and return the expectations for the first.

    Two, because the reporting table is joint (aero + auto in the real notebook) and
    the two industries have DIFFERENT sector sets — the "---" path of the table is
    only exercised when the sector codes do not coincide.
    """
    exp = _build_industry(ROOT, "test", [f"C{10 + s}A" for s in range(S)])
    exp["second"] = _build_industry(ROOT, "test2", [f"C{20 + s}A" for s in range(S)])
    with open(os.path.join(ROOT, "expected.json"), "w") as f:
        json.dump(exp, f)
    return exp


def _build_industry(ROOT, industry, sectors):
    """Write one industry's baseline + reporting tree; return its expectations."""
    BASE = os.path.join(ROOT, f"baseline_{industry}")
    RUN = os.path.join(ROOT, f"reporting_{industry}_profiled_aa_gran_kappa_nlo1_pso")
    for p in (BASE, RUN, f"{RUN}/step1", f"{RUN}/step2", f"{RUN}/step2/inference_world",
              f"{RUN}/step3", f"{RUN}/step3/inference_world"):
        os.makedirs(p, exist_ok=True)

    ze = [f"{100 + i:04d}" for i in range(R)]

    # ---- geography: downstream regions are ZE 0, 5, 9 (sorted index order) ----
    down_idx = np.array([0, 5, 9])
    N_downstream = np.zeros(R)
    N_downstream[down_idx] = [3.0, 5.0, 2.0]

    aa_of_ze = np.array([0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 0, 1])   # each ZE -> one AA
    AA_link = np.zeros((R, R_D), dtype=np.int64)
    AA_link[np.arange(R), aa_of_ze] = 1

    # ---- filter / trade: sector 3 has an EMPTY attraction area (AA 2) ---------
    filter_N = np.zeros((S, R), dtype=np.int64)
    supp_mask = np.zeros((S, R), dtype=bool)          # observed supplier cells
    for s in range(S):
        keep = RNG.random(R) < 0.75
        keep[aa_of_ze == 0] = True                      # AA 0 always populated
        if s == 3:
            keep[aa_of_ze == 2] = False                 # AA 2 inactive in sector 3
        filter_N[s, keep] = 1
        supp = keep & (RNG.random(R) < 0.8)
        supp[np.flatnonzero(keep)[0]] = True            # at least one supplier
        supp_mask[s] = supp
        RNG.uniform(1.0, 10.0, supp.sum())             # kept so the RNG stream is unchanged
    # control cells: filter == 1 but gamma == 0 (goods under :aa, zero observed gamma)

    domestic_share = RNG.uniform(0.55, 0.9, S)
    emp_gamma_ls = np.zeros((S, R))
    for s in range(S):
        supp = supp_mask[s]
        w = RNG.uniform(0.2, 1.0, supp.sum())
        emp_gamma_ls[s, supp] = w / w.sum() * domestic_share[s]

    agg_industry_share = RNG.dirichlet(np.ones(S) * 3)
    agg_labor_share = 0.42
    epsilon = -2.5

    X_dr = pd.DataFrame({
        "ze2010": ze,
        "X_dr": np.where(N_downstream > 0, RNG.uniform(50, 500, R), 0.0),
        "downstream": N_downstream > 0,
        "downstream_region": N_downstream > 0,
    })
    X_dr["ze2010_downstream"] = np.where(X_dr["downstream"], X_dr["ze2010"], "")
    X_dr.to_csv(f"{BASE}/X_dr.csv", index=False)

    pd.DataFrame({"stats": ["epsilon", "labor_share", "reg_coef_cloglog_1"],
                  "value": [epsilon, agg_labor_share, 0.23]}
                 ).to_csv(f"{BASE}/stats.csv", index=False)

    pd.DataFrame([{"A129": sectors[s], "ze2010": int(ze[r])}
                  for s in range(S) for r in range(R)]
                 ).to_csv(f"{BASE}/filter_N_upstream.csv", index=False)

    np.save(f"{BASE}/input_share.npy", agg_industry_share)
    np.save(f"{BASE}/emp_gamma_ls.npy", emp_gamma_ls)
    np.save(f"{BASE}/filter_N_upstream.npy", filter_N)
    np.save(f"{BASE}/domestic_share.npy", domestic_share)
    # The foreign block with NO country (P = 0): every importing sector keeps one global
    # supplier Phi^F_s, so the T layout is areas + the global column.
    pd.DataFrame({"stats": ["theta_alpha_foreign"], "value": [0.5]}).to_csv(
        f"{BASE}/foreign_parameters.csv", index=False)
    pd.DataFrame({"PYOD": pd.Series([], dtype=str)}).to_csv(f"{BASE}/foreign_countries.csv", index=False)
    np.save(f"{BASE}/gamma_ps.npy", np.zeros((S, 0)))
    np.save(f"{BASE}/foreign_geography_sector.npy", np.zeros(S, dtype=int))
    np.save(f"{BASE}/entry_distance.npy", np.zeros((R, S, 0)))
    np.save(f"{BASE}/N_downstream_per_region.npy", N_downstream)
    np.save(f"{BASE}/attraction_area_linkages.npy", AA_link)
    # distances: the nearest downstream region of every ZE is its attraction area (as
    # load_parameters.jl asserts), at distances spread over the distance categories; a
    # downstream ZE is at 8 km from itself, the reference category. Own stream, so RNG
    # is not consumed.
    _near = np.array([8, 12, 60, 110, 160, 8, 30, 260, 75, 8, 40, 180], float)
    _D = 400.0 + np.random.default_rng(5).uniform(0, 100, (R, R))
    _D = (_D + _D.T) / 2
    np.fill_diagonal(_D, 0.0)
    for _l in range(R):
        _j = down_idx[aa_of_ze[_l]]
        _D[_l, _j] = _D[_j, _l] = _near[_l]
    np.save(f"{BASE}/distances.npy", _D)
    # block 5 = [beta_d (N_REG) ; beta_kappa (1)], two files as the data notebook writes
    reg_coef_emp = np.array([-0.35, -0.62, -0.81, 0.48])
    np.save(f"{BASE}/beta_d_{COEF_SPEC}.npy", reg_coef_emp[:N_REG])
    np.save(f"{BASE}/beta_kappa_{COEF_SPEC}.npy", reg_coef_emp[N_REG:])
    # data covariance of block 5 (cluster-robust in the data notebook); first industry
    # only, so the second exercises the no-file path. Deterministic: RNG is not consumed.
    reg_coef_se = np.array([0.08, 0.10, 0.12, 0.05])
    reg_coef_cov = 0.3 * np.outer(reg_coef_se, reg_coef_se) + 0.7 * np.diag(reg_coef_se ** 2)
    if industry == "test":
        np.save(f"{BASE}/beta_cov_{COEF_SPEC}.npy", reg_coef_cov)

    # ---- G_K.csv --------------------------------------------------------------
    # As the data pipeline writes it (`t_G`): G = Pr(K_ls == K), the pmf, and G_cs
    # its cumulative sum. K = 0 is the targeted moment, K >= 1 the untargeted shape.
    G_target = np.array([0.30, 0.45, 0.20, 0.55])
    N_sup = np.array([40, 26, 51, 18])
    K_ROWS = 4
    # decreasing in K in some sectors, which a CDF could not be
    G_pmf_true = G_target[:, None] * np.array([1.0, 0.8, 0.5, 0.25])[None, :] \
        + np.array([0.0, 0.10, 0.05, 0.02])[None, :]
    G_curve_emp = G_pmf_true
    rows = []
    for s in range(S):
        for k in range(K_ROWS):
            # Real column layout: group, A129, G, K, N_supplier_s — `G` is the value
            # column, G = Pr(K_ls <= K), and the K = 0 row is the targeted moment.
            rows.append({"group": s + 1, "A129": sectors[s], "G": G_curve_emp[s, k],
                         "G_cs": G_curve_emp[s, :k + 1].sum(),
                         "K": k, "N_supplier_s": N_sup[s]})
    pd.DataFrame(rows).to_csv(f"{BASE}/G_K.csv", index=False)

    # No G_K_var.csv: the empirical G carries no interval and the file is not read.
    G_pmf_emp = G_curve_emp

    # ---- the model-side structures the loader must rebuild ---------------------
    supplier = (filter_N == 1) & (emp_gamma_ls > 0)
    AA_ACTIVE = np.zeros((S, R_D), dtype=bool)
    for s in range(S):
        AA_ACTIVE[s, aa_of_ze[supplier[s]]] = True
    CELL_MASK = (filter_N == 1) & AA_ACTIVE[:, aa_of_ze]

    emp_gamma_aa = np.zeros((S, R_D))
    for s in range(S):
        np.add.at(emp_gamma_aa[s], aa_of_ze[CELL_MASK[s]], emp_gamma_ls[s][CELL_MASK[s]])

    T_REF = np.full(S, -1)
    for s in range(S):
        act = np.flatnonzero(AA_ACTIVE[s])
        T_REF[s] = act[np.argmax(emp_gamma_aa[s, act])]

    # the foreign competitor (load_parameters.jl): f_s = 1 - domestic_share, a last T
    # column Phi^F_s and a foreign row of the gamma block for every importing sector
    foreign_share = 1.0 - domestic_share
    FOREIGN_ACTIVE = (foreign_share > 1e-12) & AA_ACTIVE.any(axis=1)
    T_ACTIVE = np.hstack([AA_ACTIVE, FOREIGN_ACTIVE[:, None]])

    # cells_ls.csv: n_ls (establishments) and has_sup on every simulated cell
    N_LS = RNG.integers(1, 40, (S, R))
    N_SUPPLIERS = np.where(emp_gamma_ls > 0, 1 + np.random.default_rng(5).poisson(2, (S, R)), 0)   # own stream
    pd.DataFrame([{"A129": sectors[s], "ze2010": int(ze[r]), "n_ls": int(N_LS[s, r]),
                   "K_ls": int(N_SUPPLIERS[s, r]), "has_sup": int(emp_gamma_ls[s, r] > 0)}
                  for s in range(S) for r in range(R) if CELL_MASK[s, r]]
                 ).to_csv(f"{BASE}/cells_ls.csv", index=False)

    emp_pi_r = X_dr["X_dr"].values[N_downstream != 0]
    emp_pi_r = emp_pi_r / emp_pi_r.sum()

    # ---- the SIMULATED moment vector, with a KNOWN answer ---------------------
    # gamma: per sector, a simulated import share f_s near the target and an active-only
    # split of 1 - f_s over the areas -> the reconstruction on total purchases
    # gamma_ref = 1 - f_s - sum_{a != ref}  must return sim[s, ref] exactly.
    sim_foreign = np.where(FOREIGN_ACTIVE, foreign_share * RNG.uniform(0.9, 1.1, S), 0.0)
    sim_gamma_aa = np.zeros((S, R_D))
    for s in range(S):
        act = np.flatnonzero(AA_ACTIVE[s])
        w = RNG.uniform(0.3, 1.0, act.size)
        sim_gamma_aa[s, act] = w / w.sum() * (1.0 - sim_foreign[s])

    sim_labor = np.array([agg_labor_share * 1.05])
    sim_industry = agg_industry_share * RNG.uniform(0.9, 1.1, S)
    sim_pi = emp_pi_r * RNG.uniform(0.9, 1.1, R_D)
    sim_reg = reg_coef_emp * RNG.uniform(0.8, 1.2, N_REG + 1)
    # The count moment is not free: it is `mean_l C(m-k_l, n)/C(m, n)` at the profiled
    # N_hat_s, over the cells of sector s. The reporting rebuilds the curve from the
    # `q_hat` / `N_hat` the diagnostics npz carries, so the synthetic tree has to be
    # self-consistent the way a real run is — plant the win counts first and DERIVE
    # block 6 from them, or the K = 0 identity has nothing to gate.
    N_HAT = np.array([12, 7, 21, 4])
    N_RHO = max(100, int(N_sup.max()))              # load_parameters.jl's rule
    K_COUNTS = RNG.integers(0, 30, int(CELL_MASK.sum()))
    q_hat_plant = K_COUNTS / N_RHO
    _lg = np.concatenate([[0.0], np.cumsum(np.log(np.arange(1, N_RHO + 1, dtype=float)))])

    def _lb(a, b):
        return _lg[a] - _lg[b] - _lg[a - b]

    def _gbar0(kk, n):
        out = np.zeros(np.shape(kk), float)
        ok = n <= N_RHO - kk
        out[ok] = np.exp(_lb(N_RHO - kk[ok], n) - _lb(N_RHO, n))
        return out

    _cell_s = np.flatnonzero(CELL_MASK.ravel(order="F")) % S
    sim_G0_france = np.array([_gbar0(K_COUNTS[_cell_s == s], int(N_HAT[s])).mean()
                              for s in range(S)])
    # Block 6 is the share of FRENCH cells without a supplier (model_CP.jl `gbar_sector`),
    # and its target is G_K.csv at K = 0 as is.
    sim_G0 = sim_G0_france

    final = np.concatenate([sim_labor, sim_industry, sim_pi,
                            np.hstack([sim_gamma_aa, sim_foreign[:, None]]).ravel(), sim_reg, sim_G0])
    stages = np.column_stack([final * (0.7 + 0.15 * k) for k in range(N_STAGES - 1)] + [final])
    np.save(f"{RUN}/step1/best_simulated_moments.npy", stages * 0.95)
    np.save(f"{RUN}/step3/best_simulated_moments.npy", stages)
    for st in ("step1", "step3"):
        with open(f"{RUN}/{st}/moment_blocks.txt", "w") as f:
            f.write("labor\nindustry\npi_r\ngamma_ls\nreg_coef\nG0\n")
    n_par = 1 + S + R_D + 1 + 1 + int(T_ACTIVE.sum())       # ... alpha | kappa | T (+ Phi^F)
    PAR = {st: RNG.random((n_par, N_STAGES)) + 0.1 for st in ("step1", "step3")}
    search_rng = np.random.default_rng(17)                  # own stream: RNG's draws are unchanged
    for st in PAR:
        np.save(f"{RUN}/{st}/best_parameters_list.npy", PAR[st])
        np.savez(f"{RUN}/{st}/search_history.npz", pretest_x=search_rng.random((50, 2)),
                 pretest_loss=np.append(np.inf, 1 + search_rng.random(49)),
                 local_x=search_rng.random((10, 2)), local_loss=0.5 + search_rng.random(10),
                 evaluations=np.array([400.0]))

    np.save(f"{RUN}/n_reg_coef.npy", np.array(COEF_SPEC))
    np.save(f"{RUN}/n_tau.npy", np.array(1))

    gam_free = T_ACTIVE.copy()                              # areas + foreign, minus references
    for s in range(S):
        gam_free[s, T_REF[s]] = False
    n_gb = N_REG + 1 + int(gam_free.sum()) + S
    n_mom_kept = 1 + (S - 1) + (R_D - 1) + N_REG + 1 + int(gam_free.sum()) + S

    for st in ("step1", "step2", "step3"):
        np.savez(f"{RUN}/{st}/granular_diagnostics.npz",
                 N_hat=N_HAT.astype(float),
                 N_LO=np.array([14.0, 9.0, 17.0, 6.0]),
                 N_HI=N_sup.astype(float),
                 clamped=np.array([0.0, 0.0, 0.0, -1.0]),
                 G0_fit=sim_G0, G0_target=G_target,
                 n_draw=np.array([float(N_RHO)]),
                 N_count=np.array([690.0, 120.0, 55.0, 33.0]),
                 q_hat=q_hat_plant, EK=RNG.uniform(0.1, 3, S),
                 reg_coef_model=sim_reg, reg_coef_sd_reps=np.abs(sim_reg) * 0.1,
                 reg_coef_expected=sim_reg * 1.01, reg_fail=np.array([0.0]))

    # ---- Step 2: the fake-world residuals and the weighting of block 5 -------
    B_W, k4 = 300, N_REG + 1
    L4 = RNG.normal(size=(k4, k4)) * 0.05
    e = RNG.normal(size=(B_W, k4)) @ L4.T + 0.01        # a planted non-zero mean
    beta_sim_w = sim_reg[None, :] * 0.95 + RNG.normal(size=(B_W, k4)) * 0.01
    Omega_w = np.cov(e, rowvar=False)
    np.savez(f"{RUN}/step2/world_residuals.npz", e=e, beta_world=beta_sim_w + e,
             beta_sim=beta_sim_w, N_hat_world=np.tile(N_HAT, (B_W, 1)).astype(float),
             N_hat=N_HAT.astype(float), e_data=reg_coef_emp - sim_reg * 0.95,
             G_world=np.clip(G_target[None, :] + RNG.normal(0, 0.03, (B_W, S)), 0, 1))
    np.save(f"{RUN}/step2/Omega_world.npy", Omega_w)
    np.save(f"{RUN}/step2/W_world.npy", np.linalg.inv(Omega_w))

    # ---- inference from fake worlds: step2 (theta_1, W = I) and step3 (theta_2) ----
    t_lbl = [(f"PhiF[{sectors[s]}]" if a == R_D else f"T[{sectors[s]}-AA{ze[down_idx[a]]}]")
             for s in range(S) for a in range(R_D + 1) if T_ACTIVE[s, a]]
    w_lbl = (["alpha[1]", "kappa"] + [f"N_s[{x}]" for x in sectors] + t_lbl
             + [f"A[{i + 1}]" for i in range(R_D)])
    B_I = 200
    W_DRAWS = {}
    for st, scale in (("step2", 1.0), ("step3", 0.6)):
        bp = PAR["step1" if st == "step2" else "step3"][:, -1]
        est = np.concatenate([[bp[1 + S + R_D], bp[2 + S + R_D]], N_HAT.astype(float),
                              RNG.uniform(0.5, 2.0, len(t_lbl)), RNG.uniform(0.8, 1.2, R_D)])
        P = est[None, :] * (1.0 + scale * 0.1 * RNG.normal(size=(B_I, est.size)))
        P[:, 2:2 + S] = np.maximum(1, np.rint(N_HAT[None, :] + scale *
                                              RNG.normal(0, 2, (B_I, S))))
        P[:5, 2 + S] = np.nan                           # an area empty in five worlds
        np.savez(f"{RUN}/{st}/inference_world/world_inference_draws.npz", params=P,
                 estimate=est, disp_logT=RNG.random((B_I, S)),
                 counterfactuals=RNG.random((B_I, 18)), counterfactuals_est=RNG.random(18),
                 loss=RNG.random(B_I), iters=np.full(B_I, 40.0),
                 thetas=RNG.random((B_I, n_par)))
        with open(f"{RUN}/{st}/inference_world/world_inference_labels.txt", "w") as f:
            f.write("\n".join(w_lbl) + "\n")
        W_DRAWS[st] = (P.tolist(), est.tolist())

    # ---- moment_intervals.jl: each world's moments, observed and predicted at its estimate ----
    # Own stream, so that the other draws are unchanged.
    interval_rng = np.random.default_rng(99)
    beta_predicted = sim_reg[None, :] + interval_rng.normal(0, 0.02, (B_I, k4))
    count_predicted = interval_rng.dirichlet(np.ones(5), (B_I, S))[:, :, :4]
    purchases_predicted = interval_rng.uniform(0.5, 1.5, (B_I, R))
    np.savez(f"{RUN}/step3/inference_world/moment_intervals.npz",
             beta_predicted=beta_predicted, beta_world=beta_predicted + interval_rng.normal(0, 0.03, (B_I, k4)),
             count_predicted=count_predicted, count_world=count_predicted + interval_rng.normal(0, 0.05, (B_I, S, 4)),
             purchases_predicted=purchases_predicted,
             purchases_world=purchases_predicted * interval_rng.uniform(0.8, 1.2, (B_I, R)),
             purchases_estimate=np.ones(R), theta_hat=PAR["step3"][:, -1], count_K=np.arange(4))

    # ---- sensitivity.jl: the CRN Jacobian and two profiles, at theta_hat_2 ------
    SD = f"{RUN}/step3/sensitivity"
    os.makedirs(SD, exist_ok=True)
    s_lbl = (["chi_L"] + [f"chi_s[{x}]" for x in sectors[1:]]
             + [f"A[{ze[down_idx[a]]}]" for a in range(1, R_D)]
             + [f"T[{x}]" for x in range(int(gam_free.sum()))] + ["alpha", "kappa"] + [f"N_s[{x}]" for x in sectors])
    s_kind = ([1.0] * (1 + (S - 1) + (R_D - 1)) + [4.0] * int(gam_free.sum()) + [2.0, 3.0]
              + [5.0] * S)
    K_S = 4
    Jd = RNG.normal(size=(K_S, n_mom_kept, len(s_lbl)))
    Jd[:, :, -S:] = 0.0
    Jd[:, -S:, -S:] = -0.01 * np.eye(S)[None]                  # N_s moves its own G0 only
    m_base = RNG.uniform(0.1, 1.0, n_mom_kept)
    s_theta = np.concatenate([RNG.uniform(0.2, 2.0, len(s_lbl) - S - 0), N_HAT.astype(float)])[:len(s_lbl)]
    np.savez(f"{SD}/jacobian.npz", J=Jd.mean(0), J_sd=Jd.std(0, ddof=1), J_est=Jd[0],
             J_draws=Jd, m_base=m_base, m_base_draws=np.tile(m_base, (K_S, 1)),
             theta=s_theta, N_base=N_HAT.astype(float), h=np.array([0.02]),
             K=np.array([float(K_S)]), kind=np.array(s_kind))
    with open(f"{SD}/jacobian_param_labels.txt", "w") as f:
        f.write("\n".join(s_lbl) + "\n")
    with open(f"{SD}/jacobian_moment_labels.txt", "w") as f:      # MOMENT_LABELS of load_parameters.jl
        f.write("\n".join(["labor"] + [f"chi_s[{x}]" for x in sectors[1:]]
                          + [f"pi_r[{ze[i]}]" for i in down_idx[1:]]
                          + [f"f_foreign[{sectors[s]}]" if a == R_D else f"gamma[{sectors[s]}-AA{ze[down_idx[a]]}]"
                             for s in range(S) for a in range(R_D + 1) if gam_free[s, a]]
                          + ["beta_d[]0,50]]", "beta_d[]50,100]]", "beta_d[>100]", "beta_kappa"]
                          + [f"G0[{x}]" for x in sectors]) + "\n")
    off_reg = 1 + (S - 1) + (R_D - 1) + int(gam_free.sum())
    grid_a = 0.3 * 2.0 ** np.linspace(-1, 1, 7)
    tg_a = np.arange(off_reg, off_reg + N_REG)
    ma = np.tile(m_base, (7, 1)); ma[:, tg_a] = -grid_a[:, None] * 2.0     # decreasing in alpha
    grid_n = np.arange(N_HAT[0] - 3, N_HAT[0] + 4, dtype=float)
    mn = np.tile(m_base, (7, 1)); mn[:, n_mom_kept - S] = 0.9 ** grid_n
    emp_masked = RNG.uniform(0, 1, n_mom_kept)
    for fn, grid, M, est, tg, kd in (("profile_alpha.npz", grid_a, ma, 0.3, tg_a, 2.0),
                                     (f"profile_N_s_{sectors[0]}_.npz", grid_n, mn,
                                      float(N_HAT[0]), np.array([n_mom_kept - S]), 5.0)):
        np.savez(f"{SD}/{fn}", grid=grid, m_est=M, m_mean=M + 0.01, m_sd=np.full_like(M, 0.02),
                 N_est=np.tile(N_HAT, (7, 1)).astype(float), converged=np.ones(7),
                 estimate=np.array([est]), targets=(tg + 1).astype(float), data=emp_masked,
                 kind=np.array([kd]))
    with open(f"{SD}/profiles_index.txt", "w") as f:
        f.write(f"alpha\tprofile_alpha.npz\nN_s[{sectors[0]}]\tprofile_N_s_{sectors[0]}_.npz\n")
    # identification profiles: planted linear curves whose crossing with the data is known.
    # alpha: m = data - 2 (alpha - 0.3) + 0.1 (o - 1) crosses at 0.3 + 0.05 (o - 1), kappa at (0.4, 0.5, 0.6);
    # kappa: m = data + (kappa - 0.5) - 0.02 (o - 1) crosses at 0.5 + 0.02 (o - 1), alpha at (0.2, 0.3, 0.4).
    grid_k = 0.5 + np.linspace(-0.5, 0.5, 7)
    for fn, grid, slope, est, shift, tg, others, other_kind in (
            ("identification_alpha.npz", grid_a, -2.0, 0.3, 0.1, tg_a, [0.4, 0.5, 0.6], 3.0),
            ("identification_kappa.npz", grid_k, 1.0, 0.5, -0.02, np.array([off_reg + N_REG]), [0.2, 0.3, 0.4], 2.0)):
        curves = np.tile(m_base, (3, 7, 1))
        for o in range(3):
            curves[o][:, tg] = emp_masked[tg][None, :] + slope * (grid - est)[:, None] + shift * (o - 1)
        np.savez(f"{SD}/{fn}", grid=grid, other_values=np.array(others)[:, None], other_kind=np.array([other_kind]),
                 m_est=curves, N_est=np.tile(N_HAT.astype(float), (3, 7, 1)), converged=np.ones((3, 7)),
                 estimate=np.array([est]), targets=(tg + 1).astype(float), data=emp_masked,
                 quantiles=np.array([0.025, 0.975]), n_worlds=np.array([float(B_I)]), theta_hat=PAR["step3"][:, -1])
    with open(f"{SD}/identification_index.txt", "w") as f:
        f.write("alpha\tidentification_alpha.npz\nkappa\tidentification_kappa.npz\n")

    # ---- the expectations the test checks against ----------------------------
    expected = {
        "S": S, "R": R, "n_AA": R_D, "n_coef": N_REG, "n_gb": n_gb,
        "G_curve_emp": G_curve_emp.tolist(), "K_rows": list(range(K_ROWS)),
        "G_pmf_emp": G_pmf_emp.tolist(),
        "world_e": e.tolist(), "world_labels": w_lbl, "world_draws": W_DRAWS,
        "q_hat": q_hat_plant.tolist(), "N_LS": N_LS.tolist(),
        "sens_labels": s_lbl, "sens_K": K_S, "sens_Jd": Jd.tolist(), "sens_m": m_base.tolist(),
        "sens_theta": s_theta.tolist(), "sens_kind": s_kind, "n_gb4": N_REG + 1,
        "N_hat": N_HAT.tolist(), "n_rho": N_RHO,
        "aa_names": [ze[i] for i in down_idx],
        "sector_names": sectors,
        "aa_of_ze": aa_of_ze.tolist(),
        "AA_ACTIVE": AA_ACTIVE.tolist(),
        "T_ACTIVE": T_ACTIVE.tolist(),
        "foreign_share": foreign_share.tolist(),
        "sim_foreign": sim_foreign.tolist(),
        "n_gamma_area_kept": int(gam_free[:, :R_D].sum()),
        "CELL_MASK": CELL_MASK.tolist(),
        "T_REF_AA": T_REF.tolist(),
        "emp_gamma_aa": emp_gamma_aa.tolist(),
        "sim_gamma_aa": sim_gamma_aa.tolist(),
        "emp_pi_r": emp_pi_r.tolist(),
        "reg_coef": reg_coef_emp.tolist(),
        "G_target": G_target.tolist(),
        "sim_G0_france": sim_G0_france.tolist(),
        "N_supplier_s": N_sup.astype(float).tolist(),
        "sim_final": {"labor": sim_labor.tolist(), "industry": sim_industry.tolist(),
                      "pi": sim_pi.tolist(), "reg": sim_reg.tolist(), "G0": sim_G0.tolist()},
        "domestic_share": domestic_share.tolist(),
        "agg_labor_share": agg_labor_share,
        "n_gamma_kept": int(gam_free.sum()),
        "industry": industry,
        "n_mom_kept": n_mom_kept,
        "ze": ze,
    }
    print(f"synthetic {industry}: {ROOT}  (S={S}, R={R}, n_AA={R_D}, n_gb={n_gb}, gamma kept={int(gam_free.sum())})")
    return expected


def run_checks(ns, ROOT, exp):
    ok, fail = [], []

    def check(name, cond, detail=""):
        (ok if cond else fail).append(name)
        print(("  PASS  " if cond else "  FAIL  ") + name + (f"   {detail}" if detail and not cond else ""))

    def close(a, b, tol=1e-12):
        return np.allclose(np.asarray(a, float), np.asarray(b, float), rtol=0, atol=tol)

    print("\n=== 1. loader: structure ===")
    d2 = ns["load_granular_data"]("test", mu=2, base=ROOT, regression="cloglog")
    check("run folder resolved", d2["folder"].name == "reporting_test_profiled_aa_gran_kappa_nlo1_pso")
    check("S / R / n_AA", (d2["S"], d2["R"], d2["n_AA"]) == (exp["S"], exp["R"], exp["n_AA"]))
    check("attraction-area names from X_dr.query('downstream').ze2010_downstream",
          d2["aa_names"] == exp["aa_names"], f'{d2["aa_names"]} vs {exp["aa_names"]}')
    check("sector names (sorted A129)", d2["sector_names"] == exp["sector_names"])
    check("aa_of_ze", list(d2["aa_of_ze"]) == exp["aa_of_ze"])
    check("AA_ACTIVE", (d2["AA_ACTIVE"] == np.array(exp["AA_ACTIVE"])).all())
    check("CELL_MASK", (d2["CELL_MASK"] == np.array(exp["CELL_MASK"])).all())
    check("reference AA per sector", list(d2["T_REF_AA"]) == exp["T_REF_AA"])

    print("\n=== 2. empirical moments ===")
    check("gamma aggregated to attraction areas",
          close(d2["empirical_moments_dict"]["gamma_aa"], exp["emp_gamma_aa"]))
    check("gamma rows sum to the domestic share (active cells only)",
          close(np.array(exp["emp_gamma_aa"]).sum(1), exp["domestic_share"], 1e-12))
    check("pi_r", close(d2["empirical_moments_dict"]["emp_pi_r"], exp["emp_pi_r"]))
    check("reg_coef target", close(d2["empirical_moments_dict"]["reg_coef"], exp["reg_coef"]))
    check("G0 target = G_K.csv at K = 0 as is (French regions only, no RoW region)",
          close(d2["empirical_moments_dict"]["G0"], exp["G_target"])
          and close(d2["G_target"], exp["G_target"])
          and not any(k in d2 for k in ("row_in_G", "G_target_france", "n_cells_s")))
    check("labor share", close(d2["empirical_moments_dict"]["agg_labor_share"],
                               [exp["agg_labor_share"]]))

    print("\n=== 2b. Gbar_s(0): the figure against Julia's own reporting ===")
    # Four writings of the same moment: G_K.csv and `G0_target` on the empirical side,
    # block 6 of best_simulated_moments.npy and `G0_fit` on the simulated side. They are
    # produced by different Julia code paths at the same theta, so agreement is a real
    # cross-check — and the checker has to be able to FAIL, or it checks nothing. The
    # synthetic tree supplies both cases: step3's moment vector carries exactly the
    # `G0_fit` planted in step3/granular_diagnostics.npz, while step1's is that same
    # vector scaled by 0.95 against an unscaled step2 npz.
    d1 = ns["load_granular_data"]("test", mu=1, base=ROOT, regression="cloglog")
    g2 = ns["g0_consistency"](d2, verbose=False)
    g1 = ns["g0_consistency"](d1, verbose=False)
    check("consistency table is indexed by sector, one row each",
          list(g2.index) == exp["sector_names"])
    check("target column is the targeted G0 (G_K.csv at K = 0)",
          close(g2["target (G_K.csv)"], exp["G_target"]))
    check("target agrees with the diagnostics' frozen G_TARGET",
          close(g2["d_target"], np.zeros(exp["S"])))
    check("fit column is block 6 of the moment vector",
          close(g2["fit (moment vector)"], d2["simulated_moments_dict"]["G0"]))
    check("matching moment vector and diagnostics -> agrees",
          bool(g2.attrs["agrees"]) and g2.attrs["max_abs_fit_gap"] <= 1e-12)
    check("a diagnostics file at another theta is CAUGHT, not averaged over",
          not bool(g1.attrs["agrees"]))
    check("the caught gap is the planted one (5% of G0_fit)",
          close(g1.attrs["max_abs_fit_gap"],
                np.max(np.abs(np.array(exp["sim_final"]["G0"]) * 0.05)), 1e-12))
    check("residual column is fit - target",
          close(g2["residual (fit - target)"],
                np.asarray(g2["fit (moment vector)"]) - np.asarray(g2["target (G_K.csv)"])))
    check("N_hat and clamp carried through from the diagnostics",
          list(g2["clamp"]) == ["none", "none", "none", "lo"])
    # A G_K.csv whose A129 set differs from filter_N_upstream.csv's would attach every
    # sector's zero-supplier target to another sector, silently and identically in Julia.
    gk_path = os.path.join(ROOT, "baseline_test", "G_K.csv")
    gk_orig = open(gk_path).read()
    try:
        gk = pd.read_csv(io.StringIO(gk_orig))
        gk["A129"] = gk["A129"].replace({exp["sector_names"][0]: "ZZZZ"})
        gk.to_csv(gk_path, index=False)
        raised = False
        try:
            ns["load_granular_data"]("test", mu=2, base=ROOT, regression="cloglog")
        except ValueError as e:
            raised = "do not enumerate the same sectors" in str(e)
        check("a G_K.csv covering different sectors is refused, not silently misaligned",
              raised)
    finally:
        open(gk_path, "w").write(gk_orig)

    # G_cs pins the convention: a file whose G_cs is not the cumsum of G is refused.
    gk_path3 = os.path.join(ROOT, "baseline_test", "G_K.csv")
    gk_orig3 = open(gk_path3).read()
    try:
        g = pd.read_csv(io.StringIO(gk_orig3))
        g["G_cs"] = g["G"]
        g.to_csv(gk_path3, index=False)
        raised = False
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                ns["load_granular_data"]("test", mu=2, base=ROOT, regression="cloglog")
        except ValueError as e:
            raised = "not the cumulative sum" in str(e)
        check("a G_K.csv whose G_cs is not the cumsum of G is refused", raised)
    finally:
        open(gk_path3, "w").write(gk_orig3)

    print("\n=== 2c. the count curve Gbar_s(K), K = 0..3 ===")
    # K = 0 is block 6 of the moment vector and N_hat_s is calibrated on it; K >= 1 is
    # untargeted and exists nowhere on the Julia side, so the notebook rebuilds it from
    # `q_hat` and `N_hat`. The gate that matters is that the rebuild REPRODUCES block 6
    # at K = 0 — same estimator, same cells, same draw count — because that is the only
    # thing tying the untargeted panels to the targeted one.
    cc = ns["count_curve"](d2, K_values=(0, 1, 2, 3))
    check("curve is indexed by (sector, K)", list(cc.index.names) == ["A129", "K"] and
          len(cc) == exp["S"] * 4)
    # G_K.csv stores the pmf p_s(K) = Pr[K_ls = K] (G_cs is its cumsum): read as is,
    # never differenced -- differencing gave negative "shares" on the real data.
    emp_cc = cc["empirical"].values.reshape(exp["S"], 4)
    check("empirical curve is G of G_K.csv as is (the pmf), not its difference",
          close(emp_cc, np.array(exp["G_curve_emp"])) and bool((emp_cc >= 0).all()))
    check("the unbiased estimator was used (no fallback)",
          cc.attrs["estimator"].startswith("unbiased"))
    check("N_rho read from the diagnostics' n_draw",
          cc.attrs["n_rho"] == exp["n_rho"])
    check("K = 0 column is the French-cell share (the curve of G_K.csv)",
          close(cc.xs(0, level="K")["simulated"].values, exp["sim_G0_france"], 1e-12))
    check("K = 0 column reproduces block 6 (both on the French cells)",
          close(cc.xs(0, level="K")["simulated"].values, d2["simulated_moments_dict"]["G0"], 1e-12))
    check("K = 0 gap is reported and is machine zero",
          cc.attrs["K0_gap_vs_moment_vector"] <= 1e-12)
    sim_w = cc["simulated"].values.reshape(exp["S"], 4)
    # A pmf, not a CDF: no monotonicity to check, but the panels must still be
    # probabilities and their partial sums must not exceed one.
    check("simulated curve stays in [0, 1]",
          bool((sim_w >= -1e-12).all() and (sim_w <= 1 + 1e-12).all()))
    check("the increments are a sub-probability: cumulative sum <= 1",
          bool((np.cumsum(sim_w, axis=1) <= 1 + 1e-9).all()))
    check("only K = 0 is flagged as targeted",
          list(cc["targeted"].values.reshape(exp["S"], 4)[0]) == [True, False, False, False])
    check("N_hat carried through per sector",
          close(cc.xs(0, level="K")["N_hat"].values, exp["N_hat"]))
    check("residual is simulated - empirical",
          close(cc["residual"].values, cc["simulated"].values - cc["empirical"].values))
    # ---- the band, on the simulated series only -------------------------------
    # The curves predicted by the model re-estimated on each network of Step 4. The empirical
    # series has none.
    check("the count curve carries no empirical interval column",
          "se_empirical" not in cc.columns)
    intervals = d2["moment_intervals"]
    lo, hi = np.quantile(intervals["count_predicted"], [0.025, 0.975], axis=0)
    check("simulated interval = 2.5/97.5% quantiles of the predicted curves",
          close(cc["sim_lo"].values, lo.ravel()) and close(cc["sim_hi"].values, hi.ravel()))
    gap_lo, gap_hi = np.quantile(intervals["count_world"] - intervals["count_predicted"], [0.025, 0.975], axis=0)
    gap = (cc["empirical"] - cc["simulated"]).values
    check("the data gap is read against the gaps observed - predicted of the networks",
          close(cc["gap_lo"].values, gap_lo.ravel()) and close(cc["gap_hi"].values, gap_hi.ravel())
          and list(cc["gap_ok"].astype(bool)) == list((gap >= gap_lo.ravel()) & (gap <= gap_hi.ravel())))
    check("plot_G0's interval is the K = 0 column",
          close(ns["count_curve_interval"](d2, K_values=(0,))["ci_lo"][:, 0], lo[:, 0]))
    check("a K that Julia does not tabulate has no interval",
          bool(np.isnan(ns["count_curve_interval"](d2, K_values=(0, 7))["ci_lo"][:, 1]).all()))
    check("no interval file: no interval, the points are kept",
          "gap_ok" not in ns["count_curve"]({**d2, "moment_intervals": None}, K_values=(0, 1)))
    check("the draw count is n_draw when written, not the N_HI rule (wrong under N_MAX)",
          ns["_diag_draw_count"]({"n_draw": np.array([3000.0]), "N_HI": np.array([10.0])}) == 3000
          and ns["_diag_draw_count"]({"N_HI": np.array([10.0])}) == 100)
    check("the clamp flag is carried onto every K of that sector",
          bool((cc["clamped"].values.reshape(exp["S"], 4)[3]).all()) and
          not bool((cc["clamped"].values.reshape(exp["S"], 4)[0]).any()))
    # one INDEPENDENT figure per K, each in its own file: `save_to` is a stem and K is
    # appended before the extension, so nothing overwrites anything
    cc_axes = ns["plot_count_curve"](d2, K_values=(0, 1, 2, 3),
                                     save_to=os.path.join(ROOT, "cc.pdf"))
    check("plot_count_curve draws one figure per K",
          isinstance(cc_axes, dict) and sorted(cc_axes) == [0, 1, 2, 3]
          and len({id(a.figure) for a in cc_axes.values()}) == 4)
    check("each K is written to its own file",
          all(os.path.exists(os.path.join(ROOT, f"cc_K{K}.pdf")) for K in (0, 1, 2, 3))
          and not os.path.exists(os.path.join(ROOT, "cc.pdf")))
    # the y label names the K, since there is no title to tell the figures apart
    check("the y label carries the value of K, and there is no title",
          all(cc_axes[K].get_ylabel() == rf"$\bar{{G}}_s({K})$" for K in (0, 1, 2, 3))
          and not any(cc_axes[K].get_title() for K in (0, 1, 2, 3)))
    # and a K the curve does not carry must be named, not silently dropped
    try:
        ns["plot_count_curve"](d2, df=ns["count_curve"](d2, K_values=(0, 1)), K_values=(7,))
        check("an absent K raises", False, "no exception")
    except KeyError as e:
        check("an absent K raises", "7" in str(e))

    # G_K_var.csv (a bootstrap variance) is NOT read: one left in the input folder changes
    # nothing -- no key, no column, and no empirical bar on any count-curve panel.
    gkv_path = os.path.join(ROOT, "baseline_test", "G_K_var.csv")
    try:
        pd.DataFrame([{"A129": c, "K": k, "var": 0.01} for c in exp["sector_names"]
                      for k in range(4)]).to_csv(gkv_path, index=False)
        d_v = ns["load_granular_data"]("test", mu=2, base=ROOT, regression="cloglog")
        cc_v = ns["count_curve"](d_v, K_values=(0, 1, 2, 3))
        axs_v = ns["plot_count_curve"](d_v, K_values=(0, 1, 2, 3))
        emp_all = [c for ax_ in axs_v.values() for c in ax_.containers
                   if c.get_label() == "Empirical"]
        check("G_K_var.csv is ignored: no G_pmf_se, no se_empirical, no empirical bar",
              "G_pmf_se" not in d_v and "se_empirical" not in cc_v.columns
              and emp_all and not any(getattr(c, "has_yerr", False) for c in emp_all)
              and sum(len(c[0].get_xdata()) for c in emp_all if c[0] is not None)
              == 4 * exp["S"])
    finally:
        if os.path.exists(gkv_path):
            os.remove(gkv_path)

    # k_max truncates every count-curve input at once, so raising the constant is the
    # single place that widens the reporting.
    d_k1 = ns["load_granular_data"]("test", mu=2, base=ROOT, regression="cloglog", k_max=1)
    check("k_max truncates the empirical curve",
          d_k1["G_curve_K"] == [0, 1] and d_k1["G_pmf"].shape[1] == 2)
    check("k_max leaves G_target (the K = 0 targeted moment) untouched",
          close(d_k1["G_target"], d2["G_target"]))

    # A (sector, K) row absent from G_K.csv is a K no cell has: a share of 0, announced,
    # rather than a NaN that erases the point from the figure.
    gk_path2 = os.path.join(ROOT, "baseline_test", "G_K.csv")
    gk_orig2 = open(gk_path2).read()
    try:
        g = pd.read_csv(io.StringIO(gk_orig2))
        g = g[~((g["K"] == 2) & (g["A129"] == exp["sector_names"][0]))]
        g = g.drop(columns="G_cs")   # a dropped row breaks the cumsum by construction
        g.to_csv(gk_path2, index=False)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            cc_gap = ns["count_curve"](ns["load_granular_data"]("test", mu=2, base=ROOT, regression="cloglog"),
                                       K_values=(0, 1, 2, 3))
        emp_gap = cc_gap["empirical"].values.reshape(exp["S"], 4)
        ref = np.array(exp["G_curve_emp"])
        check("a missing K row is read as a share of 0, the neighbours untouched",
              bool(np.isfinite(emp_gap).all()) and abs(emp_gap[0, 2]) < 1e-12
              and abs(emp_gap[0, 3] - ref[0, 3]) < 1e-12)
        check("and the fill is announced rather than silent",
              "read as a share of 0" in buf.getvalue())
        check("other sectors are untouched by one sector's gap",
              close(emp_gap[1:], ref[1:]))
    finally:
        open(gk_path2, "w").write(gk_orig2)

    # A K the data pipeline never tabulated must leave the panel's empirical series
    # empty rather than silently borrowing a neighbouring K.
    cc9 = ns["count_curve"](d2, K_values=(0, 9))
    check("a K absent from G_K.csv comes back NaN, not shifted",
          bool(np.isnan(cc9.xs(9, level="K")["empirical"].values).all())
          and close(cc9.xs(0, level="K")["simulated"].values, exp["sim_G0_france"], 1e-12))
    # The cell -> sector map: Julia's findall over the (S, R) CELL_MASK is
    # COLUMN-major, so reading q_hat in C order would shuffle cells between sectors.
    cs = ns["_cell_sectors"](d2)
    check("cell -> sector map is column-major, matching findall(CELL_MASK)",
          list(cs) == list(np.flatnonzero(np.array(exp["CELL_MASK"]).ravel(order="F"))
                           % exp["S"]))
    check("one q_hat per simulated cell",
          cs.size == int(np.array(exp["CELL_MASK"]).sum()))

    print("\n=== 3. moment mask (must reproduce load_parameters.jl) ===")
    mask, S, nAA = d2["moment_mask"], d2["S"], d2["n_AA"]
    off_gam = 1 + S + len(exp["emp_pi_r"])
    gam_mask = mask[off_gam:off_gam + S * (nAA + 1)].reshape(S, nAA + 1)
    free_T = np.array(exp["T_ACTIVE"])                 # areas + the foreign column
    for s in range(S):
        free_T[s, exp["T_REF_AA"][s]] = False
    free = free_T[:, :nAA]
    check("first industry share dropped", not mask[1])
    check("first pi_r dropped", not mask[1 + S])
    check("gamma mask = active & non-reference, foreign row kept for importers", (gam_mask == free_T).all())
    check("foreign target row = 1 - domestic_share",
          close(d2["emp_gamma_T"][:, nAA], np.array(exp["foreign_share"])))
    check("kept gamma count", int(gam_mask.sum()) == exp["n_gamma_kept"])
    check("G0 and regression blocks never masked", mask[-(S + exp["n_coef"] + 1):].all())
    check("kept total = n_gb + labor + industry + pi_r pieces",
          int(mask.sum()) == 1 + (S - 1) + (len(exp["emp_pi_r"]) - 1) + exp["n_gb"])

    print("\n=== 4. simulated moments: block split ===")
    sim = d2["simulated_moments_dict"]
    check("labor", close(sim["agg_labor_share"], exp["sim_final"]["labor"]))
    check("industry", close(sim["agg_industry_share"], exp["sim_final"]["industry"]))
    check("pi_r", close(sim["emp_pi_r"], exp["sim_final"]["pi"]))
    check("reg_coef", close(sim["reg_coef"], exp["sim_final"]["reg"]))
    check("gamma (S x n_AA, s-major)", close(sim["gamma_aa"], exp["sim_gamma_aa"]))
    check("import share split off the gamma block", close(sim["foreign_share"], exp["sim_foreign"]))
    check("G0", close(sim["G0"], exp["sim_final"]["G0"]))

    d1 = ns["load_granular_data"]("test", mu=1, base=ROOT, regression="cloglog")
    check("mu = 1 reads step1 moments",
          close(d1["simulated_moments_dict"]["reg_coef"],
                np.array(exp["sim_final"]["reg"]) * 0.95))
    check("mu = 1 reads its world draws from step2/inference_world, mu = 2 from step3",
          close(d1["world_inference"]["estimate"], exp["world_draws"]["step2"][1])
          and close(d2["world_inference"]["estimate"], exp["world_draws"]["step3"][1]))
    check("mu = 1 / mu = 2 folder routing",
          (d1["step_dir"], d1["inference_step"], d2["step_dir"], d2["inference_step"])
          == ("step1", "step2", "step3", "step3"))
    # A run written in another block order has the same number of moments: it must be refused.
    blocks_file = os.path.join(d2["folder"], "step3", "moment_blocks.txt")
    blocks_text = open(blocks_file).read()
    for stale_text in ("labor\nindustry\npi_r\nreg_coef\ngamma_ls\nG0\n", None):
        os.remove(blocks_file)
        if stale_text is not None:
            open(blocks_file, "w").write(stale_text)
        try:
            ns["load_granular_data"]("test", mu=2, base=ROOT, regression="cloglog")
            check("another order of the moment blocks refused", False)
        except ValueError as err:
            check("another order of the moment blocks refused", "another order" in str(err))
        open(blocks_file, "w").write(blocks_text)
    try:
        ns["load_granular_data"]("test", mu=3, base=ROOT, regression="cloglog")
        check("bad mu rejected", False)
    except ValueError:
        check("bad mu rejected", True)

    print("\n=== 5. fake-world inference: block-5 band and parameter intervals ===")
    E = np.array(exp["world_e"])
    wt = ns["reg_coef_world_table"](d2)
    sim4 = d2["simulated_moments_dict"]["reg_coef"]
    check("block-5 table: one row per [beta_d ; beta_kappa], kappa last",
          len(wt) == exp["n_coef"] + 1 and wt.index[-1] == "beta_kappa")
    check("band = simulated + quantiles of e = beta_world - beta_sim",
          close(wt["band_lo"].values, sim4 + np.quantile(E, 0.025, axis=0))
          and close(wt["band_hi"].values, sim4 + np.quantile(E, 0.975, axis=0)))
    check("z centres on the world mean of e and scales by its sd",
          close(wt["z"].values, (np.array(exp["reg_coef"]) - sim4 - E.mean(0)) / E.std(0, ddof=1)))
    r4 = np.array(exp["reg_coef"]) - sim4
    check("J = e_data' W_world e_data", close(wt.attrs["J"], r4 @ d2["W_world"] @ r4, 1e-9))
    check("Omega_world and W_world loaded, block-5 sized",
          d2["Omega_world"].shape == (exp["n_coef"] + 1,) * 2
          and close(d2["W_world"] @ d2["Omega_world"], np.eye(exp["n_coef"] + 1), 1e-8))
    pt = ns["world_param_table"](d2)
    P3, est3 = (np.array(x) for x in exp["world_draws"]["step3"])
    check("parameter table rows are Julia's labels", list(pt.index) == exp["world_labels"])
    check("kappa: estimate, sd and quantiles across worlds",
          close(pt.loc["kappa", "estimate"], est3[1])
          and close(pt.loc["kappa", "sd"], P3[:, 1].std(ddof=1))
          and close(pt.loc["kappa", "q_lo"], np.quantile(P3[:, 1], 0.025)))
    t0 = exp["world_labels"][2 + S]
    check("an area empty in some worlds is counted, and excluded from its statistics",
          close(pt.loc[t0, "empty_share"], 5 / P3.shape[0])
          and close(pt.loc[t0, "mean"], np.nanmean(P3[:, 2 + S])))
    check("kappa is read from best_params, after alpha",
          close(ns["unpack_estimated_T"](d2)["kappa"], d2["best_params"][2 + S + exp["n_AA"]]))
    T_est = ns["unpack_estimated_T"](d2)
    check("T_cell = T_a(l) * n_ls^kappa on the simulated cells, zero elsewhere",
          close(T_est["T_cell"], T_est["T"][:, d2["aa_of_ze"]]
                * np.array(exp["N_LS"], float) ** T_est["kappa"] * d2["CELL_MASK"]))

    print("\n=== 6. the search over (alpha, kappa) and the over-identification test ===")
    history = d2["search_history"]
    search = ns["search_table"](d2)
    check("local searches sorted by loss, gap to the best",
          close(search["loss"], np.sort(history["local_loss"]))
          and close(search["gap (%)"], 100 * (np.sort(history["local_loss"]) / history["local_loss"].min() - 1)))
    check("failed pre-test points are counted", search.attrs["n_failed"] == 1)
    test = ns["overidentification_test"](d2)
    world_loss = d2["world_inference"]["loss"]
    check("p-value: (1 + worlds with a larger loss) / (1 + worlds)",
          close(test["p_value"], (1 + (world_loss >= history["local_loss"].min()).sum()) / (1 + world_loss.size)))
    check("restrictions = distance coefficients - alphas", test["restrictions"] == exp["n_coef"] - 1)
    draws_path = f"{d1['folder']}/step2/inference_world/world_inference_draws.npz"
    saved = open(draws_path, "rb").read()
    planted = dict(np.load(draws_path)); planted["estimate"] = planted["estimate"] * 1.01
    np.savez(draws_path, **planted)
    stale = ns["load_granular_data"]("test", mu=1, base=ROOT, regression="cloglog")["world_inference"]
    open(draws_path, "wb").write(saved)
    check("worlds drawn at another estimate are ignored", stale is None and d1["world_inference"] is not None)
    check("no test when block 5 is just identified",
          ns["overidentification_test"]({**d2, "n_tau": d2["n_coef"]}) is None)
    draws = np.random.default_rng(0).multivariate_normal([1.0, 2.0], [[1.0, 0.6], [0.6, 2.0]], 100_000)
    contour = ns["_covariance_ellipse"](draws)
    center, precision = draws.mean(0), np.linalg.inv(np.cov(draws, rowvar=False))
    distance_to = lambda x: np.einsum("bi,ij,bj->b", x - center, precision, x - center)
    check("the 95% region holds 95% of normal draws",
          abs((distance_to(draws) <= distance_to(contour).mean()).mean() - 0.95) < 0.005)

    print("\n=== 7. figures render ===")
    outdir = os.path.join(ROOT, "out")
    os.makedirs(outdir, exist_ok=True)
    for fn, kw in (("plot_search", {}), ("plot_overidentification", {}), ("plot_reg_coef", {}),
                   ("plot_G0", {}), ("plot_count_curve", {"K_values": (0, 1, 2, 3)}),
                   ("plot_parameter_ci", {}), ("plot_world_covariance", {})):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                ax = ns[fn](d2, save_to=os.path.join(outdir, f"{fn}.pdf"), **kw)
            # plot_count_curve treats save_to as a stem and writes one file per K
            written = (os.path.join(outdir, f"{fn}_K0.pdf")
                       if fn == "plot_count_curve" else os.path.join(outdir, f"{fn}.pdf"))
            made = os.path.getsize(written) > 0
            check(f"{fn} -> pdf", made)
        except Exception as e:
            check(f"{fn} -> pdf", False, f"{type(e).__name__}: {e}")

    check("reg bin labels: three categories against the downstream ZE",
          ns["reg_bin_labels"](3) == [r"$]0,50]$", r"$]50,100]$", r"$>100$"])
    check("with_kappa appends ln n", ns["reg_bin_labels"](1, with_kappa=True)[-1] == r"$\ln n_{ls}$")
    ax4 = ns["plot_reg_coef"](d2)
    nd = d2["n_coef"]
    sims = [c for c in ax4.containers if c.get_label().startswith("Simulated")]
    seg = sims[0][2][0].get_segments() if sims and sims[0][2] else []
    check("plot_reg_coef: one panel, beta_d only, the band drawn on each distance bin",
          len(ax4.get_xticks()) == nd and len(seg) == nd
          and close(sorted([seg[-1][0][1], seg[-1][1][1]]),
                    [wt["band_lo"].iloc[nd - 1], wt["band_hi"].iloc[nd - 1]], 1e-9))
    # the data point's sampling interval, from beta_cov_<n_coef>.npy
    cov4 = np.load(os.path.join(ROOT, "baseline_test", f"beta_cov_{COEF_SPEC}.npy"))
    se4 = np.sqrt(np.diag(cov4))
    emp4 = np.array(exp["reg_coef"])
    check("beta_cov loaded as reg_coef_cov, block-5 sized",
          d2["reg_coef_cov"] is not None and close(d2["reg_coef_cov"], cov4))
    check("block-5 table: data interval = beta_hat -/+ 1.96 se",
          close(wt["data_se"].values, se4)
          and close(wt["data_lo"].values, emp4 - 1.959963984540054 * se4, 1e-12)
          and close(wt["data_hi"].values, emp4 + 1.959963984540054 * se4, 1e-12))
    emps = [c for c in ax4.containers if c.get_label().startswith("Empirical")]
    seg_e = emps[0][2][0].get_segments() if emps and emps[0][2] else []
    check("plot_reg_coef: the empirical point carries its CI on each distance bin",
          len(seg_e) == nd and close(sorted([seg_e[-1][0][1], seg_e[-1][1][1]]),
                                     [wt["data_lo"].iloc[nd - 1], wt["data_hi"].iloc[nd - 1]], 1e-9)
          and "CI" in emps[0].get_label())
    d_second = ns["load_granular_data"]("test2", mu=2, base=ROOT, regression="cloglog")
    check("no beta_cov file: no data interval, empirical point without bar",
          d_second["reg_coef_cov"] is None and ns["data_reg_coef_interval"](d_second) is None
          and "data_lo" not in ns["reg_coef_world_table"](d_second))

    # block 5 as a Poisson regression of the number of suppliers (the main specification):
    # the same tree under its `_ppml` name
    ppml_run = os.path.join(ROOT, "reporting_test_profiled_aa_gran_kappa_nlo1_ppml_pso")
    shutil.copytree(os.path.join(ROOT, "reporting_test_profiled_aa_gran_kappa_nlo1_pso"), ppml_run)
    d_ppml = ns["load_granular_data"]("test", mu=2, base=ROOT)
    check("default loader: the _ppml tree", d_ppml["folder"].name == os.path.basename(ppml_run))
    cells = ns["reg_cell_sample"](d_ppml)
    check("PPML sample: groups with a supplier and at least two cells, a superset of the cloglog's",
          bool((cells.groupby("group")["n_suppliers"].sum() > 0).all() and (cells.groupby("group").size() > 1).all())
          and len(cells) >= len(ns["reg_cell_sample"](d2)))
    design = pd.get_dummies(cells["group"]).astype(float)
    for c in range(1, exp["n_coef"] + 1):
        design.insert(c - 1, f"category_{c}", (cells["bin"] == c).astype(float) if exp["n_coef"] > 1 else cells["log_d"])
    design.insert(exp["n_coef"], "log_n", cells["log_n"])
    glm = sm.GLM(cells["n_suppliers"], design, family=sm.families.Poisson()).fit(tol=1e-13, maxiter=200)
    check("PPML target = Poisson with group dummies (statsmodels)",
          close(d_ppml["reg_coef"], glm.params.iloc[:exp["n_coef"] + 1], 1e-6),
          f'{d_ppml["reg_coef"]} vs {glm.params.iloc[:exp["n_coef"] + 1].to_numpy()}')
    check("PPML covariance: symmetric, positive standard errors",
          close(d_ppml["reg_coef_cov"], d_ppml["reg_coef_cov"].T) and bool((np.diag(d_ppml["reg_coef_cov"]) > 0).all()))
    effects = ns["extensive_ame_table"](d_ppml)
    check("PPML effects: 100 (exp(beta) - 1) percent by category, then the elasticity",
          close(effects["data"], 100 * np.r_[0.0, np.expm1(d_ppml["reg_coef"][:-1]), d_ppml["reg_coef"][-1]], 1e-10))
    ns["plot_extensive_ame"](d_ppml, table=effects, save_to=os.path.join(outdir, "plot_effects_ppml.pdf"))
    ns["plot_reg_coef"](d_ppml, save_to=os.path.join(outdir, "plot_reg_coef_ppml.pdf"))
    ppml_table = ns["generate_combined_table"]([{"industry": "test", "display_name": "Test"}], mu=2, base=ROOT,
                                               output_file=None)
    check("Panel C names the Poisson regression", "Number of Suppliers (Poisson)" in ppml_table)

    # block 5 as average marginal effects in pp (Fig. 4, Panel A's reading)
    smp = ns["reg_cell_sample"](d2)
    nd = exp["n_coef"]
    xb = ns["_index_no_fe"](smp, d2["empirical_moments_dict"]["reg_coef"], nd)
    a_g = ns["calibrate_cloglog_fe"](smp, xb)
    gsum = np.bincount(smp["group"], smp["y"])
    check("AME: the calibrated fixed effects close every group's supplier count",
          close(np.bincount(smp["group"], ns["_cloglog_F"](a_g[smp["group"]] + xb)), gsum, 1e-9))
    check("AME: every group of the regression set has variation in y",
          bool(((gsum > 0) & (gsum < np.bincount(smp["group"]))).all()))
    at = ns["extensive_ame_table"](d2, sample=smp)
    check("AME table: reference bin first and zero, distance bins, then ln n",
          len(at) == nd + (nd > 1) + 1 and (nd == 1 or (at["data"].iloc[0] == 0
                                                        and at["simulated"].iloc[0] == 0))
          and at.index[-1] == r"$\ln n_{ls}$")
    predicted, world = (np.array([100 * np.append(*ns["extensive_ame"](smp, beta, nd)) for beta in d2["moment_intervals"][name]])
                        for name in ("beta_predicted", "beta_world"))
    check("AME interval = quantiles of the AME of each network's predicted coefficients",
          close(at["ci_lo"].values, np.quantile(predicted, 0.025, axis=0))
          and close(at["ci_hi"].values, np.quantile(predicted, 0.975, axis=0)))
    check("AME gap interval = quantiles of the AME observed on the network minus predicted",
          close(at["gap_lo"].values, np.quantile(world - predicted, 0.025, axis=0))
          and close(at["gap"].values, (at["data"] - at["simulated"]).values)
          and (nd == 1 or bool(at["gap_ok"].iloc[0])))
    beta_draws = np.random.default_rng(0).multivariate_normal(emp4, cov4, size=1000)
    data_draws = np.array([100 * np.append(*ns["extensive_ame"](smp, b, nd)) for b in beta_draws])
    check("AME data interval = quantiles of the AME of beta ~ N(beta_hat, V_data)",
          at.attrs["n_data_draws"] == 1000
          and close(at["data_lo"].values, np.quantile(data_draws, 0.025, axis=0))
          and close(at["data_hi"].values, np.quantile(data_draws, 0.975, axis=0)))
    check("AME data interval: degenerate at the reference bin, covers the point elsewhere",
          (nd == 1 or (at["data_lo"].iloc[0] == 0 and at["data_hi"].iloc[0] == 0))
          and bool(((at["data_lo"] <= at["data"]) & (at["data"] <= at["data_hi"])).all()))
    z0, _ = ns["extensive_ame"](smp, np.r_[np.zeros(nd), 0.4], nd)
    check("AME: zero distance coefficients give zero distance effects", np.abs(z0).max() == 0)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            ns["plot_extensive_ame"](d2, table=at, save_to=os.path.join(outdir, "plot_extensive_ame.pdf"))
        check("plot_extensive_ame -> pdf", os.path.getsize(os.path.join(outdir, "plot_extensive_ame.pdf")) > 0)
    except Exception as e:
        check("plot_extensive_ame -> pdf", False, f"{type(e).__name__}: {e}")
    # on a planted cloglog with fixed effects, the AME at the cloglog MLE reproduces the
    # within-group LPM coefficient (the reduced-form object) to a fraction of a point
    rg = np.random.default_rng(7)
    gg = np.repeat(np.arange(120), 60); bb = rg.integers(0, 5, gg.size); ln_ = rg.normal(1, .8, gg.size)
    bt = np.array([-0.3, -0.5, -0.6, -1.0, 0.45])
    yy = (rg.uniform(size=gg.size) < ns["_cloglog_F"](rg.normal(-3, .7, 120)[gg]
          + np.r_[0, bt[:4]][bb] + bt[4] * ln_)).astype(float)
    sp = pd.DataFrame({"group": gg, "y": yy, "bin": bb, "log_n": ln_, "log_d": 0.0})
    gmean = sp.groupby("group")["y"].transform("mean")
    sp = sp[(gmean > 0) & (gmean < 1)].reset_index(drop=True)
    sp["group"] = pd.factorize(sp["group"])[0]
    Xd = pd.get_dummies(sp["bin"], prefix="b", drop_first=True).astype(float)
    Xd["log_n"] = sp["log_n"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mle = sm.GLM(sp["y"], pd.concat([Xd, pd.get_dummies(sp["group"]).astype(float)], axis=1),
                     family=sm.families.Binomial(link=sm.families.links.CLogLog())).fit()
        lpm = pf.feols("y ~ C(bin) + log_n | group", data=sp).coef().iloc[:4].to_numpy()
    ame_mle, _ = ns["extensive_ame"](sp, mle.params[list(Xd.columns)].to_numpy(), 4)
    check("AME at the cloglog MLE = within-group LPM coefficients within 0.3 pp",
          np.abs(100 * ame_mle[1:] - 100 * lpm).max() < 0.3,
          f"{np.round(100 * ame_mle[1:], 3)} vs {np.round(100 * lpm, 3)}")

    print("\n=== 9. LaTeX table: JOINT (two industries), labor + industry only ===")
    tex = ns["generate_combined_table"](
        [{"industry": "test", "display_name": "Synthetic A"},
         {"industry": "test2", "display_name": "Synthetic B"}],
        output_file=os.path.join(outdir, "moments.tex"), mu=2, base=ROOT, regression="cloglog",
        name_A129_path=os.path.join(ROOT, "does_not_exist.csv"))
    check("both industries have their own column pair",
          "Synthetic A" in tex and "Synthetic B" in tex
          and tex.count(r"{Emp.} & {Sim.}") == 2)
    check("column spec has 2 pairs", tex.count("S[table-format=-1.4]") == 4)
    check("second industry's simulated values present",
          all(f"{v:.4f}" in tex for v in exp["second"]["sim_final"]["industry"]))
    check("disjoint sector sets produce `---` cells", "{---}" in tex)
    panel_B = tex.split("Panel B:")[1].split("Panel C:")[0]
    check("row count = union of both sector sets",
          sum(1 for line in panel_B.splitlines() if line.strip().endswith(r"\\")
              and line.split("&")[0].strip() in
              set(exp["sector_names"]) | set(exp["second"]["sector_names"])) == 2 * S)
    panel_D = tex.split("Panel D:")[1].split("bottomrule")[0] if "Panel D:" in tex else ""
    imp_codes = ({c for c, a in zip(exp["sector_names"], np.array(exp["T_ACTIVE"])[:, -1]) if a}
                 | {c for c, a in zip(exp["second"]["sector_names"],
                                      np.array(exp["second"]["T_ACTIVE"])[:, -1]) if a})
    check("Panel D: one row per importing sector, target f = 1 - domestic_share beside the "
          "simulated import share",
          sum(1 for line in panel_D.splitlines() if line.strip().endswith(r"\\")
              and line.split("&")[0].strip() in imp_codes) == len(imp_codes)
          and all(f"{v:.4f}" in panel_D for v, a in zip(exp["foreign_share"],
                                                       np.array(exp["T_ACTIVE"])[:, -1]) if a)
          and all(f"{v:.4f}" in panel_D for v, a in zip(exp["sim_foreign"],
                                                       np.array(exp["T_ACTIVE"])[:, -1]) if a)
          and "profiled" in panel_D and r"\Phi^F_s" in tex)
    check("Panel A present", "Panel A: Aggregate Labor Share" in tex)
    check("Panel B present", "Panel B: Aggregate Industry Shares" in tex)
    check("Panel C: the extensive margin, beta_d bins and beta_kappa",
          "Panel C: Extensive Margin" in tex and r"$\beta_\kappa$" in tex
          and all(f"{v:.4f}" in tex for v in exp["reg_coef"]))
    beta_lo, beta_hi = np.quantile(d2["moment_intervals"]["beta_predicted"], [0.025, 0.975], axis=0)
    check("Panel C carries the 95% CI under each simulated coefficient, beta_kappa included",
          all(f"[{lo:.4f}, {hi:.4f}]" in tex for lo, hi in zip(beta_lo, beta_hi)))
    panel_C = tex.split("Panel C:")[1].split("Panel D:")[0]
    ci_rows = [line.split("&") for line in panel_C.splitlines() if "[" in line and line.strip().endswith(r"\\")]
    check("Panel C: the empirical 95% CI in brackets under Emp. of the industry with "
          "beta_cov, an empty cell for the one without, and its note",
          len(ci_rows) == exp["n_coef"] + 1
          and all(row[1].strip() == f"{{[{lo:.4f}, {hi:.4f}]}}" and row[3].strip() == "{}"
                  for row, lo, hi in zip(ci_rows, wt["data_lo"], wt["data_hi"]))
          and "clustered by commuting zone" in tex)
    ptex = ns["generate_parameter_table"](
        [{"industry": "test", "display_name": "Synthetic A"},
         {"industry": "test2", "display_name": "Synthetic B"}],
        output_file=os.path.join(outdir, "params.tex"), mu=2, base=ROOT, regression="cloglog")
    check("parameter table: alpha, kappa and N_s with their world interval",
          r"$\kappa$" in ptex and r"$\alpha$" in ptex and r"$\hat N_s$" in ptex
          and f"[{pt.loc['kappa', 'q_lo']:.3f}, {pt.loc['kappa', 'q_hi']:.3f}]" in ptex)
    check("labor share values in the table",
          f'{exp["agg_labor_share"]:.4f}' in tex and f'{exp["sim_final"]["labor"][0]:.4f}' in tex)
    check("all S industry rows present",
          all(f'{v:.4f}' in tex for v in exp["sim_final"]["industry"]))
    check("mu is recorded in the notes", "Step~3" in tex)

    print("\n=== 10. mismatched-flags guard ===")
    try:
        ns["load_granular_data"]("test", mu=2, base=ROOT, regression="cloglog", granular=False)
        check("wrong --granular flag is caught", False)
    except (ValueError, FileNotFoundError) as e:
        check("wrong --granular flag is caught", True)

    print("\n=== 11. globals().update(data) exposes the analysis.ipynb names ===")
    g = {}
    g.update(d2)
    for name in ("input_folder", "folder", "coefs", "agg_labor_share", "epsilon",
                 "agg_industry_share", "emp_pi_r", "reg_coef", "emp_gamma_ls", "X_dr",
                 "filter_N_upstream_df", "idf_ze", "N_downstream", "K",
                 "empirical_moments", "empirical_moments_dict", "best_simulated_moments",
                 "best_simulated_moments_dict", "best_params", "n_coef", "industry",
                 "emp_gamma_aa", "aa_names", "AA_ACTIVE", "G_target"):
        check(f"data['{name}'] present", name in g)
    check("empirical_moments is a column vector",
          g["empirical_moments"].shape == (len(exp["emp_gamma_aa"]) * (exp["n_AA"] + 1)
                                           + 1 + exp["S"] + len(exp["emp_pi_r"])
                                           + exp["n_coef"] + 1 + exp["S"], 1))
    check("best_simulated_moments_dict keeps the stage axis LAST (old [..., K] layout)",
          close(g["best_simulated_moments_dict"]["reg_coef"][:, -1], exp["sim_final"]["reg"])
          and g["best_simulated_moments_dict"]["gamma_aa"].shape[:2] == (exp["S"], exp["n_AA"]))
    check("best_params is the stage-K parameter column",
          g["best_params"] is not None and g["best_params"].ndim == 1)
    check("optional geography degrades to None when absent",
          g["france"] is None and g["suppliers"] is None)
    check("G_K.csv read through the `G` column (real layout: group, A129, G, K, N_supplier_s)",
          close(g["G_target"], exp["G_target"]))
    check("N_supplier_s read", close(g["N_supplier_s"], exp["N_supplier_s"]))

    print("\n=== 12. labels: the Julia layout with kappa ===")
    check("no Jacobian when the sensitivity part is not asked for",
          ns["load_granular_data"]("test", mu=2, base=ROOT, regression="cloglog",
                                   parts=("core", "moments", "inference"))["J"] is None)
    check("moment blocks: labor, industry-1, pi_r-1, gamma free, [beta_d ; beta_kappa], G0",
          list(d2["moment_block_sizes"]) ==
          [1, S - 1, exp["n_AA"] - 1, exp["n_gamma_kept"], exp["n_coef"] + 1, S]
          and sum(d2["moment_block_sizes"]) == exp["n_mom_kept"])
    check("block-5 labels as MOMENT_LABELS writes them",
          [l for l in d2["moment_labels"] if l.startswith("beta")] ==
          ["beta_d[]0,50]]", "beta_d[]50,100]]", "beta_d[>100]", "beta_kappa"])
    d0 = ns["load_granular_data"]("test", mu=2, base=ROOT, regression="cloglog", parts=("core", "moments"))
    check("parameter blocks: chi_L, chi_s-1, A-1, T free, [alpha ; kappa] (no psi block)",
          list(d0["param_block_sizes"]) ==
          [1, S - 1, exp["n_AA"] - 1, exp["n_gamma_kept"], 2]
          and "kappa" in d0["param_labels"]
          and not any(l.startswith("psi[") for l in d0["param_labels"]))
    check("gamma moment labels and T parameter labels enumerate the same (s, AA) pairs",
          [l.replace("gamma[", "") for l in d0["moment_labels"]
           if l.startswith("gamma[")] ==
          [l.replace("T[", "") for l in d0["param_labels"] if l.startswith("T[")])
    check("import-share moments and Phi^F parameters enumerate the same sectors",
          [l.replace("f_foreign[", "") for l in d0["moment_labels"] if l.startswith("f_foreign[")] ==
          [l.replace("PhiF[", "") for l in d0["param_labels"] if l.startswith("PhiF[")]
          and sum(l.startswith("PhiF[") for l in d0["param_labels"]) == int(np.array(exp["T_ACTIVE"])[:, -1].sum()))
    T_est = ns["unpack_estimated_T"](d2)
    check("unpack_estimated_T splits Phi^F off the area T, reference-normalised",
          T_est["T"].shape == (S, exp["n_AA"]) and T_est["PhiF"].shape == (S,)
          and all(abs(T_est["T"][s, exp["T_REF_AA"][s]] - 1) < 1e-12 for s in range(S))
          and ((T_est["PhiF"] > 0) == np.array(exp["T_ACTIVE"])[:, -1]).all())
    ws = ns["world_weight_summary"](d2)
    check("world_weight_summary returns the block-5 table", ws is not None and len(ws) == exp["n_coef"] + 1)

    print("\n=== 13. moment sensitivity: CRN Jacobian and profiles (sensitivity.jl) ===")
    Jd, K_S = np.array(exp["sens_Jd"]), exp["sens_K"]
    check("the Jacobian is read from step3/sensitivity and replaces the parameter axis",
          d2["J"].shape == (exp["n_mom_kept"], len(exp["sens_labels"]))
          and d2["param_labels"] == exp["sens_labels"])
    check("parameter blocks in column order, kappa its own block",
          d2["param_block_names"] == ["chi_L", "Industry shares", "Productivity",
                                      "Comparative advantage", "Trade cost", "Density",
                                      "Variety count"]
          and list(d2["param_block_sizes"]) == [1, S - 1, exp["n_AA"] - 1,
                                               exp["n_gamma_kept"], 1, 1, S]
          and d2["n_N_cols"] == S)
    check("J is the mean over the K draw sets, its SE = sd / sqrt(K)",
          close(d2["J"], Jd.mean(0)) and close(d2["J_sd"], Jd.std(0, ddof=1) / np.sqrt(K_S)))
    sc = np.where(np.array(exp["sens_kind"]) == 3, 1.0, np.array(exp["sens_theta"]))
    check("elasticity = J * theta_j / m_i, kappa as a semi-elasticity",
          close(d2["J_elast"], Jd.mean(0) * sc[None, :] / np.array(exp["sens_m"])[:, None]))
    check("the estimation-draw Jacobian is kept beside the mean", close(d2["J_est"], Jd[0]))
    pt = ns["sensitivity_profile_table"](d2)
    check("profile table: one row per (parameter, target moment)",
          len(pt) == exp["n_coef"] + 1
          and set(pt.index.get_level_values(0)) == {"alpha", f"N_s[{d2['sector_names'][0]}]"})
    check("a planted decreasing profile reads as monotone with a negative slope",
          bool((pt.loc["alpha", "slope"] < 0).all() and (pt.loc["alpha", "monotone"] == 1).all()))
    i_g0 = exp["n_mom_kept"] - S
    band = ns["world_data_band"](d2, i_g0)
    Gw = np.load(os.path.join(ROOT, "reporting_test_profiled_aa_gran_kappa_nlo1_pso", "step2",
                              "world_residuals.npz"))["G_world"][:, 0]
    check("the G0 data band is the 5/95% of the worlds' empty-cell share",
          band is not None and close(band, np.quantile(Gw, [0.05, 0.95])))
    check("no data band for a moment the worlds do not record (labor share)",
          ns["world_data_band"](d2, 0) is None)
    outd = os.path.join(ROOT, "out")
    axs = ns["plot_sensitivity_profiles"](d2, save_to=os.path.join(outd, "prof.pdf"))
    a0 = axs["alpha"].ravel()[0]
    check("one figure per parameter, one panel per target moment",
          set(axs) == {"alpha", f"N_s[{d2['sector_names'][0]}]"}
          and sum(a.get_visible() for a in axs["alpha"].ravel()) == exp["n_coef"])
    check("each panel: the estimate as a vertical line, the data moment as a horizontal one",
          any(len(l.get_xdata()) == 2 and np.allclose(l.get_xdata(), 0.3) for l in a0.lines)
          and any(len(l.get_ydata()) == 2 and np.ptp(l.get_ydata()) == 0
                  and np.allclose(l.get_xdata(), [0, 1]) for l in a0.lines))
    check("profile figures written, one file per parameter",
          os.path.exists(os.path.join(outd, "prof_alpha.pdf"))
          and os.path.exists(os.path.join(outd, f"prof_N_s_{d2['sector_names'][0]}.pdf")))
    print("\n=== 13b. identification profiles: alpha at three kappas and the reverse ===")
    it = ns["identification_profile_table"](d2)
    check("identification table: three rows per (elasticity, target moment)",
          len(it) == 3 * (exp["n_coef"] + 1))
    fits = it.loc["alpha"]["fits_data_at"].to_numpy().reshape(-1, 3)
    check("the planted alpha curves meet the data at 0.25, 0.30, 0.35",
          close(fits, np.tile([0.25, 0.30, 0.35], (exp["n_coef"], 1))))
    check("shift share of alpha = 0.05 over the width 0.2 of its interval (read from the kappa file)",
          close(it.loc["alpha"]["shift_share"].to_numpy().reshape(-1, 3), np.tile([-0.25, 0.0, 0.25], (exp["n_coef"], 1))))
    check("kappa: crossings at 0.48, 0.50, 0.52, shift share 0.1, slope 1, monotone",
          close(it.loc["kappa"]["fits_data_at"].to_numpy(), [0.48, 0.50, 0.52])
          and close(it.loc["kappa"]["shift_share"].to_numpy(), [-0.1, 0.0, 0.1])
          and close(it.loc["kappa"]["slope"].to_numpy(), [1.0, 1.0, 1.0])
          and (it.loc["kappa"]["monotone"] == 1).all())
    i_reg = exp["n_mom_kept"] - S - 1
    band = ns["identification_data_band"](d2, i_reg, 0.7)
    beta_world = d2["moment_intervals"]["beta_world"][:, -1]
    check("the data band is the data + the quantiles of one network around the mean of the networks",
          band is not None and close(band, 0.7 + np.quantile(beta_world - beta_world.mean(), [0.025, 0.975])))
    check("no data band outside block 5", ns["identification_data_band"](d2, 0, 0.7) is None)
    ident_axes = ns["plot_identification_profiles"](d2, save_to=os.path.join(outd, "ident.pdf"))
    check("one figure per (elasticity, target moment), three curves each",
          len(ident_axes) == exp["n_coef"] + 1
          and all(sum(len(l.get_xdata()) == 7 for l in ax.lines) == 3 for ax in ident_axes.values()))
    check("identification figures written",
          os.path.exists(os.path.join(outd, "ident_kappa_beta_kappa.pdf")))

    for fn in ("plot_identification_map", "plot_channel_elasticities", "plot_jacobian_full"):
        try:
            ns[fn](d2, save_to=os.path.join(outd, f"{fn}.pdf"))
            check(f"{fn} on the sensitivity Jacobian -> pdf",
                  os.path.getsize(os.path.join(outd, f"{fn}.pdf")) > 0)
        except Exception as e:
            check(f"{fn} on the sensitivity Jacobian -> pdf", False, f"{type(e).__name__}: {e}")

    print("\n" + "=" * 60)
    print(f"{len(ok)} passed, {len(fail)} failed")
    if fail:
        print("FAILED: " + ", ".join(fail))
        return 1
    return 0


def load_library_code():
    """The reporting library, as one namespace.

    This used to execute `analysis_granular.ipynb`'s definition cells and skip its run
    cells by a banner. The definitions are now modules, so they are imported: the same
    code, without a notebook's JSON in the loop, and with no need to guess which cells
    define and which run.
    """
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.join(here, "..")
    if root not in sys.path:
        sys.path.insert(0, root)
    import utils, report_lib
    ns = {"__name__": "nb"}
    for m in (utils, report_lib):
        for k in vars(m):
            if not k.startswith("__"):
                ns[k] = getattr(m, k)
    return ns


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as root:
        exp = build_synthetic_tree(root)
        ns = load_library_code()
        print("loaded code from utils.py + report_lib.py")
        sys.exit(run_checks(ns, root, exp))
