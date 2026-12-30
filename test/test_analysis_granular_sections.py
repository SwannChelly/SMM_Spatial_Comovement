"""
Gates for the reporting sections, now in `utils.py`, `report_lib.py`,
`diffusion_lib.py` and `granular_lib.py`:
  1. Identification / sensitivity  — the variety-count columns and the noise mask,
  2. Untargeted moment             — the PPML distance elasticity of comovement,
  3. Comparative advantage         — T against distance, within sector,
  4. Amplification                 — D_r and the share of upstream sales within d km,
  5. IO benchmark                  — the TES parser and the Leontief multipliers.

No Julia and no real data: each gate writes a synthetic run tree with the exact file
layout the loader expects and then EXECUTES THE NOTEBOOK'S OWN CODE CELLS against it,
so what is tested is the shipped artefact rather than a copy of it. Run with

    python test/test_analysis_granular_sections.py

Requires numpy, pandas, matplotlib, pyfixest, pyarrow.
"""
import json
import os
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import numpy as np
import pandas as pd
import statsmodels.api as sm

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TMP = HERE / "_granular_sections_tmp"
TMP.mkdir(exist_ok=True)


# The definitions are modules now, so the gate imports them. It used to assemble the
# notebook's definition cells and skip its run cells by a banner -- and had to require
# the cell to define something at top level as well, because the loader cell's own
# docstring carried the banner's text. None of that is needed to import a module.
import sys as _sys
if str(ROOT) not in _sys.path:
    _sys.path.insert(0, str(ROOT))
import utils, report_lib, diffusion_lib, granular_lib                 # noqa: E402

LIBRARIES = (utils, report_lib, diffusion_lib, granular_lib)



_REAL_THETA_FROM_JULIA = utils._theta_from_julia
# The fixtures below have no theta.npy: they plant theta themselves. The file is gated in test_modules.py.
utils._theta_of_run = lambda data: None


def fixture_theta(on=True):
    """Put `load_parameters.jl` out of `model_theta`'s reach, or put it back.

    `model_theta` prefers that file over `stats.csv` -- the deliberate precedence, since
    it is what the economy on disk was solved at -- and as a module it finds the repo's
    copy from any working directory. A fixture that plants its own `theta` and checks a
    closed form against it therefore needs the real calibration out of the way. The
    precedence itself is gated in `test_extended_economy.py`, against the real file,
    which is where it belongs.
    """

    utils._theta_from_julia = ((lambda root=None: None) if on
                               else _REAL_THETA_FROM_JULIA)


def notebook_namespace():
    """Every name the four libraries define, in one namespace."""
    ns = {}
    for m in LIBRARIES:
        for k in vars(m):
            if not k.startswith("__"):
                ns[k] = getattr(m, k)
    for name, value in (("THETA_DEFAULT", 1.789),      # the notebook Constants cell's
                        ("NU_S_DEFAULT", 1.5),
                        ("EMPIRICAL_MEAN_LOG_D", 5.8)):
        ns.setdefault(name, value)
    return ns


NS = notebook_namespace()


def gate_identification():
    """
    The variety-count columns on the parameter axis, and the noise-to-signal mask.

    Julia appends dm/dN_s to the saved Jacobian, so the notebook receives them as
    ordinary columns; what has to hold here is that the two thresholds do different
    things — a structural zero must be reported as a zero, an entry whose Monte-Carlo
    standard deviation swamps it must be reported as unmeasured, and the two must never
    be pooled.
    """
    S, n_AA, n_coef, n_tau, R_d = 3, 4, 4, 1, 4
    n_gam = 6
    moment_block_sizes = [1, S - 1, R_d - 1, n_gam, n_coef, S]
    param_block_sizes = [1, S - 1, R_d - 1, n_gam, n_tau, S]
    n_rows, n_par = sum(moment_block_sizes), sum(param_block_sizes)

    rng = np.random.default_rng(0)
    E = rng.normal(0, 0.1, (n_rows, n_par))
    E_sd = np.abs(E) * 0.1                       # readable everywhere by default
    # the N_s block: exactly zero outside the zero-supplier rows, diagonal on them
    E[:, n_par - S:] = 0.0
    E_sd[:, n_par - S:] = 0.0
    for k in range(S):
        E[n_rows - S + k, n_par - S + k] = -0.25
        E_sd[n_rows - S + k, n_par - S + k] = 0.02
    # one entry deliberately drowned in noise: large elasticity, larger SD
    E[0, 0], E_sd[0, 0] = 0.4, 0.8

    data = {
        "industry": "aero", "mu": 2, "K": 0, "granular": True, "S": S, "n_AA": n_AA,
        "n_coef": n_coef, "n_tau": n_tau, "folder": TMP / "synthrun",
        "inference_step": "step3", "n_N_cols": S,
        "sector_names": [f"S{s}" for s in range(S)],
        "moment_block_sizes": moment_block_sizes,
        "param_block_sizes": param_block_sizes,
        "moment_block_names": ["Labor share", "Industry shares", "Downstream sales",
                               "Regional sourcing shares", "Extensive margin",
                               "Zero-supplier share"],
        "param_block_names": ["chi_L", "Industry shares", "Productivity",
                              "Comparative advantage", "Trade cost", "Variety count"],
        "moment_labels": [f"m{i}" for i in range(n_rows)],
        "param_labels": [f"p{i}" for i in range(n_par - S)]
                        + [f"N_s[S{s}]" for s in range(S)],
        "J": E / 2.0, "J_elast": E, "J_sd": E_sd / 2.0, "J_elast_sd": E_sd,
    }

    R = NS["jacobian_noise_ratio"](data)
    assert np.all(R[:, n_par - S:][: n_rows - S] == 0.0), "structural zeros must read 0"
    assert abs(R[0, 0] - 2.0) < 1e-12, R[0, 0]
    assert abs(R[1, 1] - 0.1) < 1e-12, R[1, 1]
    mask = NS["jacobian_noise_mask"](data, noise_max=NS["NOISE_MAX"])
    assert mask[0, 0] and mask.sum() == 1, mask.sum()
    print("noise ratio: exact zeros measured, the planted noisy entry is the only mask")

    df = NS["identification_summary"](data)
    assert df["share_exact_zero"].loc["Extensive margin", "Variety count"] == 1.0
    assert df["share_above"].loc["Zero-supplier share", "Variety count"] > 0
    assert df["share_readable"].loc["Labor share", "chi_L"] < 1.0
    assert df["share_live"].loc["Labor share", "chi_L"] == 0.0   # large but unmeasured
    print("identification summary: structural zeros, weak channels and noise separated")

    # the channel figure must not let an unmeasurable entry produce a bar
    axes = NS["plot_channel_elasticities"](data, noise_max=NS["NOISE_MAX"])
    assert len(axes) == 3

    out = TMP / "figs"
    out.mkdir(exist_ok=True)
    for fn in ("plot_identification_map", "plot_jacobian_thresholded",
               "plot_jacobian_noise", "plot_jacobian_full", "plot_jacobian_blocks"):
        NS[fn](data, save_to=str(out / f"{fn}.png"))
    print(NS["jacobian_block_summary"](data).round(3).to_string())

    # a run whose Jacobian has no variety-count columns must say so, not plot nonsense
    plain = dict(data,
                 param_block_names=data["param_block_names"][:-1],
                 param_block_sizes=data["param_block_sizes"][:-1],
                 param_labels=data["param_labels"][:n_par - S],
                 n_N_cols=0,
                 J=data["J"][:, :n_par - S], J_elast=E[:, :n_par - S],
                 J_sd=data["J_sd"][:, :n_par - S], J_elast_sd=E_sd[:, :n_par - S])
    try:
        NS["plot_channel_elasticities"](plain)
    except ValueError as e:
        print("expected failure without the variety-count columns:", str(e)[:80])
    else:
        raise AssertionError("should have raised")

    print("ALL OK")

def gate_untargeted():
    """PPML against statsmodels, then the a_ir panel and the moment end to end."""
    rng = np.random.default_rng(7)

    # ---------------------------------------------------------------------------
    # 1. fepois_fit — the thin pyfixest wrapper — against statsmodels' Poisson GLM with
    #    EXPLICIT group dummies. Different algorithm, same estimand: what is being gated
    #    is that the formula, the weights and the absorbed fixed effect are wired the way
    #    the moment intends, not pyfixest's own arithmetic.
    # ---------------------------------------------------------------------------
    n, n_g = 4000, 12
    g = rng.integers(0, n_g, n)
    x1 = rng.normal(0, 1, n)
    a_g = rng.normal(0, 0.7, n_g)
    eta_true = -0.35
    mu_true = np.exp(a_g[g] + x1 * eta_true)
    y = rng.poisson(mu_true).astype(float)

    d = pd.DataFrame({"a_ir": y, "log_distance": x1, "fe_group": g.astype(str),
                      "sample_weight": np.ones(n), "cluster": g.astype(str)})
    fit = NS["fepois_fit"](d, "a_ir", cluster=None)
    beta = float(fit.coef()["log_distance"])

    D = pd.get_dummies(pd.Series(g), drop_first=False).to_numpy(dtype=float)
    sm_fit = sm.GLM(y, np.column_stack([x1, D]), family=sm.families.Poisson()).fit()
    print("beta   pyfixest:", beta, " statsmodels:", sm_fit.params[0])
    assert abs(beta - sm_fit.params[0]) < 1e-6, "beta mismatch"

    # a non-count outcome: PPML is a conditional-MEAN estimator, shares are legitimate
    d_share = d.assign(a_ir=mu_true * rng.gamma(3, 1 / 3, n))
    b_share = float(NS["fepois_fit"](d_share, "a_ir", cluster=None).coef()["log_distance"])
    assert abs(b_share - eta_true) < 0.1, b_share
    print("continuous (share-like) outcome recovers the truth:", b_share)

    # weights and clustering must both go through
    d_w = d.assign(sample_weight=rng.gamma(2.0, 0.5, n))
    fw = NS["fepois_fit"](d_w, "a_ir", cluster="cluster")
    print("weighted + CRV1 se:", float(fw.se()["log_distance"]),
          " classical se:", float(fit.se()["log_distance"]))

    # ---------------------------------------------------------------------------
    # 2. End to end on a synthetic run tree with a PLANTED distance decay
    # ---------------------------------------------------------------------------
    S, R, R_d, N_rho = 4, 30, 8, 60
    folder = TMP / "synthrun_unt"
    inp = TMP / "synthinput_unt"
    folder.mkdir(parents=True, exist_ok=True)
    inp.mkdir(parents=True, exist_ok=True)

    coords = rng.uniform(0, 400, (R, 2))
    Dm = np.sqrt(((coords[:, None, :] - coords[None, :, :]) ** 2).sum(-1))
    np.fill_diagonal(Dm, 0.0)
    np.save(inp / "distances.npy", Dm)
    downstream = np.sort(rng.choice(R, R_d, replace=False)) + 1     # 1-based R-indices

    ETA_PLANT = -0.45
    rows = []
    siren = 0
    for s in range(1, S + 1):
        for rho in range(1, N_rho + 1):
            l = int(rng.integers(1, R + 1))                # the winning cell
            siren += 1
            served = False
            for r in downstream:
                d = max(Dm[l - 1, r - 1], 1.0)
                p = np.clip(0.85 * (d / 50.0) ** (-0.5), 0.02, 0.95)
                if rng.random() < p:                       # extensive margin
                    served = True
                    val = np.exp(ETA_PLANT * np.log(d)) * rng.gamma(4, 0.25)
                    rows.append({"SIREN": siren, "A129": s, "ze2010": l,
                                 "ze2010_downstream": int(r), "share": val,
                                 "downstream_purchase": 1.0 + 0.1 * (r % 3),
                                 "intermediate_derivative": 0.0,
                                 "productivity": float(rng.lognormal(0, 0.5)),
                                 "sample_weight": 1.0 / N_rho})
            if not served:                                 # non-winners are not suppliers
                siren -= 1
    sup = pd.DataFrame(rows)
    sup.to_parquet(folder / "suppliers.parquet")
    print(f"\nsynthetic suppliers.parquet: {len(sup):,} linkages, "
          f"{sup.SIREN.nunique():,} suppliers, {R_d} downstream regions")

    data = {"industry": "auto", "mu": 1, "S": S, "R": R, "step_dir": "step1",
            "folder": folder, "input_folder": inp,
            "suppliers_path": folder / "suppliers.parquet",
            "suppliers": pd.read_parquet(folder / "suppliers.parquet")}

    panel = NS["build_a_ir_panel"](data)
    n_firms = sup.SIREN.nunique()
    assert len(panel) == n_firms * R_d, (len(panel), n_firms * R_d)
    assert panel["a_ir"].min() == 0.0 and (panel["a_ir"] > 0).any()
    tot = panel.groupby("SIREN")["a_ir"].sum()
    assert np.allclose(tot.values, 1.0), tot.describe()      # shares add to one per firm
    d_check = panel.sample(200, random_state=0)
    assert np.allclose(d_check["distance"].to_numpy(),
                       Dm[d_check["ze2010"] - 1, d_check["ze2010_downstream"] - 1])
    assert (panel["log_distance"] >= 0).all()
    print("panel: zero-filled, a_ir sums to 1 per supplier, distances match distances.npy")

    res_auto = NS["estimate_untargeted_moment"](data, panel=panel)
    assert res_auto["eta"] < 0, res_auto["eta"]
    print(f"planted eta = {ETA_PLANT} (plus the extensive margin, so |eta| should exceed it)")

    # ------------------------------------------- the finite-variety parquet ----
    # The post-hoc economy is now `n_rep` independent realisations with `replication`
    # and `variety` columns. Three things must hold, and the second is the one that
    # would fail silently: pooling varieties into multi-variety firms must NOT pool
    # across economies, or the ladder rung reports a firm with n_rep times as many
    # varieties as the model gives it and a correspondingly flatter profile.
    B_REP = 3
    rng_rep = np.random.default_rng(23)
    sup_rep = pd.concat(
        [sup.assign(SIREN=sup["SIREN"].astype(str) + f"-r{b}",
                    variety=lambda d: d.groupby(["ze2010", "A129"]).cumcount() + 1,
                    replication=b,
                    # the realisations must genuinely DIFFER, or the dispersion this
                    # block is about is zero by construction and asserts nothing
                    share=lambda d, _b=b: d["share"].to_numpy()
                          * np.exp(rng_rep.normal(0, 0.35, len(d))))
         for b in range(1, B_REP + 1)], ignore_index=True)
    data_rep = dict(data, suppliers=sup_rep)

    # (a) one realisation is exactly the original panel's shape
    p1 = NS["build_a_ir_panel"](data_rep, replication=1)
    assert p1.attrs["n_replications"] == 1 and p1.attrs["replication"] == 1
    assert len(p1) == n_firms * R_d, (len(p1), n_firms * R_d)
    assert np.allclose(p1.groupby("SIREN")["a_ir"].sum().to_numpy(), 1.0)

    # (b) pooled: firms stay distinct across economies under the default key ...
    p_all = NS["build_a_ir_panel"](data_rep)
    assert p_all.attrs["n_replications"] == B_REP
    assert p_all["SIREN"].nunique() == B_REP * n_firms, p_all["SIREN"].nunique()
    assert np.allclose(p_all.groupby("SIREN")["a_ir"].sum().to_numpy(), 1.0)
    # ... AND under an aggregating key, which must silently carry `replication`
    p_pool = NS["build_a_ir_panel"](data_rep, firm_key=("ze2010", "A129"))
    p_one = NS["build_a_ir_panel"](data_rep, firm_key=("ze2010", "A129"), replication=1)
    assert p_pool["SIREN"].nunique() == B_REP * p_one["SIREN"].nunique(), \
        "an aggregating firm_key merged economies into one firm"
    assert np.allclose(p_pool.groupby("SIREN")["a_ir"].sum().to_numpy(), 1.0)

    # (c) the across-replication estimate: one row per economy, and the pooled interval
    #     is the tighter one — which is exactly why it is not the one to report
    per = NS["untargeted_across_replications"](data_rep, verbose=False)
    assert len(per) == B_REP and (per["eta"] < 0).all(), per
    assert per.attrs["pooled_se"] < per["se_within"].mean(), \
        "pooling economies must tighten the clustered se — that is the defect being flagged"
    assert per.attrs["sd_across"] > 0.0, "the realisations must differ for this to bite"
    # a parquet with no `replication` column is one economy and must still work
    solo = NS["untargeted_across_replications"](data, verbose=False)
    assert len(solo) == 1 and solo.index[0] is None
    try:
        NS["build_a_ir_panel"](data, replication=1)
    except KeyError as e:
        print("expected on a tree with no replication column:", str(e)[:60], "...")
    else:
        raise AssertionError("should have raised")
    print(f"finite-variety panel: {B_REP} economies kept distinct, aggregating firm_key "
          f"does not merge them, pooled se {per.attrs['pooled_se']:.4f} vs sd across "
          f"draws {per.attrs['sd_across']:.4f}")

    # ---------------------------------------------------------------------------
    #    The STRUCTURAL moment: Lambda, the closed-form margins, and the gap. These
    #    replace the estimated decomposition, so what is gated is the arithmetic of
    #    `attach_lambda` (against a direct loop) and the shares (against their formula).
    # ---------------------------------------------------------------------------
    fixture_theta(True)                  # the fixture's own theta, not the repo's
    S_l, R_l = 2, 6
    aa_of_ze = np.array([0, 0, 1, 1, 2, 2])
    T_aa = np.array([[1.0, 0.4, 0.25], [0.7, 1.3, 0.9]])
    cell_mask = np.ones((S_l, R_l), dtype=bool)
    cell_mask[1, 5] = False                                # one cell out of the economy
    coords_l = rng.uniform(0, 200, (R_l, 2))
    D_l = np.sqrt(((coords_l[:, None, :] - coords_l[None, :, :]) ** 2).sum(-1))
    np.fill_diagonal(D_l, 0.0)
    inp_l = TMP / "synthinput_lam"
    inp_l.mkdir(exist_ok=True)
    np.save(inp_l / "distances.npy", D_l)
    al_l, th_l, R_d_l = 0.35, 1.4, 3
    n_T = int(np.ones((S_l, 3), dtype=bool).sum())
    bp_l = np.concatenate([[0.1], np.full(S_l, 0.2), np.full(R_d_l, 0.3), [al_l], [0.0],
                           T_aa.ravel()])
    data_l = {"industry": "auto", "mu": 1, "S": S_l, "R": R_l, "n_AA": 3, "n_tau": 1,
              "step_dir": "step1", "folder": TMP, "input_folder": inp_l,
              "aa_names": ["a", "b", "c"], "aa_of_ze": aa_of_ze,
              "AA_ACTIVE": np.ones((S_l, 3), dtype=bool), "CELL_MASK": cell_mask,
              "T_ACTIVE": np.hstack([np.ones((S_l, 3), dtype=bool), np.zeros((S_l, 1), dtype=bool)]),
              "T_REF_AA": np.array([0, 0]), "best_params": bp_l, "emp_pi_r": np.full(R_d_l, 1.0 / R_d_l),
              "coefs": pd.DataFrame({"stat": ["theta"], "value": [th_l]}),
              "sector_names": ["s0", "s1"]}

    rows_l = []
    for i_f, (cell, sec) in enumerate([(0, 1), (2, 1), (3, 2), (4, 2), (1, 1)]):
        for b in range(1, R_d_l + 1):
            rows_l.append({"SIREN": f"f{i_f}", "A129": sec, "ze2010": cell + 1,
                           "ze2010_downstream": b, "share": 1.0 + 0.1 * b,
                           "downstream_purchase": 1.0, "productivity": 0.5 + 0.3 * i_f,
                           "sample_weight": 1.0, "intermediate_derivative": 0.0})
    data_l["suppliers"] = pd.DataFrame(rows_l)
    data_l["suppliers_path"] = "synthetic"
    pan_l = NS["build_a_ir_panel"](data_l)
    pan_l = NS["attach_lambda"](data_l, pan_l)

    # Lambda against a direct loop over the definition. T enters REF-NORMALISED, exactly
    # as `unpack_params` normalises it inside the model — T is identified only up to a
    # per-sector scale, and Lambda inherits that normalisation.
    T_norm = T_aa / T_aa[:, data_l["T_REF_AA"]][np.arange(S_l), np.arange(S_l)][:, None]
    Tze = T_norm[:, aa_of_ze]
    dfl = np.maximum(D_l, 1.0)
    ok = True
    for k in range(0, len(pan_l), 3):
        row = pan_l.iloc[k]
        sx, ox, bx = int(row["A129"]) - 1, int(row["ze2010"]) - 1, \
            int(row["ze2010_downstream"]) - 1
        phi = sum(Tze[sx, l] * (dfl[l, bx] ** al_l) ** (-th_l)
                  for l in range(R_l) if cell_mask[sx, l] and l != ox)
        lam = phi * (dfl[ox, bx] ** al_l) ** th_l * row["productivity"] ** (-th_l)
        ok &= abs(lam - row["lambda_ir"]) < 1e-10 * max(1.0, abs(lam))
    assert ok, "attach_lambda disagrees with a direct loop over its own definition"
    print("attach_lambda: Lambda matches a direct loop over (T, w tau, Phi_{-r'})")

    # an aggregated panel has no pair-level draw, so it must be refused
    try:
        NS["attach_lambda"](data_l, NS["build_a_ir_panel"](data_l,
                                                           firm_key=("ze2010", "A129")))
        raise AssertionError("attach_lambda accepted a pooled panel")
    except ValueError as e:
        print("expected on a pooled panel:", str(e)[:70], "...")

    # the shares are the formula, exactly: no identity to fail
    sres_l = NS["structural_eta"](data_l, pan_l, verbose=False)
    nu_l = NS["model_nu_s"](data_l)
    num = th_l * sres_l["E_lambda"]
    den = num + (nu_l - 1.0) * sres_l["E_open"]
    assert abs(sres_l["share_ext"] - num / den) < 1e-12
    assert abs(sres_l["share_ext"] + sres_l["share_int"] - 1.0) < 1e-12
    assert abs(sres_l["eta_struct"] - (sres_l["eta_struct_ext"]
                                       + sres_l["eta_struct_int"])) < 1e-12
    print("structural_eta: the two shares are the closed form and sum to one exactly")

    # the served indicator the extensive-margin regression runs on    # the served indicator the extensive-margin regression runs on
    assert set(np.unique(panel["served"])) <= {0.0, 1.0}
    assert np.allclose(panel["served"].to_numpy(), (panel["a_ir"] > 0).astype(float))

    # a second industry so the joint table/figure paths are exercised
    data2 = dict(data, industry="aero")
    res_aero = NS["estimate_untargeted_moment"](data2, panel=panel)

    # ONE specification, and it is the two-way effect: the reduced form's own design, and
    # the variation the appendix's derivative is taken along. The result is flat — there is
    # no `specs` dict any more, because there is nothing to choose between.
    assert set(NS["BASELINE_FE"].split(" + ")) == {"fe_group", "SIREN"}
    assert res_auto["fe"] == NS["BASELINE_FE"] and "specs" not in res_auto
    assert abs(res_auto["dg"] - NS["delta_over_gamma_from_eta"](res_auto["eta"])) < 1e-12
    # the map is monotone and compressive, and bounded by 1/mean(log d)
    assert abs(res_auto["dg"]) < abs(res_auto["eta"]) + 1e-12
    assert abs(res_auto["dg"]) < 1.0 / NS["EMPIRICAL_MEAN_LOG_D"]
    # the round trip through the two maps must return the elasticity it started from
    e = res_auto["eta"]
    assert abs(NS["eta_from_delta_over_gamma"](NS["delta_over_gamma_from_eta"](e)) - e) < 1e-10
    print("delta/gamma map: monotone, compressive, bounded, and invertible")

    summ = NS["untargeted_summary"]([res_auto, res_aero])
    print("\n", summ.to_string())
    assert "delta/gamma (data)" in summ.columns and summ["delta/gamma (model)"].notna().all()
    # the paper reads one scale: no elasticity column anywhere in the table
    assert "eta (model)" not in summ.columns and "se" not in summ.columns
    # ONE row per industry: the section reports one specification, and the fixed effect it
    # was run under is a column rather than a second index level
    assert len(summ) == 2 and list(summ.index.names) == ["industry"]
    assert set(summ["fixed effect"]) == {NS["BASELINE_FE_LABEL"]}

    out = TMP / "figs"
    out.mkdir(exist_ok=True)
    NS["plot_untargeted_moment"]([res_auto, res_aero], save_to=str(out / "untargeted.png"))
    # the a_ir distance profile is gone: the section reports one number per rung, and a
    # bin-dummy figure of the same regression was one picture too many
    assert "plot_a_ir_profile" not in NS and "a_ir_bin_profile" not in NS

    # ---------------------------------------------------------------------------
    # 3. The specification ladder: is the gap with the reduced form a specification
    #    difference? Each rung has a property that must hold whatever the data.
    # ---------------------------------------------------------------------------
    lin = NS["linear_delta_over_gamma"](panel)
    # the closed form the markdown quotes: delta/gamma ~= eta / (1 + |eta| mean log d),
    # so a level-linear ratio can never exceed 1/mean(log d) in magnitude
    assert abs(lin["delta_over_gamma"]) < 1.0 / lin["mean_log_distance"] + 1e-9, lin
    # and the same fit read at the mean distance is strictly steeper than at d = 1 km
    assert abs(lin["elasticity_at_mean_d"]) > abs(lin["delta_over_gamma"]), lin
    # inverting the map must return the elasticity it came from
    r = NS["eta_from_delta_over_gamma"](-0.1, 5.0)
    assert abs(-0.1 - r / (1 + abs(r) * 5.0)) < 1e-12, r
    print("linear form: ratio below the 1/mean(log d) ceiling, inversion is exact")

    # pooling every variety of a (region, sector) into one firm must give strictly fewer
    # suppliers and leave the shares a proper distribution
    firms = NS["build_a_ir_panel"](data, firm_key=("ze2010", "A129"))
    assert firms["SIREN"].nunique() < panel["SIREN"].nunique()
    tot_f = firms.groupby("SIREN")["a_ir"].sum()
    assert np.allclose(tot_f.values, 1.0), tot_f.describe()
    assert len(firms) == firms["SIREN"].nunique() * R_d
    # a pooled firm serves at least as many regions as its varieties did separately
    assert (firms["a_ir"] > 0).mean() >= (panel["a_ir"] > 0).mean()
    print("multi-variety pooling: fewer suppliers, shares still sum to one, denser grid")

    ladder = NS["untargeted_specification_ladder"](data, panel=panel, structural=sres_l)
    # exactly the rows the paper shows, and no elasticity column: only the delta/gamma
    # reading is comparable to Table 3
    assert list(ladder.index) == ["Baseline eta (PPML)", "Level-linear refit",
                                  "Multi-variety firms", "Structural eta",
                                  "Empirical delta/gamma (Table 3)"], list(ladder.index)
    assert "eta" not in ladder.columns and "se" not in ladder.columns
    assert abs(ladder.loc["Baseline eta (PPML)", "delta/gamma"]
               - NS["delta_over_gamma_from_eta"](res_auto["eta"])) < 1e-12
    assert ladder.loc["Empirical delta/gamma (Table 3)", "delta/gamma"] == \
        NS["EMPIRICAL_DELTA_OVER_GAMMA"]["auto"]["estimate"]
    # the level-linear refit is a RUNG now, since it carries one part of the gap
    assert abs(ladder.loc["Level-linear refit", "delta/gamma"]
               - lin["delta_over_gamma"]) < 1e-12
    # the structural rung is computed, so it has no interval
    assert not np.isfinite(ladder.loc["Structural eta", "ci_lo"])
    # the multi-variety rung is estimated on the pooled panel, so on fewer observations
    assert (ladder.loc["Multi-variety firms", "n_obs"]
            < ladder.loc["Baseline eta (PPML)", "n_obs"])
    # every interval that exists is on the delta/gamma scale and brackets its point
    iv = ladder[np.isfinite(ladder["ci_lo"])]
    assert (iv["ci_lo"] <= iv["delta/gamma"]).all()
    assert (iv["delta/gamma"] <= iv["ci_hi"]).all()
    assert np.isfinite(ladder["delta/gamma"]).all()
    NS["plot_untargeted_ladder"](ladder, "auto", save_to=str(out / "ladder.png"))
    print("specification ladder: five rows, delta/gamma only, baseline reproduced")

    # theta*alpha is read off the RUN's own best_params, not carried in the markdown:
    # layout [chi_L(1) | chi_s(S) | A(R_d) | alpha(N_TAU) | kappa(1) | T(active (s,AA))]
    S_t, R_t, n_AA_t, alpha_t = 3, 4, 5, 0.37
    aa_active = np.zeros((S_t, n_AA_t), dtype=bool)
    aa_active[:, :2] = True
    bp = np.concatenate([[0.1], np.full(S_t, 0.2), np.full(R_t, 0.3), [alpha_t], [0.0],
                         np.full(int(aa_active.sum()), 1.0)])
    d_ta = {"best_params": bp, "S": S_t, "n_tau": 1, "aa_names": ["a"] * R_t,
            "AA_ACTIVE": aa_active, "coefs": None, "folder": ".", "step_dir": "step1",
            "T_ACTIVE": np.hstack([aa_active, np.zeros((S_t, 1), dtype=bool)])}
    assert abs(NS["theta_alpha"](d_ta) - NS["THETA_DEFAULT"] * alpha_t) < 1e-12
    try:                                   # a flag mismatch must be an error, not a number
        NS["theta_alpha"](dict(d_ta, best_params=bp[:-1]))
        raise AssertionError("theta_alpha accepted a mis-sized best_params")
    except ValueError as e:
        print("expected on a mis-sized best_params:", str(e)[:70], "...")
    print("theta*alpha: read off best_params by the raw layout")

    # controls path
    NS["estimate_untargeted_moment"](data, panel=panel, controls=("log_productivity",))

    # ---------------------------------------------------------------------------
    # 4. The granular derivation (appendix, "Untargeted moment: the granular case"),
    #    gated on an economy built the way the model builds one: Frechet draws, the
    #    lowest-cost origin takes the whole variety, CES demand within the sector. The
    #    derivation makes three claims, and none of them is a matter of taste.
    # ---------------------------------------------------------------------------
    rg = np.random.default_rng(11)
    Rc, Rb, Nv, th, al, nus = 12, 10, 300, 1.0, 0.4, 1.5
    xy = rg.uniform(0, 300, (Rc, 2))
    Dg = np.maximum(np.sqrt(((xy[:, None, :] - xy[None, :Rb, :]) ** 2).sum(-1)), 1.0)
    Tc = rg.lognormal(0, 0.8, Rc)
    Yb = rg.lognormal(0, 0.8, Rb)
    taug = Dg ** al
    zg = (Tc[:, None] / rg.exponential(1.0, (Rc, Nv))) ** (1 / th)
    costs = taug[:, None, :] / zg[:, :, None]                      # (Rc, Nv, Rb)
    wing = costs.argmin(axis=0)
    pmin = costs.min(axis=0)
    Pb = (pmin ** (1 - nus)).sum(axis=0) ** (1 / (1 - nus))
    Xg = (pmin / Pb) ** (1 - nus) * Yb                             # (Nv, Rb)

    recs = [(f"{wing[v, r]}-{v}", wing[v, r], r, Xg[v, r])
            for v in range(Nv) for r in range(Rb)]
    g = pd.DataFrame(recs, columns=["SIREN", "cell", "buyer", "X"])
    tot_i = g.groupby("SIREN")["X"].sum()
    fm = g.drop_duplicates("SIREN")[["SIREN", "cell"]]
    gp = fm.merge(pd.DataFrame({"buyer": range(Rb)}), how="cross").merge(
        g[["SIREN", "buyer", "X"]], on=["SIREN", "buyer"], how="left")
    gp["X"] = gp["X"].fillna(0.0)
    gp["a_ir"] = gp["X"] / gp["SIREN"].map(tot_i)
    gp["log_distance"] = np.log(Dg[gp["cell"].to_numpy(), gp["buyer"].to_numpy()])
    gp["served"] = (gp["a_ir"] > 0).astype(float)
    gp["fe_group"] = gp["buyer"].astype(str)
    gp["cluster"] = gp["cell"].astype(str)
    gp["sample_weight"] = 1.0

    b_tot = float(NS["fepois_fit"](gp, "a_ir", fixed_effects=NS["BASELINE_FE"],
                                   cluster=None).coef()["log_distance"])
    b_ext = float(NS["fepois_fit"](gp, "served", fixed_effects=NS["BASELINE_FE"],
                                   cluster=None).coef()["log_distance"])
    b_int = float(NS["fepois_fit"](gp[gp["a_ir"] > 0], "a_ir", fixed_effects=NS["BASELINE_FE"],
                                   cluster=None).coef()["log_distance"])
    print(f"\ngranular economy: theta*alpha = {th * al:.3f}, (1-nu_s)*alpha = "
          f"{(1 - nus) * al:.3f}")
    print(f"  total {b_tot:+.4f} (net {b_tot / (th * al):+.2f})   "
          f"ext {b_ext:+.4f} (net {b_ext / (th * al):+.2f})   "
          f"int {b_int:+.4f} (net {b_int / (th * al):+.2f})")
    # (a) conditional on winning, the share responds at the CES elasticity, EXACTLY: the
    #     supplier effect holds c/z and the portfolio total fixed, the buyer effect holds
    #     P_sr fixed, so log a is linear in log d with slope (1 - nu_s) alpha
    assert abs(b_int - (1 - nus) * al) < 1e-6, (b_int, (1 - nus) * al)
    # (b) E(Lambda | win) = 1 - gamma, so the extensive margin is the trade elasticity
    assert abs(b_ext / (th * al) + 1.0) < 0.25, b_ext / (th * al)
    #     and Lambda is exponential across draws, so E(exp(-Lambda)) is the serving rate.
    #     Lambda is computable in closed form here because the economy is known.
    Phi_all = (Tc[:, None] * taug ** (-th)).sum(0)                    # (Rb,)
    own = Tc[:, None] * taug ** (-th)
    o_i = gp["cell"].to_numpy()
    b_i = gp["buyer"].to_numpy()
    v_i = np.array([int(sr.split("-")[1]) for sr in gp["SIREN"]])
    lam_g = ((Phi_all[b_i] - own[o_i, b_i]) * taug[o_i, b_i] ** th
             * zg[o_i, v_i] ** (-th))
    p_exp = float(np.mean(np.exp(-lam_g)))
    rate = float(gp["served"].mean())
    # the panel keeps only varieties that won somewhere, so its serving rate is
    # conditional on Sup = 1 while E(exp(-Lambda)) is unconditional: the ratio sits below
    # one by the selection factor, and a ratio at or above one means Lambda is too small
    print(f"  E(exp(-Lambda)) = {p_exp:.3f} against a serving rate of {rate:.3f} "
          f"(ratio {p_exp / rate:.2f}, below one by the Sup = 1 conditioning)")
    assert 0.5 <= p_exp / rate <= 1.05, (p_exp, rate)
    # (c) the cross-sectional total is steeper than the structural comparative static,
    #     and pooling the varieties of a cell removes the gap by removing the selection
    gp2 = gp.assign(SIREN=gp["cell"].astype(str))
    gp2 = gp2.groupby(["SIREN", "buyer", "log_distance", "fe_group", "cluster"],
                      as_index=False)["X"].sum()
    gp2["a_ir"] = gp2["X"] / gp2["SIREN"].map(gp2.groupby("SIREN")["X"].sum())
    gp2["served"] = (gp2["a_ir"] > 0).astype(float)
    gp2["sample_weight"] = 1.0
    p_ext = float(NS["fepois_fit"](gp2, "served", fixed_effects=NS["BASELINE_FE"],
                                   cluster=None).coef()["log_distance"])
    assert abs(b_tot) > abs(b_ext + b_int) + 1e-3, (b_tot, b_ext + b_int)
    assert abs(p_ext) < abs(b_ext), (p_ext, b_ext)        # pooled cells serve everyone
    print("  granular derivation: intensive == (1-nu_s)alpha exactly, extensive ~ "
          "-theta*alpha, and pooling kills the extensive margin")

    # a missing artefact must say what is missing
    try:
        NS["build_a_ir_panel"](dict(data, suppliers=None))
    except FileNotFoundError as e:
        print("\nexpected:", str(e)[:70], "...")
    else:
        raise AssertionError("should have raised")

    print("\nALL OK")
    fixture_theta(False)                 # restore the real precedence

def gate_comparative_advantage():
    """The T layout, the closed-form win probabilities, and the three measurements."""
    rng = np.random.default_rng(11)

    # ---------------------------------------------------------------- synthetic run
    S, R, n_AA, n_tau = 4, 24, 6, 1
    THETA, ALPHA = 1.789, 0.30
    inp = TMP / "synthinput_ca"
    folder = TMP / "synthrun_ca"
    (folder / "step3").mkdir(parents=True, exist_ok=True)
    inp.mkdir(parents=True, exist_ok=True)

    coords = rng.uniform(0, 500, (R, 2))
    D = np.sqrt(((coords[:, None, :] - coords[None, :, :]) ** 2).sum(-1))
    np.fill_diagonal(D, 0.0)
    np.save(inp / "distances.npy", D)

    # the first n_AA regions are the downstream ones (so N_downstream flags them)
    N_down = np.zeros(R); N_down[:n_AA] = 3.0
    aa_of_ze = rng.integers(0, n_AA, R); aa_of_ze[:n_AA] = np.arange(n_AA)
    AA_ACTIVE = rng.random((S, n_AA)) < 0.8
    for s in range(S):                      # every sector needs at least two live areas
        AA_ACTIVE[s, :2] = True
    CELL_MASK = AA_ACTIVE[:, aa_of_ze]
    T_REF_AA = np.array([np.flatnonzero(AA_ACTIVE[s])[0] for s in range(S)])

    # planted T: sector 0 has one area with a large edge, sector 1 has a flat profile
    T_true = np.zeros((S, n_AA))
    for s in range(S):
        act = np.flatnonzero(AA_ACTIVE[s])
        T_true[s, act] = np.exp(rng.normal(0, 0.15 if s == 1 else 0.6, act.size))
    BIG_GAP = 3.0
    top0 = np.flatnonzero(AA_ACTIVE[0])[1]
    T_true[0, top0] = np.exp(np.median(np.log(T_true[0, AA_ACTIVE[0]])) + BIG_GAP)

    n_T = int(AA_ACTIVE.sum())
    best_params = np.concatenate([
        [0.4],                                     # chi_L
        rng.uniform(0.5, 1.5, S),                  # chi_s
        rng.uniform(0.5, 1.5, n_AA),               # A (R_downstream == n_AA)
        [ALPHA],                                   # alpha
        [0.0],                                     # kappa = 0: T_ls = T_a
        T_true[AA_ACTIVE],                         # T, s-major over (S, n_AA); no foreign supplier here
    ])

    # sector codes deliberately NOT in the model's 0..S order, so a table that comes
    # back sorted by code proves the ordering is applied rather than inherited
    sector_names = ["C29A", "C10Z", "C25A", "C22B"][:S]
    ze_codes = [f"{2000 + i:04d}" for i in range(R)]
    data = {
        "industry": "aero", "mu": 2, "S": S, "R": R, "n_AA": n_AA, "n_tau": n_tau,
        "folder": folder, "input_folder": inp, "step_dir": "step3",
        "sector_names": sector_names,
        "aa_names": [ze_codes[a] for a in range(n_AA)],
        "filter_N_upstream_df": pd.DataFrame(
            {"ze2010": ze_codes * S, "A129": np.repeat(sector_names, R)}),
        "france": pd.DataFrame({"ze2010": ze_codes,
                                "ze2010_name": [f"Zone {c}" for c in ze_codes]}),
        "aa_of_ze": aa_of_ze, "AA_ACTIVE": AA_ACTIVE, "CELL_MASK": CELL_MASK,
        "T_ACTIVE": np.hstack([AA_ACTIVE, np.zeros((S, 1), dtype=bool)]),   # no import here
        "T_REF_AA": T_REF_AA, "N_downstream": N_down,
        "emp_pi_r": rng.dirichlet(np.ones(n_AA)),
        # observed AA-level sourcing shares: what the Sinkhorn inversion targets, and
        # the empirical half of the covariance split
        "emp_gamma_aa": np.where(AA_ACTIVE, rng.uniform(0.01, 0.4, (S, n_AA)), 0.0),
        "best_params": best_params,
        "coefs": pd.DataFrame({"value": [1.0]}),        # no `theta` entry -> the default
    }

    # ------------------------------------------------------------------ unpack
    est = NS["unpack_estimated_T"](data)
    assert abs(est["alpha"][0] - ALPHA) < 1e-12
    assert abs(est["theta"] - 1.789) < 1e-12, est["theta"]
    for s in range(S):
        ref = T_REF_AA[s]
        assert abs(est["T"][s, ref] - 1.0) < 1e-12                     # ref-normalised
        act = np.flatnonzero(AA_ACTIVE[s])
        assert np.allclose(est["T"][s, act], T_true[s, act] / T_true[s, ref])
        assert np.all(est["T"][s, ~AA_ACTIVE[s]] == 0.0)
    print("unpack_estimated_T: layout + reference normalisation OK")

    try:
        NS["unpack_estimated_T"](dict(data, best_params=best_params[:-1]))
    except ValueError as e:
        print("expected on a length mismatch:", str(e)[:60], "...")
    else:
        raise AssertionError("should have raised")

    # ------------------------------------------------------------------ geometry
    geom = NS["sourcing_geometry"](data)
    for s, blk in geom["by_sector"].items():
        assert np.allclose(blk["rho"].sum(axis=0), 1.0)                 # a proper distribution
        assert blk["rho"].shape == (blk["cells"].size, n_AA)
        # rho is the closed form, recomputed independently here
        Tc = est["T"][s, aa_of_ze[blk["cells"]]]
        d = np.maximum(D[np.ix_(blk["cells"], np.arange(n_AA))], 1.0)
        psi = Tc[:, None] * d ** (-THETA * ALPHA)
        assert np.allclose(blk["rho"], psi / psi.sum(0, keepdims=True))
    print("sourcing_geometry: win probabilities match the closed form and sum to one")

    # alpha = 0 -> the same distribution for every buyer, proportional to T
    g0 = NS["sourcing_geometry"](data, alpha=0.0)
    for s, blk in g0["by_sector"].items():
        assert np.allclose(blk["rho"], blk["rho"][:, :1])
        Tc = est["T"][s, aa_of_ze[blk["cells"]]]
        assert np.allclose(blk["rho"][:, 0], Tc / Tc.sum())
    # T equalised -> pure gravity
    gT = NS["sourcing_geometry"](data, equalise_T=True)
    for s, blk in gT["by_sector"].items():
        assert np.allclose(blk["T_cell"], 1.0)
    print("counterfactual geometries behave (alpha=0 buyer-invariant; T equalised = gravity)")

    # ------------------------------------------------------- distance equivalence
    eq = NS["ca_distance_equivalence"](data)
    ta = THETA * ALPHA
    assert abs(eq.attrs["theta_alpha"] - ta) < 1e-12
    # sector 0 carries the planted gap, in T RATIOS so the reference normalisation cancels
    S0, S1 = sector_names[0], sector_names[1]
    assert abs(eq.loc[S0, "dlogT_top_vs_median"] - BIG_GAP) < 1e-9, \
        eq.loc[S0, "dlogT_top_vs_median"]
    assert abs(eq.loc[S0, "equiv_log_d"] - BIG_GAP / ta) < 1e-9
    assert eq.loc[S0, "CA_beats_typical_geography"]          # 3/0.53 = 5.7 log points
    assert not eq.loc[S1, "CA_beats_typical_geography"]      # the flat sector
    # the extreme range is anchored at the own-region cell (distance floored at 1 km), so
    # it is much wider than the spread a buyer typically faces
    assert (eq["geo_log_range"] > eq["geo_log_spread"]).all()
    print(eq[["top_area", "dlogT_top_vs_median", "equiv_log_d", "geo_log_spread",
              "geo_log_range", "CA_beats_typical_geography"]].to_string())

    # --------------------------------------------------------- variance decomposition
    vd = NS["ca_variance_decomposition"](data)
    tot = vd["share_CA"] + vd["share_distance"] + vd["share_covariance"]
    assert np.allclose(tot.to_numpy(), 1.0), tot                 # the identity is exact
    assert vd.loc[S0, "ratio_CA_over_distance"] > vd.loc[S1, "ratio_CA_over_distance"]
    print("\n", vd.to_string())

    # ------------------------------------------------------- the exact win test
    wm = NS["ca_win_margin"](data)
    w_buy = data["emp_pi_r"] / data["emp_pi_r"].sum()
    for s in range(S):
        name = sector_names[s]
        if name not in wm.index:
            continue
        blk = geom["by_sector"][s]
        act = np.flatnonzero(AA_ACTIVE[s])
        top = int(act[np.argmax(est["T"][s, act])])
        in_top = blk["areas"] == top
        # the margin must be the closed form, recomputed here from scratch
        score = np.log(est["T"][s, blk["areas"]])[:, None] - ta * np.log(blk["distance"])
        margin = (score[in_top].max(0) - score[~in_top].max(0)) / ta
        assert abs(wm.loc[name, "mean_win_margin"] - float(margin @ w_buy)) < 1e-9
        assert abs(wm.loc[name, "share_buyers_won"] - float((margin > 0) @ w_buy)) < 1e-12
        # a positive margin must mean the argmax cell really is in the top area
        winner_in_top = in_top[blk["rho"].argmax(axis=0)]
        assert np.array_equal(margin > 0, winner_in_top)
        # the within-area handicap is pure distance: T cancels inside an area
        ld = np.log(blk["distance"])
        assert abs(wm.loc[name, "mean_within_penalty"]
                   - float((ld[in_top].max(0) - ld[in_top].min(0)) @ w_buy)) < 1e-9
    # the planted 3-log-point edge must win every buyer; the flat sector must not
    assert wm.loc[S0, "share_buyers_won"] == 1.0, wm.loc[S0, "share_buyers_won"]
    assert wm.loc[S1, "share_buyers_won"] < 1.0
    print("\n", wm.to_string())
    print("win margin: matches the closed form, agrees with the argmax, T cancels within area")

    # --------------------------------------------------- where the covariance comes from
    cb = NS["ca_covariance_benchmark"](data)
    assert np.allclose(cb["check_gamma_minus_M"].to_numpy(), 0.0, atol=1e-12), cb
    assert np.allclose((cb["cov_gamma"] - cb["cov_M"]).to_numpy(),
                       cb["cov_T"].to_numpy(), atol=1e-12)
    assert cb["share_covariance"].notna().all()
    print("\n", cb.round(4).to_string())


    # ------------------------------------------- the alignment, buyer by buyer
    # This frame is the DISTRIBUTION behind the decomposition's co-location term, so
    # the binding gate is that it aggregates back to that term exactly: the
    # purchase-weighted mean of its covariances must reproduce, sector by sector,
    # the covariance implied by `share_covariance` and `sd_log_psi`. Anything that
    # drifted between the two -- a different cell set, a different weighting, logs
    # against kilometres -- breaks that identity rather than merely shifting a
    # picture, which is why the figure is gated through the table and not on its own.
    out = TMP / "figs"
    out.mkdir(exist_ok=True)
    R_d = len(geom["downstream"])
    ac = NS["alignment_correlation"](data)
    assert set(ac.columns) >= {"sector", "buyer", "cov", "corr", "sd_logT", "sd_logd",
                               "buyer_weight", "n_cells"}
    n_expect = sum(1 for s in range(S) if geom["by_sector"][s]["cells"].size >= 2) * R_d
    assert len(ac) == n_expect, (len(ac), n_expect)
    assert (ac["corr"].abs() <= 1.0 + 1e-12).all(), ac["corr"].abs().max()
    assert np.isclose(ac.groupby("sector")["buyer_weight"].sum().min(), 1.0)
    for name, sub in ac.groupby("sector"):
        w = sub["buyer_weight"].to_numpy()
        cov_bar = float(sub["cov"].to_numpy() @ w / w.sum())
        want = -vd.loc[name, "share_covariance"] * vd.loc[name, "sd_log_psi"] ** 2 / (2 * ta)
        assert abs(cov_bar - want) < 1e-12, (name, cov_bar, want)
    # the rho-weighted variant is a DIFFERENT statistic and must not silently coincide
    ac_rho = NS["alignment_correlation"](data, weights="rho")
    assert ac_rho.attrs["weights"] == "rho" and len(ac_rho) == len(ac)
    assert not np.allclose(ac_rho["corr"].to_numpy(), ac["corr"].to_numpy())
    try:
        NS["alignment_correlation"](data, weights="nope")
    except ValueError as e:
        print("expected on a bad weighting:", str(e)[:50], "...")
    else:
        raise AssertionError("should have raised")

    # the figure: one step outline per industry on ONE shared bin grid, medians ruled,
    # zero marked. Two datasets are passed (the same one twice is enough to gate the
    # mechanics; the industries differ only in their values).
    axc, frs = NS["plot_alignment_correlation"](
        [("Motor vehicles", data), ("Aerospace", data)],
        save_to=str(out / "alignment_corr.png"))
    assert len(frs) == 2
    hists = [c for c in axc.get_children() if type(c).__name__ == "Polygon"]
    assert len(hists) == 2, len(hists)                       # one outline per industry
    grids = {tuple(np.round(h.get_xy()[:, 0], 9)) for h in hists}
    assert len(grids) == 1, "the two industries must share one bin grid"
    assert len(axc.texts) == 1                               # the share-positive block
    NS["plt"].close(axc.figure)
    print(f"alignment correlation: {len(ac)} (sector, buyer) pairs, median "
          f"{ac['corr'].median():+.3f}, {float((ac['corr'] > 0).mean()):.0%} positive; "
          "aggregates back to the decomposition's co-location term")

    # ---------------------------------------------------------------------- output
    NS["plot_ca_distribution"](data, save_to=str(out / "ca_dist.png"))
    axe = NS["plot_ca_distance_equivalence"](data, save_to=str(out / "ca_equiv.png"))
    # Test 2's figure reports the distance EQUIVALENCE alone, in kilometres, on a log x
    # axis with plain-number labels — no scientific notation, and no geography markers
    # (those belong to test 3, which does the comparison buyer by buyer).
    assert axe.get_xscale() == "log"
    assert len(axe.collections) == 0, "the geography benchmark markers should be gone"
    # POINTS, not bars: the quantity is a ratio on a log axis, where a bar's origin — and
    # so its length — is set by wherever the axis happens to start
    assert len(axe.patches) == 0, "the bars should be gone"
    pts = [ln for ln in axe.lines if ln.get_marker() not in ("", "None", None)]
    assert len(pts) == 1 and len(pts[0].get_xdata()) == S, \
        f"one point per sector, got {[len(p.get_xdata()) for p in pts]}"
    assert pts[0].get_linestyle() in ("None", "none", " ", ""), "points must not be joined"
    # the y axis is a plain list of sectors, and each POINT is named with its top area
    # beside the mark — test 1's form (annotate, offset (6, 4), fs(8), ref colour). The
    # size is gated RELATIVE to the body size, not as the literal 8: every figure-local
    # size in the libraries scales with `font_size`, so a literal would pin this figure
    # to one base and fail the moment the notebook raises it.
    ticks = [t.get_text() for t in axe.get_yticklabels()]
    assert set(ticks) == set(sector_names) and len(ticks) == S, ticks
    eq_df = NS["ca_distance_equivalence"](data)
    named = [t for t in axe.texts if hasattr(t, "xy")]          # Annotation, not Text
    assert len(named) == S, [t.get_text() for t in named]
    # the name must sit on ITS OWN point: row i of the plotted frame, which is the
    # sector table reversed, at y = i
    want = list(eq_df["top_area"].astype(str))[::-1]
    assert [t.get_text() for t in named] == want, ([t.get_text() for t in named], want)
    assert [t.xy[1] for t in named] == list(range(S)), [t.xy for t in named]
    assert all(t.get_text().startswith("Zone") for t in named), want
    assert all(t.get_fontsize() == NS["fs"](8) for t in named), \
        [t.get_fontsize() for t in named]
    assert all(tuple(np.round(t.get_position(), 6)) == (6.0, 4.0) for t in named), \
        [t.get_position() for t in named]
    # the paper takes this figure as it stands: no title, and a plain distance label
    assert axe.get_title() == "", axe.get_title()
    assert axe.get_xlabel() == "Distance (km)", axe.get_xlabel()
    print("\n  test-2 figure: one point per sector, each named with its top area, no title")
    axe.figure.canvas.draw()
    labs = [t.get_text() for t in axe.get_xticklabels() if t.get_text()]
    # The axis is LOG and its labels are decades: the quantity spans orders of magnitude,
    # so what is gated is that every label is a power of ten (either the mathtext form
    # `LogFormatterSciNotation` writes, or a plain number), never an unlabelled axis.
    assert axe.get_xscale() == "log", axe.get_xscale()
    dec = re.compile(r"^\$?\\?mathdefault?\{?10\^\{?-?\d+\}?\}?\$?$")
    ok = [bool(dec.match(l.replace("\\mathdefault", "mathdefault")))
          or l.replace(",", "").replace(".", "").isdigit() for l in labs]
    assert labs and all(ok), f"x tick labels must be decades in km, got {labs}"
    assert "km" in axe.get_xlabel()
    print("\n  test-2 figure: log x, decade labels", labs[:6])
    NS["plot_ca_win_margin"](data, save_to=str(out / "ca_win_margin.png"))
    summ = NS["comparative_advantage_summary"](data)
    print("\n", summ.round(3).to_string())
    assert len(summ) == S
    # every sector-indexed object comes back in A129-CODE order, not in the model's
    # internal order and not sorted by whatever the figure ranks on
    code_order = sorted(sector_names)
    assert list(summ.index) == code_order, list(summ.index)
    assert list(eq.index) == code_order, list(eq.index)
    assert list(vd.index) == code_order, list(vd.index)
    # and the top area is named by its commuting zone, not by its ZE code
    caf = NS["comparative_advantage_frame"](data)
    assert caf["area"].str.startswith("Zone").all(), caf["area"].unique()[:3]
    assert set(caf["area_code"]) <= set(data["aa_names"])
    # Test 1 is read in base-10: one unit on its axis is an order of magnitude of T, and
    # (being scale-free) 1/(theta*alpha) decades of distance
    assert np.allclose(caf["log10_T_dev"], caf["log_T_dev"] / np.log(10.0))
    assert (summ["top_area"].astype(str).str.startswith("Zone")).all()
    print("sector-indexed output is in A129-code order; areas carry region names")

    # every column of the summary has to be documented, and nothing is documented that
    # the summary does not produce — the glossary is the table's reading guide
    gloss = NS["comparative_advantage_glossary"]()
    assert set(summ.columns) <= set(gloss.index), set(summ.columns) - set(gloss.index)
    assert set(gloss.index) - set(summ.columns) == set(), \
        set(gloss.index) - set(summ.columns)
    print("every summary column is documented in comparative_advantage_glossary()")

    # --- Figure 6: where comparative advantage pulls sourcing -------------------
    # Everything in this section is about ONE object: `d_rs`, the average sourcing
    # distance IN KILOMETRES. The gates therefore drive the panel, the regression and
    # the counterfactual against each other in those units.
    geom_al = NS["sourcing_geometry"](data)
    blocks_al = {k: v for k, v in geom_al["by_sector"].items() if v["cells"].size >= 2}
    bw = NS["_buyer_weights"](data)
    b_idx = NS["_representative_buyer"](data)
    # the representative buyer is of MEDIAN reach, so it is neither the nearest- nor the
    # furthest-sourcing one -- a figure drawn for an extreme buyer is not representative,
    # and reach is measured in km, not in log km
    reach = np.mean([(b["rho"] * b["distance"]).sum(axis=0) for b in blocks_al.values()],
                    axis=0)
    assert (reach < reach[b_idx]).any() and (reach > reach[b_idx]).any(), reach

    # the panel is the model's own allocation: one row per (sector, buyer, competing
    # cell), distance in KILOMETRES, and the weight is rho times the buyer's purchase
    # weight, so it sums to one over the whole panel
    fr_all = NS["alignment_frame"](data)
    n_pairs = sum(b["cells"].size * b["rho"].shape[1] for b in blocks_al.values())
    assert len(fr_all) == n_pairs, (len(fr_all), n_pairs)
    assert np.isclose(fr_all["weight"].sum(), 1.0), fr_all["weight"].sum()
    assert (fr_all["distance_km"] > 0).all()
    one = NS["alignment_frame"](data, buyer=b_idx)
    assert len(one) == sum(b["cells"].size for b in blocks_al.values())
    for sec, blk in blocks_al.items():
        sub = one[one["sector"] == data["sector_names"][sec]]
        assert np.allclose(np.sort(sub["distance_km"].to_numpy()),
                           np.sort(blk["distance"][:, b_idx])), sec

    # the regression IS pyfixest, and its slope is in km per log point: check it against
    # an explicit-dummy WLS on the same panel, which is the only way the paper's
    # specification sentence can be said to describe the number it reports
    areg = NS["alignment_regression"](data, frame=fr_all, cluster=None)
    D = pd.get_dummies(fr_all["group"].to_numpy()).to_numpy(float)
    rt = np.sqrt(fr_all["weight"].to_numpy(float))
    b_hat = np.linalg.lstsq(np.column_stack([fr_all["log_T"].to_numpy(float), D]) * rt[:, None],
                            fr_all["distance_km"].to_numpy(float) * rt, rcond=None)[0][0]
    assert np.isclose(b_hat, areg["slope_km_per_logT"], rtol=1e-8), \
        (b_hat, areg["slope_km_per_logT"])
    assert areg["n_obs"] == n_pairs

    # the counterfactual, in km, and the identity that produces it
    lev = NS["ca_distance_leverage"](data)
    assert np.allclose(lev["delta_km"], lev["d_km_no_CA"] - lev["d_km"], atol=1e-10)
    scale = max(float(np.abs(lev["delta_km"]).max()), 1e-9)
    assert float(np.abs(lev["check_identity"]).max()) / scale < 1e-5, \
        lev["check_identity"].abs().max()
    # d_rs is a convex combination of that sector's distances, so it lies inside them
    for sec, blk in blocks_al.items():
        name = data["sector_names"][sec]
        if name not in lev.index:
            continue
        lo, hi = float(blk["distance"].min()), float(blk["distance"].max())
        assert lo - 1e-9 <= lev.loc[name, "d_km"] <= hi + 1e-9, (name, lev.loc[name, "d_km"])
        assert lo - 1e-9 <= lev.loc[name, "d_km_no_CA"] <= hi + 1e-9, name
    # the per-sector slope on the table is the per-sector pyfixest fit, not the pooled one
    reg_s = NS["alignment_regression"](data, frame=fr_all, by_sector=True)
    assert np.allclose(pd.to_numeric(reg_s["slope_km_per_logT"]).reindex(lev.index),
                       lev["slope_km_per_logT"], equal_nan=True)
    print(f"alignment: d_rs median {lev['d_km'].median():.1f} km, equalising T moves it "
          f"{lev['delta_km'].median():+.1f} km; pooled slope "
          f"{areg['slope_km_per_logT']:+.1f} km per log point (matches an explicit-dummy WLS)")

    # the figure draws THAT buyer's fit, so the slope the eye reads is the number on the
    # panel -- the annotation must carry the same value the regression on this frame gives
    ax_al = NS["plot_spatial_alignment"](data, buyer=b_idx, n_label=3)
    tx = [t.get_text() for t in ax_al.texts]
    assert len(tx) == 4, tx
    assert sum(1 for t in tx if str(t).startswith("Zone")) == 3, tx
    b_one = NS["alignment_regression"](data, frame=one, cluster=None)["slope_km_per_logT"]
    lab = [t for t in tx if "km per log point" in t]
    assert len(lab) == 1, tx
    assert abs(float(lab[0].split()[0].strip("$")) - round(float(b_one))) < 1.0, (lab, b_one)
    line = [ln for ln in ax_al.lines if ln.get_linewidth() > 1.0]
    assert len(line) == 1
    xs, ys = line[0].get_xdata(), line[0].get_ydata()
    assert np.isclose((ys[1] - ys[0]) / (xs[1] - xs[0]), b_one, rtol=1e-8)
    assert len(ax_al.collections) == 1                      # one scatter, not one per sector
    assert ax_al.get_title() == ""
    assert "km" in ax_al.get_ylabel() and "log" in ax_al.get_xlabel()
    NS["plt"].close(ax_al.figure)
    print("spatial-alignment figure: the drawn line IS the reported slope, hubs named")

    # Binned trade costs (N_TAU = K) go through the same geometry. With every alpha_k equal
    # to alpha, ln tau = alpha (ln d - ln dbar_0): the shift is common to a buyer's
    # origins, so rho must be the power law's EXACTLY; and alpha = 0 (scalar, broadcast
    # to every segment) must remove distance altogether, as under the power law.
    # The knots (mean ln d of each distance category) are given: this tree has no
    # cells_ls.csv to rebuild the regression sample from.
    K = 3
    binned = dict(data, n_tau=K, n_coef=K, _tau_log_knots=np.log([12.0, 35.0, 75.0, 200.0]),
                  best_params=np.insert(best_params, 1 + S + n_AA + 1, [ALPHA] * (K - 1)))
    g1, gK = NS["sourcing_geometry"](data), NS["sourcing_geometry"](binned)
    assert gK["alpha"].size == K and gK["knots"].size == K + 1
    for s_ in g1["by_sector"]:
        assert np.allclose(gK["by_sector"][s_]["rho"], g1["by_sector"][s_]["rho"],
                           atol=1e-12), s_
    assert np.isclose(gK["theta_alpha"], g1["theta_alpha"], rtol=1e-12)
    g0 = NS["sourcing_geometry"](binned, alpha=0.0)
    for s_, blk in g0["by_sector"].items():
        assert np.allclose(blk["log_tau"], 0.0)
        T_ = blk["T_cell"]
        assert np.allclose(blk["rho"], (T_ / T_.sum())[:, None] * np.ones(blk["rho"].shape[1]))
    print("binned tau: equal alpha_k reproduce the power law's rho to 1e-12; alpha = 0 "
          "removes distance in every segment")

    print("\nALL OK")


def gate_amplification():
    """
    D_r and the share within a radius: the ratio, the grid, the CDF in d — and the same
    shock propagated with one force switched off.
    """
    rng = np.random.default_rng(5)

    S, R, R_d, N_rho = 3, 20, 6, 40
    inp = TMP / "synthinput_amp"
    folder = TMP / "synthrun_amp"
    (folder / "step3").mkdir(parents=True, exist_ok=True)
    inp.mkdir(parents=True, exist_ok=True)

    coords = rng.uniform(0, 600, (R, 2))
    D = np.sqrt(((coords[:, None, :] - coords[None, :, :]) ** 2).sum(-1))
    np.fill_diagonal(D, 0.0)
    np.save(inp / "distances.npy", D)
    downstream = np.arange(1, R_d + 1)                       # 1-based model indices

    # ZE codes / names, as the loader would build them
    codes = [f"{1000 + i:04d}" for i in range(R)]
    filter_df = pd.DataFrame({"ze2010": codes * S,
                              "A129": np.repeat([f"C{s}" for s in range(S)], R)})
    france = pd.DataFrame({"ze2010": codes, "ze2010_name": [f"Zone {c}" for c in codes]})

    # a firm-level economy with a planted distance gradient, so the local share is not
    # an artefact of a uniform draw
    rows, siren = [], 0
    TOTAL_INPUT_SHARE = 0.5          # every downstream region spends this on intermediates
    for r in downstream:
        w = np.exp(-np.maximum(D[:, r - 1], 1.0) / 120.0)
        w /= w.sum()
        for s in range(1, S + 1):
            for rho in range(1, N_rho + 1):
                l = int(rng.choice(np.arange(1, R + 1), p=w))
                siren += 1
                rows.append({"SIREN": siren, "A129": s, "ze2010": l,
                             "ze2010_downstream": int(r),
                             "share": TOTAL_INPUT_SHARE / (S * N_rho),
                             "downstream_purchase": 2.0,
                             "intermediate_derivative": 0.0,
                             "productivity": 1.0, "sample_weight": 1.0 / N_rho})
    sup = pd.DataFrame(rows)
    sup.to_parquet(folder / "suppliers.parquet")

    # The counterfactual reallocates with the comparative-advantage section's closed-form
    # win probabilities, so the synthetic tree has to carry the geometry those need: one
    # attraction area per downstream region, every cell modelled, and a raw best_params
    # in the layout `unpack_estimated_T` rebuilds.
    n_AA, n_tau, ALPHA, THETA = R_d, 1, 0.4, 1.789
    N_down = np.zeros(R); N_down[:R_d] = 1.0            # downstream regions are 1..R_d
    aa_of_ze = np.argmin(D[:, :R_d], axis=1)            # each ZE to its closest buyer
    CELL_MASK = np.ones((S, R), dtype=bool)
    AA_ACTIVE = np.ones((S, n_AA), dtype=bool)
    T_REF_AA = np.zeros(S, dtype=int)
    T_true = rng.lognormal(0.0, 0.8, (S, n_AA))         # a real spread, so T does work
    best_params = np.concatenate([[0.3], rng.uniform(.1, .3, S), rng.uniform(.1, .3, R_d),
                                  [ALPHA], [0.0], T_true.ravel()])   # kappa = 0

    data = {"industry": "auto", "mu": 2, "S": S, "R": R, "step_dir": "step3",
            "folder": folder, "input_folder": inp,
            "filter_N_upstream_df": filter_df, "france": france,
            "suppliers": pd.read_parquet(folder / "suppliers.parquet"),
            "n_AA": n_AA, "n_tau": n_tau, "sector_names": [f"C{s}" for s in range(S)],
            "aa_names": [codes[a] for a in range(n_AA)], "aa_of_ze": aa_of_ze,
            "AA_ACTIVE": AA_ACTIVE, "CELL_MASK": CELL_MASK, "T_REF_AA": T_REF_AA,
            "T_ACTIVE": np.hstack([AA_ACTIVE, np.zeros((S, 1), dtype=bool)]),   # no import here
            "N_downstream": N_down, "best_params": best_params, "emp_pi_r": np.full(R_d, 1.0 / R_d),
            "coefs": pd.DataFrame({"value": [1.0]})}     # no `theta` entry -> the default

    # ------------------------------------------------------------------- the frame
    diff = NS["build_diffusion_frame"](data)
    assert len(diff) == R_d * R, (len(diff), R_d * R)                 # fully zero-filled
    assert (diff["upstream_sales"] >= 0).all() and (diff["upstream_sales"] == 0).any()
    chk = diff.sample(min(200, len(diff)), random_state=1)
    assert np.allclose(chk["distance"].to_numpy(),
                       D[chk["ze2010"] - 1, chk["ze2010_downstream"] - 1])
    # the sum over cells reproduces the planted intermediate share, region by region
    tot = diff.groupby("ze2010_downstream")["upstream_sales"].sum()
    assert np.allclose(tot.to_numpy(), TOTAL_INPUT_SHARE), tot
    assert diff["ze_name"].str.startswith("Zone").all()
    print("diffusion frame: zero-filled, distances by index, sales reconstructed")

    # ------------------------------------------------------------------ the summary
    summ = NS["amplification_summary"](data, radii=(100, 200), diffusion=diff)
    assert np.allclose(summ["amplification"], TOTAL_INPUT_SHARE)
    assert {"share_within_100km", "share_within_200km"} <= set(summ.columns)
    assert (summ["share_within_100km"] <= summ["share_within_200km"] + 1e-12).all()
    assert ((summ["share_within_200km"] >= 0) & (summ["share_within_200km"] <= 1)).all()
    # the shares are ratios of the same denominator, so they must reproduce a direct count
    for r in downstream:
        sub = diff[diff["ze2010_downstream"] == r]
        want = sub.loc[sub["distance"] <= 100, "upstream_sales"].sum() / sub["upstream_sales"].sum()
        assert abs(summ.loc[r, "share_within_100km"] - want) < 1e-12
    print("summary: D_r = 1 + upstream sales; radii nested; shares match a direct count")
    print(summ.round(3).to_string())

    # a radius beyond the country keeps everything; a radius of zero keeps only own region
    wide = NS["amplification_summary"](data, radii=(10_000,), diffusion=diff)
    assert np.allclose(wide["share_within_10000km"], 1.0)
    own = NS["amplification_summary"](data, radii=(0.0,), diffusion=diff)
    for r in downstream:
        sub = diff[(diff["ze2010_downstream"] == r) & (diff["distance"] <= 0)]
        assert set(sub["ze2010"]) == {r}          # only the shocked region is at distance 0
    print("radius limits behave (0 km = own region only, 10 000 km = everything)")

    # ------------------------------------------------------------------ the profile
    prof = NS["local_share_profile"](data, diffusion=diff)
    assert prof.index.is_monotonic_increasing
    for c in ("mean", "median", "weighted_mean", "p25", "p75"):
        assert prof[c].is_monotonic_increasing, c                    # a CDF in the radius
    assert (prof["p25"] <= prof["median"] + 1e-12).all()
    assert (prof["median"] <= prof["p75"] + 1e-12).all()
    assert prof["weighted_mean"].iloc[-1] > 0.9
    print("\nprofile is a CDF in the radius:")
    print(prof.round(3).to_string())

    # ---------------------------------------------------------------------- figures
    out = TMP / "figs"
    out.mkdir(exist_ok=True)
    NS["plot_amplification"](data, summary=summ, save_to=str(out / "amp.png"))
    ax = NS["plot_amplification_by_industry"]({"A": summ, "B": summ}, save_to=str(out / "amp_both.png"))
    assert [len(c.get_offsets()) for c in ax.collections if hasattr(c, "get_sizes") and len(c.get_offsets()) > 1] \
        == [len(summ)] * 2, "one dot per zone and industry"
    # the nested bars: every radius on ONE bar, all opaque, the narrower drawn over the
    # wider — so a bar reads "this much within 100 km, this much more out to 200 km"
    axl = NS["plot_local_share"](data, radii=(100, 200), summary=summ,
                                 save_to=str(out / "amp_local.png"))
    groups = axl.containers
    assert len(groups) == 2, [len(g) for g in groups]
    outer, inner = groups[0], groups[1]                 # widest drawn first
    assert all(p.get_alpha() in (None, 1.0) for g in groups for p in g), "bars must be opaque"
    assert outer[0].get_zorder() < inner[0].get_zorder(), "the 100 km bar must be on top"
    w_out = np.array([p.get_width() for p in outer])
    w_in = np.array([p.get_width() for p in inner])
    assert np.allclose(np.sort(w_out), np.sort(summ["share_within_200km"].to_numpy()))
    assert (w_in <= w_out + 1e-12).all(), "the nested radius must not exceed the wider one"
    # `sort_by` names the column the rows are ordered on, and which one that should be
    # is an editorial choice the default has gone back and forth on: sorting on the
    # inner radius makes the staircase, sorting on the outer one separates a region that
    # holds nothing within 100 km but a great deal in the 100-200 km ring. So the
    # KWARG is gated, on both columns, rather than whichever the default happens to be.
    for k, col in ((1, "share_within_100km"), (0, "share_within_200km")):
        axs = NS["plot_local_share"](data, radii=(100, 200), summary=summ, sort_by=col)
        w = np.array([p.get_width() for p in axs.containers[k]])
        assert np.allclose(np.diff(w), np.abs(np.diff(w))), f"rows must be sorted on {col}"
        NS["plt"].close(axs.figure)
    # the outer ring is blue, the headline radius keeps the section's colour
    assert tuple(np.round(outer[0].get_facecolor()[:3], 3)) == tuple(np.round(NS["sim_color"], 3))
    print("nested-radius bars: opaque, nested, 100 km on top of 200 km, outer ring blue")
    NS["plot_local_share"](data, radius_km=100, summary=summ,
                           save_to=str(out / "amp_local_single.png"))
    NS["plot_local_share_profile"](data, profile=prof, save_to=str(out / "amp_profile.png"))
    NS["plot_amplification_vs_local"](data, radius_km=100, summary=summ,
                                      save_to=str(out / "amp_scatter.png"))
    s2, p2 = NS["amplification_report"](data, radii=(200, 100), out_folder=str(out), show=False)
    assert "share_within_200km" in s2.columns

    # the radius must actually be free: a different one gives a different column and number
    s3 = NS["amplification_summary"](data, radii=(50,), diffusion=diff)
    assert "share_within_50km" in s3.columns
    assert s3["share_within_50km"].mean() < summ["share_within_100km"].mean()
    print("\nradius is a free parameter (50 km keeps less than 100 km)")

    # ------------------------------------------------- the shock with a force off
    # The reallocation keeps the support and the geometry of the base frame and only
    # moves the euros, so everything but `upstream_sales` must come back untouched.
    frames = NS["counterfactual_frames"](data, diffusion=diff, verbose=False)
    assert set(frames) == set(NS["CF_REGIMES"])
    for lab, f in frames.items():
        assert len(f) == len(diff), (lab, len(f))
        merged = diff.merge(f, on=["ze2010_downstream", "ze2010"], suffixes=("", "_cf"))
        assert len(merged) == len(diff)
        assert np.allclose(merged["distance"], merged["distance_cf"]), lab
        assert (f["upstream_sales"] >= -1e-15).all(), lab

    # D_r cannot move: sum_l rho = 1 per (sector, buyer), so every regime redistributes
    # exactly the euros the realised economy sent upstream. This is the claim the whole
    # counterfactual rests on, so it is checked to machine precision.
    det = NS["counterfactual_amplification"](data, radii=(100, 200), diffusion=diff,
                                             frames=frames, verbose=False)
    amp = det["amplification"].unstack("regime")
    assert np.allclose(amp.to_numpy(), TOTAL_INPUT_SHARE, atol=1e-12), amp
    # the duplicate "Realised" row is gone -- every regime is a re-solved economy, so
    # the reported set is exactly CF_REGIMES and nothing else
    assert set(amp.columns) == set(NS["CF_REGIMES"]), list(amp.columns)

    # Both switches at once is the uniform 1/n draw. It is no longer a REPORTED regime —
    # `CF_REGIMES` carries the two single switches — but it is still what pins the closed
    # form exactly, so the gate asks for it explicitly rather than reading the reported
    # set: with every cell modelled, each region must receive total/R to machine precision.
    UNIFORM = {"Neither": dict(equalise_T=True, alpha=0.0)}
    assert "Neither" not in NS["CF_REGIMES"], "the uniform draw is not a reported regime"
    nei = NS["counterfactual_frames"](data, regimes=UNIFORM, diffusion=diff)["Neither"]
    tot_cf = nei.groupby("ze2010_downstream")["upstream_sales"].transform("sum")
    assert np.allclose(nei["upstream_sales"] / tot_cf, 1.0 / R, atol=1e-12)

    # gravity alone strictly pulls sourcing closer than the uniform benchmark does
    cfs = NS["counterfactual_summary"](data, radii=(100, 200), detail=det)
    uni = NS["counterfactual_summary"](
        data, regimes=UNIFORM, radii=(100, 200),
        detail=NS["counterfactual_amplification"](data, regimes=UNIFORM, radii=(100, 200),
                                                  diffusion=diff, verbose=False))
    assert (cfs.loc["Equal comparative advantage", "mean_upstream_distance"]
            < uni.loc["Neither", "mean_upstream_distance"])
    assert (cfs.loc["Equal comparative advantage", "share_within_100km"]
            > uni.loc["Neither", "share_within_100km"])
    assert np.allclose(cfs["amplification"].to_numpy(), TOTAL_INPUT_SHARE)

    # and the allocation itself is the closed form, recomputed here from T and D without
    # going through `sourcing_geometry` — the independent path
    est = NS["unpack_estimated_T"](data)
    spend = (data["suppliers"].assign(_s=data["suppliers"]["A129"].astype(int) - 1)
             .groupby(["ze2010_downstream", "_s"])["share"].sum())
    want = np.zeros((R, R_d))
    for (rd, sec), tot in spend.items():
        psi = est["T"][sec, aa_of_ze] * np.maximum(D[:, rd - 1], 1.0) ** (-THETA * ALPHA)
        want[:, rd - 1] += tot * psi / psi.sum()
    got = frames["Both forces"].pivot(index="ze2010", columns="ze2010_downstream",
                                      values="upstream_sales").to_numpy()
    assert np.allclose(got, want, atol=1e-12), np.abs(got - want).max()
    print("counterfactual: support kept, D_r invariant, uniform benchmark exact, "
          "allocation matches the closed form")

    # --- and the section must not depend on the comparative-advantage one -------
    # The counterfactual reaches for the Ricardian geometry, which the comparative-
    # advantage tests also use. When that helper lived inside THOSE cells, running this
    # section on its own raised NameError on the first counterfactual -- which is exactly
    # what happened once. The geometry is in `utils` now, so the statement to gate is a
    # module one and is stronger than the cell-exclusion it replaces: `diffusion_lib`
    # must not read a single name from `granular_lib`.
    import ast as _ast
    _src = (ROOT / "diffusion_lib.py").read_text(encoding="utf-8")
    _imports = [n for n in _ast.parse(_src).body
                if isinstance(n, (_ast.Import, _ast.ImportFrom))]
    _from = {getattr(n, "module", None) for n in _imports}
    assert "granular_lib" not in _from and "report_lib" not in _from, _from
    _gl = {n.name for n in _ast.parse((ROOT / "granular_lib.py").read_text(encoding="utf-8")).body
           if isinstance(n, (_ast.FunctionDef, _ast.AsyncFunctionDef, _ast.ClassDef))}
    _used = {n.id for n in _ast.walk(_ast.parse(_src))
             if isinstance(n, _ast.Name) and isinstance(n.ctx, _ast.Load)}
    _leak = sorted(_used & _gl)
    assert not _leak, f"diffusion_lib reads granular_lib's {_leak}"
    print("the amplification library imports nothing from the comparative-advantage one, "
          "so either section runs on its own")
    print(cfs.round(3).to_string())

    # the figures
    # the per-region counterfactual bars are retired; the profile carries the same
    # reallocation at every radius, so a single radius can no longer flatter a regime
    assert "plot_counterfactual_local_share" not in _src, \
        "the retired per-region counterfactual figure is back in diffusion_lib"
    NS["plot_counterfactual_profile"](data, frames=frames, diffusion=diff, mark=(100, 200),
                                      radii=(50, 100, 200, 400),
                                      save_to=str(out / "amp_cf_profile.png"))

    # The distance figure is drawn as a PERCENTAGE deviation from the baseline regime,
    # because in kilometres the whole counterfactual sits in the last sixth of the axis
    # and the eye reads the level rather than the movement. Three things carry that:
    # the baseline is dropped (it is exactly zero by construction, so it is the zero
    # rule and not a series), the values ARE the percentage deviations, and the level
    # is still on the figure as one kilometre annotation per row.
    axp = NS["plot_counterfactual_distance"](data, detail=det, units="pct",
                                             save_to=str(out / "amp_cf_dist_pct.png"))
    wide_km = det["mean_upstream_distance"].unstack("regime")
    drawn = {c.get_label() for c in axp.containers}
    assert "Both forces" not in drawn, drawn
    assert drawn <= set(wide_km.columns), drawn
    n_rows = len(axp.get_yticklabels())
    for lab in drawn:
        want = 100.0 * (wide_km[lab] - wide_km["Both forces"]) / wide_km["Both forces"]
        got = np.array([p.get_width() for p in
                        axp.containers[[c.get_label() for c in axp.containers].index(lab)]])
        assert np.allclose(np.sort(got), np.sort(want.to_numpy())), lab
    kms = [t for t in axp.texts if t.get_text().endswith(" km")]
    assert len(kms) == n_rows, (len(kms), n_rows)
    assert any(np.isclose(l.get_xdata()[0], 0.0) for l in axp.lines) or \
        any(np.isclose(getattr(l, "get_xdata", lambda: [np.nan])()[0], 0.0)
            for l in axp.get_children() if hasattr(l, "get_xdata"))
    # the kilometre figure is retained and does keep the honest zero origin
    axk = NS["plot_counterfactual_distance"](data, detail=det, units="km", kind="bar",
                                             save_to=str(out / "amp_cf_dist_km.png"))
    assert axk.get_xlim()[0] == 0.0, axk.get_xlim()
    assert "Both forces" in {c.get_label() for c in axk.containers}
    print(f"counterfactual distance: {len(drawn)} regimes drawn as % of the baseline, "
          f"{len(kms)} kilometre annotations, km variant keeps a zero origin")

    # the parquet's A129 is the model index 1..S; a file written with real CODES has to
    # map through `sector_names`, and anything else must be named rather than guessed
    sup_codes = data["suppliers"].assign(
        A129=lambda d: pd.Series([f"C{v - 1}" for v in d["A129"]], index=d.index))
    assert np.array_equal(NS["_parquet_sector_index"](data, sup_codes),
                          data["suppliers"]["A129"].to_numpy() - 1)
    try:
        NS["_parquet_sector_index"](data, data["suppliers"].assign(A129="ZZZ"))
    except ValueError as e:
        print("expected on an unmappable sector column:", str(e)[:60], "...")
    else:
        raise AssertionError("should have raised")

    # a missing artefact must say what is missing, and a wrong column too
    for kw, exc in ((dict(suppliers=None), FileNotFoundError),):
        try:
            NS["build_diffusion_frame"](dict(data, **kw))
        except exc as e:
            print("expected:", str(e)[:60], "...")
        else:
            raise AssertionError("should have raised")
    try:
        NS["build_diffusion_frame"](data, value_col="nope")
    except KeyError as e:
        print("expected on a bad value column:", str(e)[:50], "...")
    else:
        raise AssertionError("should have raised")

    # ------------------------------------------------------- the map of L_r(100 km)
    # The map is the paper's figure, so it is gated as a figure: the SHOCKED zones and
    # only those carry a colour, the pinned scale is the one that gets used (both
    # panels must share it or the cross-industry contrast is rescaled away), and a
    # `france` without geometry degrades to the same FileNotFoundError the loader's
    # missing-file path raises rather than to a matplotlib error deep inside.
    try:
        import geopandas as gpd
        from shapely.geometry import box
    except ImportError:
        print("map gate skipped: geopandas/shapely not installed")
    else:
        geo = gpd.GeoDataFrame(
            {"ze2010": codes, "ze2010_name": [f"Zone {c}" for c in codes]},
            geometry=[box(i * 0.5, 44 + i * 0.2, i * 0.5 + 0.4, 44 + i * 0.2 + 0.4)
                      for i in range(R)], crs="EPSG:4326")
        ax = NS["plot_local_share_map"](dict(data, france=geo), radius_km=100,
                                        summary=summ, vlim=(0.0, 1.0))
        # exactly two polygon collections: the unshocked ground and the shocked values
        colls = [c for c in ax.collections if hasattr(c, "get_paths")]
        n_shocked = len(summ)
        assert sum(len(c.get_paths()) for c in colls) == R, [len(c.get_paths()) for c in colls]
        vals = [c for c in colls if c.get_array() is not None]
        assert len(vals) == 1 and len(vals[0].get_array()) == n_shocked, \
            [len(v.get_array()) for v in vals]
        assert np.allclose(np.sort(np.asarray(vals[0].get_array(), dtype=float)),
                           np.sort(summ["share_within_100km"].to_numpy()))
        assert (vals[0].norm.vmin, vals[0].norm.vmax) == (0.0, 1.0)     # the pin holds
        assert ax.get_xlim() == (-5, 10) and ax.get_ylim() == (42, 52)
        # no zone is NAMED by default: the content is the shape of the colour field, and
        # a name pinned to the brightest patch turns the pair into a ranking of places
        assert not ax.texts, [t.get_text() for t in ax.texts]
        NS["plt"].close(ax.figure)
        named = NS["plot_local_share_map"](dict(data, france=geo), radius_km=100,
                                           summary=summ, vlim=(0.0, 1.0), n_label=2)
        assert len(named.texts) == 2, "n_label must still name that many when asked"
        NS["plt"].close(named.figure)
        try:
            NS["plot_local_share_map"](data, radius_km=100, summary=summ)   # no geometry
        except FileNotFoundError as e:
            print("expected without geometry:", str(e)[:60], "...")
        else:
            raise AssertionError("should have raised")
        print(f"map: {n_shocked} shocked zones coloured out of {R}, scale pinned")

        # the barycentre arrows, as a figure: ONE quiver artist carrying one arrow per
        # placeable shocked zone, drawn at true scale (`scale == 1` in data units, so an
        # arrow's length is the displacement the table reports), and the 4 x 2 panel
        # with a row per scenario and a column per industry. The arrow scale is gated
        # because an exaggeration factor would turn a diffuse sourcing field into a hub.
        gdata = dict(data, france=geo)
        co = NS["_zone_coordinates"](gdata, crs=None)
        assert co.index.tolist() == list(range(1, R + 1))
        assert co["x"].notna().all() and co["y"].notna().all()
        bax = NS["plot_sourcing_barycentre"](gdata, diffusion=diff, crs=None,
                                             save_to=str(out / "barycentre.png"))
        quivs = [c for c in bax.collections if hasattr(c, "U")]
        assert len(quivs) == 1, len(quivs)
        nb_ = NS["sourcing_barycentre"](gdata, diffusion=diff, crs=None)
        assert len(quivs[0].U) == int(nb_["bary_x"].notna().sum())
        assert quivs[0].scale == 1.0 and quivs[0].angles == "xy"
        assert bax.get_aspect() in (1.0, "equal")
        NS["plt"].close(bax.figure)

        fig, barys = NS["barycentre_panel"]([("Motor Vehicles", gdata),
                                             ("Aerospace", gdata)], crs=None,
                                            save_to=str(out / "barycentre_panel.png"))
        assert np.array(fig.axes).size == len(NS["CF_REGIMES"]) * 2, len(fig.axes)
        assert set(barys) == {(n, r) for n in ("Motor Vehicles", "Aerospace")
                              for r in NS["CF_REGIMES"]}
        # every panel is drawn in the same window and at the same true scale, which is
        # the only thing that makes a grid of maps comparable panel to panel
        lims = {(tuple(np.round(a.get_xlim(), 6)), tuple(np.round(a.get_ylim(), 6)))
                for a in fig.axes}
        assert len(lims) == 1, lims
        assert all(q.scale == 1.0 for a in fig.axes for q in a.collections
                   if hasattr(q, "U"))
        # each row must BE the frame the panel solved for that regime. The baseline row
        # is the CLOSED-FORM "Both forces" frame, not the realised draw `diff`: the two
        # differ by granularity, and gating against the draw would license a panel that
        # mixes the two routes. That distinction is asserted too, on the same objects.
        cf_base = NS["counterfactual_frames"](gdata, diffusion=diff,
                                              verbose=False)["Both forces"]
        want = NS["sourcing_barycentre"](gdata, diffusion=cf_base, crs=None)
        assert np.allclose(barys[("Aerospace", "Both forces")]["bary_x"].to_numpy(),
                           want["bary_x"].to_numpy(), equal_nan=True)
        assert not np.allclose(want["bary_x"].to_numpy(),
                               nb_["bary_x"].to_numpy(), equal_nan=True), \
            "closed form and realised draw coincide -- the gate would be vacuous"
        NS["plt"].close(fig)
        print("barycentre figure: one quiver at true scale, 4 x 2 panel on one window")



    # ------------------------------------------------ the sourcing barycentre
    # The barycentre is a weighted mean of POSITIONS, so it is gated against an
    # independent recomputation from the same weights and coordinates, and against two
    # planted configurations whose answer is known without any arithmetic: sourcing
    # split symmetrically about a region must give a barycentre ON that region (zero
    # displacement over a strictly positive mean distance — the case the mean distance
    # alone cannot distinguish from proximity), and sourcing sent entirely to one place
    # must give a displacement equal to the distance to it. The coordinate frame is
    # passed EXPLICITLY here, so the numerical half of the figure is gated even where
    # geopandas is absent.
    coords = pd.DataFrame({
        "ze2010": codes,
        "ze2010_name": [f"Zone {c}" for c in codes],
        "x": np.arange(R, dtype=float) * 10_000.0,      # a line of zones, 10 km apart
        "y": np.zeros(R),
    }, index=pd.Index(np.arange(1, R + 1), name="index"))

    bary = NS["sourcing_barycentre"](data, diffusion=diff, coords=coords)
    w = diff.pivot(index="ze2010_downstream", columns="ze2010",
                   values="upstream_sales").reindex(columns=np.arange(1, R + 1)).fillna(0.0)
    want_x = (w.to_numpy() @ coords["x"].to_numpy()) / w.to_numpy().sum(axis=1)
    assert np.allclose(bary["bary_x"].to_numpy(), want_x), \
        np.abs(bary["bary_x"].to_numpy() - want_x).max()
    assert np.allclose(bary["bary_y"].to_numpy(), 0.0)
    assert np.allclose(bary["displacement_km"].to_numpy(),
                       np.abs(bary["bary_x"] - bary["origin_x"]).to_numpy() / 1000.0)
    # the mean of the lengths bounds the length of the mean: concentration lives in [0,1]
    assert (bary["concentration"].dropna() <= 1.0 + 1e-12).all(), \
        bary["concentration"].max()
    assert np.allclose(bary["weight_covered"].to_numpy(), 1.0)

    # symmetric sourcing: barycentre on the shocked region, mean distance strictly positive
    # a shocked region with a neighbour on each side — only downstream zones originate
    # a shock, so the planted configuration has to be built on one of those
    shocked_ids = sorted(int(v) for v in diff["ze2010_downstream"].unique()
                         if 1 < int(v) < R)
    mid = shocked_ids[len(shocked_ids) // 2]
    sym = diff.copy()
    sym["upstream_sales"] = 0.0
    sym.loc[(sym["ze2010_downstream"] == mid) & (sym["ze2010"] == mid - 1),
            "upstream_sales"] = 1.0
    sym.loc[(sym["ze2010_downstream"] == mid) & (sym["ze2010"] == mid + 1),
            "upstream_sales"] = 1.0
    bsym = NS["sourcing_barycentre"](data, diffusion=sym, coords=coords).loc[mid]
    assert abs(bsym["displacement_km"]) < 1e-9, bsym["displacement_km"]
    assert bsym["mean_distance_km"] > 0 and abs(bsym["concentration"]) < 1e-9

    # one-sided sourcing: the arrow is the whole distance to where the euros went
    one = diff.copy()
    one["upstream_sales"] = 0.0
    one.loc[(one["ze2010_downstream"] == mid) & (one["ze2010"] == R), "upstream_sales"] = 1.0
    bone = NS["sourcing_barycentre"](data, diffusion=one, coords=coords).loc[mid]
    assert np.isclose(bone["displacement_km"], (R - mid) * 10.0), bone["displacement_km"]
    assert np.isclose(bone["concentration"], 1.0) or np.isnan(bone["concentration"])
    print(f"barycentre: median pull {bary['displacement_km'].median():.1f} km, "
          f"symmetric sourcing gives a zero arrow over a "
          f"{bsym['mean_distance_km']:.0f} km mean distance")


    # ------------------------------------------- does the barycentre follow the buyer
    # The shrinkage regression is the number that replaces "are the arrowheads
    # clustered?", so it is gated on three planted configurations whose slope is known
    # without any arithmetic: a barycentre sitting ON its buyer must give 1, a
    # barycentre common to every buyer must give 0, and a barycentre shrunk a third of
    # the way from a fixed point towards its buyer must give exactly that third. The
    # regression is fed frames built by hand rather than by `sourcing_barycentre`, so a
    # bug in one cannot mask a bug in the other.
    coords2 = coords.copy()
    coords2["y"] = (np.arange(R, dtype=float) % 5) * 7_000.0      # genuinely 2-D
    b2 = NS["sourcing_barycentre"](data, diffusion=diff, coords=coords2)
    shr = NS["barycentre_shrinkage"](b2).iloc[0]
    assert 0.0 <= shr["dispersion_ratio"] and shr["n"] == len(b2.dropna(subset=["bary_x"]))
    # |slope| can never exceed the dispersion ratio: the fitted part of the
    # barycentre's variation is a component of all of it
    assert abs(shr["slope"]) <= shr["dispersion_ratio"] + 1e-9, shr.to_dict()

    planted = b2.copy()
    cx, cy = 123_000.0, 45_000.0
    for lam in (1.0, 0.0, 1.0 / 3.0):
        planted["bary_x"] = cx * (1 - lam) + lam * planted["origin_x"]
        planted["bary_y"] = cy * (1 - lam) + lam * planted["origin_y"]
        got = NS["barycentre_shrinkage"](planted).iloc[0]
        assert np.isclose(got["slope"], lam), (lam, got["slope"])
        assert np.isclose(got["slope_x"], lam) and np.isclose(got["slope_y"], lam)
        # a barycentre common to every buyer (lam = 0) has NO variation to explain,
        # so r2 is undefined there rather than one — the degenerate case, gated as such
        assert (np.isclose(got["r2"], 1.0) if lam > 0 else np.isnan(got["r2"])), got["r2"]
        assert np.isclose(got["dispersion_ratio"], lam), got["dispersion_ratio"]
    # a barycentre that is pure noise about a common point still returns slope ~ 0
    # while its dispersion ratio does NOT vanish — that gap is the whole reason both
    # are reported
    rng_s = np.random.default_rng(7)
    planted["bary_x"] = cx + rng_s.normal(0, 5e4, len(planted))
    planted["bary_y"] = cy + rng_s.normal(0, 5e4, len(planted))
    noisy = NS["barycentre_shrinkage"](planted).iloc[0]
    # (no bound is put on the noisy slope itself: with a handful of shocked regions a
    # pure-noise draw can fit any slope. The claim being gated is the INEQUALITY —
    # the fitted part is only a component of the barycentre's variation.)
    assert noisy["dispersion_ratio"] > abs(noisy["slope"]), noisy.to_dict()

    # the dict form keys one row per (industry, regime) and is what the report prints
    tab = NS["barycentre_shrinkage"]({("auto", "Both forces"): b2,
                                      ("auto", "No trade cost"): planted})
    assert tab.shape[0] == 2 and isinstance(tab.index, pd.MultiIndex)
    # too few placeable regions must say so rather than return a slope off two points
    try:
        NS["barycentre_shrinkage"](b2.iloc[:2])
    except ValueError as e:
        print("expected on too few regions:", str(e)[:50], "...")
    else:
        raise AssertionError("should have raised")
    print(f"shrinkage: planted lambdas recovered exactly; on the synthetic economy "
          f"slope = {shr['slope']:.3f}, dispersion ratio = {shr['dispersion_ratio']:.3f}")

    # The slope is unreadable without a standard error, so the error is gated on the
    # two configurations whose answer is known: an EXACTLY planted shrinkage leaves no
    # residual, hence a zero score and se = 0; a pure-noise barycentre does not.
    for lam in (1.0, 1.0 / 3.0):
        planted["bary_x"] = cx * (1 - lam) + lam * planted["origin_x"]
        planted["bary_y"] = cy * (1 - lam) + lam * planted["origin_y"]
        got = NS["barycentre_shrinkage"](planted).iloc[0]
        assert abs(got["se"]) < 1e-9, (lam, got["se"])
    planted["bary_x"] = cx + rng_s.normal(0, 5e4, len(planted))
    planted["bary_y"] = cy + rng_s.normal(0, 5e4, len(planted))
    noisy = NS["barycentre_shrinkage"](planted).iloc[0]
    assert noisy["se"] > 0, noisy.to_dict()
    # t and the interval must be the arithmetic of the slope and its se, not a second
    # opinion on them
    assert np.isclose(noisy["t"], noisy["slope"] / noisy["se"])
    assert np.isclose(noisy["ci_lo"], noisy["slope"] - 1.96 * noisy["se"])
    assert np.isclose(noisy["ci_hi"], noisy["slope"] + 1.96 * noisy["se"])

    # the contrast is the difference of two rows with the independent-sum se
    tab2 = NS["barycentre_shrinkage"]({("auto", "Both forces"): b2,
                                       ("aero", "Both forces"): planted})
    con = NS["barycentre_shrinkage_contrast"](tab2)
    assert len(con) >= 1
    row = con.iloc[0]
    a_lam = float(tab2.loc[("aero", "Both forces"), "slope"])
    b_lam = float(tab2.loc[("auto", "Both forces"), "slope"])
    assert np.isclose(abs(row["diff"]), abs(a_lam - b_lam)), (row["diff"], a_lam - b_lam)
    se_sum = np.sqrt(float(tab2.loc[("aero", "Both forces"), "se"]) ** 2
                     + float(tab2.loc[("auto", "Both forces"), "se"]) ** 2)
    assert np.isclose(row["se"], se_sum), (row["se"], se_sum)
    print(f"shrinkage se: exact planting gives se = 0, noise gives "
          f"{noisy['se']:.4f}; the contrast differences two rows")

    # ---------------------------------------------- the finite-variety economy
    # The model has N_s varieties, not N_rho draws, so the post-hoc parquet carries
    # `n_rep` independent realisations of an N_hat_s-variety economy plus the
    # infinite-variety benchmark beside it. Three things are gated: the averaged frame
    # is the MEAN economy (not the pooled one, which would be n_rep times too big),
    # the variety-count check passes on a well-formed parquet and FAILS on one written
    # over draws, and granularity comes out as the gap between the two economies.
    B, N_HAT = 4, np.array([3, 4, 5])
    rep_rows = []
    rng2 = np.random.default_rng(11)
    siren_map = {}
    for b in range(1, B + 1):
        for r in downstream:
            w = np.exp(-np.maximum(D[:, r - 1], 1.0) / 120.0)
            w /= w.sum()
            for s in range(1, S + 1):
                for rho in range(1, int(N_HAT[s - 1]) + 1):
                    l = int(rng2.choice(np.arange(1, R + 1), p=w))
                    # keyed as main.jl keys it: one variety winning the same cell for two
                    # buyers is ONE firm, which is what bounds firms per variety by R_d
                    siren = siren_map.setdefault((b, l, s, rho), len(siren_map) + 1)
                    rep_rows.append({"SIREN": siren, "A129": s, "ze2010": l,
                                     "ze2010_downstream": int(r),
                                     "share": TOTAL_INPUT_SHARE / (S * N_HAT[s - 1]),
                                     "downstream_purchase": 2.0,
                                     "intermediate_derivative": 0.0,
                                     "productivity": 1.0,
                                     "sample_weight": 1.0 / N_HAT[s - 1],
                                     "variety": rho, "replication": b})
    gran = pd.DataFrame(rep_rows)
    np.save(folder / "step3" / "post_hoc_N_hat.npy", N_HAT)
    gdata = dict(data, suppliers=gran, post_hoc_N_hat=N_HAT,
                 suppliers_continuum=data["suppliers"])

    # the averaged frame is ONE economy: every region still spends exactly its share
    gdiff = NS["build_diffusion_frame"](gdata)
    gtot = gdiff.groupby("ze2010_downstream")["upstream_sales"].sum()
    assert np.allclose(gtot.to_numpy(), TOTAL_INPUT_SHARE), gtot
    assert len(gdiff) == R_d * R, len(gdiff)
    # ... while the per-replication frame keeps them apart, each one whole
    pdiff = NS["build_diffusion_frame"](gdata, per_replication=True)
    assert len(pdiff) == B * R_d * R, (len(pdiff), B * R_d * R)
    ptot = pdiff.groupby(["replication", "ze2010_downstream"])["upstream_sales"].sum()
    assert np.allclose(ptot.to_numpy(), TOTAL_INPUT_SHARE), ptot

    chk = NS["supplier_count_check"](gdata, verbose=False)
    assert chk.attrs["exact"] and "varieties_in_parquet" in chk.columns
    assert (chk["N_hat"].to_numpy() == N_HAT).all()
    assert chk["n_replications"].iloc[0] == B
    # the exact test: distinct variety indices per (sector, replication) IS N_hat_s
    assert np.allclose(chk["ratio"].to_numpy(), 1.0), chk["ratio"].tolist()
    # the same check on the DRAW-count parquet (no `replication`, no `variety`, N_rho
    # rows per cell) must exceed the firms-per-variety bound R_d -- the diagnosis this
    # function exists to make on a tree written before the economy was drawn
    bad = NS["supplier_count_check"](dict(gdata, suppliers=data["suppliers"]), verbose=False)
    assert not bad.attrs["exact"]
    assert bad["ratio"].max() > R_d, (bad["ratio"].tolist(), R_d)
    # and it must NOT cry wolf on a variety economy whose parquet predates the column.
    # ONE realisation, because that is what such a tree holds: without a `replication`
    # column B economies are indistinguishable from one, and the bound is per economy.
    legacy = NS["supplier_count_check"](
        dict(gdata, suppliers=gran.query("replication == 1")
                                  .drop(columns=["variety", "replication"])), verbose=False)
    assert legacy["ratio"].max() <= R_d, legacy["ratio"].tolist()

    per = NS["replication_summaries"](gdata, radii=(100, 200))
    assert per.index.get_level_values("replication").nunique() == B
    assert np.allclose(per["amplification"].to_numpy(), TOTAL_INPUT_SHARE)
    band = NS["granular_band"](gdata, radii=(100, 200))
    assert (band["n_replications"] == B).all()
    # D_r is linear in the euros, so it cannot move across realisations; the local share
    # is a ratio of a finite number of draws and must
    assert np.allclose(band["amplification_sd"].to_numpy(), 0.0, atol=1e-12)
    assert band["share_within_100km_sd"].max() > 0.0

    # the counterfactual reallocates the sector spend read off the parquet, which pools
    # n_rep economies: unless that spend is averaged, every regime allocates n_rep euros
    # where the base frame allocates one. D_r is linear in them and catches it; L_r(d) is
    # a ratio within a regime and would not, which is why D_r is what is asserted here.
    gdet = NS["counterfactual_amplification"](gdata, radii=(100,), verbose=False)
    g_amp = gdet["amplification"].unstack("regime")
    assert np.allclose(g_amp.to_numpy(), TOTAL_INPUT_SHARE, atol=1e-9), \
        g_amp.describe()
    # --- the realised (finite-variety) incidence, and the Jensen directions -------
    # These are gated as INEQUALITIES with a known sign, not as numbers: n_eff is
    # 1/sum(omega^2), convex in omega, so averaging the realisations of a mean-preserving
    # draw can only RAISE the Herfindahl and lower n_eff; tv_common is convex too and
    # can only rise. A gate on the values would be a gate on the synthetic economy.
    real = NS["realised_incidence"](gdata, verbose=False)
    assert len(real) == R_d, (len(real), R_d)
    fin = real[["n_eff_realised", "n_eff_pooled",
                "tv_common_realised", "tv_common_pooled"]].dropna()
    assert len(fin), "every buyer came back NaN"
    # against the POOLED frame -- the empirical mean of exactly these realisations --
    # the two inequalities are identities of the data, so they must hold on any fixture.
    assert (fin["n_eff_realised"] <= fin["n_eff_pooled"] + 1e-9).all(), \
        fin[fin["n_eff_realised"] > fin["n_eff_pooled"] + 1e-9]
    assert (fin["tv_common_realised"] >= fin["tv_common_pooled"] - 1e-9).all(), \
        fin[fin["tv_common_realised"] < fin["tv_common_pooled"] - 1e-9]
    assert (real["n_eff_gap"].dropna() <= 1 + 1e-9).all()
    # the realised incidence cannot reach more origins than there are varieties
    ceil_ = real.attrs["variety_ceiling"]
    if np.isfinite(ceil_):
        assert (fin["n_eff_realised"] <= ceil_ + 1e-9).all(), (ceil_, fin)
    assert real.attrs["n_replications"] == \
        int(gran["replication"].nunique())
    assert "replication" in real.attrs["per_replication"].columns
    print(f"realised incidence: n_eff falls and tv_common rises as Jensen requires; "
          f"ceiling sum_s N_hat_s = {ceil_:.0f}")

    print("counterfactual on the replicated parquet: D_r matches the realised economy")

    # neither counterfactual figure carries a title: both go into the paper under its own
    # caption, and an in-panel "auto, mu_2, one force off" duplicates it in a smaller font
    for fn, kw in (("plot_counterfactual_profile", dict(frames=frames, diffusion=diff)),):
        axf = NS[fn](data, **kw)
        assert axf.get_title() == "" and axf.get_title(loc="right") == "", (fn, axf.get_title(loc="right"))
        NS["plt"].close(axf.figure)

    # --- the distribution of sourcing distance, regime by regime ----------------
    # The mean distance and the local share are two readings of the same reallocation,
    # so the gate is that the distribution is exactly the per-region column of the
    # counterfactual detail -- not a re-derivation that could drift from it -- and that
    # every regime reaches the figure as its own step curve with a median marker.
    dd = NS["distance_distribution"](data, detail=det)
    assert list(dd.columns) == list(det.index.get_level_values("regime").categories), dd.columns
    for lab in dd.columns:
        want = det.xs(lab, level="regime")["mean_upstream_distance"]
        assert np.allclose(dd[lab].to_numpy(), want.reindex(dd.index).to_numpy(),
                           equal_nan=True), lab
    ax_dd = NS["plot_distance_distribution"](data, detail=det)
    steps = [ln for ln in ax_dd.lines if ln.get_drawstyle() != "default"]
    marks = [ln for ln in ax_dd.lines if ln.get_marker() == "o"]
    assert len(steps) == len(dd.columns), (len(steps), len(dd.columns))
    assert len(marks) == len(dd.columns)
    assert all(abs(m.get_ydata()[0] - 0.5) < 1e-12 for m in marks)
    for m, lab in zip(marks, dd.columns):
        assert np.isclose(m.get_xdata()[0], float(np.median(dd[lab].dropna())))
    assert ax_dd.get_title() == "" and "km" in ax_dd.get_xlabel()
    NS["plt"].close(ax_dd.figure)
    print(f"distance distribution: {len(dd.columns)} regimes, medians "
          + ", ".join(f"{lab} {np.median(dd[lab].dropna()):.0f} km" for lab in dd.columns))

    rep = NS["granularity_report"](gdata, radii=(100, 200), verbose=False)
    assert set(rep.columns) >= {"granular_mean", "sd_across_draws", "continuum",
                                "granularity"}
    assert np.isclose(rep.loc["amplification", "granularity"], 0.0, atol=1e-12)
    # the extensive margin is where granularity bites: N_hat_s varieties cannot reach
    # as many origins as N_rho draws do
    assert rep.loc["supplier_cells", "granularity"] < 0.0, rep.loc["supplier_cells"]
    print(f"finite-variety economy: {B} realisations averaged, count check passes and "
          f"catches a draw-count parquet, granularity on supplier_cells = "
          f"{rep.loc['supplier_cells', 'granularity']:.1f} origins")

    # --- the incidence vector: concentration and commonality --------------------
    # The barycentre is a FIRST MOMENT and cannot separate one dispersed pool from two
    # hubs, so these two statistics replace it. They are gated on planted incidence
    # matrices built BY HAND -- not through `build_diffusion_frame` -- so a bug in the
    # frame cannot mask a bug in the arithmetic, and every planted answer is known
    # without doing any: an incidence on ONE region must give n_eff = 1 exactly, one
    # spread evenly over k regions must give exactly k, buyers with identical incidence
    # must give tv_common = 0 exactly, and two disjoint halves must give 1/2 each.
    def _W(rows):
        return pd.DataFrame(rows, columns=np.arange(1, R + 1),
                            index=pd.Index(downstream, name="ze2010_downstream"))

    one = np.zeros((R_d, R)); one[:, 0] = 1.0                     # everyone on region 1
    st = NS["incidence_stats"](_W(one))
    assert np.allclose(st["n_eff"], 1.0) and np.allclose(st["top1"], 1.0)
    assert np.allclose(st["tv_common"], 0.0, atol=1e-12)          # identical => no deficit
    assert np.allclose(st["cos_common"], 1.0)

    k = 5
    ev = np.zeros((R_d, R)); ev[:, :k] = 1.0 / k                  # evenly over k regions
    st = NS["incidence_stats"](_W(ev))
    assert np.allclose(st["n_eff"], float(k)), st["n_eff"].to_numpy()
    assert np.allclose(st["hhi"], 1.0 / k)
    assert np.allclose(st["tv_common"], 0.0, atol=1e-12)

    split = np.zeros((R_d, R))                                    # two disjoint halves
    half = R_d // 2
    split[:half, 0] = 1.0
    split[half:, 1] = 1.0
    st = NS["incidence_stats"](_W(split))
    assert np.allclose(st["tv_common"], 0.5), st["tv_common"].to_numpy()
    pc, pt = NS["_pairwise_overlap"](_W(split))
    assert np.isclose(pt, 1.0) and np.isclose(pc, 0.0)     # across-group pairs dominate
    pc, pt = NS["_pairwise_overlap"](_W(ev))
    assert np.isclose(pt, 0.0, atol=1e-12) and np.isclose(pc, 1.0)
    # a buyer with no upstream sales at all is dropped, not counted as fully dispersed
    bad = ev.copy(); bad[0] = np.nan
    st = NS["incidence_stats"](_W(bad))
    assert np.isnan(st["n_eff"].iloc[0]) and np.allclose(st["n_eff"].iloc[1:], float(k))
    print("incidence stats: n_eff exact on planted matrices, tv_common exact at 0 and 1/2")

    # --- the same statistics through the model's own frames ---------------------
    inc = NS["incidence_concentration_overlap"](data, frames=frames, diffusion=diff)
    regs = list(inc.index.get_level_values("regime").unique())
    assert NS["UNIFORM_REGIME"] in regs, regs        # the benchmark is built when absent
    # the incidence matrix is a distribution over the FULL upstream support
    for lab, W in inc.attrs["omega"].items():
        assert list(W.columns) == list(range(1, R + 1)), lab
        assert np.allclose(W.sum(axis=1).dropna(), 1.0), lab
    # the benchmark is its own reference, so its ratio is exactly one
    assert np.allclose(inc.loc[NS["UNIFORM_REGIME"], "n_eff_ratio"], 1.0)
    assert ((inc["hhi"] > 0) & (inc["hhi"] <= 1 + 1e-12)).all()
    assert ((inc["tv_common"] >= -1e-12) & (inc["tv_common"] <= 1 + 1e-12)).all()
    assert (inc["top1"] <= inc["top2"] + 1e-12).all() and (inc["top2"] <= inc["top3"] + 1e-12).all()
    # switching BOTH forces off must reproduce the benchmark exactly -- it is the same
    # regime reached by two different routes, which is what pins the plumbing
    inc_n = NS["incidence_concentration_overlap"](
        data, regimes={"Neither": dict(alpha=0.0, equalise_T=True)},
        frames=None, diffusion=diff)
    assert np.allclose(inc_n.loc["Neither", "n_eff"].to_numpy(),
                       inc_n.loc[NS["UNIFORM_REGIME"], "n_eff"].to_numpy())
    # the sales weighting is a DIFFERENT question and must not silently coincide. It
    # cannot be tested on this synthetic economy -- every buyer there spends exactly
    # TOTAL_INPUT_SHARE, so the two weightings ARE the same and an assertion here would
    # pass or fail for a reason that has nothing to do with the code. It is tested on a
    # planted matrix where the buyers genuinely differ in size instead.
    inc_w = NS["incidence_concentration_overlap"](data, frames=frames, diffusion=diff,
                                                  weights="sales")
    assert np.allclose(inc_w["tv_common"].to_numpy(), inc["tv_common"].to_numpy())
    big = np.zeros((R_d, R)); big[0, 0] = 1.0; big[1:, 1] = 1.0
    st_eq = NS["incidence_stats"](_W(big))
    st_wt = NS["incidence_stats"](_W(big), weights=np.r_[100.0, np.ones(R_d - 1)])
    # equal weights put the common vector near the majority, so the lone buyer carries
    # almost all the deficit; weighting by size moves the common vector onto it and the
    # deficit changes hands. A weighting that did nothing would leave both rows alone.
    assert st_eq["tv_common"].iloc[0] > st_eq["tv_common"].iloc[1]
    assert st_wt["tv_common"].iloc[0] < st_wt["tv_common"].iloc[1]
    summ_i = NS["incidence_summary"](inc, verbose=False)
    assert set(summ_i.columns) >= {"n_eff", "n_eff_ratio", "tv_common", "pairwise_cos",
                                   "pairwise_tv"}
    assert (summ_i["pairwise_cos"].dropna() <= 1 + 1e-12).all()
    print("incidence table: full support, benchmark self-consistent, size weighting "
          "moves the common vector")
    print(summ_i.round(3).to_string())

    # --- d_r purged of the country's shape --------------------------------------
    dn = NS["distance_normalisation"](data, detail=det, diffusion=diff, verbose=False)
    assert np.allclose(dn["mean_upstream_distance"] / dn["uniform_distance"],
                       dn["distance_ratio"], equal_nan=True)
    # the uniform allocation IS the reference, so a regime equal to it ratios to one
    dn_u = NS["distance_normalisation"](
        data, regimes={"Neither": dict(alpha=0.0, equalise_T=True)},
        diffusion=diff, verbose=False)
    # `distance_normalisation` inherits the counterfactual detail's (buyer, regime)
    # index, which is the opposite order to the incidence table's -- so the regime is
    # selected with `xs`, and a `.loc` here would silently look up a buyer.
    assert np.allclose(dn_u.xs("Neither", level="regime")["distance_ratio"], 1.0)
    print("distance normalisation: ratio is d_r / d_r^uniform, and the benchmark is 1.0")

    # --- the destination composition, and the figure that replaces the arrows ----
    comp = NS["destination_composition"](data, diffusion=diff, n_hub=2)
    seg = [c for c in comp.columns if c != "region"]
    assert len(seg) == 4, seg                    # own + 2 hubs + rest
    assert np.allclose(comp[seg].sum(axis=1), 1.0), comp[seg].sum(axis=1)
    assert (comp[seg] >= -1e-12).all().all()     # no double counting => no negative rest
    # a buyer that IS a hub must have that hub column at zero: its own sourcing is
    # already in the own-zone block, and counting it twice would push `rest` negative
    for h, col in zip(comp.attrs["hubs"], comp.attrs["hub_names"]):
        if h in comp.index:
            assert comp.loc[h, col] == 0.0, (h, col, comp.loc[h])
    ax_c = NS["plot_destination_composition"](data, composition=comp)
    bars = [p for p in ax_c.patches]
    assert len(bars) == len(seg) * len(comp), (len(bars), len(seg) * len(comp))
    assert abs(ax_c.get_xlim()[0]) < 1e-12 and abs(ax_c.get_xlim()[1] - 1.0) < 1e-12
    assert ax_c.get_title() == "" and ax_c.get_title(loc="right") == ""
    assert len(ax_c.get_yticklabels()) == len(comp)
    NS["plt"].close(ax_c.figure)

    # an averaged frame carries no realisations, so it must refuse rather than pretend
    try:
        NS["realised_incidence"](data, diffusion=diff, verbose=False)
    except ValueError:
        pass
    else:
        raise AssertionError("realised_incidence should refuse an averaged frame")

    # --- the incidence plane: two regimes only, and a displacement per buyer ------
    # The crossing counter is gated first, on two configurations whose answer needs no
    # geometry: parallel arrows never cross, and two arrows swapping endpoints cross once.
    xc = NS["incidence_plane_crossings"]
    assert xc([(0.0, 0.0, 1.0, 0.0), (0.0, 1.0, 1.0, 1.0)]) == 0
    assert xc([(0.0, 0.0, 1.0, 1.0), (0.0, 1.0, 1.0, 0.0)]) == 1

    ax_p = NS["plot_incidence_plane"]([("auto", inc), ("aero", inc)], layout="single")
    # two industries x two regimes = four clouds, plus one median marker per (industry,
    # regime): the estimate is FILLED and the counterfactual HOLLOW, which is what makes
    # the four clouds read as two contrasts.
    assert len(ax_p.collections) == 8
    filled = [c for c in ax_p.collections if len(c.get_facecolor()) and
              c.get_facecolor()[0][3] > 0]
    assert len(filled) == 6, len(filled)        # 2 clouds + 4 medians are filled
    n_buyer = len(inc.xs("Both forces", level="regime"))
    arrows = [a for a in ax_p.texts if a.arrow_patch is not None]
    assert len(arrows) == 2 * n_buyer, (len(arrows), n_buyer)
    # the arrows are true-scale displacements between the two regimes, not a rescaled
    # field: a stretched arrow would turn a small reallocation into a large one
    a0 = inc.xs("Both forces", level="regime")
    a1 = inc.xs("Equal comparative advantage", level="regime")
    tail, head = arrows[0].xyann, arrows[0].xy
    b = a0.index[0]
    assert np.allclose(tail, (a0.loc[b, "n_eff_ratio"], a0.loc[b, "tv_common"]))
    assert np.allclose(head, (a1.loc[b, "n_eff_ratio"], a1.loc[b, "tv_common"]))
    # the uniform benchmark is the DENOMINATOR of the x axis and the alpha = 0 regime is
    # an identity on y, so neither may be drawn as a cloud -- the benchmark is the pair
    # of reference rules at x = 1 and y = 0 instead.
    rules = [(l.get_xdata()[0], l.get_ydata()[0]) for l in ax_p.lines]
    assert any(abs(x - 1.0) < 1e-12 for x, _ in rules)
    assert any(abs(y) < 1e-12 for _, y in rules)
    assert "buyer-specific" in ax_p.get_ylabel()
    NS["plt"].close(ax_p.figure)

    # exactly two regimes, and both must exist in the table
    for bad in (("Both forces",), ("Both forces", "Equal comparative advantage", "Neither")):
        try:
            NS["plot_incidence_plane"]([("auto", inc)], regimes=bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"regimes={bad} should have been refused")
    try:
        NS["plot_incidence_plane"]([("auto", inc)], regimes=("Both forces", "nope"))
    except KeyError:
        pass
    else:
        raise AssertionError("an absent regime should raise")

    # the two-panel fallback shares ONE window, which is the only thing that keeps the
    # panels comparable
    axs = NS["plot_incidence_plane"]([("auto", inc), ("aero", inc)], layout="panels")
    assert len(axs) == 2
    assert axs[0].get_xlim() == axs[1].get_xlim()
    assert axs[0].get_ylim() == axs[1].get_ylim()
    NS["plt"].close(axs[0].figure)
    print(f"destination composition: own + {len(comp.attrs['hub_names'])} hubs "
          f"({', '.join(comp.attrs['hub_names'])}) + rest, sums to one")
    print("incidence plane: two regimes, one true-scale arrow per buyer, benchmark drawn "
          "as the reference corner; the two-panel fallback shares one window")

    print("\nALL OK")


def gate_io_benchmark():
    """The TES parser, the column normalisation, and the Leontief algebra."""
    rng = np.random.default_rng(3)

    S, R, R_d = 4, 12, 4
    inp = TMP / "synthinput_io"
    folder = TMP / "synthrun_io"
    (folder / "step1").mkdir(parents=True, exist_ok=True)
    inp.mkdir(parents=True, exist_ok=True)

    coords = rng.uniform(0, 400, (R, 2))
    D = np.sqrt(((coords[:, None, :] - coords[None, :, :]) ** 2).sum(-1))
    np.fill_diagonal(D, 0.0)
    np.save(inp / "distances.npy", D)

    # --- a TES block: 8 sectors, of which 4 are the modelled ones + the downstream ---
    SECTORS = [f"C{10 + i}A" for i in range(8)]
    DOWN = "C29A"
    SECTORS[5] = DOWN
    MODELLED = [SECTORS[i] for i in (0, 1, 2, 3)]
    dom = pd.DataFrame(rng.gamma(2.0, 50.0, (8, 8)), index=SECTORS, columns=SECTORS)
    imp = pd.DataFrame(rng.gamma(1.0, 20.0, (8, 8)), index=SECTORS, columns=SECTORS)
    for name, M in (("dom", dom), ("imp", imp)):
        out = M.copy()
        out.to_csv(inp / f"TES_{name}.csv", sep=";", header=False,
                   float_format="%.4f", decimal=",")

    # --- a firm-level economy whose intermediate share is exactly 0.8 ---------------
    LABOR_SHARE = 0.2
    rows, siren = [], 0
    for r in range(1, R_d + 1):
        for s in range(1, S + 1):
            for rho in range(1, 20 + 1):
                siren += 1
                rows.append({"SIREN": siren, "A129": s, "ze2010": int(rng.integers(1, R + 1)),
                             "ze2010_downstream": r, "share": (1 - LABOR_SHARE) / (S * 20),
                             "downstream_purchase": 1.0, "intermediate_derivative": 0.0,
                             "productivity": 1.0, "sample_weight": 0.05})
    pd.DataFrame(rows).to_parquet(folder / "suppliers.parquet")

    codes = [f"{1000 + i:04d}" for i in range(R)]
    data = {"industry": "auto", "mu": 1, "S": S, "R": R, "step_dir": "step1",
            "folder": folder, "input_folder": inp, "d": DOWN,
            "agg_labor_share": LABOR_SHARE,
            "sector_names": MODELLED,
            "filter_N_upstream_df": pd.DataFrame({"ze2010": codes * S,
                                                  "A129": np.repeat(MODELLED, R)}),
            "france": pd.DataFrame({"ze2010": codes,
                                    "ze2010_name": [f"Zone {c}" for c in codes]}),
            "suppliers": pd.read_parquet(folder / "suppliers.parquet")}

    # ------------------------------------------------------------------ the parser
    io = NS["read_io_table"]("dom", inp)
    assert set(io.columns) == {"A129_1", "A129_2", "value"}
    piv = io.pivot(index="A129_1", columns="A129_2", values="value")
    assert np.allclose(piv.loc[SECTORS, SECTORS].to_numpy(), dom.to_numpy(), atol=1e-4)
    print("read_io_table: comma decimals and the (supplying x using) orientation round-trip")

    X = NS["io_flow_matrix"](data, kinds=("dom", "imp"))
    assert np.allclose(X.loc[SECTORS, SECTORS].to_numpy(),
                       (dom + imp).to_numpy(), atol=1e-3)
    print("io_flow_matrix: dom + imp add")

    # --------------------------------------------------------- technical coefficients
    A = NS["io_technical_coefficients"](NS["io_flow_matrix"](data), 0.6)
    assert np.allclose(A.sum(axis=0).to_numpy(), 0.6)          # every column sums to m
    Ap = NS["io_technical_coefficients"](NS["io_flow_matrix"](data),
                                         pd.Series(0.5, index=SECTORS))
    assert np.allclose(Ap.sum(axis=0).to_numpy(), 0.5)
    try:
        NS["io_technical_coefficients"](NS["io_flow_matrix"](data), 1.2)
    except ValueError as e:
        print("expected on m >= 1:", str(e)[:52], "...")
    else:
        raise AssertionError("should have raised")
    print("io_technical_coefficients: columns normalised to the intermediate share")

    # ------------------------------------------------------------------- Leontief
    mult = NS["leontief_multipliers"](A, max_rounds=3)
    # a column-stochastic-to-m matrix has EVERY multiplier equal to 1/(1-m) exactly:
    # sum_i (A^k)_{ij} = m^k, so the column sum of the inverse is the geometric series
    assert np.allclose(mult["total"].to_numpy(), 1.0 / (1.0 - 0.6)), mult["total"]
    assert np.allclose(mult["rounds_1"].to_numpy(), 1.0 + 0.6)
    assert np.allclose(mult["rounds_2"].to_numpy(), 1.0 + 0.6 + 0.36)
    assert (mult["rounds_1"] < mult["rounds_2"]).all() and (mult["rounds_2"] < mult["total"]).all()
    print("leontief_multipliers: geometric series recovered exactly, rounds nested")

    # --------------------------------------------------------------- the benchmark
    tab = NS["io_amplification_benchmark"](data)
    assert list(tab.index) == ["full", "subset"]
    assert tab.loc["full", "n_sectors"] == 8
    assert tab.loc["subset", "n_sectors"] == len(MODELLED) + 1
    # the model's D_r - 1 must equal the planted intermediate share, and the table must
    # say so against the labour-share moment
    assert abs(tab.attrs["implied_intermediate_share"] - (1 - LABOR_SHARE)) < 1e-9
    # coverage: the modelled sectors' share of the downstream column, from shares alone
    col = NS["io_downstream_column"](data)
    want_cov = dom.loc[MODELLED, DOWN].sum() / dom[DOWN].sum()
    assert abs(tab.attrs["coverage_modelled_dom"] - want_cov) < 1e-6, (
        tab.attrs["coverage_modelled_dom"], want_cov)
    assert abs(tab.attrs["implied_total_intermediate_share"]
               - (1 - LABOR_SHARE) / want_cov) < 1e-6
    assert col.loc[MODELLED, "modelled"].all() and not col.loc[[SECTORS[7]], "modelled"].any()
    assert abs(col["share_of_total"].sum() - 1.0) < 1e-9
    assert abs(col.loc[col["modelled"], "pi_s_io"].sum() - 1.0) < 1e-9
    # the model's simulated sector split is uniform here by construction
    assert np.allclose(col.loc[MODELLED, "share_model"].to_numpy(), 1.0 / len(MODELLED))
    assert tab.attrs["scalar_m"]
    print("coverage + downstream column: shares add up, model split recovered")
    assert abs(tab.attrs["data_intermediate_share"] - (1 - LABOR_SHARE)) < 1e-12
    assert np.allclose(tab["leontief_total"], 1.0 / LABOR_SHARE)     # m = 1 - 0.2
    assert (tab["captured_of_aggregate"] > 0).all()
    print(tab.round(3).to_string())

    # a downstream industry absent from the table must be named, not silently dropped
    try:
        NS["io_amplification_benchmark"](dict(data, d="ZZZZ"), verbose=False)
    except KeyError as e:
        print("expected on an unknown downstream industry:", str(e)[:55], "...")
    else:
        raise AssertionError("should have raised")

    # and a missing table must say where it looked
    try:
        NS["io_flow_matrix"](dict(data, input_folder=TMP / "nowhere",
                                  folder=TMP / "nowhere"))
    except FileNotFoundError as e:
        print("expected when the TES table is absent:", str(e)[:55], "...")
    else:
        raise AssertionError("should have raised")

    out = TMP / "figs"
    out.mkdir(exist_ok=True)
    NS["plot_io_benchmark"](data, benchmark=tab, save_to=str(out / "io_benchmark.png"))
    print("\nALL OK")


if __name__ == "__main__":
    for name, gate in (("identification", gate_identification),
                       ("untargeted moment", gate_untargeted),
                       ("comparative advantage", gate_comparative_advantage),
                       ("amplification", gate_amplification),
                       ("IO benchmark", gate_io_benchmark)):
        print("\n" + "=" * 70)
        print(f"GATE: {name}")
        print("=" * 70)
        gate()
    print("\nALL GATES PASSED")
