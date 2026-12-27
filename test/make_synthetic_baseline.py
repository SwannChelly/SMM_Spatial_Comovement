"""A synthetic `baseline_<industry>/` in the data notebook's export format, for running
the Julia code (load_parameters.jl and everything above it) without the real data.

    python3 test/make_synthetic_baseline.py <out_dir> [S] [R] [R_D] [seed] [auto_like] [foreign_mode]

`auto_like = 1` rewrites the imports as in the automobile data: the second sector does not
import (domestic_share = 1), the others import 72% and 82% of their purchases and one buyer
makes 57% of the downstream sales.

The foreign block (build_moments, section "Foreign block") is written from its own random
stream, so every draw above is unchanged: `foreign_parameters.csv` (θα*), `foreign_countries.csv`,
`gamma_ps.npy` (S × P), `foreign_geography_sector.npy` (S) and `entry_distance.npy` (R × S × P,
NaN outside the downstream zones and where γ*_ps = 0). `foreign_mode`:
  0 (default) — the last importing sector keeps a global foreign supplier, the others are
      spatial with P = 4 countries: two "European" countries enter at one zone whatever the
      sector, two others at a zone per sector; one country has a zero share in one sector;
      one buyer has an on-site entry point (entry zone = its own zone);
  1 — equivalence: every importing sector is spatial with ONE country at distance 1 km from
      every buyer (kernel ≡ 1), which is the global foreign supplier of the previous code;
  2 — no spatial sector (every importing sector global).

Writes every file load_parameters.jl reads. The geography is a 600 km square, the
attraction area of a ZE is its closest downstream region (the partition the loader
asserts), and the observed sourcing shares decay with distance so the extensive margin
has content. The beta targets are plausible numbers, not the cloglog of the planted
data: load_parameters.jl warns about the gap and carries on.
"""
import os
import sys

import numpy as np
import pandas as pd


def build(out, S=3, R=60, R_D=6, seed=7, auto_like=0, foreign_mode=0):
    rng = np.random.default_rng(seed)
    os.makedirs(out, exist_ok=True)
    xy = rng.uniform(0, 600, (R, 2))
    D = np.sqrt(((xy[:, None, :] - xy[None, :, :]) ** 2).sum(-1))
    D[np.diag_indices(R)] = rng.uniform(5, 15, R)          # own-zone internal distance
    down = np.sort(rng.choice(R, R_D, replace=False))
    N_down = np.zeros(R)
    N_down[down] = rng.integers(2, 9, R_D)
    aa = np.argmin(D[:, down], axis=1)
    AA = np.zeros((R, R_D), dtype=np.int64)
    AA[np.arange(R), aa] = 1

    filt = (rng.random((S, R)) < 0.8).astype(np.int64)
    dmin = D[:, down].min(axis=1)
    p_sup = 1 - np.exp(-np.exp(0.8 - 0.006 * dmin))           # suppliers closer to demand
    sup = (filt == 1) & (rng.random((S, R)) < p_sup[None, :])
    for s in range(S):                                       # every area keeps a supplier
        for a in range(R_D):
            z = np.flatnonzero((aa == a) & (filt[s] == 1))
            if z.size and not sup[s, z].any():
                sup[s, z[0]] = True
    domestic = rng.uniform(0.6, 0.9, S)
    gam = np.zeros((S, R))
    for s in range(S):
        w = rng.lognormal(0, 0.8, sup[s].sum())
        gam[s, sup[s]] = w / w.sum() * domestic[s]

    ze = [f"{1000 + r}" for r in range(R)]
    sectors = [f"C{20 + s}A" for s in range(S)]
    np.save(f"{out}/distances.npy", D)
    np.save(f"{out}/filter_N_upstream.npy", filt)
    np.save(f"{out}/w_rs.npy", np.ones(R))
    np.save(f"{out}/regional_wages.npy", np.ones(R))
    np.save(f"{out}/N_downstream_per_region.npy", N_down)
    np.save(f"{out}/input_share.npy", rng.dirichlet(np.full(S, 4.0)))
    np.save(f"{out}/domestic_share.npy", domestic)
    np.save(f"{out}/emp_gamma_ls.npy", gam)
    np.save(f"{out}/attraction_area_linkages.npy", AA)
    pd.DataFrame({"stats": ["epsilon", "labor_share"], "value": [-4.0, 0.35]}).to_csv(
        f"{out}/stats.csv", index=False)
    pd.DataFrame({"ze2010": ze, "X_dr": np.where(N_down > 0, rng.uniform(50, 500, R), 0.0),
                  "downstream": N_down > 0}).to_csv(f"{out}/X_dr.csv", index=False)
    pd.DataFrame([{"A129": sectors[s], "ze2010": int(ze[r])} for s in range(S) for r in range(R)]
                 ).to_csv(f"{out}/filter_N_upstream.csv", index=False)

    # count moment: the share of kept cells with no supplier, inside active areas
    active = np.zeros((S, R_D), dtype=bool)
    for s in range(S):
        active[s, aa[sup[s]]] = True
    cells = (filt == 1) & active[:, aa]
    rows = []
    for s in range(S):
        c = cells[s]
        n_sup = int(sup[s].sum())
        g0 = 1 - sup[s][c].mean()
        for K in range(4):
            # G = share of cells with EXACTLY K suppliers (the pipeline's pmf)
            rows.append({"group": s + 1, "A129": sectors[s],
                         "G": g0 if K == 0 else (1 - g0) * 0.5 ** K,
                         "K": K, "N_supplier_s": 4 * n_sup})
    pd.DataFrame(rows).to_csv(f"{out}/G_K.csv", index=False)
    n_ls = rng.integers(1, 30, (S, R))
    # K_ls: more suppliers near the downstream plants and in dense cells (own stream)
    mean_suppliers = 4 * (np.maximum(dmin, 5) / 50) ** -0.6 * (n_ls / 10) ** 0.5
    n_suppliers = np.where(sup, 1 + np.random.default_rng([seed, 6]).poisson(mean_suppliers), 0)
    pd.DataFrame([{"A129": sectors[s], "ze2010": int(ze[r]), "n_ls": int(n_ls[s, r]),
                   "K_ls": int(n_suppliers[s, r]), "has_sup": int(sup[s, r])} for s in range(S) for r in range(R) if cells[s, r]]
                 ).to_csv(f"{out}/cells_ls.csv", index=False)

    # n_coef = 4: three categories (]0,50], ]50,100], >100 km) against the downstream ZE.
    for n, bd in ((1, [-0.5]), (4, [-0.6, -0.9, -1.2])):
        np.save(f"{out}/beta_d_{n}.npy", np.array(bd))
        np.save(f"{out}/beta_kappa_{n}.npy", np.array([0.4]))

    if auto_like:
        # Imports as in the automobile data; the geography and the cells are unchanged, the
        # sourcing shares keep their profile within each sector and sum to the new domestic share.
        domestic_auto = np.tile([0.28, 1.0, 0.18], S)[:S]
        np.save(f"{out}/domestic_share.npy", domestic_auto)
        np.save(f"{out}/emp_gamma_ls.npy", gam / gam.sum(axis=1, keepdims=True) * domestic_auto[:, None])
        sales = np.zeros(R)
        sales[down] = 1000 * np.r_[0.57, np.full(R_D - 1, 0.43 / (R_D - 1))]
        pd.DataFrame({"ze2010": ze, "X_dr": sales, "downstream": N_down > 0}).to_csv(f"{out}/X_dr.csv", index=False)
        domestic = domestic_auto
    write_foreign_block(out, D, down, sectors, domestic, seed, foreign_mode)
    return out


def write_foreign_block(out, D, down, sectors, domestic, seed, foreign_mode):
    """The foreign-block files of build_moments, from their own stream (see the module docstring)."""
    rng = np.random.default_rng([seed, 5])
    S, R = len(sectors), D.shape[0]
    importing = np.asarray(domestic) < 1 - 1e-12
    if foreign_mode == 1:
        countries = ["XX"]
        spatial = importing.copy()
        gamma = np.where(spatial[:, None], 1.0, 0.0)
        entry = np.full((R, S, 1), np.nan)
        for s in np.flatnonzero(spatial):
            entry[down, s, 0] = 1.0
    else:
        countries = ["BE", "CN", "DE", "US"]
        P = len(countries)
        spatial = importing.copy()
        if foreign_mode == 2:
            spatial[:] = False
        elif importing.any():
            spatial[np.flatnonzero(importing)[-1]] = importing.sum() == 1   # last importer global
        gamma = np.zeros((S, P))
        entry = np.full((R, S, P), np.nan)
        country_zone = {0: int(rng.integers(R)), 2: int(rng.integers(R))}   # European: fixed by country
        first_spatial = True
        for s in np.flatnonzero(spatial):
            shares = rng.dirichlet(np.full(P, 2.0))
            if first_spatial:
                shares[3] = 0.0                                          # a country absent from a sector
                first_spatial = False
            gamma[s] = shares / shares.sum()
            for p in np.flatnonzero(gamma[s] > 0):
                zone = country_zone.get(p, int(rng.integers(R)))
                entry[down, s, p] = D[down, zone]
        # One on-site entry point: the first spatial sector's first country enters at the first buyer.
        if spatial.any():
            s0 = np.flatnonzero(spatial)[0]
            entry[down[0], s0, 0] = D[down[0], down[0]]
    pd.DataFrame({"stats": ["theta_alpha_foreign", "theta_alpha_foreign_se", "country_coverage_threshold",
                            "keep_rest_of_world"], "value": [0.47, 0.05, 0.9, 0.0]}).to_csv(
        f"{out}/foreign_parameters.csv", index=False)
    pd.DataFrame({"PYOD": countries}).to_csv(f"{out}/foreign_countries.csv", index=False)
    np.save(f"{out}/gamma_ps.npy", gamma)
    np.save(f"{out}/foreign_geography_sector.npy", spatial.astype(float))
    np.save(f"{out}/entry_distance.npy", entry)


if __name__ == "__main__":
    a = sys.argv[1:]
    build(a[0], *(int(x) for x in a[1:]))
    print("written", a[0])
