"""
Gates for the reporting sections of `tests_counterfactuals.ipynb` kept for the paper, in
`utils.py` and `diffusion_lib.py`:
  1. Amplification                 — D_r and the share of upstream sales within d km,
  2. IO benchmark                  — the TES parser and the Leontief multipliers.
The gates of the archived sections (identification / sensitivity, untargeted moment,
comparative advantage, barycentre, incidence, granularity) are in
old_version/reporting_2026_12/test/test_analysis_granular_sections.py.

No Julia and no real data: each gate writes a synthetic run tree with the exact file
layout the loader expects and then EXECUTES THE NOTEBOOK'S OWN CODE CELLS against it,
so what is tested is the shipped artefact rather than a copy of it. Run with

    python test/test_analysis_granular_sections.py

Requires numpy, pandas, matplotlib, pyfixest, pyarrow.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import numpy as np
import pandas as pd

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

    # the counterfactual reallocates the sector spend read off the parquet, which pools
    # n_rep economies: unless that spend is averaged, every regime allocates n_rep euros
    # where the base frame allocates one. D_r is linear in them and catches it; L_r(d) is
    # a ratio within a regime and would not, which is why D_r is what is asserted here.
    gdet = NS["counterfactual_amplification"](gdata, radii=(100,), verbose=False)
    g_amp = gdet["amplification"].unstack("regime")
    assert np.allclose(g_amp.to_numpy(), TOTAL_INPUT_SHARE, atol=1e-9), \
        g_amp.describe()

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
    for name, gate in (("amplification", gate_amplification),
                       ("IO benchmark", gate_io_benchmark)):
        print("\n" + "=" * 70)
        print(f"GATE: {name}")
        print("=" * 70)
        gate()
    print("\nALL GATES PASSED")
