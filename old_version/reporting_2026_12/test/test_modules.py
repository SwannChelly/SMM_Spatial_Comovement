"""Gates for the module layout itself, and for the two properties the refactor promised.

Three things are checked here that no section gate can check on its own.

  1. ONE definition per name across the four modules. The notebook layout forced 75
     duplicated definitions -- the whole diffusion section existed twice, and three
     helpers existed in three copies -- and the gates policed the copies for drift. A
     module removes the possibility; this is the assertion that keeps it removed.

  2. The SPECIALISED loader. `tests_counterfactuals.ipynb` reads no moment, inference or
     Jacobian artefact, and used to fail at the door of a tree that carried none. The
     gate builds a run tree with those files DELETED and requires `parts=("core",
     "geography")` to open it -- and requires asking for a part whose files are missing
     to fail, so the guard is not vacuous.

  3. The PARQUET-FREE path. `data["suppliers"]` is None and every regime, the estimated
     economy included, comes from `simulate_economy`. What has to hold is that the frame
     it emits drives the reporting stack unchanged: the amplification identity
     `D_r = 1 + sum_l X_lr` closes, and the counterfactuals move the local share while
     leaving `D_r` where it was.

No run tree and no Julia are needed; the fixture is written here.
"""
import ast, os, shutil, sys, warnings
from pathlib import Path
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import utils                                                          # noqa: E402
import diffusion_lib                                                  # noqa: E402

MODS = ["utils.py", "report_lib.py", "diffusion_lib.py", "granular_lib.py"]

# --- 1. one definition per name ------------------------------------------------------
where = {}
for m in MODS:
    for n in ast.parse(open(os.path.join(ROOT, m), encoding="utf-8").read()).body:
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            where.setdefault(n.name, []).append(m)
dupes = {k: v for k, v in where.items() if len(v) > 1}
assert not dupes, f"defined in more than one module: {dupes}"
print(f"1 ok  {len(where)} functions across {len(MODS)} modules, none defined twice")

# --- 2. the specialised loader ------------------------------------------------------
# The fixture tree is written by `_fixture_tree.build()` -- see that file for what it
# does and does not carry. The notebook gate reuses it, so the two agree by construction.
from _fixture_tree import build as build_tree                         # noqa: E402
TMP, KW = build_tree()

# NOTHING under step3 but best_parameters_list and post_hoc_N_hat; no
# best_simulated_moments, no Sigma_*, no jacobian_*, no suppliers.parquet.
data = utils.load_granular_data("test", mu=2, parts=("core", "geography"), **KW)
for k in ("best_simulated_moments", "J", "Sigma_data", "Omega", "suppliers",
          "se_empirical", "G_curve_sim"):
    assert data[k] is None, f"{k} was read although its part was not asked for"
assert data["best_params"] is not None and data["post_hoc_N_hat"] is not None
assert data["regional_wage"] is not None, "geography was asked for"
assert data["G_target"] is not None and np.isnan(data["G_target"]).all(), \
    "counts were not asked for, so Gbar_s(0) must come back empty rather than read"
# and asking for a part whose files are absent must FAIL rather than pass quietly
try:
    utils.load_granular_data("test", mu=2, parts=("moments",), **KW)
    raise AssertionError("a missing best_simulated_moments.npy was not reported")
except FileNotFoundError:
    pass
try:
    utils.load_granular_data("test", mu=2, parts=("core", "nope"), **KW)
    raise AssertionError("an unknown part was not refused")
except ValueError:
    pass
assert utils.resolve_parts("jacobian") == {"jacobian", "moments", "counts"}
print(f"2 ok  a tree with no moment, inference or Jacobian artefact opens under "
      f"parts=('core','geography'); asking for a part whose files are absent fails, "
      f"and 'jacobian' pulls in what it is read against")

# --- 3. the parquet-free path --------------------------------------------------------
assert data["suppliers"] is None                     # there is no parquet in this tree
theta_plus = utils.extended_parameters(data, verbose=False)
regs = utils.economy_by_regime(data, theta_plus, n_rep=3, verbose=False)
assert set(regs) == set(utils.CF_REGIMES)

D_of, loc_of = {}, {}
for reg, (econ, dl) in regs.items():
    assert dl["suppliers"] is not None and len(dl["suppliers"]) > 0
    utils.economy_identities(econ, theta_plus, verbose=False)
    summ = diffusion_lib.amplification_summary(dl, radii=(200,))
    # the identity the section quotes: D_r - 1 = sum over upstream cells
    hand = econ.value["D_r"].mean(axis=0) - 1.0
    assert np.allclose(np.sort(summ["amplification"].to_numpy()), np.sort(hand),
                       rtol=1e-10), (summ["amplification"].to_numpy(), hand)
    D_of[reg] = float(summ["amplification"].mean())
    loc_of[reg] = float(summ["share_within_200km"].mean())

# TWO routes to a counterfactual, and they answer different questions -- which is worth
# gating precisely because the older one is the reader's default expectation.
#
#   `counterfactual_diffusion_frame` REALLOCATES the euros across cells at a fixed
#   sector spend. Since sum_l rho = 1 per (sector, buyer), the total upstream sales of a
#   shocked region -- hence D_r -- is IDENTICAL under every regime: cancelling a channel
#   moves a shock in space, not in size. That is a property of the one-tier structure.
#
#   `simulate_economy` re-solves the WHOLE forward map, so the price indices move with
#   the regime and D_r = 1 + (1-chi_L)(P_r/c_r)^(1-lambda) moves with them. It is not
#   an inconsistency: the first holds the cost shares fixed BY CONSTRUCTION, the second
#   lets them respond. A figure that mixes the two would be reading a size change as a
#   geographic one.
assert max(loc_of.values()) - min(loc_of.values()) > 1e-6, loc_of
assert max(D_of.values()) - min(D_of.values()) > 1e-6, \
    ("the simulated regimes must move D_r -- holding it at the baseline is exactly what "
     "the two-route arrangement had to do", D_of)
base_dl = regs["Both forces"][1]
cf = {lab: diffusion_lib.counterfactual_amplification(base_dl, radii=(200,),
                                                      regimes={lab: kw}, verbose=False)
      for lab, kw in utils.CF_REGIMES.items()}
D_fixed = {lab: float(v["amplification"].mean()) for lab, v in cf.items()}
assert max(D_fixed.values()) - min(D_fixed.values()) < 1e-9, \
    ("the closed-form reallocation holds the sector spend fixed, so D_r cannot move",
     D_fixed)
# the continuum benchmark is simulated here instead of read from a second parquet
cont = utils.continuum_data(data, theta_plus, n_var=40, n_rep=2)
# the count asked for replaces theta+'s, in every sector; by default it is the run's N_MAX
continuum_counts = np.asarray(cont["post_hoc_N_hat"])
assert (continuum_counts == 40).all(), continuum_counts
default_counts = utils.continuum_economy(data, theta_plus, n_rep=1).meta["N"]
expected_count = utils._draw_count_from_diagnostics(data) or utils.N_MAX_BASELINE
assert (np.asarray(default_counts) == expected_count).all(), (default_counts, expected_count)
rep = diffusion_lib.granularity_report(data=regs["Both forces"][1], radii=(200,),
                                       continuum=cont["suppliers"], verbose=False)
assert "granularity" in rep.columns and np.isfinite(rep["granularity"]).any()
assert rep.loc["supplier_cells", "granularity"] < 0.0, \
    "the finite-variety economy must reach FEWER origins than its continuum limit"
print(f"3 ok  every regime is built from theta+ with no parquet in the tree; D_r closes "
      f"against the value block ({D_of['Both forces']:.4f}) and now MOVES across regimes "
      f"(range {max(D_of.values()) - min(D_of.values()):.4f}) where the closed-form "
      f"reallocation holds it fixed, the local share moves under both, and the "
      f"continuum benchmark is simulated "
      f"({rep.loc['supplier_cells', 'granularity']:.1f} origins of granularity)")

# --- 4. the counterfactual lets the SPENDING SHARES respond --------------------------
# The question the amplification section asks is how the distribution of comparative
# advantage governs how much of a euro is bought upstream at all. A counterfactual that
# holds the upstream spend fixed cannot answer it: T and alpha do not appear in
# D_r = 1 + (1-chi_L)(P_r/c_r)^(1-lambda), but they set which cell wins each variety and
# at what delivered cost, hence P_sr, hence P_r -- and with lambda < 1 labour and
# intermediates are COMPLEMENTS, so a higher input price index raises the intermediate
# expenditure share. Equalising comparative advantage therefore changes how much leaves
# for upstream, not only where it goes.
#
# What has to hold is the factorisation the three channels rest on, and it is EXACT:
#
#     X_{lr} = (D_r - 1) * sum_s theta_{rs} * rho_{lrs},
#
# so D_r moves through the LEVEL channel alone, while L_r(d) and d_r are ratios in which
# (D_r - 1) cancels and move through the sector MIX and the GEOGRAPHY alone.
RAD = 300
# `economy_by_regime` hands back (economy, data_like); `reporting_data` the flattened
# form. Normalise once so the gate reads the same either way.
ECON = {lab: {**dl, "economy": e} for lab, (e, dl) in regs.items()}
det = diffusion_lib.amplification_decomposition(ECON, radii=(RAD,), verbose=False)
col = f"share_within_{RAD}km"

# (a) the factorisation, within ONE replication, against the economy's own value block
worst = 0.0
for lab, dl in ECON.items():
    ec = dl["economy"]
    D, th = ec.value["D_r"], ec.value["theta_rs"]
    for s in sorted(ec):
        rep_of = np.asarray(ec[s]["replication"])
        for b in range(ec.meta["n_rep"]):
            got = ec[s]["exp_val"][rep_of == b].sum(axis=0)
            worst = max(worst, float(np.abs(got - th[b, s] * (D[b] - 1.0)).max()))
assert worst < 1e-12, worst

# (b) the baseline row is its own reference: holding either channel at the baseline
#     cannot move it
for c in ("mean_upstream_distance", col):
    b = det.xs("Both forces", level="regime")
    assert np.allclose(b[c], b[f"{c}_geography"], atol=1e-12)
    assert np.allclose(b[c], b[f"{c}_mix"], atol=1e-12)

# (c) D_r MOVES across regimes and is the value block's own -- this is the correction
amp = det["amplification"].unstack("regime")
assert float(amp.max(axis=1).sub(amp.min(axis=1)).max()) > 1e-6, amp
for lab, dl in ECON.items():
    assert np.allclose(amp[lab].to_numpy(),
                       dl["economy"].value["D_r"].mean(axis=0) - 1.0, atol=1e-12)

# (d) both channels are live: neither is identically the baseline under every regime
moved = {}
for c in (col, "mean_upstream_distance"):
    tot = det[c].unstack("regime")
    for suffix in ("_geography", "_mix"):
        ch = det[f"{c}{suffix}"].unstack("regime")
        moved[(c, suffix)] = float((ch.sub(tot["Both forces"], axis=0)).abs().max().max())
assert all(v > 0 for v in moved.values()), moved

# (e) and the fixed-spend route is the GEOGRAPHY channel, not the answer: it holds D_r
#     at the baseline by construction, which the decomposition does not
fixed = {lab: float(diffusion_lib.counterfactual_amplification(
             ECON["Both forces"], radii=(RAD,), regimes={lab: kw},
             verbose=False)["amplification"].mean())
         for lab, kw in utils.CF_REGIMES.items()}
assert max(fixed.values()) - min(fixed.values()) < 1e-9, fixed
print(f"4 ok  the counterfactual lets the spending shares respond: the factorisation "
      f"X = (D_r-1) * sum_s theta_rs rho_lrs is exact to {worst:.1e}, D_r moves with the "
      f"regime (range {float(amp.max(axis=1).sub(amp.min(axis=1)).max()):.4f}) where the "
      f"fixed-spend route pins it, and the sector MIX moves the local share "
      f"({moved[(col, '_mix')]:.2e}) beside the geography ({moved[(col, '_geography')]:.2e})")

# --- 5. two defects the merged Test 6 surfaced, both latent ---------------------------
# (a) `plot_local_share` defaulted `sort_by` to the literal "share_within_100km". The
#     section's radii are a free parameter (`AMPLIFICATION_RADII`, documented as "any
#     tuple works"), so any choice not containing 100 km raised a KeyError on a column
#     the caller had never asked for. The default now derives from `radii`.
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
base_dl = ECON["Both forces"]
for rr in ((150, 300), (77,), (100, 200)):
    ax = diffusion_lib.plot_local_share(base_dl, radii=rr)
    assert ax is not None
    plt.close("all")

# (b) `reporting_data` keyed its cache on the `n_rep` it was PASSED, so calling it once
#     with the notebook's replication count and once without produced two entries: a
#     second solve, and two economies drawn at different intensities, both legitimate and
#     silently different. `n_rep` is now resolved before the key.
utils._REPORTING_CACHE.clear()
kw = {k: v for k, v in KW.items() if k != "base"}
a = utils.reporting_data("test", mu=2, parts=("core", "geography"), base=TMP,
                         verbose=False, **kw)
n_entries = len(utils._REPORTING_CACHE)
b = utils.reporting_data("test", mu=2, parts=("core", "geography"), base=TMP,
                         n_rep=utils.ECONOMY_REPLICATIONS, verbose=False, **kw)
assert len(utils._REPORTING_CACHE) == n_entries, "an explicit n_rep missed the cache"
assert a["Both forces"] is b["Both forces"], "the same request returned two economies"
print(f"5 ok  the local-share figure accepts any radii (the default sort key derives from "
      f"them), and `reporting_data` resolves n_rep before its cache key, so naming the "
      f"replication count explicitly hits the same solve ({n_entries} cache entry)")

shutil.rmtree(TMP, ignore_errors=True)
# --- 6. the foreign competitor ------------------------------------------------------
#   Every sector of this fixture imports (domestic_share = 0.8), so the economy carries a
#   foreign bid per variety. By the Frechet property the share of buyer r's varieties of
#   sector s won abroad has expectation f_rs = Phi^F_s / (sum_l psi_lrs + Phi^F_s), the
#   closed form `sourcing_geometry` carries; and the domestic amplification is the total
#   one net of the leakage, D_r - 1 = (D_total_r - 1) - M_r, closed by the identities.
TMP6, KW6 = build_tree()
data6 = utils.load_granular_data("test", mu=2, parts=("core", "geography"), **KW6)
xp6 = utils.extended_parameters(data6, verbose=False)
geom = utils.sourcing_geometry(data6)
assert (xp6["PhiF"] > 0).all()
n6 = 4000
econ6 = utils.simulate_economy(data6, xp6, n_rep=n6, seed=11, verbose=False)
utils.economy_identities(econ6, xp6, verbose=False)
worst = 0.0
for s, blk in econ6.items():
    imp = (blk["winner"] == 0).astype(float)          # (rep * N, buyer)
    freq, f = imp.mean(axis=0), geom["by_sector"][s]["f"]
    sd = np.sqrt(f * (1 - f) / imp.shape[0])
    worst = max(worst, float(np.max(np.abs(freq - f) / sd)))
assert worst < 5.0, worst
# the counterfactuals hold every buyer's import share at its estimate (closed form and
# simulated), so they move the domestic network only
for kw in ({"equalise_T": True}, {"alpha": 0.0}):
    gcf = utils.sourcing_geometry(data6, **kw)
    for s, blk in gcf["by_sector"].items():
        b = geom["by_sector"][s]
        assert np.array_equal(blk["f"], b["f"])
        assert np.allclose(blk["PhiF_r"] / (blk["phi_dom"] + blk["PhiF_r"]), b["f"], rtol=1e-12)
    ecf = utils.simulate_economy(data6, xp6, n_rep=n6, seed=12, verbose=False, **kw)
    utils.economy_identities(ecf, xp6, verbose=False)
    for s, blk in ecf.items():
        imp = (blk["winner"] == 0).astype(float)
        f = geom["by_sector"][s]["f"]
        z = np.abs(imp.mean(axis=0) - f) / np.sqrt(f * (1 - f) / imp.shape[0])
        worst = max(worst, float(z.max()))
assert worst < 5.0, worst
leak = 1.0 - (econ6.value["D_r"] - 1.0) / (econ6.value["D_total_r"] - 1.0)
assert (leak > 0).all() and (econ6.value["D_r"] < econ6.value["D_total_r"]).all()
print(f"6 ok  the foreign competitor: the simulated import frequency matches the closed "
      f"form Phi^F/Phi_rs within {worst:.2f} binomial sd ({n6} economies) at the estimate AND "
      f"in both counterfactuals, which hold it at the estimate; the domestic "
      f"amplification sits below the total one by the leakage (mean {leak.mean():.3f})")

# --- 6b. the import share of the bill, F_r -------------------------------------------
#   D_r = 1 + s^I_r (1 - F_r) economy by economy, the leak-free formula overstates D_r by
#   s^I_r F_r, and the realised F_r averages to the closed form sum_s sigma_rs f_rs.
import_table, import_draws = diffusion_lib.import_share_distribution({**data6, "economy": econ6})
assert np.abs(import_draws["D_r"] - (1 + import_draws["s_I"] * (1 - import_draws["F_r"]))).max() < 1e-12
assert np.allclose(import_table["overstatement"], import_table["D_no_leak"] - import_table["D_r"], rtol=0, atol=1e-12)
z_F = np.abs(import_table["F_mean"] - import_table["F_closed"]) / (import_table["F_sd"] / np.sqrt(n6))
assert z_F.max() < 5.0, z_F
print(f"6b ok  F_r: D_r = 1 + s_I(1 - F_r) closes economy by economy, the leak-free formula "
      f"overstates D_r by s_I F_r (mean {import_table['overstatement'].mean():.3f}), and the "
      f"realised F_r matches the closed form within {z_F.max():.2f} se")

# --- 6c. the two channels of D_r --------------------------------------------------
#   log(D_r - 1) = log s^I_r + log(1 - F_r): the deviations add up zone by zone, the
#   variance shares sum to one, and the direct log(D_r - 1) agrees with the sum.
channels = diffusion_lib.amplification_channels({**data6, "economy": econ6}, table=import_table, draws=import_draws)
assert np.allclose(channels["dev_total"], channels["dev_cost_share"] + channels["dev_leakage"], rtol=0, atol=1e-12)
assert abs(channels.attrs["share_cost_share"] + channels.attrs["share_leakage"] - 1.0) < 1e-10
kept = import_draws[import_draws["F_r"] < 1.0 - 1e-12]
direct = kept.assign(y=np.log(kept["D_r"] - 1.0)).groupby("ze2010_downstream")["y"].mean()
assert np.allclose(direct.reindex(channels.index), channels["log_D_minus_1"], rtol=0, atol=1e-3)
print(f"6c ok  D_r's two channels: deviations add up, variance shares cost share "
      f"{channels.attrs['share_cost_share']:+.2f} / leakage {channels.attrs['share_leakage']:+.2f}, "
      f"corr {channels.attrs['corr_channels']:+.2f} ({channels.attrs['dropped_economies']} buyer-economies with F_r = 1 dropped)")

# --- 6d. the foreign geography: one supplier per country --------------------------
#   Sector 0 of this fixture imports from two countries entering at different zones
#   (`build(foreign_geography=True)`): buyer r sees country p at T_ps K_rps, K = d^(-theta alpha*)
#   from the entry zone, so its import share varies across buyers. The loader lays the
#   countries out as Julia does, the per-supplier scales add up to Phi^F_rs, the simulated
#   import frequency matches the closed form, and a counterfactual holds it.
TMP6d, KW6d = build_tree(foreign_geography=True)
data6d = utils.load_granular_data("test", mu=2, parts=("core", "geography"), **KW6d)
assert data6d["n_Tcol"] == data6d["n_AA"] + 1 + 2
assert not data6d["T_ACTIVE"][0, data6d["n_AA"]] and data6d["T_ACTIVE"][0, data6d["n_AA"] + 1:].all()
assert data6d["T_ACTIVE"][1:, data6d["n_AA"]].all() and not data6d["T_ACTIVE"][1:, data6d["n_AA"] + 1:].any()
assert np.allclose(data6d["emp_gamma_T"][0, data6d["n_AA"] + 1:], data6d["foreign_share"][0] * np.array([0.6, 0.4]))
assert [l for l in data6d["param_labels"] if l.startswith("TF[")] == ["TF[A-BE]", "TF[A-DE]"]
assert [l for l in data6d["moment_labels"] if l.startswith("gamma_F[")] == ["gamma_F[A-BE]", "gamma_F[A-DE]"]
estimate6d = utils.unpack_estimated_T(data6d)
geom6d = utils.sourcing_geometry(data6d)
sector0 = geom6d["by_sector"][0]
assert np.allclose(sector0["foreign_scale_kr"].sum(axis=0), sector0["PhiF_r"], rtol=1e-14)
assert np.allclose(estimate6d["PhiF_sr"][1:], estimate6d["PhiF"][1:, None])   # global sectors: common to buyers
assert np.ptp(sector0["f"]) > 0.01, sector0["f"]                                # the geography moves f_rs
xp6d = utils.extended_parameters(data6d, verbose=False)
worst6d = 0.0
for kw in ({}, {"equalise_T": True}):
    econ6d = utils.simulate_economy(data6d, xp6d, n_rep=n6, seed=13, verbose=False,
                                    geometry=utils.sourcing_geometry(data6d, **kw))
    utils.economy_identities(econ6d, xp6d, verbose=False)
    for s, blk in econ6d.items():
        imp = (blk["winner"] == 0).astype(float)
        f = geom6d["by_sector"][s]["f"]
        worst6d = max(worst6d, float((np.abs(imp.mean(axis=0) - f) / np.sqrt(f * (1 - f) / imp.shape[0])).max()))
assert worst6d < 5.0, worst6d
# the untargeted distribution of purchases by distance: the closed form is the mean of the
# simulated economies (imports by country included), and the data shares add up to one
import report_lib                                                     # noqa: E402
purchases6d = report_lib.purchases_by_distance(data6d, n_rep=2000)
draws6d = purchases6d.attrs["draws"]
present = draws6d.std(axis=0) > 0
z6d = ((draws6d.mean(axis=0) - purchases6d["simulated"].to_numpy())[present]
       / (draws6d.std(axis=0)[present] / np.sqrt(len(draws6d))))
assert present.sum() >= 2 and np.abs(z6d).max() < 4.0, z6d
assert np.allclose(purchases6d[["data", "simulated"]].sum(), 1.0)
print(f"6e ok  purchases by distance: closed form = mean of 2000 economies (max |z| {np.abs(z6d).max():.2f})")
# purchases per supplier: with purchases proportional to the number of suppliers inside each
# group, the two regressions coincide, whatever the scale of the group
import pandas as pd                                                    # noqa: E402
_rng = np.random.default_rng(3)
_cells = pd.DataFrame({"group": np.repeat(np.arange(30), 12), "ze": np.tile(np.arange(12), 30),
                       "bin": np.tile(np.arange(12) % 4, 30), "log_n": _rng.normal(size=360)})
_cells["n_suppliers"] = _rng.poisson(np.exp(1.0 - 0.3 * _cells["bin"] + 0.5 * _cells["log_n"]))
_scale = np.exp(_rng.normal(size=30))[_cells["group"]]
_, _size, _ = report_lib._size_regression(_cells.assign(purchases=_cells["n_suppliers"] * _scale), 3)
assert np.abs(_size).max() < 1e-6, _size
# a supplier of category 3 that sells twice as much as the others: +ln 2 on that category
_, _size, _ = report_lib._size_regression(
    _cells.assign(purchases=_cells["n_suppliers"] * _scale * np.where(_cells["bin"] == 3, 2.0, 1.0)), 3)
assert abs(_size[2] - np.log(2)) < 0.15 and np.abs(np.delete(_size, 2)).max() < 0.15, _size
print("6f ok  purchases per supplier: no gradient when purchases follow the number of suppliers")
# theta is that of the run, not of load_parameters.jl
assert utils.model_theta(data6d) == utils.THETA_BEFORE_SAVED
np.save(Path(data6d["folder"]) / "theta.npy", np.array(1.9))
assert utils.model_theta(data6d) == 1.9 and utils.extended_parameters(data6d, verbose=False)["theta_source"] == "run"
print("6g ok  theta is read from the run folder")
shutil.rmtree(TMP6d, ignore_errors=True)
print(f"6d ok  foreign geography: countries laid out as Julia's T columns (TF/gamma_F), the "
      f"suppliers' scales add up to Phi^F_rs, f_rs of the spatial sector spans "
      f"[{sector0['f'].min():.3f}, {sector0['f'].max():.3f}] across buyers, and the simulated "
      f"import frequency matches it within {worst6d:.2f} binomial sd at the estimate and under "
      f"equal T (held)")

# --- 7. the two layers of comparative advantage, removed one at a time ---------------
#   T_ls = T_a n_ls^kappa. kappa = kappa_hat is the estimate exactly; "area" at kappa = 0
#   is the full equalisation; each regime holds f_rs at the estimate and moves rho.
est6 = utils.unpack_estimated_T(data6)
g_k = utils.sourcing_geometry(data6, kappa=est6["kappa"])
g_a = utils.sourcing_geometry(data6, equalise_T="area")
g_0 = utils.sourcing_geometry(data6, kappa=0.0)
g_T = utils.sourcing_geometry(data6, equalise_T=True)
g_a0 = utils.sourcing_geometry(data6, equalise_T="area", kappa=0.0)
moved = []
for s, b in geom["by_sector"].items():
    assert np.array_equal(b["T_cell"], est6["T_cell"][s, b["cells"]])
    assert np.array_equal(g_k["by_sector"][s]["rho"], b["rho"])
    assert np.allclose(g_a0["by_sector"][s]["rho"], g_T["by_sector"][s]["rho"], rtol=0, atol=1e-15)
    for g in (g_a, g_0):
        assert np.allclose(g["by_sector"][s]["f"], b["f"], rtol=0, atol=1e-14)
        moved.append(float(np.abs(g["by_sector"][s]["rho"] - b["rho"]).max()))
assert est6["kappa"] != 0 and min(moved) > 1e-3, moved
assert set(utils.CF_REGIMES_KAPPA) <= set(utils.CF_COLORS)
print(f"7 ok  comparative advantage split in two: kappa = kappa_hat is the estimate, "
      f"'area' at kappa = 0 is the full equalisation, both regimes hold f_rs and move rho "
      f"(min max|drho| {min(moved):.3f})")

# --- 8. the three levers on the local share: closed form and paired intervals ---------------
levers = diffusion_lib.expected_local_shares(data6, radius_km=100)
theta_hat6 = np.asarray(data6["best_params"], float).ravel()
chi_s6 = theta_hat6[1:1 + data6["S"]]
for k, regime in enumerate(({}, dict(equalise_T="area"), dict(kappa=0.0), dict(equalise_T="area", kappa=0.0), dict(alpha=0.0))):
    geometry = utils.sourcing_geometry(data6, **regime)
    near = total = 0.0
    for s, b in geom["by_sector"].items():                       # the domestic bill at the estimate
        bill = chi_s6[s] * (b["phi_dom"] + b["PhiF"]) ** (-(1 - utils.NU_ACROSS_DEFAULT) / geom["theta"]) * (1 - b["f"])
        near = near + bill * (geometry["by_sector"][s]["rho"] * (b["distance"] <= 100)).sum(axis=0)
        total = total + bill
    assert np.allclose(levers[k], near / total, rtol=0, atol=1e-12), k
assert (levers[-1] <= levers[0] + 1e-12).all()                    # distance always favours the near cells
# re-estimates equal to the estimate give intervals of width zero at the point
same = dict(data6, world_inference={"thetas": np.tile(theta_hat6, (3, 1))})
lever_table = diffusion_lib.local_share_lever_table(same, radius_km=100)
assert np.allclose(lever_table[["lower", "upper", "worlds_mean"]], lever_table[["change"]].to_numpy(), atol=1e-14)
assert np.allclose(lever_table[["local_lower", "local_upper"]], lever_table[["local"]].to_numpy(), atol=1e-14)
diffusion_lib.plot_local_share_levers({"A": lever_table, "B": lever_table})
print("8 ok  local share by lever = sourcing_geometry's regimes at the estimated sector mix; intervals paired")

print("\nall gates pass")
