"""Gates for `gamma_lib`: the variance decomposition of gamma_ls and its simulated benchmark.

Runs on the parts fixture enlarged to 3 sectors x 60 ZE x 6 areas (the base fixture has
at most one positive cell per area, so no within-area variation), with a synthetic
`cells_gamma_ls.csv` whose wage is planted on the model's residual.
"""
import os, sys, types
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..")); sys.path.insert(0, HERE)
import matplotlib; matplotlib.use("Agg")
import utils, gamma_lib as gl

# The base fixture, enlarged by editing its source (the RNG stream stays a function of the seed).
source = open(os.path.join(HERE, "_fixture_tree.py")).read()
for old, new in [("S, R, R_D, coef_spec = 3, 8, 4, 4", "S, R, R_D, coef_spec = 3, 60, 6, 4"),
                 ("filt[:, :6] = 1", "filt[:, :50] = 1"),
                 ("emp_gamma[:, :6] = rng.uniform(0.05, 0.5, (S, 6))",
                  "emp_gamma[:, :50] = rng.uniform(0.05, 0.5, (S, 50))"),
                 ("emp_gamma[:, 4:6] = 0.0",
                  "emp_gamma[:, 40:50] = 0.0; emp_gamma[:, rng.permutation(40)[:8]] = 0.0"),
                 ("np.array([3, 4, 2, 5] + [0] * (R - R_D), dtype=float)",
                  "np.array([3, 4, 2, 5, 3, 2] + [0] * (R - R_D), dtype=float)"),
                 ("for r in range(R if category_geometry else 6)]", "for r in range(R if category_geometry else 50)]"),
                 ("np.array([4, 7, 5])", "np.array([40, 70, 50])")]:
    assert old in source, f"fixture changed: {old!r} not found"
    source = source.replace(old, new)
fixture = types.ModuleType("big_fixture"); exec(source, fixture.__dict__)
# Sector 0 has a foreign geography (one T_ps per country), the others a global Phi^F_s.
TMP, KW = fixture.build(foreign_geography=True)
data = utils.reporting_data("test", mu=2, n_rep=200, base=TMP, verbose=False,
                            **{k: v for k, v in KW.items() if k != "base"})["Both forces"]
economy = data["economy"]
prediction = gl.gamma_model_prediction(data, economy)

rng = np.random.default_rng(1)
upstream = data["filter_N_upstream_df"]
sectors = sorted(upstream.A129.astype(str).unique())
zones = sorted(upstream.ze2010.map(utils._ze_key).unique())
rows = []
for s in range(data["S"]):
    for l in np.flatnonzero(data["CELL_MASK"][s]):
        g = data["emp_gamma_ls"][s, l]
        rows.append(dict(A129=sectors[s], ze2010_downstream=zones[l], gamma_ls=g,
                         log_gamma_ls=np.log(g) if g > 0 else np.nan, log_d=rng.normal(5, .5),
                         dist_bin=rng.integers(1, 5), employment_ls=rng.lognormal(3, 1),
                         mean_firm_headcount=rng.lognormal(3, 1),
                         max_firm_headcount=rng.lognormal(4, 1),
                         sector_employment_share_in_ze=rng.uniform(0, .1)))
cells = pd.DataFrame(rows)
model = prediction.set_index(["sector", "ze_index"])
key = [(sectors.index(a), zones.index(z) + 1) for a, z in zip(cells.A129, cells.ze2010_downstream)]
cells["wage_ls"] = np.exp(cells.log_gamma_ls - model.loc[key, "log_gamma_model"].to_numpy()
                          + rng.normal(0, .1, len(cells)))
cells.loc[rng.random(len(cells)) < .1, "wage_ls"] = np.nan
cells.to_csv(data["input_folder"] / gl.CELLS_GAMMA_FILE, index=False)

# 1. the prediction sums, per sector, to the closed-form domestic share
geometry = utils.sourcing_geometry(data)
purchases = gl._buyer_sector_purchases(data, economy)
for s, block in geometry["by_sector"].items():
    domestic = ((1 - block["f"]) * purchases[s]).sum() / purchases[s].sum()
    assert abs(prediction.query("sector == @s").gamma_model.sum() - domestic) < 1e-12
print("1 ok  sum_l gamma_model = buyer-weighted domestic share, per sector")

# 2. both decompositions are exact
frame = gl.gamma_cells_frame(data, economy)
assert frame.attrs["ze_column"] == "ze2010_downstream" and len(frame) == len(cells)
decomposition = gl.gamma_variance_decomposition(frame)
assert np.allclose(decomposition[["var_share_sector", "var_share_area", "var_share_within"]]
                   .sum(axis=1), 1)
assert np.allclose(decomposition[["share_density", "share_market_access", "share_residual"]]
                   .sum(axis=1), 1)
print("2 ok  nested and within-area covariance shares each sum to one")

# 2b. the realised shares average to the closed-form prediction across worlds
realised = gl.simulated_cell_shares(data, economy)
moments = realised.groupby(["sector", "ze_index"]).gamma_realised.agg(["mean", "std", "size"])
moments = moments.join(prediction.set_index(["sector", "ze_index"]).gamma_model)
z_scores = (moments["mean"] - moments["gamma_model"]) / (moments["std"] / np.sqrt(moments["size"]))
assert z_scores.abs().max() < 5, z_scores.abs().max()
print(f"2b ok mean realised gamma = closed form, worst |z| = {z_scores.abs().max():.2f} "
      f"over {len(moments)} cells")

# 3. a simulated world fed in as data gives back that world's own statistics
worlds = gl.gamma_world_benchmark(data, economy, frame, n_worlds=100)
simulated = gl.simulated_cell_shares(data, economy, 1)
as_data = frame.drop(columns="log_gamma_ls").merge(
    simulated[["sector", "ze_index", "gamma_realised"]], on=["sector", "ze_index"])
as_data["log_gamma_ls"] = gl._safe_log(as_data["gamma_realised"])
own = gl.gamma_variance_decomposition(as_data, by_sector=False).loc["pooled"]
for name in ("r2_model", "r2_projection", "share_density", "share_market_access"):
    assert abs(own[name] - worlds.loc[0, name]) < 1e-10, name
print("3 ok  world 0 as data reproduces world 0's statistics (data and world paths agree)")

# 4. the planted proxy is detected, the random ones are not out of the band
proxies = gl.gamma_proxy_comparison(frame)
benchmark = gl.gamma_benchmark_table(decomposition, proxies, worlds)
assert benchmark.loc["r2_log_wage_on_residual", "data"] > 0.9
assert benchmark.loc["r2_log_wage_on_residual", "share_worlds_below_data"] == 1.0
assert proxies.loc["log_wage", "n_cells"] < proxies.loc["log_employment", "n_cells"]
fit = gl.gamma_residual_regression(frame)
assert abs(fit.coef()["log_wage"] - 1) < 0.1
print("4 ok  wage planted on the residual: partial R^2 > 0.9, above every world; joint slope ~ 1")

# 5. a CSV whose gamma does not match the run's target is refused
cells.assign(gamma_ls=cells.gamma_ls * 1.5).to_csv(data["input_folder"] / gl.CELLS_GAMMA_FILE,
                                                    index=False)
try:
    gl.gamma_cells_frame(data, economy)
    raise AssertionError("a mismatched CSV was accepted")
except ValueError:
    pass
print("5 ok  a CSV that does not reproduce emp_gamma_ls.npy is refused")
print("\nall gates pass")
