"""
Variance decomposition of the cell-level sourcing shares gamma_ls: an ex-post test of the
attraction-area comparative-advantage hypothesis (T-area), T_ls = T_{a(l)s} * n_ls^kappa.

The question. Inside an attraction area the model allows only two sources of
heterogeneity across cells: the density term n_ls^kappa and the cell's own geography
(its distance to every buyer, through tau^{-theta}). Everything else is granularity, i.e.
which cell happens to win the N_s finite varieties. The test asks how much of the
within-area variance of log gamma_ls these two terms explain, and whether a proxy left out
of T (wages, firm size, specialisation) explains what they leave.

The model's prediction for a cell is closed form,

    gamma_ls^model = sum_r omega_rs (1 - f_rs) rho_lrs / sum_r omega_rs,
    rho_lrs = T_ls tau_lr^{-theta} / sum_l' T_l's tau_l'r^{-theta},

with omega_rs = pi_r X_rs the buyer's purchases from sector s (pi_r the empirical sales
target, as in the Sinkhorn inversion, X_rs the model's cost share) and f_rs the buyer's
import share. Taking logs,

    log gamma_ls^model = log T_{a(l)s} + kappa log n_ls + log MA_ls,

so within an area log T_a drops out and the within-area prediction is the SUM of a density
term and a market-access term MA_ls = sum_r omega_rs (1-f_rs) tau_lr^{-theta}/Phi^dom_rs /
sum_r omega_rs. The within-area deviation of the data then splits exactly into
covariance shares, Var(y) = Cov(y, density) + Cov(y, MA) + Cov(y, residual).

The benchmark. A within-area R^2 below one is not a rejection: with finite N_s the realised
shares are noisy even when the hypothesis is exactly true. The same statistics are therefore
computed on the economies simulated at theta+ (`simulate_economy`), where (T-area) holds by
construction and only granularity separates the realised shares from the prediction. The
data statistic is read against that distribution.

Sample: positive cells only (log gamma is not defined at zero), in (sector, area) groups
with at least two positive cells (a singleton has no within-area variation). This conditions
on the outcome, in the data and in the simulated worlds alike, so the comparison is like
for like; the extensive margin is block 4's job, not this test's.
"""
import numpy as np
import pandas as pd
import pyfixest as pf

from utils import _ze_key, sourcing_geometry, unpack_estimated_T

CELLS_GAMMA_FILE = "cells_gamma_ls.csv"

# Candidate shifters of T within an area. Each is (column built here, description).
# Logs are taken on strictly positive values only, so a zero wage or employment is missing.
GAMMA_PROXIES = {
    "log_distance": "log distance of the cell to downstream demand (`log_d`)",
    "log_wage": "log sectoral wage in the cell (DADS)",
    "log_employment": "log sectoral employment in the cell (DADS)",
    "log_mean_firm_headcount": "log mean headcount of the cell's firms",
    "log_max_firm_headcount": "log headcount of the cell's largest firm",
    "sector_employment_share_in_ze": "sector's share of the commuting zone's employment",
}


# ============================================================================
# The model's prediction, cell by cell
# ============================================================================

def _buyer_sector_purchases(data, economy):
    """omega_rs = pi_r X_rs, (S, R_d): what buyer r spends on sector s, imports included,
    in the units the Sinkhorn inversion weighs buyers in. X_rs = theta_total_rs (D_total_r - 1)
    is averaged over the simulated economies, so it is the expected cost share."""
    sector_cost_share = _sector_cost_share(economy.value).mean(axis=0)
    buyer_sales_share = np.asarray(data["emp_pi_r"], dtype=float).ravel()
    return sector_cost_share * buyer_sales_share[None, :]


def _sector_cost_share(value):
    """X_rs per replication, (rep, S, R_d): the buyer's purchases from sector s, imports
    included, per unit of cost = (total sector mix) x (whole intermediate bill)."""
    return value["theta_total_rs"] * (value["D_total_r"][:, None, :] - 1.0)


def gamma_model_prediction(data, economy):
    """
    One row per simulated cell (CELL_MASK): the closed-form expected share of the sector's
    TOTAL purchases, `gamma_model`, and its log split into the area term log T_a, the density
    term kappa log n_ls and the market-access term (the remainder). Keys: `sector` (0-based),
    `ze_index` (1-based, the model's region order), `area` (0-based attraction area).
    """
    geometry = sourcing_geometry(data)
    estimate = unpack_estimated_T(data)
    purchases = _buyer_sector_purchases(data, economy)
    log_density = estimate["kappa"] * np.asarray(data["log_n_ls"], dtype=float)
    blocks = []
    for sector, block in geometry["by_sector"].items():
        weights = purchases[sector]
        # The buyer-weighted French win probability of each cell, scaled by the domestic
        # share of each buyer's purchases: the cell's expected share of TOTAL purchases.
        gamma_model = (block["rho"] * ((1.0 - block["f"]) * weights)[None, :]).sum(axis=1) \
            / weights.sum()
        cells = block["cells"]
        blocks.append(pd.DataFrame({
            "sector": sector, "ze_index": cells + 1, "area": block["areas"],
            "gamma_model": gamma_model,
            "log_T_area": np.log(estimate["T"][sector, block["areas"]]),
            "log_density_term": log_density[sector, cells]}))
    prediction = pd.concat(blocks, ignore_index=True)
    prediction["log_gamma_model"] = np.log(prediction["gamma_model"])
    prediction["log_market_access_term"] = (prediction["log_gamma_model"]
                                            - prediction["log_T_area"]
                                            - prediction["log_density_term"])
    return prediction


# ============================================================================
# The data
# ============================================================================

def _model_keys(data):
    """Sector and ZE keys exactly as the loader keys `cells_ls.csv` (sorted A129 strings,
    sorted 4-character ZE codes), so a CSV row lands on the model's own cell."""
    upstream = data["filter_N_upstream_df"]
    sector_keys = sorted(upstream["A129"].astype(str).unique())
    ze_keys = sorted(upstream["ze2010"].map(_ze_key).unique())
    return ({key: s for s, key in enumerate(sector_keys)},
            {key: l + 1 for l, key in enumerate(ze_keys)})


def _safe_log(series):
    return np.log(series.where(series > 0))


def gamma_cells_frame(data, economy, path=None):
    """
    `cells_gamma_ls.csv` merged onto the model's cells and the model's prediction.

    The CSV is matched on (A129, cell ZE). Which column carries the cell's ZE is checked
    rather than assumed: the candidate whose gamma_ls reproduces `emp_gamma_ls.npy` (the
    target the estimation read) is used, and the function stops if none does.
    """
    path = data["input_folder"] / CELLS_GAMMA_FILE if path is None else path
    cells = pd.read_csv(path)
    if "A129" not in cells.columns:
        raise KeyError(f"{path} has no `A129` column; columns: {list(cells.columns)}")
    sector_of, ze_index_of = _model_keys(data)
    emp_gamma = np.asarray(data["emp_gamma_ls"], dtype=float)

    best = None
    for ze_column in [c for c in ("ze2010", "ze2010_upstream", "ze2010_downstream")
                      if c in cells.columns]:
        candidate = cells.assign(sector=cells["A129"].astype(str).map(sector_of),
                                 ze_index=cells[ze_column].map(_ze_key).map(ze_index_of))
        matched = candidate.dropna(subset=["sector", "ze_index"]).astype(
            {"sector": int, "ze_index": int})
        target = emp_gamma[matched["sector"], matched["ze_index"] - 1]
        gap = float(np.abs(matched["gamma_ls"].to_numpy() - target).max()) \
            if len(matched) else np.inf
        if best is None or gap < best[1]:
            best = (ze_column, gap, matched)
    if best is None:
        raise KeyError(f"{path} has no ZE column among ze2010 / ze2010_downstream.")
    ze_column, gap, matched = best
    if gap > 1e-6:
        raise ValueError(
            f"no ZE column of {path} reproduces emp_gamma_ls.npy (best: `{ze_column}`, "
            f"max |gap| = {gap:.2e}): the CSV and the run's baseline disagree.")

    frame = matched.merge(gamma_model_prediction(data, economy),
                          on=["sector", "ze_index"], how="inner", validate="one_to_one")
    frame["sector_area"] = frame["sector"].astype(str) + "_" + frame["area"].astype(str)
    frame["sector_name"] = frame["A129"].astype(str)
    frame["log_distance"] = frame["log_d"]
    frame["log_wage"] = _safe_log(frame["wage_ls"])
    frame["log_employment"] = _safe_log(frame["employment_ls"])
    frame["log_mean_firm_headcount"] = _safe_log(frame["mean_firm_headcount"])
    frame["log_max_firm_headcount"] = _safe_log(frame["max_firm_headcount"])
    frame.attrs.update(ze_column=ze_column, n_csv=len(cells), n_matched=len(matched),
                       n_cells_model=int(np.asarray(data["CELL_MASK"]).sum()))
    return frame


# ============================================================================
# The decomposition
# ============================================================================

def _within_sample(frame, outcome="log_gamma_ls", group="sector_area"):
    """Positive cells in groups with at least two of them: the cells that carry
    within-area variation."""
    sample = frame[np.isfinite(frame[outcome])]
    return sample[sample.groupby(group)[outcome].transform("size") >= 2].copy()


def _demean(sample, columns, group):
    """Within-area deviations by pyfixest (`x ~ 1 | group`), checked row by row."""
    out = {}
    for column in columns:
        fit = pf.feols(f"{column} ~ 1 | {group}", data=sample)
        residuals = fit.resid()
        assert len(residuals) == len(sample), (
            f"pyfixest dropped observations when demeaning {column}.")
        out[column] = residuals
    return pd.DataFrame(out, index=sample.index)


def _within_statistics(deviations, outcome, density, access):
    """Covariance shares and R^2 of the within-area outcome on the model's prediction."""
    y, d, m = deviations[outcome], deviations[density], deviations[access]
    prediction = d + m
    residual = y - prediction
    variance = float((y ** 2).sum())
    slope = float((y * prediction).sum() / (prediction ** 2).sum())
    return {
        "share_density": float((y * d).sum()) / variance,
        "share_market_access": float((y * m).sum()) / variance,
        "share_residual": float((y * residual).sum()) / variance,
        # slope fixed at one: the model's own prediction, can be negative
        "r2_model": 1.0 - float((residual ** 2).sum()) / variance,
        # free slope: how much of the variance the prediction's DIRECTION captures
        "r2_projection": float((y * prediction).sum()) ** 2
        / (variance * float((prediction ** 2).sum())),
        "slope": slope,
    }


def gamma_variance_decomposition(frame, outcome="log_gamma_ls", by_sector=True):
    """
    Two panels, pooled and sector by sector.

    Nested ANOVA of log gamma_ls on the positive cells, total = between sectors + between
    areas within a sector + within area, the three shares summing to one. And the within-area
    covariance decomposition y_w = density_w + market_access_w + residual_w on the cells of
    groups with at least two positive cells, plus the R^2 with the slope fixed at one (the
    model) and free (the projection).
    """
    positive = frame[np.isfinite(frame[outcome])].copy()
    within = _within_sample(frame, outcome)
    deviations = _demean(within, [outcome, "log_density_term", "log_market_access_term"],
                         "sector_area")

    def one(subset_positive, subset_deviations, label):
        y = subset_positive[outcome]
        sector_mean = subset_positive.groupby("sector")[outcome].transform("mean")
        area_mean = subset_positive.groupby("sector_area")[outcome].transform("mean")
        total = float(((y - y.mean()) ** 2).sum())
        row = {"sector": label,
               "n_cells": int(len(frame) if label == "pooled"
                              else (frame["sector_name"] == label).sum()),
               "n_positive": len(subset_positive),
               "n_within_sample": len(subset_deviations),
               "n_groups_2plus": int(within.loc[subset_deviations.index, "sector_area"]
                                     .nunique()),
               "var_share_sector": float(((sector_mean - y.mean()) ** 2).sum()) / total,
               "var_share_area": float(((area_mean - sector_mean) ** 2).sum()) / total,
               "var_share_within": float(((y - area_mean) ** 2).sum()) / total}
        if len(subset_deviations) > 1:
            row.update(_within_statistics(subset_deviations, outcome, "log_density_term",
                                          "log_market_access_term"))
        return row

    rows = [one(positive, deviations, "pooled")]
    if by_sector:
        for name in sorted(positive["sector_name"].unique()):
            rows.append(one(positive[positive["sector_name"] == name],
                            deviations[within["sector_name"] == name], name))
    return pd.DataFrame(rows).set_index("sector")


def gamma_proxy_comparison(frame, proxies=None, outcome="log_gamma_ls"):
    """
    Isa's question, proxy by proxy, on the within-area sample.

    For each candidate x: the within-area R^2 of log gamma on x ALONE (does x explain the
    within-area variance better than the model?), the model's own within-area R^2 on the
    SAME cells (the proxies are not observed everywhere, so the head-to-head is on a common
    sample), and the partial R^2 of x on the MODEL'S RESIDUAL (does x explain what the model
    leaves?). The distance categories enter as dummies. Standard errors clustered by area.
    """
    proxies = list(GAMMA_PROXIES) if proxies is None else list(proxies)
    within = _within_sample(frame, outcome)
    # The model's residual; log T_a is constant within an area, so the fixed effect absorbs it.
    within["model_residual"] = within[outcome] - within["log_gamma_model"]
    rows = []
    for proxy in proxies + ["dist_bin"]:
        sample = _within_sample(within[np.isfinite(within[proxy])] if proxy != "dist_bin"
                                else within.dropna(subset=["dist_bin"]), outcome)
        regressor = "C(dist_bin)" if proxy == "dist_bin" else proxy
        fits = {name: pf.feols(f"{dependent} ~ {regressor} | sector_area", data=sample,
                               vcov={"CRV1": "sector_area"})
                for name, dependent in (("raw", outcome), ("residual", "model_residual"))}
        model_fit = pf.feols(f"{outcome} ~ log_gamma_model | sector_area", data=sample)
        row = {"proxy": proxy, "n_cells": len(sample),
               "n_groups": sample["sector_area"].nunique(),
               "r2_within_proxy": float(fits["raw"]._r2_within),
               "r2_within_model_same_cells": float(model_fit._r2_within),
               "r2_within_proxy_on_residual": float(fits["residual"]._r2_within)}
        if proxy != "dist_bin":
            row.update(coef_on_residual=float(fits["residual"].coef()[proxy]),
                       se_on_residual=float(fits["residual"].se()[proxy]))
        rows.append(row)
    return pd.DataFrame(rows).set_index("proxy")


def gamma_residual_regression(frame, proxies=None, outcome="log_gamma_ls"):
    """The model's within-area residual on every continuous proxy jointly (common sample),
    area fixed effects, errors clustered by area: the candidate shifters x of T = T_a n^kappa
    x^eta, read conditionally on each other. Returns the pyfixest fit (for `pf.etable`)."""
    proxies = list(GAMMA_PROXIES) if proxies is None else list(proxies)
    within = _within_sample(frame, outcome)
    within["model_residual"] = within[outcome] - within["log_gamma_model"]
    sample = _within_sample(within.dropna(subset=proxies)
                            .loc[lambda f: np.isfinite(f[proxies]).all(axis=1)], outcome)
    return pf.feols(f"model_residual ~ {' + '.join(proxies)} | sector_area", data=sample,
                    vcov={"CRV1": "sector_area"})


# ============================================================================
# The benchmark: the same statistics where (T-area) holds by construction
# ============================================================================

def simulated_cell_shares(data, economy, n_worlds=None):
    """
    Realised gamma_ls in each simulated economy, long format
    (world, sector, ze_index, gamma_realised), zeros included.

    X_ls^b = sum_r pi_r sum_{varieties won by l} spend, divided by the sector's total
    purchases sum_r pi_r X_rs^b (imports included), the same weights as the prediction.
    The panel holds n_rep x N_s x R_d spending entries per sector (of the order of 10^8 on
    the data); a long DataFrame of them would take several gigabytes, so the aggregation
    to cells is a weighted `np.bincount` on the flat array, and the result is returned to
    pandas at the cell level.
    """
    value = economy.value
    n_rep = int(economy.meta["n_rep"])
    n_worlds = n_rep if n_worlds is None else min(int(n_worlds), n_rep)
    buyer_sales_share = np.asarray(data["emp_pi_r"], dtype=float).ravel()
    all_buyers = np.asarray(economy.meta["value_buyers"]).astype(int)
    R = data["R"]
    sector_purchases = (_sector_cost_share(value)
                        * buyer_sales_share[None, None, :]).sum(axis=2)       # (rep, S)
    blocks = []
    for sector in sorted(economy):
        panel = economy[sector]
        buyers = np.asarray(panel["buyers"]).astype(int)
        weight = buyer_sales_share[np.searchsorted(all_buyers, buyers)]
        world = np.asarray(panel["replication"]).astype(int)
        keep = world < n_worlds
        winner = panel["winner"][keep]
        spend = panel["exp_val"][keep] * weight[None, :]
        world_of_entry = np.broadcast_to(world[keep][:, None], winner.shape)
        # An imported variety has no French winner (winner 0, or NaN in older trees).
        french = np.isfinite(winner) & (winner > 0)
        flat_index = world_of_entry[french] * R + (winner[french].astype(int) - 1)
        sales = np.bincount(flat_index, weights=spend[french], minlength=n_worlds * R)
        sales = sales.reshape(n_worlds, R) / sector_purchases[:n_worlds, sector][:, None]
        cells = np.flatnonzero(np.asarray(data["CELL_MASK"])[sector])
        blocks.append(pd.DataFrame({
            "world": np.repeat(np.arange(n_worlds), cells.size), "sector": sector,
            "ze_index": np.tile(cells + 1, n_worlds),
            "gamma_realised": sales[:, cells].ravel()}))
    return pd.concat(blocks, ignore_index=True)


def gamma_world_benchmark(data, economy, frame, n_worlds=200):
    """
    The decomposition statistics in each simulated world: the distribution of the
    within-area R^2 and of the covariance shares under (T-area) with granularity as the
    only noise, and of each proxy's partial R^2 on the residual (the proxies are the data's,
    held fixed, so this is the null distribution of a spurious fit).
    """
    keys = ["sector", "ze_index"]
    covariates = frame[keys + ["sector_area", "sector_name", "log_T_area", "log_gamma_model",
                               "log_density_term", "log_market_access_term"]
                       + list(GAMMA_PROXIES)]
    worlds = simulated_cell_shares(data, economy, n_worlds).merge(covariates, on=keys)
    worlds["log_gamma_ls"] = _safe_log(worlds["gamma_realised"])
    worlds["world_area"] = worlds["world"].astype(str) + "_" + worlds["sector_area"]
    within = _within_sample(worlds, group="world_area")
    # One pyfixest call per variable on the stacked worlds: a world x sector x area fixed
    # effect is each world's own within-area demeaning.
    deviations = _demean(within, ["log_gamma_ls", "log_density_term",
                                  "log_market_access_term"], "world_area")
    deviations["world"] = within["world"]
    rows = []
    for world, world_deviations in deviations.groupby("world"):
        row = {"world": world}
        row.update(_within_statistics(world_deviations, "log_gamma_ls", "log_density_term",
                                      "log_market_access_term"))
        rows.append(row)
    statistics = pd.DataFrame(rows).set_index("world")

    # Partial R^2 of each proxy on the residual, world by world (one regressor: the squared
    # within-area correlation), on the proxy's own non-missing cells.
    residual = (deviations["log_gamma_ls"] - deviations["log_density_term"]
                - deviations["log_market_access_term"])
    for proxy in GAMMA_PROXIES:
        observed = within[np.isfinite(within[proxy])]
        if observed.empty:
            continue
        sample = _within_sample(observed, group="world_area")
        proxy_deviation = _demean(sample, [proxy], "world_area")[proxy]
        residual_deviation = _demean(sample.assign(model_residual=residual.loc[sample.index]),
                                     ["model_residual"], "world_area")["model_residual"]
        products = pd.DataFrame({"world": sample["world"],
                                 "xy": proxy_deviation * residual_deviation,
                                 "xx": proxy_deviation ** 2, "yy": residual_deviation ** 2})
        sums = products.groupby("world")[["xy", "xx", "yy"]].sum()
        statistics[f"r2_{proxy}_on_residual"] = sums["xy"] ** 2 / (sums["xx"] * sums["yy"])
    return statistics


def gamma_benchmark_table(decomposition, proxy_table, world_statistics):
    """Data against the simulated worlds: the data value, the worlds' median and 2.5 / 97.5
    percentiles, and the share of worlds at or below the data (a small share for an R^2
    means the data fit worse than granularity alone allows)."""
    pooled = decomposition.loc["pooled"]
    data_values = {name: pooled[name] for name in
                   ("share_density", "share_market_access", "share_residual",
                    "r2_model", "r2_projection", "slope")}
    for proxy in GAMMA_PROXIES:
        column = f"r2_{proxy}_on_residual"
        if column in world_statistics and proxy in proxy_table.index:
            data_values[column] = proxy_table.loc[proxy, "r2_within_proxy_on_residual"]
    rows = []
    for name, data_value in data_values.items():
        draws = world_statistics[name].dropna()
        rows.append({"statistic": name, "data": data_value,
                     "worlds_median": draws.median(),
                     "worlds_q2.5": draws.quantile(0.025),
                     "worlds_q97.5": draws.quantile(0.975),
                     "share_worlds_below_data": float((draws <= data_value).mean()),
                     "n_worlds": len(draws)})
    return pd.DataFrame(rows).set_index("statistic")


def plot_gamma_benchmark(world_statistics, benchmark, title="", save_to=None):
    """Left: the within-area R^2 of the model (slope one) across the simulated worlds, the
    data value as a vertical line. Right: each proxy's partial R^2 on the model's residual,
    data (dot) against the worlds' 95% band (bar)."""
    import matplotlib.pyplot as plt
    from utils import _despine, sim_color, toulouse_color

    figure, (left, right) = plt.subplots(1, 2, figsize=(11, 3.8),
                                         gridspec_kw={"width_ratios": [1, 1.4]})
    left.hist(world_statistics["r2_model"].dropna(), bins=30, color=sim_color, alpha=0.6)
    left.axvline(benchmark.loc["r2_model", "data"], color=toulouse_color, lw=2)
    left.set_xlabel(r"within-area $R^2$ of the model")
    left.set_ylabel("simulated worlds")
    _despine(left)

    proxy_rows = benchmark[benchmark.index.str.endswith("_on_residual")]
    positions = np.arange(len(proxy_rows))
    right.hlines(positions, proxy_rows["worlds_q2.5"], proxy_rows["worlds_q97.5"],
                 color=sim_color, lw=6, alpha=0.6)
    right.plot(proxy_rows["data"], positions, "o", color=toulouse_color)
    right.set_yticks(positions)
    right.set_yticklabels([name[3:-len("_on_residual")].replace("_", " ")
                           for name in proxy_rows.index])
    right.set_xlabel(r"partial $R^2$ on the model's residual")
    _despine(right)
    if title:
        figure.suptitle(title)
    figure.tight_layout()
    if save_to:
        figure.savefig(save_to, bbox_inches="tight")
    return figure
