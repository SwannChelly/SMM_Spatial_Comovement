"""
Amplification and the spatial diffusion of a downstream shock -- part of the library
behind `tests_counterfactuals.ipynb`.

The amplification coefficient D_r - 1, the local share L_r(d) and its map, the
counterfactual regimes, the sourcing barycentre, where the response LANDS (the incidence
vector, its concentration and its commonality), and the input-output benchmark for it.

Convention: the AMPLIFICATION COEFFICIENT is `D_r - 1 = sum_l X_lr`, the upstream sales
in FRENCH cells that one euro of final demand in region r generates -- the euro itself
excluded. `D_r` (domestic, the euro included) stays the name of the model object
(`econ.value["D_r"]`); the column `amplification` everywhere in this module is `D_r - 1`,
and `amplification_total` is the whole intermediate bill `D_total_r - 1`.
"""

import os
import math
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
import matplotlib.patheffects as pe
import statsmodels.api as sm

try:
    import geopandas as gpd
except Exception:            # maps are optional
    gpd = None

from utils import (
    AMPLIFICATION_RADII, CF_COLORS, CF_REGIMES, NU_ACROSS_DEFAULT, UNIFORM_REGIME,
    _as_ze_string, _despine, _downstream_ze_index, _parquet_sector_index,
    _region_labels, fs, get_figsize, log_tau, name_axis_fontsize, pct, reference_color,
    set_name_axis_fontsize,
    sim_color, sourcing_geometry, tau_log_knots, toulouse_color, unpack_estimated_T,
)


# ============================================================================
# Amplification and the local share
# ============================================================================

# The two objects of Figure 6 — the amplification coefficient D_r - 1 and the share of
# the upstream sales it generates that stays within a radius of the shock. Both are
# read off the simulated firm-level economy, so `mu` selects them. The conventions
# that set the LEVEL of D_r are in the markdown above; the radius is a free
# parameter throughout.
#
# D_r IS THE DOMESTIC AMPLIFICATION. One extra euro of final demand for region r's output
# raises r's cost bill by one euro (constant returns, markup aside), of which
#
#     (1 - chi_L) (P_r / c_r)^(1 - lambda)                 goes to intermediates, and
#     (1 - chi_L) (P_r / c_r)^(1 - lambda) * (1 - m_r)     to FRENCH upstream cells,
#
# with m_r = sum_s theta_rs f_rs the import share of r's intermediate bill (theta_rs the
# sector mix of that bill, f_rs = Phi^F_s / Phi_rs sector s's import share for buyer r):
# the rest leaks to the foreign competitors and creates no French sales. Upstream cells
# use labour only (no upstream price index), so there is no further round, and
#
#     D_r = 1 + (1 - chi_L) (P_r / c_r)^(1 - lambda) (1 - m_r).
#
# The parquet carries French linkages only, so `1 + sum of its shares` IS this domestic
# D_r; the simulated economy's value block reports it as `D_r`, with the total
# (`D_total_r`) and the imports (`M_rs`) beside it.

AMPLIFICATION_RADIUS_KM = 100      # the paper's Figure 6; 200 etc. are just as valid
# The radii every function below defaults to. It is a PRIVATE copy of the Constants
# cell's `AMPLIFICATION_RADII`, so re-running that cell cannot clobber an edit here
# and the section still runs when only the definition cells have been executed.
_DEFAULT_RADII = (AMPLIFICATION_RADIUS_KM, 200)


def build_diffusion_frame(data, value_col="share", per_replication=False):
    """
    One row per (shocked downstream region, upstream cell): the upstream sales that
    one euro spent in the downstream region generates there, and the distance
    between the two.

    The grid is ZERO-FILLED over every (downstream region, region) pair — a cell that
    supplies nothing still belongs in the denominator's support and, more to the
    point, in the map. Distances come from `distances.npy` read by the model's own
    integer region indices, so there is no ZE-name round trip to get wrong.
    """
    suppliers = data.get("suppliers")
    if suppliers is None:
        raise FileNotFoundError(
            f"no suppliers.parquet under {data['folder']}/{data.get('step_dir','<step>')}/ "
            f"or {data['folder']}/ — main.jl writes one per estimate in its post-hoc block.")
    if value_col not in suppliers.columns:
        raise KeyError(f"`{value_col}` is not a column of suppliers.parquet "
                       f"({list(suppliers.columns)}).")

    R = data["R"]
    distances = np.load(data["input_folder"] / "distances.npy")[:R, :R]

    # The parquet holds `n_rep` INDEPENDENT realisations of the finite-variety economy
    # (see the section header). Pooling and dividing by `n_rep` gives E[X_lr], on which
    # D_r -- linear in the euros -- is the exact expectation. `per_replication=True`
    # keeps the realisations apart instead, which is what the dispersion needs.
    keys = ["ze2010_downstream", "ze2010"]
    has_rep = "replication" in suppliers.columns
    n_rep = int(suppliers["replication"].nunique()) if has_rep else 1
    if per_replication and has_rep:
        keys = ["replication"] + keys
        scale = 1.0
    else:
        scale = 1.0 / n_rep
    sales_by_pair = (suppliers.groupby(keys, as_index=False)
              .agg(upstream_sales=(value_col, "sum"),
                   n_links=(value_col, "size")))
    sales_by_pair["upstream_sales"] *= scale
    sales_by_pair["n_links"] = sales_by_pair["n_links"] * scale
    shocked = np.sort(suppliers["ze2010_downstream"].unique())

    levels = ([np.sort(suppliers["replication"].unique())] if keys[0] == "replication" else []) \
        + [shocked, np.arange(1, R + 1)]
    grid = pd.MultiIndex.from_product(levels, names=keys).to_frame(index=False)
    df = grid.merge(sales_by_pair, on=keys, how="left").fillna(
        {"upstream_sales": 0.0, "n_links": 0})
    df["distance"] = distances[df["ze2010"].to_numpy() - 1, df["ze2010_downstream"].to_numpy() - 1]

    region_labels = _region_labels(data)
    df = (df.merge(region_labels.rename(columns={"index": "ze2010", "ze2010": "ze_code",
                                       "ze2010_name": "ze_name"}), on="ze2010")
            .merge(region_labels.rename(columns={"index": "ze2010_downstream",
                                       "ze2010": "shocked_code",
                                       "ze2010_name": "shocked_name"}),
                   on="ze2010_downstream"))
    df["value_col"] = value_col
    return df


def amplification_summary(data, radii=(AMPLIFICATION_RADIUS_KM,), value_col="share",
                          diffusion=None):
    """
    One row per shocked downstream region: the amplification coefficient
    `D_r - 1 = sum_l X_lr` (column `amplification`, equal to `upstream_sales`) and the
    share of the upstream sales it generates that stays within each radius.

    `radii` is a tuple, so 100 km and 200 km (or any other) come out of one pass.
    """
    df = build_diffusion_frame(data, value_col) if diffusion is None else diffusion
    upstream_total = df.groupby("ze2010_downstream")["upstream_sales"].sum()
    summary = pd.DataFrame({
        "region": df.groupby("ze2010_downstream")["shocked_name"].first(),
        "upstream_sales": upstream_total,
        "amplification": upstream_total,                # D_r - 1, DOMESTIC: the parquet has French rows only
        "supplier_cells": df.assign(hit=df["upstream_sales"] > 0)
                            .groupby("ze2010_downstream")["hit"].sum(),
        "mean_upstream_distance": df.eval("upstream_sales * distance")
                                    .groupby(df["ze2010_downstream"]).sum() / upstream_total.replace(0, np.nan),
    })
    for radius in radii:
        near = df.loc[df["distance"] <= radius].groupby("ze2010_downstream")["upstream_sales"].sum()
        summary[f"share_within_{int(radius)}km"] = (near.reindex(summary.index).fillna(0.0)
                                           / upstream_total.replace(0, np.nan))
    summary.attrs["value_col"] = value_col
    summary.attrs["radii"] = tuple(radii)
    return summary.sort_values("amplification", ascending=False)


def local_share_profile(data, radii=(25, 50, 75, 100, 150, 200, 300, 500),
                        value_col="share", diffusion=None):
    """
    The share within `d` as a FUNCTION of `d`: the mean across shocked regions, its
    interquartile band, and the sales-weighted mean. The single 100 km number of
    Figure 6 is one point on this curve, and the curve says whether that number is a
    knife edge or a plateau.
    """
    df = build_diffusion_frame(data, value_col) if diffusion is None else diffusion
    upstream_total = df.groupby("ze2010_downstream")["upstream_sales"].sum()
    rows = []
    for radius in radii:
        near = (df.loc[df["distance"] <= radius].groupby("ze2010_downstream")["upstream_sales"]
                  .sum().reindex(upstream_total.index).fillna(0.0))
        local_share = (near / upstream_total.replace(0, np.nan)).dropna()
        rows.append({"radius_km": radius, "mean": local_share.mean(), "median": local_share.median(),
                     "p25": local_share.quantile(0.25), "p75": local_share.quantile(0.75),
                     "weighted_mean": float(near.sum() / upstream_total.sum()) if upstream_total.sum() > 0 else np.nan})
    return pd.DataFrame(rows).set_index("radius_km")


# --- The same shock, with one force switched off ----------------------------
#
# Where a shock goes is decided by the Ricardian competition, which is closed form
# (`sourcing_geometry`, in utils), so the propagation can be recomputed with either
# force removed without re-simulating or re-estimating anything. The regimes
# themselves (`CF_REGIMES`, `CF_COLORS`) are in utils, beside the economy that
# builds them.


def counterfactual_diffusion_frame(data, alpha=None, equalise_T=False,
                                   value_col="share", diffusion=None, verbose=True):
    """
    ONE CHANNEL of a counterfactual, not the counterfactual: the upstream euros
    REALLOCATED across cells at a FIXED upstream spend.

    Read `amplification_decomposition` for the full answer. This function holds the
    spending shares where the estimated economy put them and moves only the within-sector
    geography, so

        X_{lr} = sum_s spend_{sr} * rho^{regime}_{lrs},

    with `spend` read off the economy and rho from `sourcing_geometry`. Since
    sum_l rho = 1 for every (sector, buyer), the total upstream sales of a shocked region
    -- hence $D_r$ -- come out IDENTICAL under every regime here. That is a property of
    what this function holds fixed, NOT a property of the model.

    An earlier version of this docstring argued the opposite: that
    $D_r = 1 + (1-\\chi_L)(P_r/c_r)^{1-\\lambda}(1 - m_r)$ carries no comparative-advantage
    parameter, so `T` and `alpha` could not move it. They do not appear in that
    expression, but they decide which cell wins each variety and at what delivered cost,
    so they set $P_{sr}$ and hence $P_r$. With `lambda < 1` labour and intermediates are
    COMPLEMENTS, so a higher input price index raises the intermediate expenditure share:
    equalising comparative advantage makes sourcing less efficient, $P_r$ rises, and the
    buyer spends MORE of its euro upstream. Switching distance off runs the other way.
    That response is part of how comparative advantage governs amplification and must not
    be assumed away; it is channel (a) of `amplification_decomposition`, which this
    function is channel (c) of.

    And "Both forces" is the closed-form EXPECTATION of the allocation, whereas the
    parquet is one realised finite-variety draw of it: the closed form spreads mass over
    every modelled cell, the realisation concentrates it on the varieties that happened
    to win. The two therefore differ, and the gap is simulation noise plus that
    granularity — `counterfactual_amplification` prints it rather than hiding it, and
    "Both forces" (not the realised frame) is the right baseline to read the other three
    regimes against.
    """
    base = (build_diffusion_frame(data, value_col) if diffusion is None
            else diffusion).copy()
    suppliers = data.get("suppliers")
    if suppliers is None:
        raise FileNotFoundError(
            f"no suppliers.parquet under {data['folder']}/{data.get('step_dir','<step>')}/ "
            "— the counterfactual needs the realised sector-level spending.")

    geometry = sourcing_geometry(data, alpha=alpha, equalise_T=equalise_T)
    col_of_rd = {int(zone): buyer_column for buyer_column, zone in enumerate(geometry["downstream"])}
    spend = (suppliers.assign(_s=_parquet_sector_index(data, suppliers))
                .groupby(["ze2010_downstream", "_s"])[value_col].sum())
    # `sup` pools `n_rep` realisations of the finite-variety economy, so the sector spend
    # is AVERAGED over them, exactly as `build_diffusion_frame` averages the euros it
    # reallocates. Without this every regime would allocate `n_rep` euros where the base
    # frame allocates one and $D_r$ — linear in those euros — would come out `n_rep`
    # times too large. $L_r(d)$ is a ratio within a regime and would not have shown it,
    # which is why the division is here rather than left to the reader.
    if "replication" in suppliers.columns:
        spend = spend / float(suppliers["replication"].nunique())

    R = data["R"]
    X_lr = np.zeros((R, R))                      # [upstream region, shocked region], 0-based
    dropped = []
    for (buyer, s), sector_spend in spend.items():
        sector_block = geometry["by_sector"].get(int(s))
        buyer_column = col_of_rd.get(int(buyer))
        if sector_block is None or buyer_column is None:
            dropped.append((int(buyer), int(s), float(sector_spend)))
            continue
        X_lr[sector_block["cells"], int(buyer) - 1] += float(sector_spend) * sector_block["rho"][:, buyer_column]
    if dropped and verbose:
        lost = sum(t for _, _, t in dropped)
        print(f"  [counterfactual] {len(dropped)} (buyer, sector) pairs have no modelled "
              f"cells or no downstream column and were dropped "
              f"({lost:.3g} of upstream sales): {[(r, s) for r, s, _ in dropped[:4]]}")

    frame = base.drop(columns=[c for c in ("upstream_sales", "n_links") if c in base.columns])
    frame["upstream_sales"] = X_lr[frame["ze2010"].to_numpy() - 1,
                              frame["ze2010_downstream"].to_numpy() - 1]
    frame["n_links"] = np.nan       # a closed-form allocation has no realised linkages
    no_tau = alpha is not None and bool(np.all(np.asarray(alpha, dtype=float) == 0))
    frame.attrs["regime"] = ("alpha=0 " if no_tau else "") + ("T equalised" if equalise_T else "")
    frame.attrs["value_col"] = value_col
    return frame


def counterfactual_frames(data, regimes=CF_REGIMES, value_col="share", diffusion=None,
                          verbose=True):
    """One reallocated diffusion frame per regime, built once off a shared base frame."""
    base = build_diffusion_frame(data, value_col) if diffusion is None else diffusion
    return {label: counterfactual_diffusion_frame(data, value_col=value_col,
                                                  diffusion=base, verbose=verbose, **kw)
            for label, kw in regimes.items()}


def simulated_frames(economies, value_col="share"):
    """`{regime: diffusion frame}` from the SIMULATED economies.

    A drop-in replacement for `counterfactual_frames` wherever the full response is
    wanted rather than the geography channel alone: every consumer that takes `frames=`
    (`counterfactual_amplification`, `incidence_concentration_overlap`, the figures) then
    reads an economy in which the intermediate expenditure share and the sector mix have
    responded, not one in which they were pinned at the estimate.
    """
    economies = {regime: ({**entry[1], "economy": entry[0]} if isinstance(entry, tuple) else entry)
                 for regime, entry in economies.items()}
    return {regime: build_diffusion_frame(data_like, value_col) for regime, data_like in economies.items()}


def counterfactual_amplification(data, regimes=CF_REGIMES, radii=None, value_col="share",
                                 frames=None, diffusion=None, verbose=True):
    """
    One row per (shocked region, regime): the amplification coefficient, the share of
    upstream sales within each radius, and the mean distance those sales travel.

    Every regime, "Both forces" included, is a re-solved economy, so there is no
    separate "realised" row to read the baseline against: it would be the same economy
    drawn at the same seed, and it measured 0.00 against "Both forces" on D_r, on every
    distance quantile and on the local share.
    """
    radii = _DEFAULT_RADII if radii is None else tuple(radii)
    base = build_diffusion_frame(data, value_col) if diffusion is None else diffusion
    frames = (counterfactual_frames(data, regimes=regimes, value_col=value_col,
                                    diffusion=base, verbose=verbose)
              if frames is None else frames)

    rows = {regime: amplification_summary(data, radii=radii, value_col=value_col,
                                       diffusion=frame) for regime, frame in frames.items()}
    detail = pd.concat([s.assign(regime=regime) for regime, s in rows.items()])
    detail["regime"] = pd.Categorical(detail["regime"], categories=list(rows), ordered=True)
    detail = detail.reset_index().set_index(["ze2010_downstream", "regime"]).sort_index()

    if verbose:
        amplification = detail["amplification"].unstack("regime")
        spread = float((amplification[list(frames)].max(axis=1) - amplification[list(frames)].min(axis=1)).max())
        headline_column = f"share_within_{int(radii[0])}km"
        if spread < 1e-9:
            print(f"  [counterfactual] D_r - 1 is identical across regimes to {spread:.2e} "
                  "-- because these frames hold the upstream spend fixed, not because "
                  "the model says so; see `amplification_decomposition`")
        else:
            print(f"  [counterfactual] D_r - 1 RANGES {spread:.4f} across regimes: these "
                  "frames come from re-solved economies, so the intermediate "
                  "expenditure share has responded")
    return detail


# --- The counterfactual, with the SPENDING SHARES allowed to respond -----------------
#
# `counterfactual_diffusion_frame` above holds the upstream spending fixed and reallocates
# it. Its docstring used to argue that this was not an approximation -- that
# `D_r = 1 + (1-chi_L)(P_r/c_r)^{1-lambda}` carries no comparative-advantage parameter,
# so `T` and `alpha` cannot move it. That is wrong, and the error matters for the section's
# own question. (With imports the domestic coefficient is
# `1 + (1-chi_L)(P_r/c_r)^{1-lambda} (1 - m_r)`, see the top of this module.)
# `T` and `alpha` do not appear in that expression, but they decide WHICH
# cell wins each variety and at what delivered cost, so they set `P_sr`, hence `P_r`. With
# `lambda < 1` labour and intermediates are COMPLEMENTS, so a higher input price index
# RAISES the intermediate expenditure share: equalising comparative advantage makes
# sourcing less efficient, `P_r` rises, and the buyer spends MORE of its euro upstream, not
# the same amount redistributed. Switching distance off runs the other way.
#
# So the amplification counterfactual has to come from the re-solved economy, which is what
# `simulate_economy` gives. The fixed-spend reallocation is kept, demoted to what it
# actually is: one CHANNEL of the answer, not the answer.
#
# The three channels are EXACT, not an approximation, because the model factorises:
#
#     X_{lr} = (D_r - 1) * sum_s theta_{rs} * rho_{lrs}
#
# with `theta_rs` the sector's share of the DOMESTIC intermediate bill (it sums to one
# over sectors -- gated by `economy_identities`) and `rho` the within-sector geography
# of French sourcing, which the common foreign competitor does not distort. Hence
#
#   (a) LEVEL       D_r - 1        how much of the euro reaches French upstream cells at
#                                  all = (total intermediate share) x (1 - m_r): the
#                                  labour-against-intermediates margin AND the import
#                                  leakage, reported separately;
#   (b) MIX         theta_rs       which upstream SECTORS it goes to;
#   (c) GEOGRAPHY   rho_lrs        where inside a sector it lands.
#
# and each statistic is moved by a known subset of them. `D_r` moves through (a) ALONE.
# `L_r(d)` and `d_r` are RATIOS in which `(D_r - 1)` cancels exactly, so they move through
# (b) and (c) alone -- and (b) is a channel the fixed-spend route also shut down, since
# equalising `T` changes relative sector price indices and sectors differ in geography.


def _regime_profile(data, geometry, mix, radii):
    """`p_rs(d)` and `d_rs` per (sector, buyer), and their mix-weighted aggregates.

    `p_rs(d) = sum_{l : d_lr <= d} rho_lrs` and `d_rs = sum_l rho_lrs d_lr` are pure
    geometry; the buyer-level statistics are `sum_s mix_rs * (.)`, exact because
    `sum_l rho = 1` per (sector, buyer) so the level factor cancels.
    """
    buyers = np.asarray(geometry["downstream"]).astype(int)
    n_buyers = buyers.size
    dist = np.zeros(n_buyers)
    near = {radius: np.zeros(n_buyers) for radius in radii}
    for s, sector_block in geometry["by_sector"].items():
        rho, distance = sector_block["rho"], sector_block["distance"]          # (n_cell, n_buyer)
        mix_weight = np.asarray(mix)[int(s)]                    # (n_buyer,)
        dist += mix_weight * (rho * distance).sum(axis=0)
        for radius in radii:
            near[radius] += mix_weight * np.where(distance <= radius, rho, 0.0).sum(axis=0)
    profile = pd.DataFrame({"ze2010_downstream": buyers,
                        "mean_upstream_distance": dist}).set_index("ze2010_downstream")
    for radius in radii:
        profile[f"share_within_{int(radius)}km"] = near[radius]
    return profile


# --- Averaging over realisations, and what granularity costs ----------------
#
# With N_s finite the network is a RANDOM object, so no single realisation is a result.
# Two different things follow, and they must not be run together.
#
# (1) The AVERAGE network. `build_diffusion_frame` divides the pooled euros by the
#     number of realisations, so every downstream object is built on E[X_lr]. D_r is
#     linear in those euros, so the averaged frame gives E[D_r] exactly.
#
# (2) The DISPERSION, which is content and not error. `L_r(d)` is a ratio, so its mean
#     across realisations is not the ratio of the means; more to the point, the SUPPORT
#     is what granularity moves — a buyer sources N_hat_s varieties per sector, so it
#     reaches a few dozen origins, not every commuting zone.
#
# And granularity itself is the deviation from the N_s -> infinity economy, which is
# `suppliers_continuum.parquet`: the SAME parameters solved on the estimation draws.
# The two differ for a reason that is not sampling noise. The within-sector index
# p_sr = [N_s^{-1} sum_rho p_rho^{1-nu}]^{1/(1-nu)} is nonlinear in the draws, so its
# EXPECTATION moves with N_s; with lambda < 1 a higher intermediate price index raises
# the intermediate share, hence D_r. That is the price-index channel.


# ============================================================================
# The figures
# ============================================================================

# The two Figure-6 panels (the second with every radius nested on one bar), the radius
# sweep the fixed 100 km hides, the two together in one scatter, and the same shock
# propagated with one force switched off.


def plot_amplification_by_industry(summaries, named_zones=("Île-de-France", "Toulouse"), figsize=None,
                                   save_to=None):
    """
    Figure 6 of the paper: D_r - 1 of every downstream zone, both industries on one axis.

    `summaries` is `{industry name: table of amplification_summary}`, drawn from top to bottom. One dot
    per zone, a vertical tick at the industry's unweighted mean. Named: the lowest and the highest zone
    of each industry (above the dots) and `named_zones` when they are downstream zones (below).
    """
    fig_width, _ = get_figsize()
    fig, ax = plt.subplots(figsize=figsize or (fig_width, 0.6 + 1.0 * len(summaries)))
    rows = range(len(summaries) - 1, -1, -1)
    for row, (industry_name, summary) in zip(rows, summaries.items()):
        zones = summary.assign(region=summary["region"].astype(str).map(
            lambda name: unicodedata.normalize("NFC", name))).sort_values("amplification")
        mean = zones["amplification"].mean()
        ax.hlines(row, zones["amplification"].iloc[0], zones["amplification"].iloc[-1],
                  color="lightgray", linewidth=1.0, zorder=1)
        ax.scatter(zones["amplification"], np.full(len(zones), row), s=45, color=toulouse_color,
                   alpha=0.45, edgecolor="white", linewidth=0.6, zorder=2)
        ax.vlines(mean, row - 0.17, row + 0.17, color="black", linewidth=1.6, zorder=3)
        extremes = zones.iloc[[0, -1]]
        others = zones[zones["region"].isin(named_zones) & ~zones.index.isin(extremes.index)]
        for named, side in ((extremes, 1), (others, -1)):
            for zone in named.itertuples():
                ax.annotate(zone.region, (zone.amplification, row + 0.09 * side),
                            (zone.amplification, row + 0.25 * side), ha="center",
                            va="bottom" if side > 0 else "top", fontsize=fs(8),
                            arrowprops=dict(arrowstyle="-", linewidth=0.5, color="gray"))
        print(f"{industry_name}: mean D_r - 1 = {mean:.3f}, from {zones['amplification'].iloc[0]:.3f} "
              f"to {zones['amplification'].iloc[-1]:.3f}, {len(zones)} zones")
    ax.set_yticks(list(rows), list(summaries))
    ax.set_ylim(-0.6, len(summaries) - 0.4)
    ax.margins(x=0.1)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel(r"Amplification coefficient $D_r - 1$")
    ax.grid(axis="x", linestyle="dashed", alpha=0.5)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    if save_to:
        os.makedirs(os.path.dirname(save_to) or ".", exist_ok=True)
        fig.savefig(save_to, bbox_inches="tight")
    return ax


# ----------------------------------------------------------------------------
# The import share of the intermediate bill, F_r
# ----------------------------------------------------------------------------
#
# One euro of extra cost in downstream region r raises its intermediate bill by s^I_r =
# (1 - chi_L)(P_r/c_r)^(1-lambda) and its purchases from FRENCH cells by s^I_r (1 - F_r),
# with F_r = sum_s sigma_rs f_rs the import share of the bill (sigma_rs = chi_s
# (P_sr/P_r)^(1-nu) the sector mix of the TOTAL bill, f_rs = Phi^F_s/Phi_rs). Hence
#
#     D_r = 1 + s^I_r (1 - F_r),
#
# and the formula without the leakage, 1 + s^I_r (`D_total_r`), overstates the French
# response by s^I_r F_r. With Phi^F_s common to every buyer, F_r varies across buyers only
# through the domestic index Phi^dom_rs, i.e. through the buyer's access to French cells.
#
# In one simulated economy the realised share is M_r / s^I_r, both read off the value
# block; across the economies it is a distribution, whose mean is close to (not exactly)
# the closed form sum_s sigma_rs f_rs: the realised mix sigma_rs and the realised import
# indicators are drawn together.

def import_share_distribution(data, quantiles=(0.025, 0.10, 0.50, 0.90, 0.975)):
    """
    The import share F_r of each downstream zone's intermediate bill, economy by economy.

    `data` is one regime's entry of `utils.reporting_data` (it must carry `"economy"`).
    Returns `(table, draws)`:

      draws  one row per (replication, buyer): `F_r` = M_r / s^I_r the realised import
             share, `s_I` the total intermediate share of cost, `D_r` (domestic) and
             `D_no_leak` = 1 + s^I_r, the formula that counts imports as French sales;
      table  one row per buyer (index `ze2010_downstream`, the model's 1-based ZE): the
             closed form `F_closed` = sum_s sigma_rs f_rs (sigma_rs averaged over the
             economies), the mean, sd and `quantiles` of the realised F_r, the means of
             s^I_r, D_r and D_no_leak, and `overstatement` = mean of s^I_r F_r, the euros
             the leak-free formula wrongly attributes to French suppliers.
    `table.attrs["f_rs"]` is the (sector x buyer) matrix of f_rs behind F_closed.
    """
    economy = data.get("economy")
    if economy is None:
        raise KeyError("no simulated economy: pass an entry of `utils.reporting_data`.")
    value = economy.value
    buyers = np.asarray(economy.meta.get("value_buyers", economy.meta["buyers"])).astype(int)
    intermediate_share = value["D_total_r"] - 1.0                                  # (rep, buyer) s^I_r
    imports_r = value["M_rs"].sum(axis=1)                                          # (rep, buyer) M_r
    F_r = np.divide(imports_r, intermediate_share, out=np.full_like(imports_r, np.nan),
                    where=intermediate_share > 0)

    # closed form: the expected sector mix of the TOTAL bill times each sector's import share
    geometry = sourcing_geometry(data)
    if not np.array_equal(np.asarray(geometry["downstream"]).astype(int), buyers):
        raise ValueError("the geometry's buyers are not the economy's value-block buyers.")
    S = data["S"]
    f_rs = np.zeros((S, buyers.size))
    for s, sector in geometry["by_sector"].items():
        f_rs[int(s)] = sector["f"]
    sigma_rs = value["theta_total_rs"].mean(axis=0)                                # (S, buyer)
    F_closed = (sigma_rs * f_rs).sum(axis=0)

    n_rep = F_r.shape[0]
    draws = pd.DataFrame({
        "replication": np.repeat(np.arange(n_rep), buyers.size),
        "ze2010_downstream": np.tile(buyers, n_rep),
        "F_r": F_r.ravel(), "s_I": intermediate_share.ravel(),
        "D_r": value["D_r"].ravel(), "D_no_leak": value["D_total_r"].ravel()})

    table = pd.DataFrame({"F_closed": F_closed, "F_mean": np.nanmean(F_r, axis=0),
                          "F_sd": np.nanstd(F_r, axis=0, ddof=1)}, index=pd.Index(buyers, name="ze2010_downstream"))
    for q in quantiles:
        table[f"F_q{100 * q:g}"] = np.nanquantile(F_r, q, axis=0)
    table["s_I"] = intermediate_share.mean(axis=0)
    table["D_r"] = value["D_r"].mean(axis=0)
    table["D_no_leak"] = value["D_total_r"].mean(axis=0)
    table["overstatement"] = (intermediate_share * F_r).mean(axis=0)
    names = _region_labels(data).set_index("index")["ze2010_name"].reindex(buyers).to_numpy()
    table.insert(0, "region", names)
    draws["region"] = np.tile(names, n_rep)
    table.attrs["f_rs"] = f_rs
    table.attrs["n_rep"] = n_rep
    return table, draws


def plot_import_share_distribution(data, table=None, draws=None, figsize=None, save_to=None):
    """
    F_r by downstream zone: the distribution across the simulated economies (box: 10-90%,
    whiskers: 2.5-97.5%, dot: median) and the closed form sum_s sigma_rs f_rs (open
    diamond). Zones are sorted by the closed form.
    """
    if table is None or draws is None:
        table, draws = import_share_distribution(data)
    order = table.sort_values("F_closed")
    fig, ax = plt.subplots(figsize=figsize or (8, max(3.0, 0.30 * len(order))))
    y = np.arange(len(order))
    ax.hlines(y, order["F_q2.5"], order["F_q97.5"], color=sim_color, lw=1.0)
    ax.hlines(y, order["F_q10"], order["F_q90"], color=sim_color, lw=6.0, alpha=0.45,
              label="Simulated economies (p10-p90, p2.5-p97.5)")
    ax.plot(order["F_q50"], y, "o", color=sim_color, ms=4, label="Median")
    ax.plot(order["F_closed"], y, "D", mfc="none", mec=toulouse_color, ms=6, mew=1.4,
            label=r"Closed form $\sum_s \sigma_{rs} f_{rs}$")
    ax.set_yticks(y)
    ax.set_yticklabels(order["region"].astype(str))
    set_name_axis_fontsize(ax, len(order))
    ax.set_xlabel(r"Import share of the intermediate bill $F_r$")
    ax.grid(alpha=0.2, axis="x")
    ax.set_title(f"{data['industry']}, " rf"$\hat\mu_{data['mu']}$"
                 f"   mean $F_r$ = {table['F_mean'].mean():.3f}", fontsize=fs(11))
    _despine(ax)
    fig.tight_layout()
    # the legend just below the x-axis label, whatever the number of zones
    fig.canvas.draw()
    axis_box = ax.xaxis.get_tightbbox(fig.canvas.get_renderer())
    axis_bottom = ax.transAxes.inverted().transform((0.0, axis_box.y0))[1]
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, axis_bottom - 0.01), ncol=3,
              frameon=False, fontsize=fs(9), handletextpad=0.3, columnspacing=1.0)
    if save_to:
        os.makedirs(os.path.dirname(save_to) or ".", exist_ok=True)
        fig.savefig(save_to, bbox_inches="tight")
    return ax


# ----------------------------------------------------------------------------
# The domestic amplification split into its two channels
# ----------------------------------------------------------------------------
#
#     log(D_r - 1) = log s^I_r + log(1 - F_r)
#
# holds economy by economy, so it holds for the mean over the simulated economies too.
# Across zones, the deviation of log(D_r - 1) from its cross-zone mean is the sum of the
# deviation of the COST-SHARE channel (log s^I_r: with lambda < 1, cheaper inputs lower
# their share of cost) and of the LEAKAGE channel (log(1 - F_r): cheaper French inputs
# lower the import share). The variance of log(D_r - 1) splits exactly into
# Cov(y, log s^I)/Var(y) + Cov(y, log(1 - F))/Var(y) = 1; a negative correlation between
# the two channels is the offset that compresses the dispersion of D_r.
#
# Both channels move with the buyer's access to French cells, summarised by
# log_access_r = sum_s sigma_rs log Phi^dom_rs (sigma_rs the sector mix of the bill):
# with Phi^F_s common to every buyer it is the only regional variable of the model.

def amplification_channels(data, weights=None, table=None, draws=None):
    """
    The domestic amplification D_r split into its cost-share and leakage channels.

    `data` is one regime's entry of `utils.reporting_data`. `weights` (one per buyer, in
    the value block's buyer order) weight the cross-zone means and moments; None is
    unweighted. Returns one row per buyer (index `ze2010_downstream`):

      log_D_minus_1, log_s_I, log_1_minus_F   means over the economies (exact sum);
      dev_total, dev_cost_share, dev_leakage   deviations from the cross-zone mean
                                               (dev_total = dev_cost_share + dev_leakage);
      pts_cost_share, pts_leakage              the same in points of D_r, scaled by the
                                               mean of D_r - 1 (first order);
      log_access                               sum_s sigma_rs log Phi^dom_rs, demeaned.

    `attrs` carries the variance shares of the two channels (sum to one), their sds and
    correlation, the sd that log(D_r - 1) would have without the offset
    (sqrt(var_cost + var_leak)), and the cross-zone slopes of each channel on log_access.
    """
    if table is None or draws is None:
        table, draws = import_share_distribution(data)
    # log(D_r - 1) is taken as the sum of the two channels: D_r - 1 = s^I - M_r cancels
    # when F_r is near one, so the direct log is the LESS precise of the two (equal up to
    # rounding, see the gate in test_modules.py)
    # An economy in which a buyer imports its whole bill (F_r = 1, D_r = 1: possible with
    # very few varieties) has no log; it is dropped for all three columns and counted.
    usable = (draws["F_r"] < 1.0 - 1e-12) & (draws["s_I"] > 0)
    draws = draws[usable].assign(log_s_I=lambda d: np.log(d["s_I"]),
                                 log_1_minus_F=lambda d: np.log1p(-d["F_r"]))
    draws["log_D_minus_1"] = draws["log_s_I"] + draws["log_1_minus_F"]
    channels = (draws.groupby("ze2010_downstream", sort=False)[["log_D_minus_1", "log_s_I", "log_1_minus_F"]]
                .mean().reindex(table.index))
    buyers = table.index.to_numpy()

    # the buyer's access to French cells, in the sector mix of its bill
    economy, geometry = data["economy"], sourcing_geometry(data)
    sigma_rs = economy.value["theta_total_rs"].mean(axis=0)                       # (S, buyer)
    log_phi_dom = np.zeros_like(sigma_rs)
    for s, sector in geometry["by_sector"].items():
        log_phi_dom[int(s)] = np.log(np.maximum(sector["phi_dom"], 1e-300))
    log_access = (sigma_rs * log_phi_dom).sum(axis=0) / sigma_rs.sum(axis=0)

    w = np.ones(buyers.size) if weights is None else np.asarray(weights, float)
    w = w / w.sum()
    mean = lambda x: float(w @ x)
    cov = lambda x, y: float(w @ ((x - mean(x)) * (y - mean(y))))

    y, cost, leak = (channels[c].to_numpy() for c in ("log_D_minus_1", "log_s_I", "log_1_minus_F"))
    access = log_access - mean(log_access)
    level = mean(table["D_r"].to_numpy() - 1.0)
    out = pd.DataFrame({"region": table["region"], "D_r": table["D_r"], "s_I": table["s_I"],
                        "F_r": table["F_mean"]}, index=table.index)
    out = out.join(channels)
    out["dev_total"], out["dev_cost_share"], out["dev_leakage"] = y - mean(y), cost - mean(cost), leak - mean(leak)
    out["pts_cost_share"], out["pts_leakage"] = level * out["dev_cost_share"], level * out["dev_leakage"]
    out["log_access"] = access

    var_y = cov(y, y)
    var_access = cov(access, access)
    out.attrs.update({
        "share_cost_share": cov(y, cost) / var_y if var_y > 0 else np.nan,
        "share_leakage": cov(y, leak) / var_y if var_y > 0 else np.nan,
        "sd_total": np.sqrt(var_y), "sd_cost_share": np.sqrt(cov(cost, cost)),
        "sd_leakage": np.sqrt(cov(leak, leak)),
        "corr_channels": cov(cost, leak) / np.sqrt(cov(cost, cost) * cov(leak, leak)),
        "sd_without_offset": np.sqrt(cov(cost, cost) + cov(leak, leak)),
        "slope_cost_share_on_access": cov(cost, access) / var_access if var_access > 0 else np.nan,
        "slope_leakage_on_access": cov(leak, access) / var_access if var_access > 0 else np.nan,
        "weighted": weights is not None, "dropped_economies": int((~usable).sum())})
    return out


def amplification_channels_report(channels, industry=""):
    """Prints the variance split of log(D_r - 1) and the offset between the two channels."""
    a = channels.attrs
    print(f"[{industry}] log(D_r - 1) across zones: sd {a['sd_total']:.4f} "
          f"(cost share {a['sd_cost_share']:.4f}, leakage {a['sd_leakage']:.4f}, "
          f"corr {a['corr_channels']:+.2f}; without the offset the sd would be {a['sd_without_offset']:.4f})")
    print(f"    variance shares: cost share {a['share_cost_share']:+.2f}, leakage {a['share_leakage']:+.2f} (sum to one)")
    print(f"    slopes on log access to French cells: cost share {a['slope_cost_share_on_access']:+.3f}, "
          f"leakage {a['slope_leakage_on_access']:+.3f}")


def plot_amplification_channels(data, channels=None, figsize=None, save_to=None):
    """
    Each zone's deviation of D_r from the cross-zone mean, in points of D_r, split into the
    cost-share channel and the leakage channel (bars) with their sum (dot). Sorted by the sum.
    """
    if channels is None:
        channels = amplification_channels(data)
    order = channels.sort_values("dev_total")
    total = order["pts_cost_share"] + order["pts_leakage"]
    fig, ax = plt.subplots(figsize=figsize or (8, max(3.0, 0.30 * len(order))))
    y = np.arange(len(order))
    ax.barh(y - 0.18, order["pts_cost_share"], height=0.36, color=sim_color,
            label=r"Cost share $s^I_r$")
    ax.barh(y + 0.18, order["pts_leakage"], height=0.36, color=toulouse_color,
            label=r"Leakage $1 - F_r$")
    ax.plot(total, y, "o", color="black", ms=4, label="Total")
    ax.axvline(0.0, color="grey", lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(order["region"].astype(str))
    set_name_axis_fontsize(ax, len(order))
    ax.set_xlabel(r"Deviation of $D_r - 1$ from the mean across zones")
    ax.grid(alpha=0.2, axis="x")
    ax.set_title(f"{data['industry']}, " rf"$\hat\mu_{data['mu']}$"
                 f"   corr(channels) = {channels.attrs['corr_channels']:+.2f}", fontsize=fs(11))
    _despine(ax)
    fig.tight_layout()
    fig.canvas.draw()
    axis_box = ax.xaxis.get_tightbbox(fig.canvas.get_renderer())
    axis_bottom = ax.transAxes.inverted().transform((0.0, axis_box.y0))[1]
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, axis_bottom - 0.01), ncol=3,
              frameon=False, fontsize=fs(9), handletextpad=0.3, columnspacing=1.0)
    if save_to:
        os.makedirs(os.path.dirname(save_to) or ".", exist_ok=True)
        fig.savefig(save_to, bbox_inches="tight")
    return ax


def _ring_colors(n):
    """
    Colours for nested radii: the headline radius in the section's own colour, every
    ring beyond it in blue, lightening outward so the order of the radii is visible
    without reading the legend.
    """
    if n <= 1:
        return [toulouse_color]
    blue = np.asarray(sim_color, dtype=float)
    rings = [tuple(1.0 - (1.0 - blue) * (1.0 - 0.30 * k / max(1, n - 2)))
             if n > 2 else tuple(blue) for k in range(n - 1)]
    return [toulouse_color] + rings


def plot_local_share(data, radii=None, value_col="share", summary=None, radius_km=None,
                     sort_by=None, order=None, xmax=None, ax=None, figsize=None,
                     save_to=None, title=None):
    """
    Bottom panel of Figure 6, with every radius on the SAME bar.

    $L_r(d)$ is a CDF in $d$: the 200 km share CONTAINS the 100 km one. Side-by-side
    bars would hide that nesting and invite the two numbers to be read as competing
    measurements. Drawn nested instead — the widest radius first, each narrower one
    painted over it, all fully opaque — one bar says "this much stays within 100 km, and
    this much more is picked up by going out to 200 km", which is what the nesting
    means. Regions are sorted by the headline (smallest) radius, so the inner segments
    form a staircase and the blue extensions are read against it. `sort_by` defaults to
    that radius rather than to a hard-coded column name: the section's radii are a free
    parameter (`AMPLIFICATION_RADII`), and a default naming one of them turned any other
    choice into a `KeyError` on a column the caller had never asked for.

    `xmax` pins the axis. Left to itself it tracks the widest bar, which uses the panel
    but gives the two industries different scales; pass the same number to both when the
    figures are to be compared side by side.
    """
    if radii is None:
        radii = (radius_km,) if radius_km is not None else _DEFAULT_RADII
    radii = tuple(sorted({float(r) for r in np.atleast_1d(radii)}))
    cols = [f"share_within_{int(r)}km" for r in radii]

    s = (amplification_summary(data, radii=radii, value_col=value_col)
         if summary is None else summary)
    missing = [column for column in cols if column not in s.columns]
    if missing:
        raise KeyError(f"{missing} not in the summary — pass `radii={radii}` to "
                       "amplification_summary, or let this function build it.")
    s = s.reindex(order) if order is not None else s.sort_values(sort_by or cols[0])

    if ax is None:
        _, ax = plt.subplots(figsize=figsize or (8, max(3.0, 0.28 * len(s))))
    colors = _ring_colors(len(radii))
    y = np.arange(len(s))
    handles = []
    for i in range(len(radii) - 1, -1, -1):          # widest first, narrowest on top
        legend_label = (f"within {radii[0]:g} km" if i == 0
               else f"{radii[i-1]:g}–{radii[i]:g} km")
        handles.append(ax.barh(y, s[cols[i]].to_numpy(), height=0.75, color=colors[i],
                               alpha=1.0, label=legend_label, zorder=2 + (len(radii) - i)))
    ax.set_yticks(y)
    ax.set_yticklabels(s["region"].astype(str))
    set_name_axis_fontsize(ax, len(s))
    ax.set_ylim(-0.7, len(s) - 0.3)
    # no bar comes near 1, and a mostly empty panel is harder to read, not more honest:
    # the axis tracks the widest bar unless `xmax` pins it
    widest_share = float(s[cols[-1]].max())
    ax.set_xlim(0, xmax if xmax is not None else max(0.1, np.ceil(widest_share * 20) / 20 + 0.05))
    # the means ride on the x label: inside the panel they would sooner or later land on
    # a bar, and in the title they would run into the legend
    ax.set_xlabel("Share of the upstream sales a shock generates\n"
                  + "mean  " + ",  ".join(f"{s[column].mean():.3f} within {r:g} km"
                                          for r, column in zip(radii, cols)))
    ax.grid(alpha=0.2, axis="x")
    # the legend sits ABOVE the axes: with a bar per commuting zone there is no corner
    # inside the plot it can occupy without covering the regions it explains
    ax.legend(handles=handles[::-1], frameon=False, fontsize=fs(9), ncol=len(radii),
              loc="lower left", bbox_to_anchor=(0.0, 1.005))
    ax.set_title(title or (f"{data['industry']}, " rf"$\hat\mu_{data['mu']}$"),
                 fontsize=fs(10), loc="right")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.figure.tight_layout()
    if save_to:
        os.makedirs(os.path.dirname(save_to) or ".", exist_ok=True)
        ax.figure.savefig(save_to, bbox_inches="tight")
    return ax


# The 100 km share is a number attached to a PLACE, and the contrast between the two
# industries is a contrast of geography: aerospace concentrates on two hubs, motor
# vehicles spreads over a corridor. A bar chart sorted by value hides exactly that,
# so the same column is also drawn on the map of commuting zones.
#
# The colour scale is PINNED by default and shared by both panels. The whole content
# of the pair is that aerospace reaches 0.42 where motor vehicles never passes 0.18;
# a per-panel scale would rescale that away and paint the two maps alike.
LOCAL_SHARE_MAP_VLIM = (0.0, 0.45)
LOCAL_SHARE_MAP_VLIM_WIDE = (0.0, 0.60)   # the same scale, pinned for the 200 km map


def plot_local_share_map(data, radius_km=None, value_col="share", summary=None,
                         diffusion=None, vlim=LOCAL_SHARE_MAP_VLIM, cmap="viridis",
                         n_label=0, missing_color="0.88", ax=None, figsize=None,
                         save_to=None, title=None, cbar=True):
    """
    $L_r(d)$ on the map: every SHOCKED downstream commuting zone coloured by the share
    of the upstream sales its own shock keeps within `radius_km`.

    Only downstream zones carry a value — the object is indexed by where the shock
    STARTS, not by where the euros land — so every other zone is drawn in
    `missing_color`. That is not missing data: those zones host no downstream producer
    and there is no shock to originate there.

    `vlim` pins the colour scale so the two industries are comparable; a value outside
    it would be clipped, so an exceedance is reported rather than silently flattened.

    `n_label` names that many of the most local zones on the map. It defaults to ZERO:
    the figure's content is the SHAPE of the colour field — a couple of bright hubs
    against a dark ground, or an even mid-tone corridor — and a name pinned to the
    brightest patch pulls the eye to one zone and invites the pair to be read as a
    ranking of places rather than as two geographies. The zones that matter are named in
    the text, where they can be given their number.
    """
    france = data.get("france")
    # a GeoDataFrame, not merely a table of codes: the loader leaves `france` at None
    # when geopandas is absent, and a run tree assembled without the geometry can still
    # carry the names, so the geometry is what is checked for
    if france is None or not hasattr(france, "geometry"):
        raise FileNotFoundError(
            "no commuting-zone GEOMETRY in `data['france']` (france.gpkg missing, or "
            "geopandas is not installed) — the map cannot be drawn.")

    radius_km = _DEFAULT_RADII[0] if radius_km is None else radius_km
    s = (amplification_summary(data, radii=(radius_km,), value_col=value_col,
                               diffusion=diffusion)
         if summary is None else summary).copy()
    share_column = f"share_within_{int(radius_km)}km"
    if share_column not in s.columns:
        raise KeyError(f"{share_column} is not in the summary — pass `radii=({radius_km},)` to "
                       "amplification_summary, or let this function build it.")

    # the summary is indexed by the MODEL's downstream region index; the map is keyed on
    # the ZE code, so it goes through the same index -> code table as every label here
    code_of = _region_labels(data).set_index("index")["ze2010"]
    s["ze2010"] = _as_ze_string(code_of.reindex(s.index))

    zones = france.copy()
    zones["ze2010"] = _as_ze_string(zones["ze2010"])
    zones = zones.merge(s[["ze2010", share_column, "region"]], on="ze2010", how="left")
    shocked = zones[zones[share_column].notna()]
    if shocked.empty:
        raise ValueError("no shocked commuting zone matched france.gpkg on `ze2010` — "
                         "the codes are formatted differently on the two sides.")

    vmin, vmax = (float(shocked[share_column].min()), float(shocked[share_column].max())) if vlim is None \
        else (float(vlim[0]), float(vlim[1]))
    over = shocked.loc[shocked[share_column] > vmax, "region"]
    if len(over):
        print(f"  [map] {len(over)} zone(s) above the pinned vmax = {vmax:g} and so "
              f"clipped: {', '.join(map(str, over))} — widen LOCAL_SHARE_MAP_VLIM.")
    norm = plt.Normalize(vmin=vmin, vmax=vmax)

    if ax is None:
        _, ax = plt.subplots(figsize=figsize or get_figsize(width_fraction=0.5, height_fraction=1.0))
    zones[zones[share_column].isna()].plot(facecolor=missing_color, ax=ax, edgecolor="white",
                              linewidth=0.25)
    shocked.plot(column=share_column, ax=ax, norm=norm, cmap=cmap, edgecolor="black",
                 linewidth=0.35)

    for _, zone_row in shocked.nlargest(n_label, share_column).iterrows() if n_label else ():
        label_point = zone_row.geometry.representative_point()
        ax.annotate(str(zone_row["region"]), (label_point.x, label_point.y), fontsize=fs(8), xytext=(6, 4),
                    textcoords="offset points", color="black",
                    path_effects=[pe.withStroke(linewidth=2.0, foreground="white")])

    ax.set_xlim(-5, 10)
    ax.set_ylim(42, 52)
    ax.set_axis_off()
    if title is not None:
        ax.set_title(title, fontsize=fs(11))
    if cbar:
        scalar_mappable = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
        scalar_mappable.set_array([])
        colorbar = ax.figure.colorbar(scalar_mappable, ax=ax, orientation="horizontal", fraction=0.035,
                                pad=0.02, aspect=35)
        colorbar.set_label(f"Share of upstream sales within {radius_km:g} km", fontsize=fs(9))
        colorbar.ax.tick_params(labelsize=fs(8))
        colorbar.minorticks_off()
    ax.figure.tight_layout()
    if save_to:
        os.makedirs(os.path.dirname(save_to) or ".", exist_ok=True)
        ax.figure.savefig(save_to, bbox_inches="tight")
    return ax


def plot_local_share_profile(data, radii=(25, 50, 75, 100, 150, 200, 300, 500),
                             mark=(AMPLIFICATION_RADIUS_KM,), value_col="share",
                             profile=None, figsize=None, save_to=None):
    """
    The share within `d` against `d`: the median across shocked regions with its
    interquartile band, and the sales-weighted mean. Shows whether the headline
    number is robust to the radius or sits on a steep part of the curve.
    """
    profile_table = (local_share_profile(data, radii=radii, value_col=value_col)
         if profile is None else profile)
    fig, ax = plt.subplots(figsize=figsize or get_figsize(width_fraction=0.8, height_fraction=0.6))
    ax.fill_between(profile_table.index, profile_table["p25"], profile_table["p75"], color=sim_color, alpha=0.20,
                    label="interquartile range across regions")
    ax.plot(profile_table.index, profile_table["median"], marker="o", color=sim_color, label="median region")
    ax.plot(profile_table.index, profile_table["weighted_mean"], marker="s", color=reference_color,
            linestyle="--", label="sales-weighted mean")
    ax.set_ylim(0, 1)
    for radius_mark in mark:
        ax.axvline(radius_mark, color="0.6", linewidth=0.9, linestyle=":")
        ax.annotate(f"{radius_mark:g} km", (radius_mark, 0.98), fontsize=fs(8), color="0.4", ha="left",
                    va="top", xytext=(3, 0), textcoords="offset points")
    ax.set_xlabel("Radius around the shocked region (km)")
    ax.set_ylabel("Share of upstream sales within the radius")
    ax.legend(frameon=False, fontsize=fs(8), loc="upper left")
    ax.set_title(f"{data['industry']}, " rf"$\hat\mu_{data['mu']}$", fontsize=fs(11))
    _despine(ax)
    fig.tight_layout()
    if save_to:
        os.makedirs(os.path.dirname(save_to) or ".", exist_ok=True)
        fig.savefig(save_to, bbox_inches="tight")
    return ax


def plot_counterfactual_distance(data, regimes=CF_REGIMES, value_col="share",
                                 detail=None, frames=None, diffusion=None,
                                 units="pct", baseline="Both forces",
                                 kind="bar", annotate_km=True, xmin=None, xmax=None,
                                 figsize=None, save_to=None):
    """
    The average sourcing distance `d_r` of each shocked region, one mark per regime,
    regions ordered by the realised local share (the order of `plot_local_share`, so the
    two read together).

    `units` is the design decision, and it is the one that makes the figure readable.
    Every `d_r` sits between roughly 250 and 450 km, so in KILOMETRES the entire
    counterfactual lives in the last sixth of the axis and the eye reads the LEVEL of
    the sourcing distance -- which is common across regions and carries no information --
    rather than its MOVEMENT, which is the whole content. `units="pct"` (the default)
    therefore plots each regime as a percentage deviation from `baseline` ("Both forces",
    the estimated economy), so the origin IS the baseline: a bar's length is then the
    effect itself, read against a zero that means something, and the honest-zero
    objection that forced `kind="point"` in kilometres no longer applies. The level is
    not thrown away -- with `annotate_km=True` each row carries its baseline `d_r` in
    kilometres at the right margin, so the percentage can be converted back to a
    distance buyer by buyer. `units="km"` keeps the original levels figure.

    `kind` still switches bars (length from the origin) against points joined by a rule
    (position only, so a cropped window is legitimate). In percentage units the baseline
    regime is exactly zero by construction and is drawn as the zero rule, not as a
    series.
    """
    detail_table = (counterfactual_amplification(data, regimes=regimes, value_col=value_col,
                                        frames=frames, diffusion=diffusion, verbose=False)
           if detail is None else detail)
    if kind not in ("bar", "point"):
        raise ValueError(f"kind must be 'bar' or 'point', got {kind!r}.")
    if units not in ("pct", "km"):
        raise ValueError(f"units must be 'pct' or 'km', got {units!r}.")

    wide = detail_table["mean_upstream_distance"].unstack("regime")
    # ordered by the realised local share, so the panels line up with plot_local_share
    share_cols = [column for column in detail_table.columns if column.startswith("share_within_")]
    if share_cols and baseline in wide.columns:
        order = detail_table[sorted(share_cols)[0]].unstack("regime")[baseline].sort_values().index
    else:
        order = wide.iloc[:, 0].sort_values().index
    labels = [r for r in regimes if r in wide.columns]
    wide = wide[labels].reindex(order)
    names = detail_table["region"].groupby(level="ze2010_downstream").first().reindex(wide.index)

    base_km = None
    if units == "pct":
        if baseline not in wide.columns:
            raise KeyError(f"baseline regime {baseline!r} not among {list(wide.columns)}.")
        base_km = wide[baseline].astype(float)
        wide = wide.drop(columns=[baseline]).apply(
            lambda column: 100.0 * (column.astype(float) - base_km) / base_km)
        labels = [l for l in labels if l != baseline]

    # A ROW must hold a buyer's NAME as well as its marks, so the per-row height is the
    # larger of the two demands. Sizing it off the mark count alone leaves ~12pt a row
    # once a regime is dropped, which no name fits into; 0.28 in is the row height the
    # other per-buyer figures use.
    fig, ax = plt.subplots(
        figsize=figsize or (9, max(3.5, max(0.28, 0.085 * max(len(labels), 1))
                                   * len(wide))))
    y = np.arange(len(wide))
    if kind == "bar":
        height = 0.8 / max(len(labels), 1)
        for k, regime in enumerate(labels):
            offset = ((len(labels) - 1) / 2 - k) * height
            ax.barh(y + offset, wide[regime].to_numpy(), height=height, alpha=1.0,
                    color=CF_COLORS.get(regime, toulouse_color),
                    edgecolor="white", linewidth=0.4, label=regime)
        lo = (min(0.0, float(np.nanmin(wide.to_numpy()))) * 1.05 if units == "pct"
              else 0.0) if xmin is None else xmin
    else:
        for row_position, (_, buyer_row) in enumerate(wide.iterrows()):
            row_values = buyer_row.to_numpy(dtype=float)
            if np.isfinite(row_values).any():
                ax.plot([np.nanmin(row_values), np.nanmax(row_values)], [row_position, row_position], color="0.8",
                        linewidth=1.0, zorder=1)
        for regime in labels:
            ax.plot(wide[regime].to_numpy(), y, linestyle="none", marker="o", markersize=5,
                    color=CF_COLORS.get(regime, toulouse_color), label=regime, zorder=2)
        span = float(np.nanmax(wide.to_numpy()) - np.nanmin(wide.to_numpy()))
        lo = (np.nanmin(wide.to_numpy()) - 0.05 * span) if xmin is None else xmin
    hi = (np.nanmax(wide.to_numpy()) * 1.02 if units == "km"
          else float(np.nanmax(wide.to_numpy())) + 0.05 * (
              float(np.nanmax(wide.to_numpy())) - float(np.nanmin(wide.to_numpy())) + 1e-9)
          ) if xmax is None else xmax
    if units == "pct":
        ax.axvline(0.0, color="0.35", linewidth=1.0, zorder=3)
    ax.set_yticks(y)
    ax.set_yticklabels(names.astype(str))
    set_name_axis_fontsize(ax, len(wide))
    ax.set_ylim(-0.6, len(wide) - 0.4)
    ax.set_xlim(lo, hi)
    if units == "pct":
        ax.set_xlabel(f"Change in the mean distance travelled by the upstream euro "
                      f"({pct()} of {baseline})")
    else:
        ax.set_xlabel("Mean distance travelled by the upstream euro (km)")
    ax.grid(alpha=0.2, axis="x")
    # the level the percentages are taken against, so the figure never hides the km
    if units == "pct" and annotate_km and base_km is not None:
        # one entry per row, like the names on the left, so it takes the same cap
        margin_size = name_axis_fontsize(ax, len(wide), size_at_ref=7.5)
        for row_position, buyer in enumerate(wide.index):
            ax.annotate(f"{base_km.loc[buyer]:.0f} km", xy=(1.005, row_position),
                        xycoords=("axes fraction", "data"), va="center", ha="left",
                        fontsize=margin_size, color="0.35", annotation_clip=False)
        ax.annotate(f"{baseline}\n(km)", xy=(1.005, 1.005),
                    xycoords="axes fraction", va="bottom", ha="left",
                    fontsize=margin_size, color="0.35", annotation_clip=False)
    ax.legend(frameon=False, fontsize=fs(9), ncol=min(3, max(len(labels), 1)),
              loc="lower left", bbox_to_anchor=(0.0, 1.005))
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    if save_to:
        os.makedirs(os.path.dirname(save_to) or ".", exist_ok=True)
        fig.savefig(save_to, bbox_inches="tight")
    return ax


def plot_counterfactual_profile(data, regimes=CF_REGIMES,
                                radii=(25, 50, 75, 100, 150, 200, 300, 500),
                                mark=None, value_col="share", frames=None,
                                diffusion=None, figsize=None, save_to=None):
    """
    The whole curve rather than one radius: $L_r(d)$ against $d$, median across shocked
    regions, one line per regime.

    A single radius can flatter a regime that happens to cross it steeply; the curves
    say whether a gap at 100 km is a level difference that persists or a crossing that
    closes by 200 km. The vertical distance from `Both forces` to each switched-off
    regime is what that force was contributing at every radius, and the SIGN of the first
    gap is what separates the two industries: where `Equal comparative advantage` sits ABOVE `Both
    forces`, comparative advantage is sending the shock further away than proximity alone
    would.
    """
    mark = _DEFAULT_RADII if mark is None else mark
    base = build_diffusion_frame(data, value_col) if diffusion is None else diffusion
    frames = (counterfactual_frames(data, regimes=regimes, value_col=value_col,
                                    diffusion=base) if frames is None else frames)

    fig, ax = plt.subplots(figsize=figsize or get_figsize(width_fraction=0.8, height_fraction=0.6))
    curves = {regime: local_share_profile(data, radii=radii, value_col=value_col,
                                       diffusion=frame) for regime, frame in frames.items()}
    for regime, profile in curves.items():
        ax.plot(profile.index, profile["median"], marker="o", markersize=4,
                color=CF_COLORS.get(regime, "0.3"), linewidth=1.6, label=regime)
    for radius_mark in mark:
        ax.axvline(radius_mark, color="0.6", linewidth=0.9, linestyle=":")
        ax.annotate(f"{radius_mark:g} km", (radius_mark, 0.99), fontsize=fs(8), color="0.4", ha="left",
                    va="top", xytext=(3, 0), textcoords="offset points")
    ax.set_ylim(0, 1)
    ax.set_xlabel("Radius around the shocked region (km)")
    ax.set_ylabel("Share within the radius (median region)")
    ax.legend(frameon=False, fontsize=fs(8), loc="lower right")
    _despine(ax)
    fig.tight_layout()
    if save_to:
        os.makedirs(os.path.dirname(save_to) or ".", exist_ok=True)
        fig.savefig(save_to, bbox_inches="tight")
    return ax


def distance_distribution(data, regimes=CF_REGIMES, value_col="share", detail=None,
                          frames=None, diffusion=None):
    """
    The mean sourcing distance of each shocked downstream region, regime by regime.

    `L_r(d)` answers how much of a shock stays near its origin; this answers how far the
    average euro travels. They are two readings of the same reallocation and they need
    not move together — mass taken off a distant hub can land partly next door and partly
    at an intermediate distance, raising the local share while leaving the mean flat.
    Reported as a distribution ACROSS shocked regions rather than as one number, because
    a force can shift the whole distribution or only its tail, and the mean alone cannot
    tell the two apart.
    """
    detail_table = (counterfactual_amplification(data, regimes=regimes, value_col=value_col,
                                        frames=frames, diffusion=diffusion, verbose=False)
           if detail is None else detail)
    return detail_table["mean_upstream_distance"].unstack("regime").dropna(how="all")


def plot_distance_distribution(data, regimes=CF_REGIMES, value_col="share", detail=None,
                               frames=None, diffusion=None,
                               figsize=None, save_to=None):
    """
    How far the shock travels, and how each force moves that.

    One empirical CDF per regime over the shocked downstream regions: the share of
    regions whose average upstream euro travels no further than `d`. A force that shifts
    the whole curve moves every region; a force that only bends its tail moves the
    remote ones. Medians are marked on the axis, so the level shift is readable beside
    the shape change.

    `Both forces` is the estimated economy and the curve the other two are read
    against.
    """
    dist = distance_distribution(data, regimes=regimes, value_col=value_col, detail=detail,
                                 frames=frames, diffusion=diffusion)
    fig, ax = plt.subplots(figsize=figsize or get_figsize(width_fraction=0.8, height_fraction=0.6))
    for regime in dist.columns:
        sorted_distance = np.sort(dist[regime].dropna().to_numpy())
        if sorted_distance.size == 0:
            continue
        ax.step(sorted_distance, np.arange(1, sorted_distance.size + 1) / sorted_distance.size, where="post",
                color=CF_COLORS.get(regime, "0.3"), linewidth=1.6, label=regime)
        ax.plot([np.median(sorted_distance)], [0.5], marker="o", markersize=5,
                color=CF_COLORS.get(regime, "0.3"), zorder=3)
    ax.axhline(0.5, color="0.8", linewidth=0.8, zorder=0)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Mean distance travelled by the upstream euro (km)")
    ax.set_ylabel("Share of shocked regions")
    ax.legend(frameon=False, fontsize=fs(8), loc="lower right")
    _despine(ax)
    fig.tight_layout()
    if save_to:
        os.makedirs(os.path.dirname(save_to) or ".", exist_ok=True)
        fig.savefig(save_to, bbox_inches="tight")
    return ax


def plot_distance_histogram(data, regimes=CF_REGIMES, value_col="share", detail=None,
                            frames=None, diffusion=None,
                            bins=12, layout="overlay", figsize=None, save_to=None):
    """
    The density companion of `plot_distance_distribution`: the same `d_r` values, drawn
    as a histogram rather than a cumulative curve.

    The CDF is the better object for reading a SHIFT (two curves, the horizontal gap is
    the effect at every quantile); the histogram is the better object for reading a
    SHAPE — whether a regime is unimodal, whether it splits the cross-section in two,
    where the mass actually sits. Both are drawn from the identical vector, so they
    cannot disagree; they only make different features legible.

    Two things are fixed rather than left to matplotlib, because both would otherwise
    invalidate the comparison. The bin EDGES are computed once on the POOLED values
    across every regime and reused for all of them — per-regime edges would put each
    curve on its own grid and the overlay would compare nothing. And the histogram is
    drawn as a STEP outline, not filled bars: four filled series overlap and the one
    drawn last wins, which silently hides whichever regime happens to be plotted first.

    `layout="overlay"` puts every regime on one panel (the direct comparison);
    `layout="panels"` gives each its own row on a shared axis, which is the readable
    choice when the curves cross. Medians are marked in both.

    CAVEAT worth weighing before this replaces the CDF in the paper: there are only as
    many observations as there are shocked commuting zones (of order twenty), so the
    shape is sensitive to `bins` in a way the CDF is not — the CDF uses every point
    exactly, a histogram of twenty points does not. Vary `bins` before believing a mode.
    """
    dist = distance_distribution(data, regimes=regimes, value_col=value_col, detail=detail,
                                 frames=frames, diffusion=diffusion)
    labels = [c for c in dist.columns if dist[c].notna().any()]
    if not labels:
        raise ValueError("no regime carries a finite mean sourcing distance.")
    if layout not in ("overlay", "panels"):
        raise ValueError(f"layout must be 'overlay' or 'panels', got {layout!r}.")

    pooled = dist[labels].to_numpy(dtype=float).ravel()
    pooled = pooled[np.isfinite(pooled)]
    edges = np.histogram_bin_edges(pooled, bins=bins)   # ONE grid for every regime

    def _draw(ax, regime):
        distance_values = dist[regime].dropna().to_numpy(dtype=float)
        color = CF_COLORS.get(regime, "0.3")
        ax.hist(distance_values, bins=edges, histtype="step", linewidth=1.6, color=color, label=regime)
        ax.axvline(np.median(distance_values), color=color, linewidth=1.0, alpha=0.55, linestyle=":")

    if layout == "overlay":
        fig, ax = plt.subplots(figsize=figsize or get_figsize(width_fraction=0.8, height_fraction=0.6))
        for regime in labels:
            _draw(ax, regime)
        ax.set_xlabel("Mean distance travelled by the upstream euro (km)")
        ax.set_ylabel("Number of shocked regions")
        ax.legend(frameon=False, fontsize=fs(8))
        _despine(ax)
        axes = ax
    else:
        fig, panel_axes = plt.subplots(len(labels), 1, sharex=True, sharey=True,
                                figsize=figsize or get_figsize(width_fraction=0.8,
                                                               height_fraction=0.28 * len(labels)))
        panel_axes = np.atleast_1d(panel_axes)
        for ax, regime in zip(panel_axes, labels):
            _draw(ax, regime)
            ax.set_ylabel(regime, fontsize=fs(8), rotation=0, ha="right", va="center")
            _despine(ax)
        panel_axes[-1].set_xlabel("Mean distance travelled by the upstream euro (km)")
        axes = panel_axes
    fig.tight_layout()
    if save_to:
        os.makedirs(os.path.dirname(save_to) or ".", exist_ok=True)
        fig.savefig(save_to, bbox_inches="tight")
    return axes


# ============================================================================
# The mean sourcing distance on the percentage scale of the counterfactual figure
# ============================================================================

def distance_normalisation(data, regimes=CF_REGIMES, value_col="share", detail=None,
                           frames=None, diffusion=None, verbose=True):
    """
    The average sourcing distance divided by the distance the SAME euro would travel
    under the uniform allocation.

    `d_r` mixes the allocation with the shape of the country: a buyer in Brest has a
    mechanically larger `d_r` than one in Bourges under ANY allocation, so the
    cross-buyer dispersion of `d_r` is partly hexagon geometry. Dividing by
    `d_r^uniform` — the same sector spending spread evenly over each sector's modelled
    cells — removes exactly that, and leaves a number with a meaningful anchor: one
    means the response travels as far as an unselective allocation would send it, below
    one means the two forces pull it closer than geometry alone.
    """
    base = build_diffusion_frame(data, value_col) if diffusion is None else diffusion
    uniform_frame = counterfactual_diffusion_frame(data, alpha=0.0, equalise_T=True,
                                          value_col=value_col, diffusion=base,
                                          verbose=False)
    uniform_distance_by_buyer = amplification_summary(data, radii=(), value_col=value_col,
                                diffusion=uniform_frame)["mean_upstream_distance"]
    detail_table = (counterfactual_amplification(data, regimes=regimes, radii=_DEFAULT_RADII,
                                        value_col=value_col, frames=frames,
                                        diffusion=base, verbose=False)
           if detail is None else detail)
    table = detail_table[["region", "mean_upstream_distance"]].copy()
    table["uniform_distance"] = uniform_distance_by_buyer.reindex(
        table.index.get_level_values("ze2010_downstream")).to_numpy()
    table["distance_ratio"] = table["mean_upstream_distance"] / table["uniform_distance"]
    if verbose:
        print("  d_r normalised by the uniform-allocation distance (1 = as far as an "
              "unselective allocation would send it):")
        print(table.groupby(level="regime", observed=True)["distance_ratio"]
                 .describe()[["mean", "50%", "min", "max"]].round(3).to_string())
    return table


# ============================================================================
# The input-output benchmark for D_r
# ============================================================================

# The input-output benchmark for D_r: the composition and coverage of the downstream
# industry's intermediate purchases, then the Leontief cascade. The caveat about the
# intermediate share the TES block cannot supply is in the markdown above, and the
# scalar path repeats it at runtime.

IO_TABLE_KINDS = ("dom", "imp")     # TES_dom.csv = domestic flows, TES_imp.csv = imports


def read_io_table(kind, folder):
    """
    One INSEE TES intermediate-flow block, long: (A129_1 supplying, A129_2 using, value).

    Same parsing as the pipeline that built `pi_s`: semicolon separated, no header,
    the first column being the row labels, and a comma decimal separator.
    """
    path = Path(folder) / f"TES_{kind}.csv"
    if not path.exists():
        raise FileNotFoundError(path)
    io_table = pd.read_csv(path, sep=";", header=None, index_col=0)
    io_table.columns = io_table.index
    io_table = io_table.reset_index()
    first = io_table.columns[0]
    io_table = io_table.melt(id_vars=first, var_name="A129_2", value_name="value")
    io_table = io_table.rename(columns={first: "A129_1"})
    io_table["value"] = io_table["value"].astype(str).str.replace(",", ".").astype(float)
    io_table["A129_1"] = io_table["A129_1"].astype(str).str.strip()
    io_table["A129_2"] = io_table["A129_2"].astype(str).str.strip()
    return io_table


def io_flow_matrix(data, kinds=("dom",), io_folder=None):
    """
    The square (supplying x using) flow matrix, summed over `kinds`.

    `kinds=("dom",)` is the domestic technology — the right support for a multiplier
    that is meant to stay in France, since imports leak out of the cascade.
    `("dom", "imp")` is total use, which is the support the sector shares `pi_s` were
    built on.
    """
    folders = ([Path(io_folder)] if io_folder is not None
               else [data["input_folder"], data["folder"], data["input_folder"].parent])
    total, used = None, None
    for folder_candidate in folders:
        try:
            parts = [read_io_table(k, folder_candidate) for k in kinds]
        except FileNotFoundError:
            continue
        used = folder_candidate
        for table_part in parts:
            flow_block = table_part.pivot(index="A129_1", columns="A129_2", values="value").fillna(0.0)
            total = flow_block if total is None else total.add(flow_block, fill_value=0.0)
        break
    if total is None:
        raise FileNotFoundError(
            "no TES table found. Looked for " + ", ".join(f"TES_{k}.csv" for k in kinds)
            + " in " + ", ".join(str(folder_candidate) for folder_candidate in folders) +
            ". Pass `io_folder=` to point at the directory that holds them.")
    sectors = sorted(set(total.index) | set(total.columns))
    total = total.reindex(index=sectors, columns=sectors).fillna(0.0)
    total.attrs["io_folder"] = str(used)
    total.attrs["kinds"] = tuple(kinds)
    return total


def io_technical_coefficients(X, intermediate_share):
    """
    `A` from the flow block: each column normalised to sum to that sector's
    intermediate share of output.

    `intermediate_share` is a scalar applied to every sector, or a Series indexed by
    A129. A column of zeros (a sector that buys nothing in the table) stays zero.
    """
    column_total = X.sum(axis=0).replace(0.0, np.nan)
    intermediate_shares = (pd.Series(float(intermediate_share), index=X.columns)
         if np.isscalar(intermediate_share)
         else pd.Series(intermediate_share).reindex(X.columns))
    if intermediate_shares.isna().any():
        raise ValueError(f"no intermediate share for {list(intermediate_shares.index[intermediate_shares.isna()])}")
    if (intermediate_shares >= 1).any():
        raise ValueError("an intermediate share >= 1 makes (I - A) singular: a sector "
                         "cannot spend its whole output on intermediates and still "
                         "close the cascade.")
    return (X / column_total).fillna(0.0) * intermediate_shares


def leontief_multipliers(A, max_rounds=None):
    """
    Column sums of the Leontief inverse — total output per euro of final demand — and,
    when `max_rounds` is given, the same truncated after that many rounds.

    `(I - A)^{-1} = I + A + A^2 + ...`, so the round-1 truncation `1 + sum_i a_{id}`
    is the object the model's single upstream tier corresponds to.
    """
    n = A.shape[0]
    L = np.linalg.inv(np.eye(n) - A.to_numpy())
    if (np.diag(L) <= 0).any() or not np.isfinite(L).all():
        raise ValueError("(I - A) is not invertible or the inverse is not positive — "
                         "check the intermediate shares.")
    multipliers = {"total": pd.Series(L.sum(axis=0), index=A.columns)}
    if max_rounds:
        A_power, cumulative = np.eye(n), np.eye(n)
        for round_index in range(max_rounds):
            A_power = A_power @ A.to_numpy()
            cumulative = cumulative + A_power
            multipliers[f"rounds_{round_index + 1}"] = pd.Series(cumulative.sum(axis=0), index=A.columns)
    return pd.DataFrame(multipliers)


def io_downstream_column(data, io_folder=None, summary=None):
    """
    Who supplies the downstream industry, in the IO table and in the model.

    Needs no gross output and no assumption: both sides are SHARES of the downstream
    industry's intermediate purchases. `pi_s_io` is the object the sector weights were
    calibrated on (dom + imp over the modelled sectors, renormalised); `share_model` is
    the simulated split of upstream sales across sectors, so the two should agree, and
    a sector where they do not is a fit problem rather than a benchmarking one.
    """
    downstream_code = data["d"]
    domestic_flows = io_flow_matrix(data, kinds=("dom",), io_folder=io_folder)
    import_flows = io_flow_matrix(data, kinds=("imp",), io_folder=io_folder)
    if downstream_code not in domestic_flows.columns:
        raise KeyError(f"the downstream industry {downstream_code} is not a column of the TES table.")
    column_table = pd.DataFrame({"dom": domestic_flows[downstream_code], "imp": import_flows[downstream_code].reindex(domestic_flows.index).fillna(0.0)})
    column_table["total"] = column_table["dom"] + column_table["imp"]
    column_table["modelled"] = column_table.index.isin(data["sector_names"])
    column_table["share_of_total"] = column_table["total"] / column_table["total"].sum()
    column_table["share_of_dom"] = column_table["dom"] / column_table["dom"].sum()
    column_table["pi_s_io"] = np.where(column_table["modelled"],
                              column_table["total"] / column_table.loc[column_table["modelled"], "total"].sum(), np.nan)

    suppliers = data.get("suppliers")
    if suppliers is not None:
        share_by_sector = suppliers.groupby("A129")["share"].sum()
        share_by_sector = share_by_sector / share_by_sector.sum()
        # the parquet keys sectors by the model's 1..S index, in A129-code order
        names = list(data["sector_names"])
        share_by_sector.index = [names[int(i) - 1] if 1 <= int(i) <= len(names) else str(i)
                      for i in share_by_sector.index]
        column_table["share_model"] = share_by_sector.reindex(column_table.index)
    return column_table.sort_values("total", ascending=False)


def io_amplification_benchmark(data, summary=None, intermediate_share=None,
                               kinds=("dom",), io_folder=None, verbose=True):
    """
    The model's amplification coefficient D_r - 1 against the input-output benchmarks,
    read on the same footing (multiplier - 1: output induced UPSTREAM per euro of final
    demand, the euro itself excluded): the first round, and the whole Leontief cascade — the latter on TWO supports, since restricting the economy to the
    modelled sectors is a judgement call rather than a fact.

      FULL     every A129 sector in the table: the true aggregate multiplier;
      SUBSET   the modelled sectors plus the downstream industry: the cascade the model
               could in principle represent, so the honest ceiling for it.

    Returns a one-row-per-support table plus the per-sector multipliers for the figure.
    `round1`, `rounds_2`, `leontief_total` are the IO multipliers (euro included, the IO
    convention); `model_amplification` is D_r - 1, and the two ratios compare it with
    `multiplier - 1`.
    """
    downstream_code = data["d"]                                    # C29A (auto) / C30C (aero)
    X = io_flow_matrix(data, kinds=kinds, io_folder=io_folder)
    if downstream_code not in X.columns:
        raise KeyError(f"the downstream industry {downstream_code} is not a column of the TES table "
                       f"({len(X.columns)} sectors).")
    intermediate_share_used = (1.0 - float(data["agg_labor_share"])) if intermediate_share is None \
        else intermediate_share
    scalar_m = np.isscalar(intermediate_share_used)

    subset = [summary_table for summary_table in data["sector_names"] if summary_table in X.columns]
    if downstream_code not in subset:
        subset = subset + [downstream_code]
    missing = [summary_table for summary_table in data["sector_names"] if summary_table not in X.columns]

    rows, per_sector = [], {}
    for label, support_sectors in (("full", list(X.columns)), ("subset", subset)):
        X_support = X.loc[support_sectors, support_sectors]
        A = io_technical_coefficients(X_support, intermediate_share_used)
        mult = leontief_multipliers(A, max_rounds=2)
        per_sector[label] = mult
        rows.append({
            "support": label,
            "n_sectors": len(support_sectors),
            "round1": 1.0 + float(A[downstream_code].sum()),
            "rounds_2": float(mult.loc[downstream_code, "rounds_2"]),
            "leontief_total": float(mult.loc[downstream_code, "total"]),
        })
    benchmark = pd.DataFrame(rows).set_index("support")

    # --- coverage: what fraction of the true first round the model can represent,
    # from shares alone, with no output data and no assumption
    column_table = io_downstream_column(data, io_folder=io_folder, summary=summary)
    cov_dom = float(column_table.loc[column_table["modelled"], "dom"].sum() / column_table["dom"].sum())
    cov_tot = float(column_table.loc[column_table["modelled"], "total"].sum() / column_table["total"].sum())
    dom_share = float(column_table["dom"].sum() / column_table["total"].sum())

    # the model side: the amplification coefficient D_r - 1 IS the domestic intermediate
    # share of downstream unit cost
    summary_table = amplification_summary(data) if summary is None else summary
    amplification_mean = float(summary_table["amplification"].mean())
    benchmark["model_amplification"] = amplification_mean
    benchmark["captured_of_aggregate"] = amplification_mean / (benchmark["leontief_total"] - 1.0)
    benchmark["model_over_round1"] = amplification_mean / (benchmark["round1"] - 1.0)
    benchmark.attrs.update(intermediate_share=intermediate_share_used, downstream=downstream_code, kinds=tuple(kinds),
                     io_folder=X.attrs["io_folder"], per_sector=per_sector,
                     missing_sectors=missing, downstream_column=column_table,
                     scalar_m=scalar_m,
                     coverage_modelled_dom=cov_dom, coverage_modelled_total=cov_tot,
                     domestic_share_of_column=dom_share,
                     implied_intermediate_share=amplification_mean,
                     implied_total_intermediate_share=amplification_mean / cov_dom
                     if cov_dom > 0 else np.nan,
                     data_intermediate_share=1.0 - float(data["agg_labor_share"]))

    if verbose:
        print(f"[{data['industry']}]  downstream industry {downstream_code}, TES from "
              f"{X.attrs['io_folder']} ({'+'.join(kinds)}), "
              f"intermediate share m = {intermediate_share_used if np.isscalar(intermediate_share_used) else 'per sector'}")
        print(f"  model  : mean D_r - 1 = {amplification_mean:.3f}  -> the modelled domestic "
              f"sectors are {amplification_mean:.3f} of downstream unit cost")
        print(f"  IO     : those sectors are {100 * cov_dom:.1f}% of the industry's "
              f"DOMESTIC intermediate purchases ({100 * cov_tot:.1f}% of dom + imp; "
              f"the column is {100 * dom_share:.1f}% domestic)")
        print(f"           => implied TOTAL intermediate share of unit cost = "
              f"{amplification_mean / cov_dom:.3f}" if cov_dom > 0 else "")
        print(f"           1 - aggregate labor share (the targeted moment) = "
              f"{1 - float(data['agg_labor_share']):.3f}")
        if scalar_m:
            print("  NOTE: a COMMON intermediate share was used, so every sector's "
                  f"Leontief total is exactly 1/(1-m) = {1 / (1 - intermediate_share_used):.3f} and the "
                  "cascade below measures that assumption, not the network. Pass a "
                  "per-sector `intermediate_share` (value added / gross output) for an "
                  "informative comparison.")
        for support_label, r in benchmark.iterrows():
            print(f"  IO {support_label:<6}: round 1 - 1 = {r['round1'] - 1:.3f}, "
                  f"two rounds - 1 = {r['rounds_2'] - 1:.3f}, Leontief total - 1 = "
                  f"{r['leontief_total'] - 1:.3f}   "
                  f"(model captures {100 * r['captured_of_aggregate']:.0f}% of the "
                  f"aggregate, {100 * r['model_over_round1']:.0f}% of round 1)")
        if missing:
            print(f"  NOTE: {len(missing)} modelled sector(s) absent from the TES "
                  f"table: {missing}")
    return benchmark


def plot_io_benchmark(data, benchmark=None, figsize=None, save_to=None, **kw):
    """
    Is D_r - 1 large? The distribution of the Leontief total multiplier minus one (upstream
    output per euro of final demand) across ALL sectors, with the downstream industry, the
    model's mean D_r - 1 and the first-round benchmark marked on it. A number is high or
    low relative to that distribution, not in itself.
    """
    benchmark_table = io_amplification_benchmark(data, verbose=False, **kw) if benchmark is None \
        else benchmark
    mult = benchmark_table.attrs["per_sector"]["full"]["total"].sort_values() - 1.0     # upstream part
    downstream_code = benchmark_table.attrs["downstream"]
    amplification_mean = float(benchmark_table["model_amplification"].iloc[0])
    if benchmark_table.attrs.get("scalar_m", False):
        print("plot_io_benchmark: the cross-sector distribution is degenerate under a "
              "common intermediate share (every sector at 1/(1-m)). The figure still "
              "places the model, but the spread is an artefact — pass a per-sector "
              "`intermediate_share` for a real distribution.")

    fig, ax = plt.subplots(figsize=figsize or get_figsize(width_fraction=0.85, height_fraction=0.6))
    ax.plot(mult.to_numpy(), np.linspace(0, 1, len(mult)), color=sim_color, lw=1.6,
            label="all A129 sectors (Leontief total $-$ 1)")
    round1_upstream = float(benchmark_table.loc["full", "round1"]) - 1.0
    for line_x, line_color, legend_label in ((mult.get(downstream_code, np.nan), reference_color,
                       f"{downstream_code} Leontief total $-$ 1 = {mult.get(downstream_code, np.nan):.2f}"),
                      (round1_upstream, "0.45",
                       f"{downstream_code} round 1 $-$ 1 = {round1_upstream:.2f}"),
                      (amplification_mean, toulouse_color,
                       rf"model mean $D_r - 1$ = {amplification_mean:.2f}")):
        if np.isfinite(line_x):
            ax.axvline(line_x, color=line_color, linestyle="--", lw=1.3, label=legend_label)
    percentile_rank = float((mult <= amplification_mean).mean())
    ax.set_xlabel("Upstream output per euro of final demand")
    ax.set_ylabel("Share of sectors below")
    ax.set_title(f"{data['industry']}, " rf"$\hat\mu_{data['mu']}$"
                 f"   model $D_r - 1$ at the {100 * percentile_rank:.0f}th percentile of sectors",
                 fontsize=fs(11))
    ax.legend(frameon=False, fontsize=fs(8), loc="lower right")
    _despine(ax)
    fig.tight_layout()
    if save_to:
        os.makedirs(os.path.dirname(save_to) or ".", exist_ok=True)
        fig.savefig(save_to, bbox_inches="tight")
    return ax


# ----------------------------------------------------------------------------
# The local share region by region: three levers, with their confidence intervals
# ----------------------------------------------------------------------------
# psi_lrs = T_a n_ls^kappa d_lr^(-theta alpha). Each lever removes one term; "No clusters" removes the two
# terms that depend on the supplier's location only, so that distance alone is left.
LOCAL_SHARE_TERMS_REMOVED = {"Equal area advantage": ("area advantage",),
                             "No density gradient": ("number of firms",),
                             "No clusters": ("area advantage", "number of firms"),
                             "No trade cost": ("distance",)}
LOCAL_SHARE_LEVERS = tuple(LOCAL_SHARE_TERMS_REMOVED)
LEVER_TITLES = {"Equal area advantage": "Equal area\nadvantage", "No density gradient": "Equal number\nof firms",
                "No clusters": "No clusters\n(both)", "No trade cost": "No trade\ncost"}
CF_COLORS["No clusters"] = (0.40, 0.20, 0.45)
AVERAGE_ZONE = "Average"
EMPTY_T_CUT = 1e-20          # an area that won nothing in a simulated network has T below it (inference.jl)


def expected_local_shares(data, theta_vec=None, radius_km=AMPLIFICATION_RADIUS_KM,
                          levers=LOCAL_SHARE_LEVERS, hold_sector_mix=True):
    """
    Closed form of L_r = the share of buyer r's purchases from French suppliers landing within
    `radius_km`, at the parameter vector `theta_vec` (default: the estimate) and with the terms of
    psi_lrs = T_a n_ls^kappa tau_lr^(-theta) listed in `LOCAL_SHARE_TERMS_REMOVED` removed, lever by lever.
    (1 + n_levers, R_d), estimate first.

    Within a sector the share is the share of psi_lrs within the radius. Across sectors it is averaged
    with the domestic bill of the buyer, chi_s P_rs^(1-nu) (1 - f_rs), f_rs held at the estimate.
    `hold_sector_mix=True` keeps that bill at the estimate in every scenario: removing a term rescales
    all the psi of a sector by a factor that depends on units (the reference area's T, the number of
    firms, the km), which the model cannot tell from chi_s, so the induced change of the sector mix has no
    interpretation. `False` re-solves it, as Julia's `incidence_stats` does.

    An area without T (inactive, or empty in a simulated network) stays without supplier, as in Julia.
    """
    if theta_vec is not None:
        data = {**data, "best_params": np.asarray(theta_vec, dtype=float)}
    estimate = unpack_estimated_T(data)
    theta = estimate["theta"]
    knots = tau_log_knots(data) if estimate["alpha"].size > 1 else None              # unused under tau = d^alpha
    distances = np.load(data["input_folder"] / "distances.npy")[:data["R"], :data["R"]]
    downstream = _downstream_ze_index(data) - 1
    chi_s = np.asarray(data["best_params"], dtype=float).ravel()[1:1 + data["S"]]

    numerator = np.zeros((1 + len(levers), downstream.size))
    denominator = np.zeros_like(numerator)
    for s in range(data["S"]):
        cells = np.flatnonzero(data["CELL_MASK"][s])
        T_area = estimate["T"][s, data["aa_of_ze"][cells]]
        cells, T_area = cells[T_area > EMPTY_T_CUT], T_area[T_area > EMPTY_T_CUT]
        if cells.size == 0:
            continue
        distance = np.maximum(distances[np.ix_(cells, downstream)], 1.0)                 # (cell, buyer)
        terms = {"area advantage": np.log(T_area)[:, None],
                 "number of firms": estimate["kappa"] * estimate["log_n"][s, cells][:, None],
                 "distance": -theta * log_tau(estimate["alpha"], np.log(distance), knots)}
        PhiF_r = estimate["PhiF_sr"][s]
        for k, removed in enumerate(((), *(LOCAL_SHARE_TERMS_REMOVED[lever] for lever in levers))):
            psi = np.exp(sum(term for name, term in terms.items() if name not in removed)
                         + np.zeros(distance.shape))
            Phi_domestic = psi.sum(axis=0)
            if k == 0:
                domestic_share = Phi_domestic / (Phi_domestic + PhiF_r)                 # 1 - f_rs
            if k == 0 or not hold_sector_mix:
                # P_rs is Gamma_s (Phi^dom/(1 - f_rs))^(-1/theta); Gamma_s is common to all sectors
                price = np.where(domestic_share > 0, Phi_domestic / np.maximum(domestic_share, 1e-300), 1.0) ** (-1.0 / theta)
                domestic_bill = chi_s[s] * price ** (1.0 - NU_ACROSS_DEFAULT) * domestic_share
            local_share = (psi * (distance <= radius_km)).sum(axis=0) / Phi_domestic
            numerator[k] += domestic_bill * local_share
            denominator[k] += domestic_bill
    return numerator / denominator


def local_share_lever_table(data, radius_km=AMPLIFICATION_RADIUS_KM, levers=LOCAL_SHARE_LEVERS,
                            quantiles=(0.025, 0.975), hold_sector_mix=True):
    """
    The effect of each lever on the expected local share, by downstream zone and on average (unweighted).

    One row per (lever, zone) and one per (lever, "Average"): `local` the estimated share with its interval
    `local_lower`/`local_upper`, `change` the effect of removing the term, `lower`/`upper` the quantiles of
    the SAME difference computed on every re-estimated simulated network of the inference step (`thetas` of world_inference_draws.npz),
    `worlds_mean` its mean (against `change`: the bias), `excludes_zero`. Shares in [0, 1]. Without the
    draws the interval columns are NaN. alpha > 0 in every re-estimate, so the interval of "No trade cost"
    measures the size of the effect and does not test its existence.
    """
    def with_average(shares):                                   # (1 + n_levers, R_d + 1), average last
        return np.column_stack([shares, shares.mean(axis=1)])

    settings = dict(radius_km=radius_km, levers=levers, hold_sector_mix=hold_sector_mix)
    shares = with_average(expected_local_shares(data, **settings))
    world_inference = data.get("world_inference") or {}
    thetas = np.atleast_2d(world_inference["thetas"]) if "thetas" in world_inference else np.zeros((0, 0))
    if thetas.shape[0]:
        world_shares = np.stack([with_average(expected_local_shares(data, theta_vec, **settings)) for theta_vec in thetas])
        world_changes = world_shares[:, 1:] - world_shares[:, :1]                       # (B, lever, zone)
        local_lower, local_upper = np.quantile(world_shares[:, 0], quantiles, axis=0)
        lower, upper = np.quantile(world_changes, quantiles, axis=0)
        worlds_mean = world_changes.mean(axis=0)
    else:
        local_lower = local_upper = np.full(shares.shape[1], np.nan)
        lower = upper = worlds_mean = np.full((len(levers), shares.shape[1]), np.nan)

    names = _region_labels(data).set_index("index").loc[_downstream_ze_index(data), "ze2010_name"].astype(str)
    zones = [*names, AVERAGE_ZONE]
    table = pd.concat([pd.DataFrame({"lever": lever, "zone": zones, "local": shares[0],
                                     "local_lower": local_lower, "local_upper": local_upper,
                                     "change": shares[k + 1] - shares[0], "lower": lower[k], "upper": upper[k],
                                     "worlds_mean": worlds_mean[k]}) for k, lever in enumerate(levers)])
    table["excludes_zero"] = (table["lower"] > 0) | (table["upper"] < 0)
    table.attrs.update(radius_km=radius_km, n_worlds=thetas.shape[0], hold_sector_mix=hold_sector_mix)
    return table.set_index(["lever", "zone"])


def plot_local_share_levers(tables, figsize=None, save_to=None):
    """
    One row per downstream zone, sorted by estimated local share, and one column per lever.

    `tables` is `{industry name: local_share_lever_table}`, stacked with the same row height. First column:
    the estimated local share, with its 95% interval. Others: its change when the term is removed, in percentage points, with the
    95% interval; hollow when the interval contains zero. The grey zone is the interval of the estimated
    share, centred on its point estimate: it tells whether the counterfactual share leaves the range of the
    baseline, whereas the interval of the change (paired) tells whether the effect differs from zero. The last row of an industry is its average.
    """
    levers = list(next(iter(tables.values())).index.get_level_values("lever").unique())
    n_rows = [table.loc[levers[0]].shape[0] for table in tables.values()]
    fig_width, _ = get_figsize()
    fig, axes = plt.subplots(len(tables), 1 + len(levers), sharex="col", squeeze=False,
                             figsize=figsize or (fig_width, 1.0 + 0.17 * sum(n_rows)),
                             gridspec_kw={"height_ratios": n_rows, "width_ratios": [1.0] + [1.15] * len(levers)})
    for row_axes, (industry_name, table) in zip(axes, tables.items()):
        zones = table.loc[levers[0]].drop(index=AVERAGE_ZONE).sort_values("local").index
        order, rows = [AVERAGE_ZONE, *zones], np.arange(len(zones) + 1)
        is_average = rows == 0
        for ax in row_axes:
            ax.hlines(rows, 0, 1, transform=ax.get_yaxis_transform(), color="0.88", linewidth=0.5, zorder=0)   # row guides
            ax.axhline(0.5, color="gray", linewidth=0.6)
            ax.set_ylim(-0.6, rows[-1] + 0.5)
            ax.set_yticks([])
            ax.grid(axis="x", linestyle="dashed", alpha=0.4)
            for side in ("top", "right", "left"):
                ax.spines[side].set_visible(False)

        def draw(ax, values, filled, color):
            for selected, marker, size in ((~is_average, "o", 14), (is_average, "D", 24)):
                for full in (True, False):
                    shown = selected & (filled == full)
                    ax.scatter(values[shown], rows[shown], s=size, marker=marker, zorder=3,
                               facecolor=color if full else "white", edgecolor=color, linewidth=1.0)

        baseline = table.loc[levers[0]].loc[order]
        row_axes[0].hlines(rows, 100 * baseline["local_lower"], 100 * baseline["local_upper"], color="black", linewidth=1.4, alpha=0.6)
        draw(row_axes[0], 100 * baseline["local"].to_numpy(), np.full(rows.size, True), "black")
        row_axes[0].set_yticks(rows, order, fontsize=fs(7.5))
        row_axes[0].get_yticklabels()[0].set_fontweight("bold")
        row_axes[0].tick_params(axis="y", length=0)
        row_axes[0].set_ylabel(industry_name, fontsize=fs(10))
        for ax, lever in zip(row_axes[1:], levers):
            effect = table.loc[lever].loc[order]
            # the interval of the estimated share, as a deviation from its point: a change outside it puts the
            # counterfactual share outside the interval of the baseline
            ax.barh(rows, 100 * (effect["local_upper"] - effect["local_lower"]), left=100 * (effect["local_lower"] - effect["local"]),
                    height=1.0, color="0.85", linewidth=0, zorder=0.5)
            ax.axvline(0.0, color="black", linewidth=0.8)
            ax.hlines(rows, 100 * effect["lower"], 100 * effect["upper"], color=CF_COLORS[lever], linewidth=1.4, alpha=0.7)
            draw(ax, 100 * effect["change"].to_numpy(), effect["excludes_zero"].to_numpy(), CF_COLORS[lever])
    axes[0, 0].set_title(f"Estimated\nlocal share ({pct()})", fontsize=fs(9))
    axes[-1, 0].set_xlabel(pct(), fontsize=fs(9))
    axes[-1, 0].set_xlim(left=0.0)
    for j, lever in enumerate(levers, start=1):
        axes[0, j].set_title(LEVER_TITLES[lever], fontsize=fs(9), color=CF_COLORS[lever])
        axes[-1, j].set_xlabel("Change (pp)", fontsize=fs(9))
    for ax in axes[-1]:
        ax.tick_params(axis="x", labelsize=fs(8))
    fig.tight_layout(h_pad=1.0, w_pad=0.5)
    if save_to:
        os.makedirs(os.path.dirname(save_to) or ".", exist_ok=True)
        fig.savefig(save_to, bbox_inches="tight")
    return axes
