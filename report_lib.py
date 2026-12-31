"""
The fit of the structural model to its targets -- the library behind `model_report.ipynb`.

Moment tables, the extensive margin and the zero-supplier share with their bands, the count
curve, the search over (alpha, kappa) and the over-identification test, the untargeted
distribution of purchases by distance, the Jacobian and what it
says about identification, the moment covariance matrices, and the untargeted distance
elasticity of spatial comovement.
"""

import os
import re
import math
import warnings
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
import statsmodels.api as sm
from scipy.stats import gaussian_kde
import pyfixest as pf          # PPML with absorbed fixed effects (ppmlhdfe)

from utils import (
    CF_COLORS, THETA_DEFAULT,
    _despine, _downstream_ze_index, _ze_key, fs, get_figsize,
    load_granular_data, model_theta, pct, reference_color, set_name_axis_fontsize, sim_color,
    toulouse_color, reg_cell_sample,
    reporting_folder, sourcing_geometry, simulate_economy, extended_parameters, distance_category,
)


# 2.5/97.5% quantiles: the fake-world intervals reported everywhere (inference.jl)
WORLD_Q = (0.025, 0.975)


# ============================================================================
# Moment table
# ============================================================================

def generate_combined_table(industries_config, output_file="moments_comparison_combined.tex",
                            mu=2, name_A129_path="../external/A129_name_fr_eng.csv", **load_kwargs):
    """
    LaTeX table with one {Emp., Sim.} column pair per industry.

    Panel A: aggregate labor share.  Panel B: aggregate industry shares.
    Panel C: block 5 = [beta_d ; beta_kappa] -- the cell-level Poisson regression of the
    number of suppliers (or the cloglog of their presence, `regression="cloglog"`) on the
    distance regressor(s) and on ln n_ls. Under each simulated
    coefficient, in brackets, its 95% confidence interval: the quantiles of the coefficients
    predicted by the model re-estimated on each network of Step 4 (`moment_intervals.npz`). Under each EMPIRICAL coefficient, in brackets, its 95% sampling
    interval (cluster-robust by ZE, `data_reg_coef_interval`; for the cloglog, when
    `beta_cov_<n>.npy` is in the input folder). beta_kappa is reported here only (`plot_reg_coef` draws beta_d).
    Panel D: the import share of each upstream sector, f_s = 1 - domestic_share, the
    foreign row of the sourcing-share block. It is a PROFILED moment: Phi^F_s is set so
    the closed-form share equals the target exactly, so the simulated share differs from
    it only by the Monte-Carlo error of the realised prices. Sectors that do not import
    are omitted; the panel is dropped when no industry imports.

    industries_config : [{'industry': 'aero', 'display_name': 'Aerospace'}, ...]
    mu                : 1 (step1 best parameters) or 2 (step3 best parameters)
    """
    all_data = {industry_config["industry"]: load_granular_data(industry_config["industry"], mu=mu, **load_kwargs)
                for industry_config in industries_config}

    try:
        name_A129 = pd.read_csv(name_A129_path)
    except Exception:
        name_A129 = None

    n_ind = len(industries_config)
    col_spec = "l " + " ".join(["S[table-format=-1.4] S[table-format=-1.4]"] * n_ind)
    header_row1 = " & " + " & ".join(
        [f"\\multicolumn{{2}}{{c}}{{{industry_config['display_name']}}}" for industry_config in industries_config]) + r" \\"
    cmidrules = " ".join([f"\\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(n_ind)])
    header_row2 = " & " + " & ".join(["{Emp.} & {Sim.}"] * n_ind) + r" \\"

    # --- Panel A -------------------------------------------------------------
    row_A = ["Aggregate Labor Share"]
    for industry_config in industries_config:
        industry_data = all_data[industry_config["industry"]]
        row_A += [float(industry_data["empirical_moments_dict"]["agg_labor_share"][0]),
                  float(industry_data["simulated_moments_dict"]["agg_labor_share"][0])]

    # --- Panel B -------------------------------------------------------------
    all_codes = sorted({code for industry_data in all_data.values() for code in industry_data["sector_names"]})
    shares = {}
    for industry_config in industries_config:
        industry_data = all_data[industry_config["industry"]]
        shares[industry_config["industry"]] = pd.DataFrame({
            "A129": industry_data["sector_names"],
            "Empirical": industry_data["empirical_moments_dict"]["agg_industry_share"],
            "Simulated": industry_data["simulated_moments_dict"]["agg_industry_share"],
        })

    def _label(code):
        if name_A129 is not None and "A129" in name_A129.columns:
            name_match = name_A129.loc[name_A129["A129"].astype(str) == str(code), "name"].values
            if len(name_match):
                return name_match[0]
        return code

    # --- Panel D: import shares (the foreign row of the gamma block) ----------
    imports = {}
    for industry_config in industries_config:
        industry_data = all_data[industry_config["industry"]]
        foreign_active = np.asarray(industry_data.get("FOREIGN_ACTIVE", np.zeros(len(industry_data["sector_names"]), bool)))
        sim_f = industry_data["simulated_moments_dict"].get("foreign_share")
        imports[industry_config["industry"]] = {
            str(code): (float(industry_data["foreign_share"][s]),
                        np.nan if sim_f is None else float(sim_f[s]))
            for s, code in enumerate(industry_data["sector_names"]) if foreign_active[s]}
    import_codes = sorted({code for value in imports.values() for code in value})
    panel_D_rows = [[_label(code)] + [x for industry_config in industries_config
                                      for x in imports[industry_config["industry"]].get(code, ("---", "---"))]
                    for code in import_codes]

    panel_B_rows = []
    for code in all_codes:
        label = code
        if name_A129 is not None and "A129" in name_A129.columns:
            name_match = name_A129.loc[name_A129["A129"].astype(str) == str(code), "name"].values
            if len(name_match):
                label = name_match[0]
        row = [label]
        for industry_config in industries_config:
            df = shares[industry_config["industry"]]
            m = df[df["A129"].astype(str) == str(code)]
            row += ([float(m.iloc[0]["Empirical"]), float(m.iloc[0]["Simulated"])]
                    if len(m) else ["---", "---"])
        panel_B_rows.append(row)

    # --- Panel C: block 5 -----------------------------------------------------
    # Rows are keyed on the coefficient LABEL (bins or ln d, then ln n), so two industries
    # estimated with the same n_coef line up; a label absent from one industry is `---`.
    all_coef_labels, coef_values, sim_cis, coef_cis = [], {}, {}, {}
    for industry_config in industries_config:
        industry_data = all_data[industry_config["industry"]]
        coef_labels = reg_bin_labels(industry_data["n_coef"], with_kappa=True)
        for l in coef_labels:
            if l not in all_coef_labels:
                all_coef_labels.append(l)
        is_ppml = industry_data["regression"] == "ppml"
        emp_coef = industry_data["empirical_moments_dict"]["reg_coef"]
        sim_coef = industry_data["simulated_moments_dict"]["reg_coef"]
        intervals = industry_data.get("moment_intervals")
        coef_values[industry_config["industry"]] = {l: (float(e), float(m)) for l, e, m in zip(coef_labels, emp_coef, sim_coef)}
        sim_cis[industry_config["industry"]] = ({} if intervals is None else
                                dict(zip(coef_labels, np.quantile(intervals["beta_predicted"], WORLD_Q, axis=0).T)))
        data_interval = data_reg_coef_interval(industry_data)
        coef_cis[industry_config["industry"]] = ({} if data_interval is None else
                                                 dict(zip(coef_labels, zip(data_interval[1], data_interval[2]))))
    # ln n last, whatever the order the industries listed the bins in
    all_coef_labels = [l for l in all_coef_labels if "n_{ls}" not in l] + [l for l in all_coef_labels if "n_{ls}" in l]

    def fmt(value, decimals=4):
        if isinstance(value, str) or (isinstance(value, float) and np.isnan(value)):
            return "{---}"
        return f"{value:.{decimals}f}"

    mu_label = r"$\hat{\mu}_1$ (Step~1)" if mu == 1 else r"$\hat{\mu}_2$ (Step~3)"
    latex = (r"\begin{table}[H]" "\n" r"\centering" "\n"
           r"\caption{Empirical and Simulated Moments: Comparison Across Industries}" "\n"
           r"\label{tab:moments_comparison_combined}" "\n"
           r"\renewcommand{\arraystretch}{1.2}" "\n" r"\small" "\n"
           r"\begin{tabular}{" + col_spec + "}\n" r"\toprule" "\n"
           + header_row1 + "\n" + cmidrules + "\n" + header_row2 + "\n")

    latex += "\\midrule\n"
    latex += f"\\multicolumn{{{1 + 2 * n_ind}}}{{l}}{{\\textbf{{Panel A: Aggregate Labor Share}}}} \\\\\n"
    latex += "\\midrule\n"
    latex += row_A[0] + " & " + " & ".join(fmt(value) for value in row_A[1:]) + " \\\\\n"

    latex += "\\midrule\n"
    latex += f"\\multicolumn{{{1 + 2 * n_ind}}}{{l}}{{\\textbf{{Panel B: Aggregate Industry Shares}}}} \\\\\n"
    latex += "\\midrule\n"
    for row in panel_B_rows:
        latex += str(row[0]) + " & " + " & ".join(fmt(value) for value in row[1:]) + " \\\\\n"

    latex += "\\midrule\n"
    latex += (f"\\multicolumn{{{1 + 2 * n_ind}}}{{l}}{{\\textbf{{Panel C: "
              f"{'Number of Suppliers (Poisson)' if is_ppml else 'Extensive Margin (cell cloglog)'}}}}} \\\\\n")
    latex += "\\midrule\n"
    any_sim_ci = any_ci = False
    for l in all_coef_labels:
        name = (r"Density, $\beta_\kappa$ on " + l if "n_{ls}" in l
                else r"Distance, $\beta_d$ " + l)
        row, interval_cells = [name], [""]
        for industry_config in industries_config:
            value = coef_values[industry_config["industry"]].get(l)
            row += ["---", "---"] if value is None else list(value)
            sim_ci = sim_cis[industry_config["industry"]].get(l)
            ci = coef_cis[industry_config["industry"]].get(l)
            ok_ci = ci is not None and np.isfinite(ci).all()
            interval_cells += [f"{{[{ci[0]:.4f}, {ci[1]:.4f}]}}" if ok_ci else "{}",
                               "{}" if sim_ci is None else f"{{[{sim_ci[0]:.4f}, {sim_ci[1]:.4f}]}}"]
            any_sim_ci |= sim_ci is not None
            any_ci |= ok_ci
        latex += str(row[0]) + " & " + " & ".join(fmt(value) for value in row[1:]) + " \\\\\n"
        if any(x not in ("", "{}") for x in interval_cells):
            latex += " & ".join(interval_cells) + " \\\\\n"

    if panel_D_rows:
        latex += "\\midrule\n"
        latex += (f"\\multicolumn{{{1 + 2 * n_ind}}}{{l}}{{\\textbf{{Panel D: Import Shares "
                f"(profiled)}}}} \\\\\n")
        latex += "\\midrule\n"
        for row in panel_D_rows:
            latex += str(row[0]) + " & " + " & ".join(fmt(value) for value in row[1:]) + " \\\\\n"

    latex += "\\bottomrule\n" + r"\end{tabular}" + "\n\n"
    latex += (r"\vspace{0.3cm}" "\n"
            r"\caption*{\footnotesize \emph{Notes}: Empirical moments against moments simulated "
            r"from the model calibrated on each industry, evaluated at " + mu_label + r". "
            r"``Emp.'' = Empirical, ``Sim.'' = Simulated. Panel~A reports the aggregate labor "
            r"share, Panel~B the sectoral industry shares. ``---'' indicates the sector is not "
            r"present in that industry's sample. Panel~C reports the cell-level "
            + ("Poisson regression of the number of suppliers" if is_ppml else "cloglog of the supplier indicator")
            + r" on distance and on the log number of establishments $n_{ls}$, "
            r"with a sector $\times$ attraction-area fixed effect; the model counterpart is "
            r"averaged over 100 networks of $\hat N_s$ varieties."
            + (r" In brackets under Emp.: the 95\% confidence interval of the empirical "
               r"coefficient, standard errors clustered by commuting zone." if any_ci else "")
            + (r" In brackets under Sim.: the 95\% confidence interval of the simulated "
               r"coefficient, i.e. the 2.5\% and 97.5\% quantiles of the coefficients predicted by "
               r"the model re-estimated on each network drawn at the estimate." if any_sim_ci else "")
            + (r" Panel~D reports each upstream sector's import share $f_s = 1 - $ domestic "
               r"share (Emp.) against the simulated share of the buyers' spending on that "
               r"sector won by its foreign competitor (Sim.). It is matched exactly by the "
               r"foreign Fr\'echet scale $\Phi^F_s$ in closed form, so the gap is simulation "
               r"error only." if panel_D_rows else "")
            + r" The zero-supplier shares $\bar{G}_s(0)$ are reported in a separate figure.}"
            "\n" r"\end{table}" "\n")

    if output_file is not None:
        os.makedirs(os.path.dirname(output_file) or ".", exist_ok=True)
        with open(output_file, "w") as f:
            f.write(latex)
        print(f"Combined table saved to: {output_file}")
    return latex


def generate_parameter_table(industries_config, output_file="parameters_combined.tex",
                             mu=2, quantiles=WORLD_Q, **load_kwargs):
    """
    LaTeX table of the searched parameters with their fake-world 95% intervals.

    One {Estimate, 95% interval} column pair per industry; rows alpha (one per segment
    under binned tau), kappa, then N_hat_s per sector. The interval is the 2.5/97.5%
    quantiles of the parameter re-estimated in each fake world of the inference step
    (`<inf_step>/inference_world/`): Step 2 at theta_hat_1 (mu = 1), Step 4 at
    theta_hat_2 (mu = 2). Below each estimate, in parentheses, the sd across worlds.
    """
    all_data = {industry_config["industry"]: load_granular_data(industry_config["industry"], mu=mu, **load_kwargs)
                for industry_config in industries_config}
    tabs = {k: world_param_table(industry_data, quantiles=quantiles) for k, industry_data in all_data.items()}
    n_ind = len(industries_config)

    def _key_label(l, industry_data):
        if l.startswith("alpha"):
            return r"$\alpha$" if industry_data["n_tau"] == 1 else rf"$\alpha_{{{l[6:-1]}}}$"
        if l == "kappa":
            return r"$\kappa$"
        return rf"$\hat N_s$, {l[4:-1]}"

    rows = []                                   # (label, {industry: (est, sd, lo, hi)})
    for industry_config in industries_config:
        world_table, industry_data = tabs[industry_config["industry"]], all_data[industry_config["industry"]]
        if world_table is None:
            continue
        for l in world_table.index:
            if not (_is_trade_param(l) or l.startswith("N_s[")):
                continue
            key = _key_label(l, industry_data)
            row_entry = next((param_row for param_row in rows if param_row[0] == key), None)
            if row_entry is None:
                row_entry = (key, {})
                rows.append(row_entry)
            param_row = world_table.loc[l]
            row_entry[1][industry_config["industry"]] = (param_row["estimate"], param_row["sd"], param_row["q_lo"], param_row["q_hi"])

    col_spec = "l " + " ".join(["c c"] * n_ind)
    head1 = " & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{industry_config['display_name']}}}"
                               for industry_config in industries_config) + r" \\"
    cmid = " ".join(rf"\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(n_ind))
    head2 = " & " + " & ".join([r"Estimate & 95\% interval"] * n_ind) + r" \\"
    mu_label = r"$\hat{\mu}_1$ (Step~1)" if mu == 1 else r"$\hat{\mu}_2$ (Step~3)"
    latex = (r"\begin{table}[H]" "\n" r"\centering" "\n"
           r"\caption{Parameter Estimates and Confidence Intervals}" "\n"
           r"\label{tab:parameters_combined}" "\n" r"\small" "\n"
           r"\begin{tabular}{" + col_spec + "}\n" r"\toprule" "\n"
           + head1 + "\n" + cmid + "\n" + head2 + "\n" r"\midrule" "\n")
    for i, (key, values_by_industry) in enumerate(rows):
        if i and key.startswith(r"$\hat N_s$") and not rows[i - 1][0].startswith(r"$\hat N_s$"):
            latex += r"\midrule" "\n"
        is_N = key.startswith(r"$\hat N_s$")
        cells, sd_cells = [key], [""]
        for industry_config in industries_config:
            estimates = values_by_industry.get(industry_config["industry"])
            if estimates is None:
                cells += ["---", "---"]; sd_cells += ["", ""]
                continue
            e, sd, lo, hi = estimates
            formatter = (lambda x: f"{x:.0f}") if is_N else (lambda x: f"{x:.3f}")
            cells += [formatter(e), f"[{formatter(lo)}, {formatter(hi)}]"]
            sd_cells += [f"({sd:.1f})" if is_N else f"({sd:.3f})", ""]
        latex += " & ".join(cells) + r" \\" "\n" + " & ".join(sd_cells) + r" \\" "\n"
    n_worlds_by_industry = {k: (world_table.attrs["n_worlds"] if world_table is not None else 0) for k, world_table in tabs.items()}
    latex += (r"\bottomrule" "\n" r"\end{tabular}" "\n\n" r"\vspace{0.3cm}" "\n"
            r"\caption*{\footnotesize \emph{Notes}: Estimates at " + mu_label + r". "
            r"Inference from economies simulated from the model at the estimate: in each one, "
            r"one network of $\hat N_s$ varieties with independent draws gives its own data "
            r"moments, on which the whole estimator is re-run (T and A re-inverted, "
            r"$N_s$ re-calibrated, $(\alpha,\kappa)$ re-estimated). 95\% interval: "
            r"2.5--97.5\% quantiles across simulations; standard deviation in parentheses. "
            r"Usable simulations: " + ", ".join(f"{industry_config['display_name']} {n_worlds_by_industry[industry_config['industry']]}"
                                           for industry_config in industries_config) + r".}" "\n"
            r"\end{table}" "\n")
    if output_file is not None:
        os.makedirs(os.path.dirname(output_file) or ".", exist_ok=True)
        with open(output_file, "w") as formatter:
            formatter.write(latex)
        print(f"Parameter table saved to: {output_file}")
    return latex


# ============================================================================
# Fit: sourcing shares and downstream sales
# ============================================================================

# ============================================================================
# Fit with standard errors: extensive margin, zero-supplier share, count curve
# ============================================================================

def _paired_errorbar(ax, labels, emp, sim, se_emp=None, se_sim=None, z_critical=1.96,
                     ylabel="", xlabel="", title=None, rotate=0,
                     band_emp=None, band_sim=None, sim_label="Simulated", legend=True,
                     emp_label="Empirical"):
    """
    Empirical (left) against simulated (right) at each tick, with +/- ci*SE bars.

    `band_emp` / `band_sim` = (lo, hi) arrays draw an ASYMMETRIC interval in data units
    instead (a fake-world quantile band is not symmetric about the point) and take
    precedence over the corresponding SE.

    A point whose SE is zero, missing or NaN keeps its MARKER and simply gets no bar.
    Drawing it through `errorbar` with a zero yerr would put a bare cap on the marker,
    which reads as a measurement of zero precision rather than as an absent one; and a
    NaN yerr silently drops the point altogether, which is worse — the value is known,
    only its uncertainty is not.
    """
    x = np.arange(len(labels), dtype=float)
    off = 0.12

    def _series(xs, vals, se, band=None, **kw):
        vals = np.asarray(vals, float)
        if band is not None:
            lo, hi = (np.asarray(b, float) for b in band)
            has = np.isfinite(lo) & np.isfinite(hi) & (hi > lo)
            if has.any():
                yerr = np.vstack([np.maximum(vals[has] - lo[has], 0.0),
                                  np.maximum(hi[has] - vals[has], 0.0)])
                ax.errorbar(xs[has], vals[has], yerr=yerr, **kw)
                kw = {**kw, "label": None}
            if (~has).any():
                ax.errorbar(xs[~has], vals[~has], yerr=None, **kw)
            return
        if se is None:
            ax.errorbar(xs, vals, yerr=None, **kw)
            return
        se = np.asarray(se, float)
        has = np.isfinite(se) & (se > 0)
        # With bars, then without — one legend entry, taken from whichever is non-empty.
        if has.any():
            ax.errorbar(xs[has], vals[has], yerr=z_critical * se[has], **kw)
            kw = {**kw, "label": None}
        if (~has).any():
            ax.errorbar(xs[~has], vals[~has], yerr=None, **kw)

    _series(x - off, emp, se_emp, band_emp,
            fmt="o", color=toulouse_color, capsize=3, markersize=7,
            markeredgecolor="black", markeredgewidth=0.5, linestyle="none",
            label=emp_label)
    _series(x + off, sim, se_sim, band_sim,
            fmt="D", color=sim_color, capsize=3, markersize=6,
            markeredgecolor="black", markeredgewidth=0.5, linestyle="none",
            label=sim_label)
    #ax.axhline(0, color="black", linewidth=0.6, alpha=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=rotate, ha="right" if rotate else "center")
    ax.set_xlim(-0.6, len(labels) - 0.4)
    ax.set_ylabel(ylabel)
    ax.set_xlabel(xlabel)
    if title:
        ax.set_title(title)
    ax.grid(axis="y", linestyle="dashed", alpha=0.5)
    if legend:
        ax.legend(frameon=False)
    _despine(ax)
    return ax


def _legend_below_xaxis(ax, pad=0.02, ncol=2, size_at_ref=11):
    """One-row legend centred under the x-axis, just clear of its (rotated) tick labels."""
    fig = ax.figure
    fig.canvas.draw()
    axis_bbox = ax.xaxis.get_tightbbox(fig.canvas.get_renderer())
    axis_bottom = ax.transAxes.inverted().transform((0.0, axis_bbox.y0))[1] if axis_bbox is not None else -0.15
    return ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, axis_bottom - pad),
                     ncol=ncol, fontsize=fs(size_at_ref), handletextpad=0.3,
                     columnspacing=1.2)


def reg_bin_labels(n_coef, with_kappa=False):
    """Tick labels of block 5: the distance coefficients (`n_coef` of them: ln d, or the
    three categories against the downstream ZE of the area), then (optionally) ln n."""
    labels_by_n_coef = {1: [r"$\ln d$"], 3: [r"$]0,50]$", r"$]50,100]$", r"$>100$"]}
    labels = labels_by_n_coef.get(n_coef, [rf"$\beta_{{{i + 1}}}$" for i in range(n_coef)])
    return labels + ([r"$\ln n_{ls}$"] if with_kappa else [])


# ---------------------------------------------------------------------------
# Fake-world confidence bands (inference.jl). Nothing is re-estimated here.
# ---------------------------------------------------------------------------

def _sim_regression(data):
    return np.asarray(data["simulated_moments_dict"]["reg_coef"], float)


def _ci_label(base, has_interval, what):
    """Legend entry, e.g. 'Empirical (95% CI)', with the percent sign escaped under usetex."""
    if not has_interval:
        return base
    return f"{base} (95\\% {what})" if mpl.rcParams.get("text.usetex") else f"{base} (95% {what})"


def data_reg_coef_interval(data, quantiles=WORLD_Q):
    """
    Sampling interval of the DATA block 5, [beta_d ; beta_kappa]: beta_hat -/+ z se, se
    from the cluster-robust covariance (by ZE): estimated by the loader for the Poisson
    regression, read from `beta_cov_<n_coef>.npy` for the cloglog. `z` is the normal quantile at `quantiles[1]` (1.96 for the 95% interval).
    Returns (se, lo, hi), each of length n_coef + 1, or None when that file is absent.

    It measures the precision of the reduced-form estimator on the observed cells (cells
    as draws, correlated within a ZE). The fake-world band of the simulated point
    measures the dispersion of the same estimator across economies drawn from the model.
    The two are not the same experiment, and the overlap of two 95% intervals is not a 5%
    test: the test of fit remains the data point against the fake-world band.
    """
    cov = data.get("reg_coef_cov")
    if cov is None:
        return None
    emp_coef = np.asarray(data["empirical_moments_dict"]["reg_coef"], float)
    se = np.sqrt(np.clip(np.diag(cov), 0.0, None))
    z = NormalDist().inv_cdf(quantiles[1])
    return se, emp_coef - z * se, emp_coef + z * se


def moment_interval(predicted, world, gap, quantiles=WORLD_Q):
    """
    The two intervals of a moment, from the networks of Step 4 (moment_intervals.jl). First axis
    of `predicted` and `world`: the networks b, drawn at the estimate, the model being
    re-estimated on each.

    * `ci_lo`, `ci_hi`: quantiles of the predictions M(theta_b). The confidence interval of the
      simulated moment: the error on the parameters carried over to the prediction.
    * `gap_lo`, `gap_hi`: quantiles of world - predicted, how far the moment of ONE network is
      from the prediction of the model re-estimated on it. `gap_ok`: the data `gap` (observed -
      simulated) lies inside. This is the reading of the fit: the observed moment contains the
      noise of one network, so it may lie outside [ci_lo, ci_hi] although the model is correct.
    """
    ci_lo, ci_hi = np.nanquantile(predicted, quantiles, axis=0)
    gap_lo, gap_hi = np.nanquantile(np.asarray(world) - np.asarray(predicted), quantiles, axis=0)
    gap = np.asarray(gap, float)
    tolerance = 1e-9                              # a moment without noise has a zero interval
    return {"ci_lo": ci_lo, "ci_hi": ci_hi, "gap": gap, "gap_lo": gap_lo, "gap_hi": gap_hi,
            "gap_ok": (gap >= gap_lo - tolerance) & (gap <= gap_hi + tolerance)}


def _print_gaps(caller, data, names):
    """Names the moments whose gap is larger than the noise of one network explains."""
    if len(names):
        print(f"[{caller}] {data['industry']}: observed - simulated is outside the 95% interval of the "
              f"simulated networks for {list(names)}.")


def reg_coef_world_table(data, quantiles=WORLD_Q):
    """
    Block 5 = [beta_d ; beta_kappa]: data, simulated, and the fake-world 95% band.

    `step2/world_residuals.npz` holds, for B worlds drawn at theta_hat_1, the residual
    `e_b = beta_world - beta_sim` (a world's own cell regression on ONE network of N_hat_s
    varieties, minus the continuum simulator at the world's recalibrated T, A, N). Its
    covariance IS the Omega_world the estimator weights block 5 with. Under the model,
    the data residual `e_data = data - simulated` is one more draw of `e`, so

        band = simulated + [q_2.5(e), q_97.5(e)]

    is where the model places the DATA moment of a single finite economy. The data point
    outside the band is a rejection of the fit for that coefficient at 5%. `z` is the
    same reading in sd units, centred on the world mean of `e` (the continuum simulator's
    bias against a finite world, the `mean e_b` column of world_weight_report.txt).

    (alpha, kappa) are NOT re-estimated in these worlds, so the band is wider than the gap a
    fitted model leaves: `extensive_ame_table` has the intervals with everything re-estimated.

    The band is built at theta_hat_1 (Step 2 is the only step that saves the residuals);
    for mu = 2 it is re-centred on the step-3 simulated moment. Returns None when the
    residuals are absent.
    """
    world_residuals = data.get("world_residuals")
    if world_residuals is None:
        return None
    residual_draws = np.asarray(world_residuals["e"], float)
    emp_coef = np.asarray(data["empirical_moments_dict"]["reg_coef"], float)
    sim_coef = _sim_regression(data)
    lo_e, hi_e = np.nanquantile(residual_draws, quantiles[0], axis=0), np.nanquantile(residual_draws, quantiles[1], axis=0)
    mu_e, sd_e = np.nanmean(residual_draws, axis=0), np.nanstd(residual_draws, axis=0, ddof=1)
    labels = [f"beta_d[{l}]" for l in data["reg_coef_labels"][:-1]] + ["beta_kappa"]
    df = pd.DataFrame({
        "data": emp_coef, "simulated": sim_coef, "residual": emp_coef - sim_coef,
        "world_mean_e": mu_e, "world_sd_e": sd_e,
        "band_lo": sim_coef + lo_e, "band_hi": sim_coef + hi_e,
        "z": (emp_coef - sim_coef - mu_e) / sd_e,
    }, index=pd.Index(labels, name="moment"))
    df["inside_band"] = (df["data"] >= df["band_lo"]) & (df["data"] <= df["band_hi"])
    data_interval = data_reg_coef_interval(data, quantiles=quantiles)
    if data_interval is not None:
        df["data_se"], df["data_lo"], df["data_hi"] = data_interval
    W = data.get("W_world")
    residual = emp_coef - sim_coef
    J = float(residual @ W @ residual) if W is not None and W.shape == (emp_coef.size, emp_coef.size) else np.nan
    # Under the model e_data is one more draw of e, so J is read against the same
    # quadratic form over the worlds (uncentred on both sides: the simulator's bias
    # against a finite world is part of what e_data carries too).
    J_worlds = (np.einsum("bi,ij,bj->b", residual_draws, W, residual_draws) if np.isfinite(J) else None)
    df.attrs.update(n_worlds=int(residual_draws.shape[0]), q=quantiles, J=J,
                    J_pvalue=(float(np.mean(J_worlds >= J)) if J_worlds is not None else np.nan))
    return df


def world_param_table(data, select=None, quantiles=WORLD_Q, prefixes=None):
    """
    Parameter-level inference from the fake worlds of `<inf_step>/inference_world/`.

    One row per parameter: the estimate, the mean across worlds, bias = mean - estimate,
    sd, and the 2.5/97.5% quantiles -- the same numbers as Julia's
    `world_inference.txt`. `select` is a predicate on the label (e.g.
    `lambda l: l.startswith("alpha") or l == "kappa"`), `prefixes` a tuple of label
    prefixes (e.g. `("alpha", "kappa", "N_s")`). A T entry that is NaN in a world
    is an area that won nothing there (T set to zero); `empty_share` counts them and the
    statistics are over the other worlds, as in Julia's report.
    """
    world_inference = data.get("world_inference")
    if world_inference is None:
        return None
    labels, param_draws, estimate = world_inference["labels"], np.asarray(world_inference["params"], float), np.asarray(world_inference["estimate"], float)
    keep = [j for j, l in enumerate(labels) if (select is None or select(l))
            and (prefixes is None or l.startswith(tuple(prefixes)))]
    rows = []
    for j in keep:
        draws_j = param_draws[:, j]
        finite_draws = draws_j[np.isfinite(draws_j)]
        rows.append({"parameter": labels[j], "estimate": estimate[j],
                     "mean": finite_draws.mean() if finite_draws.size else np.nan,
                     "bias": (finite_draws.mean() - estimate[j]) if finite_draws.size else np.nan,
                     "sd": finite_draws.std(ddof=1) if finite_draws.size > 1 else np.nan,
                     "q_lo": np.quantile(finite_draws, quantiles[0]) if finite_draws.size else np.nan,
                     "q_hi": np.quantile(finite_draws, quantiles[1]) if finite_draws.size else np.nan,
                     "empty_share": float(np.mean(~np.isfinite(draws_j)))})
    df = pd.DataFrame(rows).set_index("parameter")
    df.attrs.update(n_worlds=int(param_draws.shape[0]), folder=str(world_inference.get("folder", "")))
    return df


def _is_trade_param(label):
    return label.startswith("alpha") or label == "kappa"


def _n_hat_world(data):
    """(B, S) variety counts re-calibrated in each fake world, or None."""
    world_inference = data.get("world_inference")
    if world_inference is None:
        return None
    cols = [world_inference["labels"].index(f"N_s[{s}]") for s in data["sector_names"]
            if f"N_s[{s}]" in world_inference["labels"]]
    if len(cols) != data["S"]:
        return None
    return np.rint(np.asarray(world_inference["params"], float)[:, cols]).astype(int)


def plot_reg_coef(data, ax=None, save_to=None, quantiles=WORLD_Q):
    """
    The distance coefficients beta_d of block 5, empirical against simulated, with the
    95% fake-world band on the simulated point (`reg_coef_world_table`).

    beta_kappa (ln n_ls) is not drawn: it is on another scale and identifies another
    parameter, and is reported with its fake-world sd in Panel C of
    `generate_combined_table`. The data point carries its 95% sampling interval when
    `data_reg_coef_interval` has one. The Julia estimator does not use that covariance (W comes from the worlds).
    """
    n_distance = data["n_coef"]
    emp_coef = np.asarray(data["empirical_moments_dict"]["reg_coef"], float)[:n_distance]
    sim_coef = _sim_regression(data)[:n_distance]
    world_table = reg_coef_world_table(data, quantiles=quantiles)
    band = None if world_table is None else (world_table["band_lo"].values[:n_distance], world_table["band_hi"].values[:n_distance])
    data_interval = data_reg_coef_interval(data, quantiles=quantiles)
    band_emp = None if data_interval is None else (data_interval[1][:n_distance], data_interval[2][:n_distance])
    if ax is None:
        fig, ax = plt.subplots(figsize=get_figsize(height_fraction=0.62))
    else:
        fig = ax.figure
    _paired_errorbar(ax, reg_bin_labels(n_distance), emp_coef, sim_coef, band_emp=band_emp, band_sim=band,
                     ylabel=("Poisson" if data["regression"] == "ppml" else "Cloglog") + " coefficient on distance",
                     xlabel="Distance bin (km)" if n_distance > 1 else "",
                     sim_label=_ci_label("Simulated", band is not None, "band"),
                     emp_label=_ci_label("Empirical", band_emp is not None, "CI"), legend=False)
    # legend above the axes: inside, it sits on the bands of the far bins
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    fig.tight_layout()
    if world_table is not None:
        outside = world_table.iloc[:n_distance]
        outside = list(outside.index[~outside["inside_band"]])
        if outside:
            print(f"[plot_reg_coef] {data['industry']}: data outside the 95% simulation band "
                  f"for {outside}.")
    if save_to:
        os.makedirs(os.path.dirname(save_to) or ".", exist_ok=True)
        fig.savefig(save_to, format="pdf", bbox_inches="tight")
    return ax


# ---------------------------------------------------------------------------
# Block 5 as effects relative to the reference category
# ---------------------------------------------------------------------------
#
# Poisson (`regression = "ppml"`): the expected number of suppliers is exp(a_g + x'beta), so the
# effect of a distance category is 100 (exp(beta_b) - 1) percent of the number of suppliers
# of an otherwise identical cell in the reference, and beta_kappa is an elasticity.
#
# Cloglog: average marginal effects (AME) in probability points. The coefficients are index effects, P(y=1) = F(a_g + x'beta) with
# F(eta) = 1 - exp(-e^eta), so they are not comparable with the LPM coefficients of the
# reduced-form figure (Fig. 4, Panel A). The AME relative to the reference bin is:
#
#   eta0_i  = a_g(i) + beta_kappa ln n_i            (every distance dummy at zero)
#   AME_b   = mean_i [F(eta0_i + beta_b) - F(eta0_i)],     AME_0 = 0,
#   AME_kap = mean_i f(eta_i) beta_kappa,   f(eta) = e^eta exp(-e^eta),
#
# over the regression set A (groups with variation in the data y). The fixed effects are
# not returned by the cloglog, and beta is either the data's or the model's, so a_g is
# set by ONE rule for both: sum_{i in g} F(a_g + x_i'beta) = sum_{i in g} y_i (data),
# i.e. the LPM-with-FE property that fitted group means equal observed ones. Empirical
# and simulated AMEs are then evaluated on the same cells and group levels, and differ
# only through beta. With n_coef = 1 the regressor is ln d and AME_d = mean f(eta) beta_d.


def _cloglog_F(eta):
    return -np.expm1(-np.exp(np.minimum(eta, 30.0)))


def _cloglog_f(eta):
    exp_eta = np.exp(np.minimum(eta, 30.0))
    return exp_eta * np.exp(-exp_eta)


def _index_no_fe(sample, beta, n_coef, drop_distance=False):
    """x_i' beta without the fixed effect; `drop_distance` sets every distance term to 0."""
    beta = np.asarray(beta, float)
    linear_index = beta[-1] * sample["log_n"].to_numpy()
    if drop_distance:
        return linear_index
    if n_coef == 1:
        return linear_index + beta[0] * sample["log_d"].to_numpy()
    bin_effects = np.concatenate([[0.0], beta[:n_coef]])
    return linear_index + bin_effects[sample["bin"].to_numpy()]


def calibrate_cloglog_fe(sample, linear_index, n_iter=100):
    """
    a_g with sum_{i in g} F(a_g + xb_i) = sum_{i in g} y_i, for every group at once.
    The left side is increasing in a_g, so the root is unique; bisection on a bracket
    that puts every eta in [-40, 40] (F saturates well inside it).
    """
    group = sample["group"].to_numpy()
    n_groups = int(group.max()) + 1
    target = np.bincount(group, weights=sample["y"].to_numpy(), minlength=n_groups)
    xmin = np.full(n_groups, np.inf); np.minimum.at(xmin, group, linear_index)
    xmax = np.full(n_groups, -np.inf); np.maximum.at(xmax, group, linear_index)
    lo, hi = -40.0 - xmax, 40.0 - xmin
    for _ in range(n_iter):
        midpoint = 0.5 * (lo + hi)
        below_target = np.bincount(group, weights=_cloglog_F(midpoint[group] + linear_index), minlength=n_groups) < target
        lo, hi = np.where(below_target, midpoint, lo), np.where(below_target, hi, midpoint)
    return 0.5 * (lo + hi)


def extensive_ame(sample, beta, n_coef, regression="cloglog"):
    """
    With `regression="ppml"`, the relative change of the number of suppliers (a fraction), the
    `sample` being unused: exp(beta) - 1 by category (beta itself, an elasticity, for a log
    regressor). With the cloglog, the AMEs (probability, not pp) of block 5 at `beta` = [beta_d (n_coef) ; beta_kappa]:
    `(ame_d, ame_kappa)`, `ame_d` of length n_coef + 1 with the reference bin first (0)
    when n_coef > 1, of length 1 (per unit of ln d) when n_coef = 1.
    """
    beta = np.asarray(beta, float)
    if regression == "ppml":
        ame_distance = beta[:1] if n_coef == 1 else np.append(0.0, np.expm1(beta[:n_coef]))
        return ame_distance, float(beta[-1])
    linear_index = _index_no_fe(sample, beta, n_coef)
    group_effect = calibrate_cloglog_fe(sample, linear_index)[sample["group"].to_numpy()]
    eta = group_effect + linear_index
    ame_kappa = float(np.mean(_cloglog_f(eta)) * beta[-1])
    if n_coef == 1:
        return np.array([np.mean(_cloglog_f(eta)) * beta[0]]), ame_kappa
    eta0 = group_effect + _index_no_fe(sample, beta, n_coef, drop_distance=True)
    F_reference = _cloglog_F(eta0)
    ame_distance = np.array([0.0] + [np.mean(_cloglog_F(eta0 + beta_bin) - F_reference) for beta_bin in beta[:n_coef]])
    return ame_distance, ame_kappa


def extensive_ame_table(data, quantiles=WORLD_Q, sample=None, n_data_draws=1000, seed=0):
    """
    Block 5 as effects relative to the reference category, data against simulated: percent
    of the number of suppliers (Poisson) or percentage points of the supply probability
    (cloglog, average marginal effects), see `extensive_ame`. With `moment_intervals.npz`, the
    two intervals of `moment_interval`: each network's coefficients, predicted and observed, go
    through the same non-linear map (a_g re-solved), then the quantiles are taken.

    When the data covariance of beta is loaded (`reg_coef_cov`), the data AME gets its
    interval the same way: `n_data_draws` draws beta ~ N(beta_hat, V_cluster), the AME of
    each (a_g re-solved), then its quantiles (`data_lo`, `data_hi`). It is the delta
    method done by simulation, so it inherits the normal approximation of beta_hat; the
    a_g are calibrated on the data y and are not resampled.

    Rows: the reference bin (0 by construction) and the distance bins, then ln n_ls.
    `.attrs`: the data's supply rate in the reference bin, the sample size, the number
    of groups, networks and data draws.
    """
    sample_cells = reg_cell_sample(data) if sample is None else sample
    n_distance = int(data["n_coef"])
    emp_beta = np.asarray(data["empirical_moments_dict"]["reg_coef"], float)
    sim_beta = _sim_regression(data)
    regression = data["regression"]
    emp_ame_d, emp_ame_kappa = extensive_ame(sample_cells, emp_beta, n_distance, regression)
    sim_ame_d, sim_ame_kappa = extensive_ame(sample_cells, sim_beta, n_distance, regression)
    emp_ame = 100 * np.append(emp_ame_d, emp_ame_kappa)
    sim_ame = 100 * np.append(sim_ame_d, sim_ame_kappa)
    labels = _ame_labels(n_distance)
    df = pd.DataFrame({"data": emp_ame, "simulated": sim_ame},
                      index=pd.Index(labels, name="effect (%)" if regression == "ppml" else "AME (pp)"))
    intervals = data.get("moment_intervals")
    n_worlds = 0
    if intervals is not None:
        n_worlds = len(intervals["beta_predicted"])

        def _effects(coefficients):
            return np.array([100 * np.append(*extensive_ame(sample_cells, beta, n_distance, regression))
                             for beta in coefficients])

        for column, values in moment_interval(_effects(intervals["beta_predicted"]), _effects(intervals["beta_world"]),
                                              df["data"] - df["simulated"], quantiles).items():
            df[column] = values
    reg_coef_cov = data.get("reg_coef_cov")
    n_data_used = 0
    if reg_coef_cov is not None and n_data_draws > 0:
        beta_draws = np.random.default_rng(seed).multivariate_normal(emp_beta, reg_coef_cov, size=n_data_draws)
        data_draws = np.array([100 * np.append(*extensive_ame(sample_cells, beta_draw, n_distance, regression)) for beta_draw in beta_draws])
        df["data_lo"] = np.quantile(data_draws, quantiles[0], axis=0)
        df["data_hi"] = np.quantile(data_draws, quantiles[1], axis=0)
        n_data_used = n_data_draws
    reference_rate = (sample_cells.loc[sample_cells["bin"] == 0, "y"].mean() if n_distance > 1 else np.nan)
    df.attrs.update(ref_rate=float(reference_rate), n_cells=len(sample_cells),
                    n_groups=int(sample_cells["group"].nunique()), n_worlds=n_worlds,
                    n_data_draws=n_data_used, q=quantiles)
    return df


def _ame_labels(n_coef):
    dist = reg_bin_labels(n_coef)
    reference_label = [r"Downstream ZE"] if n_coef > 1 else []
    return (dist if n_coef == 1 else reference_label + dist) + [r"$\ln n_{ls}$"]


def plot_extensive_ame(data, table=None, density=False, save_to=None, quantiles=WORLD_Q):
    """
    Block 5 as Fig. 4, Panel A reads it: the effect of each distance bin RELATIVE TO the
    reference bin, on the number of suppliers of a cell in percent (Poisson) or on the
    probability that it hosts one in percentage points (cloglog), which stays on the axis at zero (dashed line). Empirical (red) against
    simulated (blue) with its 95% confidence interval (`moment_interval`); the empirical point carries its 95%
    sampling interval when the data covariance is loaded. The default is the distance panel
    alone, as in the paper's Fig. 5; `density=True` adds a narrow panel with the AME of
    ln n_ls (pp per unit of ln n). The reference-bin supply rate of the
    data is in `table.attrs["ref_rate"]` and belongs in the caption.
    """
    ame_table = extensive_ame_table(data, quantiles=quantiles) if table is None else table
    n_distance = int(data["n_coef"])
    labels = list(ame_table.index)
    has_interval = "ci_lo" in ame_table
    band = (ame_table["ci_lo"].to_numpy(), ame_table["ci_hi"].to_numpy()) if has_interval else None
    has_data_interval = "data_lo" in ame_table
    band_emp = (ame_table["data_lo"].to_numpy(), ame_table["data_hi"].to_numpy()) if has_data_interval else None
    sim_label = _ci_label("Simulated", has_interval, "CI")
    emp_label = _ci_label("Empirical", has_data_interval, "CI")
    n_distance_ticks = n_distance + (1 if n_distance > 1 else 0)
    if density:
        fig, panel_axes = plt.subplots(1, 2, figsize=get_figsize(height_fraction=0.62),
                                gridspec_kw={"width_ratios": [n_distance_ticks + 0.6, 1.6]})
    else:
        fig, single_ax = plt.subplots(figsize=get_figsize(height_fraction=0.62))
        panel_axes = [single_ax]
    percent = r"\%" if mpl.rcParams.get("text.usetex") else "%"
    if data["regression"] == "ppml":
        effect_label, density_label = f"Number of suppliers\ndifference (in {percent})", f"{percent} per unit of ln n"
    else:
        effect_label, density_label = "Supply probability\ndifference (in pp)", "pp per unit of ln n"
    panel_slices = [slice(0, n_distance_ticks), slice(n_distance_ticks, n_distance_ticks + 1)]
    for k, panel_ax in enumerate(panel_axes):
        panel_slice = panel_slices[k]
        _paired_errorbar(panel_ax, labels[panel_slice], ame_table["data"].to_numpy()[panel_slice],
                         ame_table["simulated"].to_numpy()[panel_slice],
                         band_sim=None if band is None else (band[0][panel_slice], band[1][panel_slice]),
                         band_emp=None if band_emp is None else (band_emp[0][panel_slice], band_emp[1][panel_slice]),
                         emp_label=emp_label,
                         ylabel=effect_label if k == 0 else density_label,
                         xlabel=("Distance" if n_distance > 1 else "") if k == 0 else "Density",
                         sim_label=sim_label, legend=False)
        panel_ax.axhline(0, color="black", ls="dashed", lw=0.8, zorder=0)
        if k == 0 and n_distance_ticks >= 5:
            # five bin labels plus the reference do not fit at the default size
            panel_ax.tick_params(axis="x", labelsize=0.75 * mpl.rcParams["xtick.labelsize"]
                          if isinstance(mpl.rcParams["xtick.labelsize"], (int, float))
                          else "small")
    fig.tight_layout()
    # Legend below the x-axis of the distance panel, as in plot_G0.
    _legend_below_xaxis(panel_axes[0])
    if has_interval:
        _print_gaps("plot_extensive_ame", data, ame_table.index[~ame_table["gap_ok"]])
    if save_to:
        os.makedirs(os.path.dirname(save_to) or ".", exist_ok=True)
        fig.savefig(save_to, format="pdf", bbox_inches="tight")
    return panel_axes


def count_curve_interval(data, K_values=(0,), gap=None, quantiles=WORLD_Q):
    """
    `moment_interval` of the share of cells with exactly K suppliers, arrays (S, |K|). Each
    network's prediction uses its own (alpha, kappa, T, N_s). `gap`: observed - simulated,
    (S, |K|). NaN for a K that Julia does not tabulate; None without `moment_intervals.npz`.
    """
    intervals = data.get("moment_intervals")
    if intervals is None:
        return None
    K_in_file = [int(K) for K in intervals["count_K"]]
    n_networks, S = intervals["count_predicted"].shape[:2]
    predicted, world = (np.full((n_networks, S, len(K_values)), np.nan) for _ in range(2))
    for i, K in enumerate(K_values):
        if K in K_in_file:
            predicted[:, :, i] = intervals["count_predicted"][:, :, K_in_file.index(K)]
            world[:, :, i] = intervals["count_world"][:, :, K_in_file.index(K)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)       # a K absent from the file is all NaN
        return moment_interval(predicted, world, np.zeros((S, len(K_values))) if gap is None else gap, quantiles)


def plot_G0(data, ax=None, save_to=None, z_critical=1.96, annotate_N=True, quantiles=WORLD_Q):
    """
    Empirical vs simulated Gbar_s(0) -- the share of French regions with no supplier
    (block 6: both points).

    The simulated point carries its 95% confidence interval (`count_curve_interval`); each sector is annotated with N_hat_s and, when the fake worlds are on
    disk, its 95% interval across worlds.
    """
    if not data["granular"]:
        raise ValueError("Gbar_s(0) only exists under --granular=true")
    emp_G0 = np.asarray(data["empirical_moments_dict"]["G0"], float)
    sim_G0 = np.asarray(data["simulated_moments_dict"]["G0"], float)
    interval = count_curve_interval(data, K_values=(0,), quantiles=quantiles)
    band = None if interval is None else (interval["ci_lo"][:, 0], interval["ci_hi"][:, 0])

    fig, ax = (plt.subplots(figsize=get_figsize(height_fraction=0.62)) if ax is None else (ax.figure, ax))
    _paired_errorbar(ax, data["sector_names"], emp_G0, sim_G0, z_critical=z_critical, band_sim=band,
                     ylabel=r"$\bar{G}_s(0)$", rotate=45,
                     sim_label=_ci_label("Simulated", band is not None, "CI"), legend=False)
    # Legend OUTSIDE the axes, below the rotated tick labels, one row, small: inside the
    # axes it sits on the low-G sectors. Anchored to the measured bottom of the x-axis
    # (ticks + labels) rather than a fixed offset, so it clears the labels at any font.
    _legend_below_xaxis(ax)

    # The profiled variety count is what the model moves to hit this moment, so
    # print it next to each sector — a clamped sector cannot close its own residual.
    diag = data.get("granular_diagnostics")
    if annotate_N and diag is not None and "N_hat" in diag:
        N_hat = np.asarray(diag["N_hat"]).ravel()
        clamped = np.asarray(diag.get("clamped", np.zeros_like(N_hat))).ravel()
        N_worlds = _n_hat_world(data)
        y_top = ax.get_ylim()[1]
        for i, (n, clamp_state) in enumerate(zip(N_hat, clamped)):
            annotation = rf"$\hat{{N}}_s={int(n)}$" + ("*" if clamp_state != 0 else "")
            if N_worlds is not None:
                N_world_lo, N_world_hi = np.quantile(N_worlds[:, i], quantiles)
                annotation += rf" $[{int(N_world_lo)},{int(N_world_hi)}]$"
            # The START of the rotated text sits above the sector's tick (centred text, once
            # rotated, starts to the left of it by half its own length).
            ax.annotate(annotation, xy=(i, y_top), xytext=(0, 5), textcoords="offset points",
                        ha="left", va="center", rotation=45, rotation_mode="anchor",
                        fontsize=fs(12), annotation_clip=False)
    if save_to:
        os.makedirs(os.path.dirname(save_to) or ".", exist_ok=True)
        ax.figure.savefig(save_to, format="pdf", bbox_inches="tight")

    # The same two numbers are printed by Julia's own reporting; a gap between the
    # figure and that report is a wiring fault, not a modelling result, so say so
    # rather than leaving it to be discovered by eye.
    consistency = g0_consistency(data, verbose=False)
    if consistency is not None and not bool(consistency.attrs.get("agrees", True)):
        print(f"[plot_G0] {data['industry']}: the figure and "
              f"{data['inference_step']}/granular_diagnostics.npz disagree on "
              "Gbar_s(0) — run g0_consistency(data) for the per-sector table.")
    return ax


def plot_parameter_ci(data, save_to=None, quantiles=WORLD_Q):
    """
    (alpha, kappa) and N_hat_s with their 95% fake-world intervals.

    Left: the trade-cost elasticity (one per segment under binned tau) and the density
    elasticity kappa -- the two parameters the search runs over. Right: the variety count
    of each sector, re-calibrated in every world (its integer jumps are part of the
    distribution). Points are the estimate, bars the 2.5/97.5% quantiles across worlds,
    open circles the world mean (its distance to the point is the bias).
    """
    world_table = world_param_table(data, quantiles=quantiles)
    if world_table is None:
        raise FileNotFoundError(
            f"no {data['inference_step']}/inference_world/world_inference_draws.npz under "
            f"{data['folder']} — run the inference step of main.jl.")
    head = world_table[[_is_trade_param(l) for l in world_table.index]]
    N_table = world_table.loc[[f"N_s[{s}]" for s in data["sector_names"]]]

    fig, panel_axes = plt.subplots(1, 2, figsize=get_figsize(height_fraction=0.55),
                            gridspec_kw={"width_ratios": [len(head) + 0.6, len(N_table) + 0.6]})

    def _draw(a, df, labels, ylabel):
        x = np.arange(len(df), dtype=float)
        v = df["estimate"].values
        a.errorbar(x, v, yerr=np.vstack([np.maximum(v - df["q_lo"].values, 0),
                                         np.maximum(df["q_hi"].values - v, 0)]),
                   fmt="o", color=toulouse_color, capsize=3, markersize=7,
                   markeredgecolor="black", markeredgewidth=0.5, linestyle="none")
        a.plot(x, df["mean"].values, "o", mfc="none", mec="black", markersize=8)
        a.set_xticks(x)
        a.set_xticklabels(labels, rotation=45 if len(df) > 4 else 0,
                          ha="right" if len(df) > 4 else "center")
        a.set_xlim(-0.6, len(df) - 0.4)
        a.set_ylabel(ylabel)
        a.grid(axis="y", linestyle="dashed", alpha=0.5)
        _despine(a)

    head_labels = [(r"$\alpha$" if l == "alpha[1]" and data["n_tau"] == 1 else
           rf"$\alpha_{{{l[6:-1]}}}$" if l.startswith("alpha") else r"$\kappa$")
          for l in head.index]
    _draw(panel_axes[0], head, head_labels, "Estimate")
    panel_axes[0].axhline(0, color="black", linewidth=0.6, alpha=0.5)
    _draw(panel_axes[1], N_table, data["sector_names"], r"$\hat N_s$")
    fig.tight_layout()
    if save_to:
        os.makedirs(os.path.dirname(save_to) or ".", exist_ok=True)
        fig.savefig(save_to, format="pdf", bbox_inches="tight")
    return panel_axes


G0_TOL = 1e-6


def g0_consistency(data, tol=None, verbose=True):
    """
    The four places Gbar_s(0) is written down, side by side.

    The figure above plots two numbers, and Julia's own reporting prints the same two
    out of a different file, so the pair is a cross-check rather than one source read
    twice:

    ``target``      G_K.csv at K = 0, i.e. block 6 of the empirical moment vector — the
                    red marker in the figure, and `G0_emp` in a stage `report.txt`.
    ``target_diag`` `G0_target` in `<step>/granular_diagnostics.npz`, written by
                    `report_granular` straight off `G_TARGET`.
    ``fit``         block 6 of `<step>/best_simulated_moments.npy` — the blue marker.
                    `run_reporting` evaluates it at the LAST stage folder's
                    `best_params.npy`, on `U_DRAWS`.
    ``fit_diag``    `G0_fit` in the same npz, evaluated by `granular_report` at the
                    theta the step saved (`theta_hat_1` for mu = 1, `theta_hat_2` for
                    mu = 2), also on `U_DRAWS`.

    The two thetas are the same vector — `run_optimization` returns the final
    sub-stage's parameters and writes that same vector into the last stage folder —
    and `Gbar_s(0)` is a closed form in the win counts, carrying no simulation noise of
    its own. So `fit` and `fit_diag` must agree to the inversion tolerance. They
    separate when the npz is STALE: `report_granular` writes it only when its step
    actually runs (Step 2 for mu = 1, Step 4 for mu = 2), while the post-hoc block of
    `main.jl` rewrites `best_simulated_moments.npy` on every invocation. A run resumed
    with `run_step4 = false` therefore leaves the npz at an older theta while the
    figure moves with the latest one.

    Returns a per-sector DataFrame (`None` when the npz is absent);
    `df.attrs["agrees"]` carries the verdict.
    """
    if not data["granular"]:
        raise ValueError("Gbar_s(0) only exists under --granular=true")
    tol = G0_TOL if tol is None else tol
    diag = data.get("granular_diagnostics")
    if diag is None:
        if verbose:
            print(f"[g0_consistency] {data['industry']}: no granular_diagnostics.npz in "
                  f"{data['folder'].name}/{data['inference_step']}/ — nothing to check against.")
        return None

    target = np.asarray(data["empirical_moments_dict"]["G0"], float)
    fit = np.asarray(data["simulated_moments_dict"]["G0"], float)
    nanlike = np.full_like(target, np.nan)
    target_diag = np.asarray(diag["G0_target"], float).ravel() if "G0_target" in diag else nanlike
    fit_diag = np.asarray(diag["G0_fit"], float).ravel() if "G0_fit" in diag else nanlike
    N_hat = np.asarray(diag["N_hat"], float).ravel() if "N_hat" in diag else nanlike
    clamp = np.asarray(diag["clamped"], float).ravel() if "clamped" in diag else np.zeros_like(target)

    df = pd.DataFrame({
        "target (G_K.csv)": target,
        "target (diagnostics)": target_diag,
        "d_target": target - target_diag,
        "fit (moment vector)": fit,
        "fit (diagnostics)": fit_diag,
        "d_fit": fit - fit_diag,
        "N_hat": N_hat,
        "clamp": np.where(clamp < 0, "lo", np.where(clamp > 0, "hi", "none")),
        "residual (fit - target)": fit - target,
    }, index=pd.Index(data["sector_names"], name="A129"))

    worst_t = float(np.nan_to_num(np.nanmax(np.abs(df["d_target"].values))))
    worst_f = float(np.nan_to_num(np.nanmax(np.abs(df["d_fit"].values))))
    agrees = bool(worst_t <= tol and worst_f <= tol)
    df.attrs.update(agrees=agrees, max_abs_target_gap=worst_t, max_abs_fit_gap=worst_f)

    if verbose or not agrees:
        source_text = (f"{data['folder'].name}: moments {data['step_dir']}/best_simulated_moments.npy "
               f"vs {data['inference_step']}/granular_diagnostics.npz")
        if agrees:
            print(f"[g0_consistency] {data['industry']} (mu = {data['mu']}) OK — {source_text}; "
                  f"max |gap| target {worst_t:.2e}, fit {worst_f:.2e}")
        else:
            print(f"[g0_consistency] {data['industry']} (mu = {data['mu']}) MISMATCH — {source_text}\n"
                  f"  max |gap| on the target {worst_t:.2e}, on the fit {worst_f:.2e} "
                  f"(tol {tol:.0e}).\n"
                  "  A TARGET gap means G_K.csv changed since the run: the figure reads the "
                  "CSV now, the npz froze G_TARGET at estimation time.\n"
                  "  A FIT gap means the npz sits at a different theta than the last stage "
                  "folder — typically a resumed run whose Step 2 / Step 4 did not re-execute. "
                  "Re-run that step, or read both numbers off the moment vector.")
    return df


# ---------------------------------------------------------------------------
# The whole count curve, Gbar_s(K) for K = 0, 1, 2, 3 — only K = 0 is targeted
# ---------------------------------------------------------------------------
# The K to show is a free parameter: the run cells pass `COUNT_CURVE_K` from the
# Constants cell, and this is the fallback when a function is called on its own.
_DEFAULT_COUNT_K = tuple(range(int(globals().get("COUNT_CURVE_K_MAX", 3)) + 1))


def _logfact(m):
    """`lg[i] = log(i!)` for i = 0..m, by cumulative sum — Julia's gbar_logfact_table."""
    log_factorial = np.zeros(int(m) + 1)
    if m >= 1:
        log_factorial[1:] = np.cumsum(np.log(np.arange(1, int(m) + 1, dtype=float)))
    return log_factorial


def _log_binom(a, b, log_factorial):
    return log_factorial[a] - log_factorial[b] - log_factorial[a - b]


def gbar_cells(k, m, n, K, log_factorial):
    """
    Unbiased per-cell estimate of `Pr(K_ls == K)` -- EXACTLY K suppliers, not at most K.

    A cell hosts a supplier for a variety it wins somewhere, so with `n` varieties
    `K_ls ~ Bin(n, q_ls)`. Take the `n` varieties to be `n` of the `m` simulated draws
    sampled WITHOUT replacement: the number of wins among them is Hypergeometric, and
    marginalising over the draws each is a win with probability `q` independently, so

        E[ C(k,K) C(m-k, n-K) / C(m,n) ]  =  C(n,K) q^K (1-q)^(n-K)

    exactly. At `K = 0` it collapses to `C(m-k,n)/C(m,n)`, which is `gbar_cell` in
    model_CP.jl verbatim -- so the targeted panel and the untargeted ones are the same
    estimator, and a discrepancy at K = 0 is a bug rather than a convention.

    INCREMENTS, not the CDF. `N_hat_s` is calibrated on the K = 0 level, so under a
    cumulative convention every panel would contain that fitted level and re-test what
    is already targeted; the increments isolate the free content -- the SHAPE of the
    supplier-count distribution (gate V8).
    """
    k = np.asarray(k, dtype=int)
    m, n, K = int(m), int(n), int(K)
    if n <= 0:
        return np.ones(k.shape) if K == 0 else np.zeros(k.shape)
    pmf = np.zeros(k.shape, float)
    if K < 0 or K > n:
        return pmf
    ok = (K <= k) & (n - K <= m - k)
    if ok.any():
        k_ok = k[ok]
        pmf[ok] = np.exp(_log_binom(k_ok, K, log_factorial)
                         + _log_binom(m - k_ok, n - K, log_factorial) - _log_binom(m, n, log_factorial))
    return pmf


def _plugin_cells(q_hat, n, K):
    """Plug-in fallback: the Binomial(n, q_hat) pmf at exactly K. Biased (Jensen), robust."""
    q_hat = np.clip(np.asarray(q_hat, float), 0.0, 1.0)
    n, K = int(n), int(K)
    if K < 0 or K > n:
        return np.zeros(q_hat.shape, float)
    log_factorial = _logfact(max(n, 1))
    return float(np.exp(_log_binom(n, K, log_factorial))) * q_hat ** K * (1 - q_hat) ** (n - K)


def _cell_sectors(data):
    """
    Sector of each simulated cell, in the model's own good order.

    `load_parameters.jl` builds the cells as `findall(CELL_MASK)` over the `(S, R)`
    mask, and Julia's `findall` walks a matrix in COLUMN-major order — sector fastest,
    region slowest. Reading `q_hat` (which is stored in that order) with numpy's
    default C-order would silently shuffle cells between sectors.
    """
    S = data["S"]
    flat = np.flatnonzero(np.asarray(data["CELL_MASK"]).ravel(order="F"))
    return flat % S


def _diag_draw_count(diag):
    """
    The simulator's draw count m = N_rho: `n_draw` of granular_diagnostics.npz, written by
    Julia. Older npz files lack it; then `max(100, max N_HI)`, load_parameters.jl's
    automatic rule (wrong under `N_MAX`).
    """
    if "n_draw" in diag:
        return int(round(float(np.asarray(diag["n_draw"]).ravel()[0])))
    N_HI = np.asarray(diag["N_HI"], float).ravel() if "N_HI" in diag else np.array([100.0])
    return max(100, int(round(np.nanmax(N_HI))))


def count_curve(data, K_values=None, tol=1e-9):
    """
    Empirical against simulated `Gbar_s(K)` = share of cells with EXACTLY K suppliers.

    **Only `K = 0` is targeted.** It is block 6 of the moment vector and the variety
    count `N_hat_s` is calibrated on it, so a good fit there is close to mechanical.
    `K >= 1` is free: nothing in the criterion asks the model to reproduce the SHAPE of
    the supplier-count distribution, which makes the rest of the curve an untargeted
    check (gate V8 of `documentation/granular_validation.md`).

    Increments, not the CDF -- see `gbar_cells`. `p_s(0) = G_s(0)`, so the targeted
    panel is the same number under either convention; only `K >= 1` changes.

    Sources, in order of preference:

    * simulated  -- rebuilt here from `q_hat` and `N_hat_s` under the same unbiased convention,
      with `m = N_rho` read from the diagnostics (`n_draw`; older files: `max(100, max
      N_HI)`) and CHECKED twice: `q_hat * m` must be integral (it is a win count), and the
      K = 0 column must reproduce block 6 of the moment vector. The curve is on the
      French cells, as G_K.csv. If either fails the plug-in Binomial pmf is used and
      `attrs["estimator"]` says so.
    * empirical  -- `G` of `G_K.csv`, the share of cells with EXACTLY K suppliers (read
      as is: the data pipeline writes the pmf, `G_cs` being its cumulative sum).

    With `moment_intervals.npz` the simulated curve carries its 95% confidence interval
    (`sim_lo`, `sim_hi`) and the gap to the data its own (`gap_lo`, `gap_hi`, `gap_ok`), see
    `moment_interval`; the empirical curve carries no interval.

    Returns a (sector, K)-indexed DataFrame;
    `df.attrs` carries the estimator, the K = 0 gap against the moment vector, and the
    draw count used.
    """
    if not data["granular"]:
        raise ValueError("the count curve only exists under --granular=true")
    K_list = list(_DEFAULT_COUNT_K if K_values is None else K_values)
    S = data["S"]
    diag = data.get("granular_diagnostics")
    if diag is None or "q_hat" not in diag or "N_hat" not in diag:
        raise FileNotFoundError(
            f"{data['folder'].name}/{data['inference_step']}/granular_diagnostics.npz is "
            "absent or carries no q_hat/N_hat — the simulated curve is rebuilt from those "
            "two, so there is nothing to plot against. Re-run the step that writes it "
            f"({'Step 2' if data['mu'] == 1 else 'Step 4'} of main.jl).")

    q_hat = np.asarray(diag["q_hat"], float).ravel()
    N_hat = np.rint(np.asarray(diag["N_hat"], float).ravel()).astype(int)
    clamped = (np.asarray(diag["clamped"], float).ravel() if "clamped" in diag
               else np.zeros(S))
    good_s = _cell_sectors(data)
    if q_hat.size != good_s.size:
        raise ValueError(f"q_hat has {q_hat.size} cells but CELL_MASK has {good_s.size} — "
                         "the run's granular/ca_level flags and the ones passed here disagree.")

    n_rho = _diag_draw_count(diag)
    k_counts = np.rint(q_hat * n_rho).astype(int)
    integral_gap = float(np.max(np.abs(q_hat * n_rho - k_counts))) if q_hat.size else 0.0
    log_factorial = _logfact(n_rho)

    def curve(unbiased):
        out = np.full((S, len(K_list)), np.nan)
        for s in range(S):
            cells = good_s == s
            if not cells.any():
                continue
            for i, K in enumerate(K_list):
                out[s, i] = (gbar_cells(k_counts[cells], n_rho, N_hat[s], K, log_factorial).mean()
                             if unbiased else _plugin_cells(q_hat[cells], N_hat[s], K).mean())
        return out

    # Block 6 and the curve are both on the French cells, so the K = 0 column is block 6.
    block6 = np.asarray(data["simulated_moments_dict"]["G0"], float)

    def k0_gap(curve_values):
        return float(np.nanmax(np.abs(curve_values[:, K_list.index(0)] - block6)))

    sim_curve = curve(True)
    estimator, gap = "unbiased (gbar_cell)", np.inf
    if 0 in K_list:
        gap = k0_gap(sim_curve)
    if integral_gap > 1e-6 or (0 in K_list and gap > 1e-6):
        sim_pi = curve(False)
        gap_pi = k0_gap(sim_pi) if 0 in K_list else np.inf
        print(f"[count_curve] {data['industry']}: the unbiased reconstruction does not "
              f"reproduce block 6 at K = 0 (gap {gap:.2e}, q_hat*N_rho integrality "
              f"{integral_gap:.2e} at N_rho = {n_rho}); falling back to the plug-in "
              f"Binomial pmf (gap {gap_pi:.2e}). K >= 1 is then biased by Jensen "
              "— read it as indicative, and check N_rho against the run's log line.")
        sim_curve, estimator, gap = sim_pi, "plug-in Binomial(N_hat, q_hat)", gap_pi

    # ---- empirical: the shares of G_K.csv (exactly K suppliers), no interval ----
    emp_curve = np.full((S, len(K_list)), np.nan)
    K_in_file, pmf_in_file = data.get("G_curve_K"), data.get("G_pmf")
    if pmf_in_file is not None and K_in_file is not None:
        for i, K in enumerate(K_list):
            if K in K_in_file:
                emp_curve[:, i] = pmf_in_file[:, K_in_file.index(K)]
    missing = [K for K in K_list if K_in_file is not None and K not in K_in_file]
    if missing:
        print(f"[count_curve] {data['industry']}: G_K.csv has no row for K = {missing} — "
              "those panels show the simulated curve only.")

    interval = count_curve_interval(data, K_values=K_list, gap=emp_curve - sim_curve)
    no_interval = np.full((S, len(K_list)), np.nan)
    sim_lo, sim_hi = (no_interval, no_interval) if interval is None else (interval["ci_lo"], interval["ci_hi"])

    sector_K_index = pd.MultiIndex.from_product([data["sector_names"], K_list], names=["A129", "K"])
    df = pd.DataFrame({"empirical": emp_curve.ravel(),
                       "simulated": sim_curve.ravel(),
                       "sim_lo": sim_lo.ravel(), "sim_hi": sim_hi.ravel(),
                       "residual": (sim_curve - emp_curve).ravel(),
                       "N_hat": np.repeat(N_hat, len(K_list)),
                       "clamped": np.repeat(clamped != 0, len(K_list)),
                       "targeted": np.tile([K == 0 for K in K_list], S)}, index=sector_K_index)
    if interval is not None:
        for column in ("gap_lo", "gap_hi", "gap_ok"):
            df[column] = interval[column].ravel()
    df.attrs.update(estimator=estimator, K0_gap_vs_moment_vector=gap,
                    n_rho=n_rho, K_values=K_list)
    return df


def plot_count_curve(data, K_values=None, save_to=None, z_critical=1.96, df=None):
    """
    One INDEPENDENT figure per K: empirical against simulated `Gbar_s(K)` across sectors.

    Same marks and same layout as `plot_G0`, which IS the K = 0 case — so each K stands
    on its own, in its own file, and can be dropped into a paper or a slide without
    carrying the others with it. The y label names the K it shows (`Gbar_s(1)`,
    `Gbar_s(2)`, ...), which is what distinguishes the panels now that there is no title
    and no shared axis to read them against.

    Because the panels are INCREMENTS rather than a CDF they do not climb mechanically
    toward 1: a model whose count distribution is too concentrated puts too much mass at
    low K and too little in the tail, which reads directly as a mismatch at each K.

    One interval, on the SIMULATED point only: the 2.5/97.5% quantiles of the curves predicted by
    the models re-estimated on the networks of Step 4 (`count_curve_interval`). The empirical
    points carry NO interval (the data side has no model-based error). `z_critical` is unused
    and kept so existing calls parse.

    `save_to` is a STEM, not a file: K is appended before the extension, so
    `.../count_curve_auto_mu2.pdf` writes `..._K0.pdf`, `..._K1.pdf`, ... One call still
    produces the whole set, and nothing overwrites anything.

    `K_values` selects which K to draw; passed alongside a precomputed `df` it SUBSETS
    it, which is how a run cell draws only the untargeted K >= 1 while `plot_G0` keeps
    the targeted one (with its N_hat annotation). Returns `{K: ax}`.
    """
    df = count_curve(data, K_values=K_values) if df is None else df
    available = list(df.attrs["K_values"])
    K_list = available if K_values is None else [int(K) for K in np.atleast_1d(K_values)]
    absent = [K for K in K_list if K not in available]
    if absent:
        raise KeyError(f"K = {absent} is not in the count curve passed here "
                       f"(it carries K = {available}) — rebuild it with "
                       f"`count_curve(data, K_values={K_list})`.")
    sectors = data["sector_names"]

    stem, ext = os.path.splitext(save_to) if save_to else (None, ".pdf")
    axes = {}
    for K in K_list:
        curve_K = df.xs(K, level="K").reindex(sectors)
        _, ax = plt.subplots(figsize=get_figsize(height_fraction=0.62))
        band = ((curve_K["sim_lo"].values, curve_K["sim_hi"].values)
                if np.isfinite(curve_K["sim_lo"].values).any() else None)
        _paired_errorbar(
            ax, sectors, curve_K["empirical"].values, curve_K["simulated"].values,
            None, None, z_critical=z_critical, band_sim=band,          # no interval on the data point
            ylabel=rf"$\bar{{G}}_s({K})$", rotate=45,
            sim_label=_ci_label("Simulated", band is not None, "CI"), legend=False)
        if "gap_ok" in curve_K:
            _print_gaps(f"plot_count_curve, K = {K}", data, curve_K.index[~curve_K["gap_ok"].astype(bool)])
        ax.figure.tight_layout()
        # Legend below the rotated tick labels, as in plot_G0.
        _legend_below_xaxis(ax)
        if stem:
            path = f"{stem}_K{K}{ext or '.pdf'}"
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
            ax.figure.savefig(path, format="pdf", bbox_inches="tight")
        axes[K] = ax
    return axes


# ============================================================================
# The search over (alpha, kappa), and what is left of the criterion at its minimum
# ----------------------------------------------------------------------------
# gamma, pi_r, the sector shares and the labour share are matched exactly by the profile
# at every (alpha, kappa), so a figure of their fit would show Monte-Carlo noise only.
# ============================================================================

def search_table(data):
    """
    The local searches of the step, best first: where each one ended (alpha, kappa), its
    loss, and its gap to the best one in percent. Several searches at the same point and
    loss support a global minimum; ends far apart at almost the same loss say that
    (alpha, kappa) is weakly identified. `attrs`: the number of evaluations and of
    pre-test points, and the number of these where the profile failed (infinite loss).
    None when `search_history.npz` is absent.
    """
    history = data.get("search_history")
    if history is None:
        return None
    alpha_names = ["alpha"] if data["n_tau"] == 1 else [f"alpha_{k + 1}" for k in range(data["n_tau"])]
    table = pd.DataFrame(history["local_x"], columns=alpha_names + ["kappa"])
    table["loss"] = history["local_loss"]
    table = table.sort_values("loss", ignore_index=True)
    best_loss = table["loss"].iloc[0]
    table["gap (%)"] = 100 * (table["loss"] / best_loss - 1) if best_loss > 0 else np.nan
    table.attrs.update(evaluations=int(history["evaluations"][0]), n_pretest=len(history["pretest_loss"]),
                       n_failed=int((~np.isfinite(history["pretest_loss"])).sum()))
    return table


def _covariance_ellipse(draws, coverage=0.95, n_points=200):
    """Contour (n_points, 2) of the normal `coverage` region of (B, 2) draws."""
    angle = np.linspace(0, 2 * np.pi, n_points)
    radius = np.sqrt(-2 * np.log(1 - coverage))            # chi2(2) quantile, in closed form
    cholesky = np.linalg.cholesky(np.cov(draws, rowvar=False))
    return draws.mean(axis=0) + radius * np.column_stack([np.cos(angle), np.sin(angle)]) @ cholesky.T


def plot_search(data, save_to=None):
    """
    The two searched parameters. Left: the criterion over the whole box, one dot per
    pre-test point coloured by its loss (log scale; a cross where the profile failed), the
    ends of the local searches (squares) and the estimate (star). Right: the re-estimates
    of (alpha, kappa) in the fake worlds, with their 95% normal region and the estimate:
    a tilted region means that the two elasticities are not pinned down separately. The
    right panel is dropped when the inference has not run. Only for one alpha.
    """
    history = data.get("search_history")
    if history is None or data["n_tau"] != 1:
        print(f"[plot_search] {data['industry']}: no figure "
              + ("(search_history.npz is absent)." if history is None else "(more than one alpha: see search_table)."))
        return None
    pretest, loss = history["pretest_x"], history["pretest_loss"]
    estimate = history["local_x"][np.argmin(history["local_loss"])]
    world_inference = data.get("world_inference")
    fig, axes = plt.subplots(1, 1 if world_inference is None else 2, squeeze=False,
                             figsize=get_figsize(height_fraction=0.5), layout="constrained")

    def _mark_estimate(ax):
        ax.plot(*estimate, "*", color=toulouse_color, markersize=16, markeredgecolor="black",
                markeredgewidth=0.6, linestyle="none", label="Estimate", zorder=4)
        ax.set_xlabel(r"$\alpha$")
        ax.set_ylabel(r"$\kappa$")
        ax.grid(linestyle="dashed", alpha=0.5)
        _despine(ax)

    box_ax = axes[0, 0]
    solved = np.isfinite(loss)
    dots = box_ax.scatter(*pretest[solved].T, c=loss[solved], norm=mpl.colors.LogNorm(), cmap="viridis", s=18)
    box_ax.plot(*pretest[~solved].T, "x", color="0.6", markersize=4, linestyle="none")
    box_ax.plot(*history["local_x"].T, "s", mfc="none", mec="black", markersize=5, linestyle="none",
                label="Local searches", zorder=5)
    _mark_estimate(box_ax)
    fig.colorbar(dots, ax=box_ax, label="Loss")
    if world_inference is not None:
        world_ax = axes[0, 1]
        columns = [world_inference["labels"].index(label) for label in ("alpha[1]", "kappa")]
        draws = world_inference["params"][:, columns]
        world_ax.plot(*draws.T, "o", color=sim_color, alpha=0.35, markersize=4, linestyle="none", label="Fake worlds")
        world_ax.plot(*_covariance_ellipse(draws).T, color=sim_color)
        _mark_estimate(world_ax)
    for ax in axes[0]:
        ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=2,
                  fontsize=fs(11), handletextpad=0.2, columnspacing=1.0)
    if save_to:
        os.makedirs(os.path.dirname(save_to) or ".", exist_ok=True)
        fig.savefig(save_to, format="pdf", bbox_inches="tight")
    return axes[0]


def overidentification_test(data):
    """
    The over-identification test, by parametric bootstrap: the minimised loss on the data
    against the minimised losses of the fake worlds, where the model is true and
    (alpha, kappa) are re-estimated with the same weighting. The p-value is the share of
    worlds with a larger loss, (1 + #)/(1 + B). Unlike the J of `world_weight_summary`,
    the parameters are re-estimated, so the lost degrees of freedom are accounted for.
    One asymmetry: a world runs one local search from the estimate, the data a global one, so
    a world's loss can be slightly too high, hence the p-value slightly too large.
    None without the inputs, or when block 5 is just identified (as many alphas as
    distance coefficients).
    """
    history, world_inference = data.get("search_history"), data.get("world_inference")
    degrees = int(data["n_coef"]) - int(data["n_tau"])
    if history is None or world_inference is None or degrees == 0:
        return None
    world_loss = np.asarray(world_inference["loss"], float)
    loss = float(np.min(history["local_loss"]))
    return pd.Series({"loss": loss, "world_median": np.median(world_loss),
                      "world_q95": np.quantile(world_loss, 0.95),
                      "p_value": (1 + np.sum(world_loss >= loss)) / (1 + world_loss.size),
                      "restrictions": degrees, "n_worlds": world_loss.size}, name=data["industry"])


def plot_overidentification(data, save_to=None):
    """Histogram of the worlds' minimised losses, with the data's (vertical line) and the p-value."""
    test = overidentification_test(data)
    if test is None:
        print(f"[plot_overidentification] {data['industry']}: no test (just identified, or files absent).")
        return None
    fig, ax = plt.subplots(figsize=get_figsize(height_fraction=0.5))
    ax.hist(data["world_inference"]["loss"], bins=30, color=sim_color, alpha=0.6, label="Fake worlds")
    ax.axvline(test["loss"], color=toulouse_color, linewidth=2, label=rf"Data ($p = {test['p_value']:.2f}$)")
    ax.set_xlabel("Minimised loss")
    ax.set_ylabel("Number of worlds")
    ax.legend(frameon=False)
    _despine(ax)
    if save_to:
        os.makedirs(os.path.dirname(save_to) or ".", exist_ok=True)
        fig.savefig(save_to, format="pdf", bbox_inches="tight")
    return ax


# ============================================================================
# Untargeted: where the VALUE of domestic purchases comes from, by distance
# ============================================================================

def purchases_by_distance(data, n_rep=1, seed=20261227, quantiles=WORLD_Q):
    """
    Share of domestic input purchases (all sectors) coming from each distance category of
    block 5: the downstream ZE of the attraction area, then ]0,50], ]50,100] and >100 km.

    Block 5 targets the NUMBER of suppliers by distance and block 4 the purchases from each
    AREA; how an area's purchases are split across its ZE is not targeted. The purchases
    from cell (l, s) are X_ls = sum_r pi_r e_rs (1 - f_rs) rho_lrs, e_rs the share of sector
    s in the buyer's cost: `simulated` is this closed form (the expectation). Data:
    agg_industry_share_s gamma_ls. The intervals are those of `moment_interval`, from the
    purchases by ZE of `moment_intervals.npz`. `attrs["draws"]`: the shares in `n_rep` economies
    of N_hat_s varieties at the estimate, whose mean is the closed form (gate 6e of test_modules.py).
    """
    geometry = sourcing_geometry(data)
    theta_plus = extended_parameters(data, verbose=False)
    downstream = geometry["downstream"] - 1                                          # 0-based ZE
    distance = np.load(data["input_folder"] / "distances.npy")[:data["R"], downstream].min(axis=1)
    category = distance_category(distance, downstream[data["aa_of_ze"]] == np.arange(data["R"]))
    labels = ["Downstream ZE"] + reg_bin_labels(3)

    def _shares(purchases_by_ze):
        purchases = np.bincount(category, weights=purchases_by_ze, minlength=len(labels))
        return purchases / purchases.sum()

    # Data: purchases from every simulated cell, imports excluded
    data_purchases = (data["agg_industry_share"][:, None] * np.where(data["CELL_MASK"], data["emp_gamma_ls"], 0.0)).sum(axis=0)

    # Model: the finite economies, one at a time (memory), then the expectation
    draws = []
    for b in range(n_rep):
        economy = simulate_economy(data, theta_plus, n_rep=1, seed=seed + b, geometry=geometry)
        sales = economy.value["Y_r"][0]                       # total cost is mu Y_r: proportional to pi_r
        purchases = np.zeros(data["R"] + 1)                                          # position 0: imported
        for s in range(data["S"]):
            np.add.at(purchases, economy[s]["winner"].astype(int), economy[s]["exp_val"] * sales)
        draws.append(_shares(purchases[1:]))
    intermediate_share = economy.value["D_total_r"][0] - 1.0
    sector_cost_share = economy.value["theta_total_rs"][0] * intermediate_share       # (S, R_d)
    expected_purchases = np.zeros(data["R"])
    for s, sector in geometry["by_sector"].items():
        expected_purchases[sector["cells"]] += sector["rho"] @ (sales * sector_cost_share[s] * (1.0 - sector["f"]))

    table = pd.DataFrame({"data": _shares(data_purchases), "simulated": _shares(expected_purchases)},
                         index=pd.Index(labels, name="distance"))
    intervals = data.get("moment_intervals")
    if intervals is not None:
        julia_gap = np.abs(_shares(intervals["purchases_estimate"]) - table["simulated"]).max()
        if julia_gap > 1e-6:
            print(f"[purchases_by_distance] {data['industry']}: Julia and Python differ by {julia_gap:.1e} at the estimate.")
        predicted, world = (np.array([_shares(purchases) for purchases in intervals[name]])
                            for name in ("purchases_predicted", "purchases_world"))
        for column, values in moment_interval(predicted, world, table["data"] - table["simulated"], quantiles).items():
            table[column] = values
    table.attrs.update(n_rep=n_rep, draws=np.array(draws))
    return table


def plot_purchases_by_distance(data, table=None, save_to=None):
    """`purchases_by_distance`: data against the model with its 95% confidence interval, in percent."""
    table = purchases_by_distance(data) if table is None else table
    fig, ax = plt.subplots(figsize=get_figsize(height_fraction=0.62))
    percent = r"\%" if mpl.rcParams.get("text.usetex") else "%"
    has_interval = "ci_lo" in table
    _paired_errorbar(ax, list(table.index), 100 * table["data"], 100 * table["simulated"],
                     band_sim=(100 * table["ci_lo"], 100 * table["ci_hi"]) if has_interval else None,
                     ylabel=f"Domestic purchases (in {percent})", xlabel="Distance",
                     sim_label=_ci_label("Simulated", has_interval, "CI"), legend=False)
    if has_interval:
        _print_gaps("plot_purchases_by_distance", data, table.index[~table["gap_ok"]])
    ax.set_ylim(bottom=0)
    _legend_below_xaxis(ax)
    if save_to:
        os.makedirs(os.path.dirname(save_to) or ".", exist_ok=True)
        fig.savefig(save_to, format="pdf", bbox_inches="tight")
    return ax


def _size_regression(cells, n_coef):
    """
    The Poisson regression of block 5 on two outcomes for the same cells: the number of
    suppliers, and the purchases. Within each sector x area group the purchases are rescaled to
    add up to the number of suppliers, so that a group has the same weight in both and the
    difference of the coefficients is the gradient of the average purchases per supplier.

    `cells`: `reg_cell_sample` with columns `n_suppliers` and `purchases`. Returns, in block-5
    order [beta_d ; beta_kappa]: the coefficients of the number, the difference (purchases -
    number) and the standard error of the difference, clustered by ZE. NaN when a coefficient
    is not identified (no supplier in a distance category).
    """
    # Groups that identify something: a supplier, purchases, and two cells
    by_group = cells.groupby("group")
    suppliers, purchases = by_group["n_suppliers"].transform("sum"), by_group["purchases"].transform("sum")
    cells = cells[(suppliers > 0) & (purchases > 0) & (by_group["ze"].transform("size") > 1)]
    terms = ["log_d"] if n_coef == 1 else [f"category_{c}" for c in range(1, n_coef + 1)]
    if n_coef > 1:
        cells = cells.assign(**{f"category_{c}": (cells["bin"] == c).astype(float) for c in range(1, n_coef + 1)})
    terms = terms + ["log_n"]

    # The two outcomes stacked: every effect may differ between them
    stacked = pd.concat([cells.assign(outcome=cells["n_suppliers"].astype(float), is_value=0),
                         cells.assign(outcome=cells["purchases"] * suppliers / purchases, is_value=1)])
    stacked["group_outcome"] = 2 * stacked["group"] + stacked["is_value"]
    differences = [f"{term}_value" for term in terms]
    for term, difference in zip(terms, differences):
        stacked[difference] = stacked[term] * stacked["is_value"]
    if (stacked.loc[stacked["outcome"] > 0, terms[:-1]].abs().sum() == 0).any():
        return (np.full(len(terms), np.nan),) * 3
    fit = pf.fepois(f"outcome ~ {' + '.join(terms + differences)} | group_outcome", data=stacked,
                    vcov={"CRV1": "ze"}, iwls_tol=1e-8)
    coef, se = fit.coef().reindex(terms + differences), fit.se().reindex(terms + differences)
    return coef[terms].to_numpy(float), coef[differences].to_numpy(float), se[differences].to_numpy(float)


def supplier_size_by_distance(data, n_rep=100, seed=20261230, quantiles=WORLD_Q):
    """
    Untargeted: do suppliers close to the downstream ZE sell more to the industry than remote ones?

    Block 5 targets the number of suppliers by distance. The same Poisson regression with the
    purchases as outcome (`_size_regression`: same cells, distance, ln n_ls, sector x area
    effects) gives the gradient of the purchases; the difference is that of the average
    purchases per supplier. In the model a more competitive region wins more varieties but does
    not sell more per variety TO A GIVEN BUYER. The number of buyers per variety does change with
    distance (a supplier next to one buyer often serves that buyer only), so the difference is not
    zero and the data must be compared with `simulated`.

    Data: K_ls and gamma_ls. Model: `n_rep` networks of N_hat_s varieties at the estimate,
    regressed one by one as the data; `simulated` is their mean and `net_lo`, `net_hi` the
    2.5/97.5% quantiles: where the model places ONE network, hence the data. The parameters are
    held at the estimate. One row per distance category and ln n_ls, columns by outcome
    (suppliers, purchases, size), in percent of the reference (100(exp(beta) - 1)).
    """
    n_coef = int(data["n_coef"])
    # The cells of the data regression, without the selection on the data outcome (redone per network)
    cells = reg_cell_sample(data, drop_uninformative_groups=False).reset_index(drop=True)
    s, ze = cells["s"].to_numpy(int), cells["ze"].to_numpy(int)
    cells["purchases"] = np.asarray(data["emp_gamma_ls"], float)[s, ze]
    number, size, size_se = _size_regression(cells, n_coef)

    geometry, theta_plus = sourcing_geometry(data), extended_parameters(data, verbose=False)
    draws = np.full((n_rep, 3, n_coef + 1), np.nan)
    for b in range(n_rep):
        economy = simulate_economy(data, theta_plus, n_rep=1, seed=seed + b, geometry=geometry)
        sales = economy.value["Y_r"][0]
        n_suppliers, network_purchases = np.zeros((2, data["S"], data["R"] + 1))         # ZE 0: imported
        for sector in range(data["S"]):
            winner = economy[sector]["winner"].astype(int)                           # (variety, buyer)
            np.add.at(network_purchases[sector], winner, economy[sector]["exp_val"] * sales)
            won = np.zeros((winner.shape[0], data["R"] + 1), bool)
            won[np.arange(winner.shape[0])[:, None], winner] = True
            n_suppliers[sector] = won.sum(axis=0)
        beta_number, beta_size, _ = _size_regression(
            cells.assign(n_suppliers=n_suppliers[s, ze + 1], purchases=network_purchases[s, ze + 1]), n_coef)
        draws[b] = beta_number, beta_number + beta_size, beta_size

    def _percent(beta):
        return 100 * np.expm1(beta)

    labels = _ame_labels(n_coef)[-(n_coef + 1):]
    usable = np.isfinite(draws).all(axis=(1, 2))
    blocks = {}
    for k, (outcome, beta) in enumerate((("suppliers", number), ("purchases", number + size), ("size", size))):
        lo, hi = np.quantile(draws[usable, k], quantiles, axis=0)
        block = {"data": _percent(beta), "simulated": _percent(draws[usable, k].mean(axis=0)),
                 "net_lo": _percent(lo), "net_hi": _percent(hi)}
        if outcome == "size":
            z_critical = NormalDist().inv_cdf(quantiles[1])
            block["data_lo"], block["data_hi"] = _percent(beta - z_critical * size_se), _percent(beta + z_critical * size_se)
        blocks[outcome] = pd.DataFrame(block, index=pd.Index(labels, name="effect (%)"))
    table = pd.concat(blocks, axis=1)
    table.attrs.update(n_networks=int(usable.sum()), n_rep=n_rep,
                       without_purchases=int(((cells["n_suppliers"] > 0) & (cells["purchases"] <= 0)).sum()),
                       with_suppliers=int((cells["n_suppliers"] > 0).sum()))
    return table


def plot_supplier_size(data, table=None, save_to=None):
    """`supplier_size_by_distance`: average purchases per supplier by distance, relative to the
    downstream ZE of the area, data (95% confidence interval) against the model (95% of the networks)."""
    table = supplier_size_by_distance(data) if table is None else table
    n_coef = int(data["n_coef"])
    size = table["size"].iloc[:n_coef]
    if n_coef > 1:                                             # the reference category, zero by construction
        size = pd.concat([pd.DataFrame(0.0, index=_ame_labels(n_coef)[:1], columns=size.columns), size])
    fig, ax = plt.subplots(figsize=get_figsize(height_fraction=0.62))
    percent = r"\%" if mpl.rcParams.get("text.usetex") else "%"
    has_data_interval = "data_lo" in size
    _paired_errorbar(ax, list(size.index), size["data"].to_numpy(), size["simulated"].to_numpy(),
                     band_emp=(size["data_lo"].to_numpy(), size["data_hi"].to_numpy()) if has_data_interval else None,
                     band_sim=(size["net_lo"].to_numpy(), size["net_hi"].to_numpy()),
                     ylabel=f"Purchases per supplier\ndifference (in {percent})", xlabel="Distance" if n_coef > 1 else "",
                     emp_label=_ci_label("Empirical", has_data_interval, "CI"),
                     sim_label=_ci_label("Simulated", True, "band"), legend=False)
    _legend_below_xaxis(ax)
    if save_to:
        os.makedirs(os.path.dirname(save_to) or ".", exist_ok=True)
        fig.savefig(save_to, format="pdf", bbox_inches="tight")
    return ax


# ============================================================================
# Moment sensitivity -- one-parameter profiles (Catherine et al., Figure D.1)
# ============================================================================


def _moment_block_of(data, i):
    """(block index 0..5, position inside the block) of masked moment `i`."""
    block_edges = np.cumsum([0] + list(data["moment_block_sizes"]))
    block = int(np.searchsorted(block_edges, i, side="right") - 1)
    return block, i - block_edges[block]


def _moment_tex(label):
    if label.startswith("beta_d["):
        # the category goes in math mode: under usetex a text-mode ">" prints as "¿"
        return rf"$\beta_d$ ${label[7:-1].replace('ln d', r'\ln d')}$"
    if label == "beta_kappa":
        return r"$\beta_\kappa$"
    if label.startswith("G0["):
        return rf"$\bar G_s(0)$, {label[3:-1]}"
    return label.replace("_", r"\_")


def _param_tex(label):
    if label == "alpha":
        return r"$\alpha$"
    if label.startswith("alpha"):
        return rf"$\alpha_{{{label.split('_')[-1]}}}$"
    if label == "kappa":
        return r"$\kappa$"
    if label.startswith("N_s["):
        return rf"$N_s$, {label[4:-1]}"
    return label.replace("_", r"\_")


# ============================================================================
# Identification of (alpha, kappa): each sweep with the other elasticity at three values
# ============================================================================

IDENTIFICATION_SETTINGS = ("lower bound", "estimate", "upper bound")
IDENTIFICATION_LINESTYLES = ("dashed", "solid", "dotted")


def _identification(data):
    sens = data.get("sensitivity") or {}
    if not sens.get("identification"):
        raise FileNotFoundError(
            f"no identification profiles in {data['folder']}/{data['inference_step']}/sensitivity/ -- "
            "main.jl writes them after Step 4 (step 4b); for an earlier run, "
            "main_identification_profiles.jl <industry>. Load with parts including 'sensitivity'.")
    return sens["identification"]


def _other_tex(profile, values):
    """'$\\kappa = 0.41$' or, for several alphas, '$\\alpha = (0.2, 0.3)$'."""
    name = r"\kappa" if profile["other_kind"] == "kappa" else r"\alpha"
    values = np.ravel(values)
    shown = f"{values[0]:.3g}" if values.size == 1 else "(" + ", ".join(f"{v:.3g}" for v in values) + ")"
    return rf"${name} = {shown}$"


def identification_data_band(data, i, data_moment, quantiles=WORLD_Q):
    """
    Where the moment of ONE network falls, centred on the data: data + the quantiles of
    beta_world_b - mean_b beta_world_b over the networks of Step 4, drawn at the estimate
    (moment_intervals.npz). The counterpart of the bootstrap band of the data moment in
    Figure D.1 of Coster, di Giovanni and Mejean, for a network observed once. None for a
    moment outside block 5, or without the file.
    """
    intervals = data.get("moment_intervals")
    block, position = _moment_block_of(data, i)
    if intervals is None or block != 4 or "beta_world" not in intervals:
        return None
    draws = np.asarray(intervals["beta_world"], float)[:, position]
    draws = draws[np.isfinite(draws)]
    if draws.size < 2:
        return None
    return tuple(data_moment + np.quantile(draws - draws.mean(), quantiles))


def _crossing(grid, curve, target, estimate):
    """The swept value where the curve meets `target` (linear interpolation), the crossing
    nearest the estimate; NaN if the curve does not reach it inside the grid."""
    ok = np.isfinite(curve)
    grid, gap = grid[ok], curve[ok] - target
    crossings = [grid[k] - gap[k] * (grid[k + 1] - grid[k]) / (gap[k + 1] - gap[k])
                 for k in range(gap.size - 1) if gap[k] * gap[k + 1] <= 0 and gap[k + 1] != gap[k]]
    return min(crossings, key=lambda v: abs(v - estimate)) if crossings else np.nan


def identification_profile_table(data):
    """
    One row per (swept elasticity, target moment, value of the other elasticity):

    * `other`: the value of the other elasticity (bounds of its Step-4 interval, estimate);
    * `slope`: d moment / d swept elasticity at the estimate (central difference on the grid);
    * `monotone`: share of the grid steps with the sign of that slope;
    * `fits_data_at`: the swept value where the curve meets the data moment (NaN outside the grid);
    * `shift`: fits_data_at minus its value with the other at the estimate -- how far the
      other elasticity, over its interval, moves the value that fits the data;
    * `shift_share`: that shift over the width of the swept elasticity's own Step-4
      interval (read from the other file). Small shares: the cross effect is negligible
      against the precision of the elasticity.
    """
    identification = _identification(data)
    own_interval = {}
    for label, profile in identification.items():                 # bounds of the OTHER, by name
        other_values = np.asarray(profile["other_values"], float)
        if profile["other_kind"] == "kappa":
            own_interval["kappa"] = (other_values[0, 0], other_values[2, 0])
        elif other_values.shape[1] == 1:
            own_interval["alpha"] = (other_values[0, 0], other_values[2, 0])
    rows = []
    for label, profile in identification.items():
        grid = np.asarray(profile["grid"], float)
        estimate_position = int(np.argmin(np.abs(grid - profile["estimate"])))
        curves = np.asarray(profile["m_est"], float)
        converged = np.asarray(profile["converged"], float) > 0
        interval = own_interval.get("kappa" if label == "kappa" else "alpha" if label.startswith("alpha") else None)
        width = interval[1] - interval[0] if interval else np.nan
        for i in profile["targets"]:
            data_moment = float(np.asarray(profile["data"], float)[i])
            fits = []
            for o, setting in enumerate(IDENTIFICATION_SETTINGS):
                curve = np.where(converged[o], curves[o, :, i], np.nan)
                slope = ((curve[estimate_position + 1] - curve[estimate_position - 1])
                         / (grid[estimate_position + 1] - grid[estimate_position - 1])
                         if 0 < estimate_position < grid.size - 1 else np.nan)
                steps = np.diff(curve[np.isfinite(curve)])
                fits.append(_crossing(grid, curve, data_moment, profile["estimate"]))
                rows.append({"parameter": label, "moment": data["moment_labels"][i], "setting": setting,
                             "other": np.ravel(profile["other_values"][o]).round(4).tolist(),
                             "slope": slope,
                             "monotone": (np.mean(np.sign(steps) == np.sign(slope))
                                          if steps.size and np.isfinite(slope) else np.nan),
                             "fits_data_at": fits[-1]})
            for row, fit in zip(rows[-3:], fits):
                row["shift"] = fit - fits[1]
                row["shift_share"] = (fit - fits[1]) / width if width > 0 else np.nan
    return pd.DataFrame(rows).set_index(["parameter", "moment", "setting"])


def plot_identification_profiles(data, save_to=None, quantiles=WORLD_Q):
    """
    Figure D.1 of Coster, di Giovanni and Mejean, with the cross effects: one figure per
    (swept elasticity, target moment). The moment predicted by the model (estimation draws,
    T and the aggregates re-profiled, N_hat_s re-calibrated at each point) against the swept
    elasticity, with the other elasticity at the lower bound of its Step-4 interval (dashed),
    at its estimate (solid) and at its upper bound (dotted). Brown line: the data moment; brown
    band: where the moment of one network drawn at the estimate falls, centred on the data
    (`identification_data_band`); dotted vertical line: the estimate.

    Monotone curves identify the elasticity given the other; curves close to one another say
    that the other elasticity, within its interval, hardly moves the moment. The width of the
    band over the slope is the precision the moment gives. `save_to` is a stem: the elasticity
    and the moment are appended. Returns {(parameter, moment): axis}.
    """
    identification = _identification(data)
    labels = data["moment_labels"]
    stem, ext = os.path.splitext(save_to) if save_to else (None, ".pdf")
    axes = {}
    for label, profile in identification.items():
        grid = np.asarray(profile["grid"], float)
        curves = np.asarray(profile["m_est"], float)
        converged = np.asarray(profile["converged"], float) > 0
        for i in profile["targets"]:
            fig, ax = plt.subplots(figsize=get_figsize(height_fraction=0.62))
            data_moment = float(np.asarray(profile["data"], float)[i])
            band = identification_data_band(data, i, data_moment, quantiles)
            if band is not None:
                ax.axhspan(band[0], band[1], color=reference_color, alpha=0.15, linewidth=0,
                           label=f"Data ({int(round(100 * (quantiles[1] - quantiles[0])))}\\% of one network)")
            ax.axhline(data_moment, color=reference_color, linewidth=1.3,
                       label=None if band is not None else "Data")
            for o, (setting, linestyle) in enumerate(zip(IDENTIFICATION_SETTINGS, IDENTIFICATION_LINESTYLES)):
                ok = converged[o] & np.isfinite(curves[o, :, i])
                ax.plot(grid[ok], curves[o, ok, i], color=sim_color, linestyle=linestyle,
                        linewidth=1.6 if o == 1 else 1.2, marker="o" if o == 1 else None, markersize=3,
                        label=_other_tex(profile, profile["other_values"][o]))
            ax.axvline(profile["estimate"], color="black", linewidth=0.6, linestyle="dotted")
            ax.set_xlabel(_param_tex(label))
            ax.set_ylabel(_moment_tex(labels[i]))
            ax.grid(axis="y", linestyle="dashed", alpha=0.4)
            _despine(ax)
            _legend_below_xaxis(ax, ncol=2)
            if stem:
                tag = "_".join(re.sub(r"[^A-Za-z0-9]+", "_", part).strip("_") for part in (label, labels[i]))
                path = f"{stem}_{tag}{ext or '.pdf'}"
                os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
                fig.savefig(path, format="pdf", bbox_inches="tight")
            axes[(label, labels[i])] = ax
    return axes


# ---------------------------------------------------------------------------
# The fake-world weighting of block 5 (Step 2)
# ---------------------------------------------------------------------------

def plot_world_covariance(data, figsize=None, save_to=None):
    """
    Omega_world = Cov(beta_world - beta_sim) over the Step-2 fake worlds, as a covariance
    (left, annotated) and a correlation (right). This is the whole weighting of the
    estimator: W_world = inv(Omega_world) on block 5, gamma and G being matched exactly.
    """
    from matplotlib.colors import TwoSlopeNorm
    Omega_world = data.get("Omega_world")
    if Omega_world is None:
        raise FileNotFoundError(f"no step2/Omega_world.npy under {data['folder']}")
    labels = reg_bin_labels(data["n_coef"], with_kappa=True)
    sd_diagonal = np.sqrt(np.clip(np.diag(Omega_world), 1e-300, None))
    correlation = Omega_world / np.outer(sd_diagonal, sd_diagonal)
    n_coefficients = Omega_world.shape[0]
    fig, panel_axes = plt.subplots(1, 2, figsize=figsize or get_figsize(height_fraction=0.5))
    color_limit = np.abs(Omega_world).max() or 1.0
    for panel_ax, matrix, norm, number_format in ((panel_axes[0], Omega_world, TwoSlopeNorm(vmin=-color_limit, vcenter=0, vmax=color_limit), "{:.2g}"),
                            (panel_axes[1], correlation, TwoSlopeNorm(vmin=-1, vcenter=0, vmax=1), "{:.2f}")):
        panel_ax.matshow(matrix, cmap="RdBu_r", norm=norm)
        for i in range(n_coefficients):
            for j in range(n_coefficients):
                panel_ax.text(j, i, number_format.format(matrix[i, j]), ha="center", va="center", fontsize=fs(8))
        panel_ax.set_xticks(range(n_coefficients)); panel_ax.set_xticklabels(labels, rotation=45, ha="left", fontsize=fs(9))
        panel_ax.set_yticks(range(n_coefficients)); panel_ax.set_yticklabels(labels, fontsize=fs(9))
    panel_axes[0].set_xlabel(r"$\tilde\Omega$ (covariance)")
    panel_axes[1].set_xlabel("correlation")
    fig.tight_layout()
    if save_to:
        os.makedirs(os.path.dirname(save_to) or ".", exist_ok=True)
        fig.savefig(save_to, format="pdf", bbox_inches="tight")
    return panel_axes


def world_weight_summary(data):
    """
    `reg_coef_world_table` plus the global reading: J = e_data' W e_data at this step's
    simulated moments, against the distribution of e_b' W e_b over the world residuals.
    The worlds are drawn at theta_hat_1 and NOT re-estimated, so this is a reading of
    the fit at fixed parameters, not Hansen's J (which would re-estimate (alpha, kappa)
    in each world and lose N_TAU + 1 degrees of freedom). With as many block-5 entries as (alpha, kappa) the system
    is exactly identified, so J is ~0 at theta_hat_2 by construction and carries no test.
    """
    world_table = reg_coef_world_table(data)
    if world_table is None:
        return None
    n_regression = len(world_table)
    exact = n_regression == data["n_tau"] + 1
    print(f"{data['industry']} (mu = {data['mu']}): {world_table.attrs['n_worlds']} usable worlds; "
          f"J = {world_table.attrs['J']:.3g}, share of worlds with a larger quadratic form "
          f"{world_table.attrs['J_pvalue']:.3f}"
          + ("  [exactly identified: no over-identification test]" if exact else ""))
    return world_table


# ---------------------------------------------------------------------------
# How far can the true elasticities be from the estimate? (truth_test.jl)
# ---------------------------------------------------------------------------
def load_truth_test(industry, base="..", relax_n_lo=True, regression="ppml"):
    """
    The output of `main_truth_test.jl`: `points` (one row per imposed value, with its p-value),
    `intervals` (one row per elasticity) and `outcomes` (the counterfactual outcomes that every
    imposed value implies, by regime and downstream zone). None when the test is not computed yet.
    """
    folder = reporting_folder(industry, base=base, relax_n_lo=relax_n_lo, regression=regression) / "step3" / "truth_test"
    if not (folder / "truth_test_points.csv").exists():
        return None
    return {name: pd.read_csv(folder / f"truth_test_{name}.csv") for name in ("points", "intervals", "outcomes")}


def truth_test_curve(truth_test, parameter):
    """The p-values along one elasticity, the estimate included (p = 1 by construction)."""
    estimate = truth_test["intervals"].set_index("parameter").loc[parameter, "estimate"]
    curve = truth_test["points"].query("parameter in [@parameter, 'estimate']")
    return curve.assign(value=curve["value"].fillna(estimate)).dropna(subset=["p_value"]).sort_values("value")


def truth_interval_table(truth_test, data=None):
    """
    The confidence interval of each elasticity (`lower`, `upper`), next to the 2.5--97.5% range of
    its re-estimates in the Step-4 worlds when `data` (`load_granular_data(..., mu=2)`) is given.
    `lower_beyond_grid`, `upper_beyond_grid`: no imposed value is rejected on that side, the bound
    is farther.
    """
    table = truth_test["intervals"].set_index("parameter")
    table = table.assign(lower_beyond_grid=table["lower_status"].eq("beyond_grid"),
                         upper_beyond_grid=table["upper_status"].eq("beyond_grid"))
    table = table[["estimate", "lower", "upper", "lower_beyond_grid", "upper_beyond_grid"]]
    worlds = world_param_table(data, select=_is_trade_param) if data is not None else None
    if worlds is None:
        return table
    # Step 4 labels the elasticities alpha[1], ..., alpha[K], kappa; the test alpha (or alpha_1, ...), kappa: same order.
    worlds = worlds.set_axis(table.index)
    return table.join(worlds[["q_lo", "q_hi"]].rename(columns={"q_lo": "worlds_lower", "q_hi": "worlds_upper"}))


def plot_truth_test(truth_test, data=None, save_to=None):
    """
    One figure per elasticity: the p-value of every imposed value. The values under the dashed line
    are rejected and the shaded range is the confidence interval. With `data`, the bar at the top is
    the 2.5--97.5% range of the re-estimates in the Step-4 worlds.

    Separate figures, in the form of the other paper figures (`plot_G0`, `plot_count_curve`): full
    document width, dashed horizontal grid, legend below the x-axis, no title; the paper sets them in
    a tabular, elasticities in rows and industries in columns. `save_to` is a path with a
    `{parameter}` field, filled with the elasticity's label (`alpha`, `kappa`, ...). Returns the axes,
    by elasticity.
    """
    intervals = truth_interval_table(truth_test, data)
    level = truth_test["intervals"]["level"].iloc[0]
    axes_by_parameter = {}
    for interval in intervals.itertuples():
        curve = truth_test_curve(truth_test, interval.Index)
        fig, ax = plt.subplots(figsize=get_figsize(height_fraction=0.62))
        ax.axvspan(interval.lower, interval.upper, color=sim_color, alpha=0.15, linewidth=0,
                   label=f"Not rejected at {100 * level:.0f}{pct()}")
        ax.plot(curve["value"], curve["p_value"], color=sim_color, marker="o", markersize=5, linewidth=1.4)
        if "worlds_lower" in intervals:
            ax.hlines(1.06, interval.worlds_lower, interval.worlds_upper, color="black", linewidth=2.5,
                      label="Re-estimates (Step 4)")
        ax.axhline(level, color="red", linewidth=1.0, linestyle="dashed")
        ax.axvline(interval.estimate, color="black", linewidth=0.8)
        ax.set_ylim(0, 1.12)
        ax.set_xlabel(_param_tex(interval.Index))
        ax.set_ylabel(r"$p$-value")
        ax.grid(axis="y", linestyle="dashed", alpha=0.5)
        _despine(ax)
        _legend_below_xaxis(ax)
        if save_to:
            _save_truth_figure(fig, save_to.format(parameter=interval.Index))
        axes_by_parameter[interval.Index] = ax
    return axes_by_parameter


def truth_test_networks(truth_test, industry, parameter, base="..", relax_n_lo=True, regression="ppml"):
    """
    The networks simulated at every value v imposed on one elasticity, summarised by the estimate
    that each of them would give: v + delta_b. delta_b is the weighted least squares response of the
    elasticity to the network's gap e_b on block 5, the other elasticities adjusting (the linear
    approximation of `truth_test.jl`; (delta_b / s.e.)^2 = LR_b away from the bounds of the search).

    One row per network: `value` (v), `p_value`, `estimate` (v + delta_b) and `far` (the network
    loses at least as much fit as the observed one, LR_b(v) >= LR(v)). Excluded networks are dropped.
    """
    run_folder = reporting_folder(industry, base=base, relax_n_lo=relax_n_lo, regression=regression)
    draws = np.load(run_folder / "step3" / "truth_test" / "truth_test_draws.npz")
    W = np.load(run_folder / "step2" / "W_world.npy")
    position = truth_test["intervals"]["parameter"].tolist().index(parameter)

    networks = []
    points = truth_test["points"].query("parameter == @parameter").dropna(subset=["p_value", "LR"])
    for point in points.itertuples():
        G, LR_networks = draws["derivatives"][point.Index], draws["LR_networks"][point.Index]
        usable = np.isfinite(LR_networks)
        gaps = draws["e_networks"][point.Index][usable]
        delta = np.linalg.solve(G.T @ W @ G, G.T @ W @ gaps.T)[position]
        networks.append(pd.DataFrame({"value": point.value, "p_value": point.p_value,
                                      "estimate": point.value + delta, "far": LR_networks[usable] >= point.LR}))
    return pd.concat(networks, ignore_index=True)


def plot_truth_test_networks(truth_test, industry, base="..", relax_n_lo=True, regression="ppml", save_to=None):
    """
    One figure per elasticity: how the confidence interval is built, on the data.

    Top: for every value v, the distribution of the estimates over the networks simulated at v,
    around the diagonal (its width is the granular noise at v). Dashed line: the observed network.
    Dark part: the networks at least as far from v as the observed one. Bottom: their share p(v).
    Simulated networks in blue, observed network in brown; filled: values not rejected, outlined:
    rejected values. Shaded range: the interval. `save_to` has a `{parameter}` field.
    Returns the two axes, by elasticity.
    """
    axes_by_parameter = {}
    for interval in truth_test["intervals"].itertuples():
        networks = truth_test_networks(truth_test, industry, interval.parameter, base, relax_n_lo, regression)
        curve = truth_test_curve(truth_test, interval.parameter)
        symbol = _param_tex(interval.parameter)
        fig, (ax, ax_p) = plt.subplots(2, 1, sharex=True, figsize=get_figsize(height_fraction=0.85),
                                       gridspec_kw={"height_ratios": [3, 1], "hspace": 0.08})
        for axis in (ax, ax_p):
            axis.axvspan(interval.lower, interval.upper, color=sim_color, alpha=0.10, linewidth=0)
            axis.axvline(interval.estimate, color="black", linewidth=0.6, linestyle="dotted")
            _despine(axis)

        # The networks simulated at each value.
        values = np.sort(networks["value"].unique())
        width = 0.85 * np.diff(values).min()
        for value, group in networks.groupby("value"):
            not_rejected = group["p_value"].iloc[0] >= interval.level
            grid = np.linspace(group["estimate"].min(), group["estimate"].max(), 200)
            density = gaussian_kde(group["estimate"])(grid)
            right_edge = value + width * density / density.max()
            if not_rejected:
                ax.fill_betweenx(grid, value, right_edge, color=sim_color, alpha=0.35, linewidth=0)
            else:
                ax.fill_betweenx(grid, value, right_edge, facecolor="none", edgecolor=sim_color, linewidth=0.8)
            if group["far"].any():
                observed_distance = group.loc[group["far"], "estimate"].sub(value).abs().min()
                ax.fill_betweenx(grid, value, right_edge, where=np.abs(grid - value) >= observed_distance,
                                 color=sim_color, linewidth=0)
        ax.plot(values, values, color="black", linewidth=1.0)
        ax.axhline(interval.estimate, color=reference_color, linewidth=1.3, linestyle="dashed")
        ax.annotate("Observed network", (1, interval.estimate), xycoords=("axes fraction", "data"), xytext=(0, -4),
                    textcoords="offset points", color=reference_color, ha="right", va="top", fontsize=14)
        ax.set_ylabel(f"Estimate of {symbol} by network")

        # The share of networks at least as far as the observed one.
        fill_colors = [sim_color if p_value >= interval.level else "white" for p_value in curve["p_value"]]
        ax_p.plot(curve["value"], curve["p_value"], color="black", linewidth=1.0, zorder=1)
        ax_p.scatter(curve["value"], curve["p_value"], facecolor=fill_colors, edgecolor=sim_color, s=18, zorder=2)
        ax_p.axhline(interval.level, color="grey", linewidth=0.9, linestyle="dashed")
        ax_p.set(xlabel=f"True value $v$ of {symbol}", ylabel="$p(v)$", ylim=(0, 1.08))
        fig.align_ylabels()
        if save_to:
            _save_truth_figure(fig, save_to.format(parameter=interval.parameter))
        axes_by_parameter[interval.parameter] = (ax, ax_p)
    return axes_by_parameter


TRUTH_REGIME_NAMES = {"estimate": "Both forces", "equal_T": "Equal comparative advantage",
                      "no_trade_cost": "No trade cost"}
TRUTH_OUTCOME_NAMES = {"amplification": r"Amplification $D_r - 1$", "distance_km": "Sourcing distance (km)",
                       "local_share_100km": "Local share, 100 km (%)",
                       "local_share_200km": "Local share, 200 km (%)"}
TRUTH_OUTCOME_SCALE = {"amplification": 1, "distance_km": 1, "local_share_100km": 100, "local_share_200km": 100}
TRUTH_REGIME_COLORS = {"estimate": sim_color, "equal_T": CF_COLORS["Equal comparative advantage"],
                       "no_trade_cost": CF_COLORS["No trade cost"]}


def outcome_range_over_truths(truth_test):
    """
    What the error on the elasticities does to the counterfactuals: for every regime, outcome
    and downstream zone, the value at the estimate and its range over the imposed values
    that are not rejected. `change` is the difference with the estimated regime computed
    candidate by candidate, since both regimes then share the same elasticities. The range
    covers candidates that move one elasticity at a time.
    """
    level = truth_test["intervals"]["level"].iloc[0]
    outcomes = truth_test["outcomes"]
    kept = outcomes[(outcomes["p_value"] >= level) | (outcomes["parameter"] == "estimate")]
    candidate = ["parameter", "deviation_pct", "outcome", "buyer"]
    both_forces = kept.loc[kept["regime"] == "estimate", candidate + ["value"]]
    kept = kept.merge(both_forces.rename(columns={"value": "both_forces"}), on=candidate)
    kept["change"] = kept["value"] - kept["both_forces"]
    keys = ["outcome", "regime", "buyer"]
    ranges = kept.groupby(keys, sort=False)[["value", "change"]].agg(["min", "max"])
    ranges.columns = [f"{column}_{bound}" for column, bound in ranges.columns]
    at_estimate = kept[kept["parameter"] == "estimate"].set_index(keys)[["value", "change"]]
    return at_estimate.join(ranges)[["value", "value_min", "value_max", "change", "change_min", "change_max"]]


def _save_truth_figure(fig, save_to):
    if save_to:
        os.makedirs(os.path.dirname(save_to) or ".", exist_ok=True)
        fig.savefig(save_to, bbox_inches="tight")


def plot_outcome_curves(truth_test, outcomes=("amplification", "distance_km", "local_share_200km"),
                        regime="estimate", buyer="average", save_to=None):
    """
    What each imposed value implies for the counterfactuals: one row per outcome, one column
    per elasticity, against the deviation from the estimate. Filled dots are the candidates
    that are not rejected, hollow red ones those that are. A flat curve means that the error
    on this elasticity does not matter for this outcome.
    """
    level = truth_test["intervals"]["level"].iloc[0]
    parameters = truth_test["intervals"]["parameter"].tolist()
    table = truth_test["outcomes"].query("regime == @regime and buyer == @buyer")
    fig_width, _ = get_figsize()
    fig, panel_axes = plt.subplots(len(outcomes), len(parameters), squeeze=False, sharex="col", sharey="row",
                                   figsize=(1.5 * fig_width, 0.4 + 1.9 * len(outcomes)))
    for row_axes, outcome in zip(panel_axes, outcomes):
        values = table[table["outcome"] == outcome].assign(value=lambda t: t["value"] * TRUTH_OUTCOME_SCALE[outcome])
        at_estimate = values.loc[values["parameter"] == "estimate", "value"].item()
        for panel_ax, parameter in zip(row_axes, parameters):
            curve = values[values["parameter"].isin([parameter, "estimate"])].sort_values("deviation_pct")
            rejected = curve[(curve["p_value"] < level) & (curve["parameter"] != "estimate")]
            kept = curve.drop(index=rejected.index)
            panel_ax.axhline(at_estimate, color="0.6", linewidth=0.8)
            panel_ax.plot(curve["deviation_pct"], curve["value"], color=sim_color, linewidth=1.2, alpha=0.6)
            panel_ax.plot(kept["deviation_pct"], kept["value"], "o", color=sim_color, markersize=4)
            panel_ax.plot(rejected["deviation_pct"], rejected["value"], "o", markerfacecolor="white",
                          markeredgecolor="red", markersize=4)
            panel_ax.plot(0, at_estimate, "o", color="black", markersize=5, zorder=3)
            panel_ax.grid(linestyle="dashed", alpha=0.4)
            _despine(panel_ax)
        # The axis spans at least 10% of the estimate on each side, so that a flat curve looks flat.
        lowest, highest = values["value"].min(), values["value"].max()
        margin = 0.05 * (highest - lowest)
        row_axes[0].set_ylim(min(lowest - margin, 0.9 * at_estimate), max(highest + margin, 1.1 * at_estimate))
        row_axes[0].set_ylabel(TRUTH_OUTCOME_NAMES[outcome].replace(", ", ",\n").replace("%", pct()), fontsize=fs(10))
    for panel_ax, parameter in zip(panel_axes[0], parameters):
        panel_ax.set_title(_param_tex(parameter))
    for panel_ax in panel_axes[-1]:
        panel_ax.set_xlabel(f"Deviation ({pct()})")
    fig.tight_layout()
    _save_truth_figure(fig, save_to)
    return panel_axes


def plot_outcome_by_zone(truth_test, outcome="local_share_200km", save_to=None):
    """
    One row per downstream zone, and their average at the top. Left panel: the outcome in the
    estimated regime. Other panels: its change when comparative advantage is equalised or trade
    costs removed. Dot: at the estimate. Bar: range over the imposed values not rejected. In
    the right panels, a bar on one side of zero means that the sign of the effect is robust.
    """
    ranges = outcome_range_over_truths(truth_test).xs(outcome, level="outcome") * TRUTH_OUTCOME_SCALE[outcome]
    order = ranges.xs("estimate", level="regime")["value"].drop("average").sort_values().index
    order = [*order, "average"]
    rows = np.arange(len(order), dtype=float)
    rows[-1] += 0.5
    regimes = [regime for regime in TRUTH_REGIME_NAMES if regime in ranges.index.get_level_values("regime")]
    fig_width, _ = get_figsize()
    fig, panel_axes = plt.subplots(1, len(regimes), sharey=True, squeeze=False,
                                   figsize=(1.5 * fig_width, 1.4 + 0.26 * len(order)))
    for panel_ax, regime in zip(panel_axes[0], regimes):
        column = "value" if regime == "estimate" else "change"
        zones = ranges.xs(regime, level="regime").loc[order]
        panel_ax.hlines(rows, zones[f"{column}_min"], zones[f"{column}_max"], color=TRUTH_REGIME_COLORS[regime],
                        alpha=0.5, linewidth=5)
        panel_ax.plot(zones[column], rows, "o", color="black", markersize=4)
        if regime != "estimate":
            panel_ax.axvline(0, color="black", linewidth=0.8)
        panel_ax.axhline(rows[-1] - 0.75, color="0.6", linewidth=0.8)
        panel_ax.set_title(TRUTH_REGIME_NAMES[regime], fontsize=fs(11))
        panel_ax.set_xlabel("Level" if regime == "estimate" else "Change")
        panel_ax.grid(axis="x", linestyle="dashed", alpha=0.4)
        _despine(panel_ax)
    escape = "\\&" if mpl.rcParams["text.usetex"] else "&"
    panel_axes[0, 0].set_yticks(rows)
    panel_axes[0, 0].set_yticklabels([str(zone).replace("&", escape) for zone in order[:-1]] + ["Average"])
    fig.suptitle(TRUTH_OUTCOME_NAMES[outcome].replace("%", pct()), fontsize=fs(12))
    fig.tight_layout()
    _save_truth_figure(fig, save_to)
    return panel_axes[0]
