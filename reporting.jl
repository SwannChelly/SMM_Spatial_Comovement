##### reporting.jl — stage reports, run summaries, granular diagnostics, post-hoc economy #####

using Printf
using Dates

##################### Stage report (fit.png + report.txt) ###################

"""
    plot_targeted_fit(granular) -> plot

The two blocks the profile does not match by construction, data against model. Left: the
regression block (β_d by distance category, β_κ), the model being the mean over the networks
with ± 1.96 sd across them. Right: Ḡ_s(0), the share of French cells without a supplier, with
N̂_s (starred when it sits on a bound). `granular` is the output of `granular_report`.
"""
function plot_targeted_fit(granular)
    data_color, model_color = RGB(132/255, 46/255, 27/255), RGB(0.247, 0.404, 0.667)
    function paired_points(labels, data_values, model_values; band = nothing, title = "")
        positions = 1:length(labels)
        figure = scatter(positions .- 0.1, data_values; color = data_color, label = "Data", title = title,
                         xticks = (positions, labels), xlims = (0.5, length(labels) + 0.5), xrotation = 45,
                         grid = true, gridstyle = :dash)
        scatter!(figure, positions .+ 0.1, model_values; yerror = band, color = model_color, markershape = :diamond, label = "Model")
        return figure
    end
    fig_regression = paired_points(REG_COEF_LABELS, reg_coef, granular.reg_coef; band = 1.96 .* granular.reg_sd,
                                   title = "Regression of the number of suppliers")
    REGRESSION_PPML || title!(fig_regression, "Cloglog of the presence of suppliers")
    hline!(fig_regression, [0.0]; color = :black, ls = :dash, label = "")
    sector_labels = [string(SECTOR_NAMES[s], " (", granular.N_hat[s], granular.clamped[s] == :none ? "" : "*", ")") for s in 1:S]
    fig_count = paired_points(sector_labels, G_TARGET, granular.G0; title = "Cells without a supplier (N̂)")
    return plot(fig_regression, fig_count; layout = (1, 2), size = (1200, 500), margin = 8Plots.mm)
end

"""
    calibration_gaps(simulated) -> Vector of (name, gap)

Largest |simulated − data| of each block the profile matches exactly: labour share, sector
shares, π_r, and γ_{s,a} with the import shares. The first three are zero up to rounding; γ
keeps the simulation noise of the realised prices.
"""
calibration_gaps(simulated) = [
    ("labour share", abs(simulated[1][1] - agg_labor_share)),
    ("sector shares", maximum(abs, simulated[2] .- agg_industry_share)),
    ("π_r", maximum(abs, simulated[3] .- emp_pi_r)),
    ("γ_{s,a}", maximum(abs, simulated[4] .- EMP_GAMMA_T))]

"""
    generate_report(folder, params; variable="", weight_matrix=nothing, moment_blocks=nothing)

Writes `fit.png` (`plot_targeted_fit`), `pi_r.npy`, `productivity.npy` and `report.txt`
(block 5 against the data, Ḡ_s(0) with N̂_s and its clamps, the foreign suppliers, and one
line per block matched by the profile, `calibration_gaps`). The score is the
criterion of the stage: `weight_matrix` (nothing: the identity) on `moment_blocks` (nothing: all).
"""
function generate_report(folder::String, params::Vector{Float64}; variable::String = "",
                         weight_matrix::Union{Nothing, AbstractMatrix} = nothing,
                         moment_blocks::Union{Nothing, Vector{Int}} = nothing)
    mkpath(folder)
    loss, simulated = full_SMM(params; W_override = weight_matrix, moment_blocks = moment_blocks)
    npzwrite(joinpath(folder, "pi_r.npy"), simulated[3])
    npzwrite(joinpath(folder, "productivity.npy"), unpack_params(params)[3])

    granular = try granular_report(params) catch e; @warn "granular section skipped: $e"; nothing end
    try
        granular === nothing || savefig(plot_targeted_fit(granular), joinpath(folder, "fit.png"))
    catch e
        @warn "fit.png skipped: $e"             # a figure never blocks the estimation
    end
    open(joinpath(folder, "report.txt"), "w") do io
        println(io, "Date: $(Dates.format(now(), "yyyy-mm-dd HH:MM"))")
        println(io, "Optimisation: $(isempty(variable) ? "All" : variable)")
        println(io, "Score: $(loss[1])   (criterion minimised, blocks $(moment_blocks === nothing ? "1-6" : join(moment_blocks, ", ")))")
        println(io, "α = $(round.(params[alpha_range()], digits = 4))   κ = $(round(unpack_kappa(params), digits = 4))\n")
        println(io, ">> Blocks matched by the profile, largest |simulated - data|:")
        for (name, gap) in calibration_gaps(simulated)
            @printf(io, "%-14s %.2e\n", name, gap)
        end
        print(io, foreign_supplier_table(params, simulated[4]))
        println(io, "\n>> Block 5 — cell-level $(REGRESSION_PPML ? "Poisson regression of the number of suppliers" : "cloglog"):")
        for (i, lab) in enumerate(REG_COEF_LABELS)
            @printf(io, "%-10s Empirical: %8.3f | Simulated: %8.3f\n", lab, reg_coef[i], simulated[5][i])
        end
        println(io, "\n>> Count moment Ḡ_s(0) and the profiled variety count:")
        @printf(io, "%-10s %9s %9s %6s %6s %6s %6s %9s\n", "sector", "G0 data", "G0 model",
                "N_LO", "N̂_s", "N_HI", "clamp", "N_count")
        for s in 1:S
            @printf(io, "%-10s %9.4f %9.4f %6d %6s %6s %6s %9s\n", SECTOR_NAMES[s], G_TARGET[s], simulated[6][s],
                    granular === nothing ? N_LO[s] : granular.N_lo[s], granular === nothing ? "-" : string(granular.N_hat[s]),
                    granular === nothing ? string(N_HI[s]) : string(granular.N_hi[s]),
                    granular === nothing ? "-" : string(granular.clamped[s]),
                    granular === nothing ? "-" : @sprintf("%.1f", granular.N_count[s]))
        end
        println(io, "\n  clamp :lo/:hi = the variety count sits on a bound (a rejection signal, not a nuisance).")
        println(io, "  N_count = N_supplier_s / Σ_l q̂_ls is the independent second route to N_s.")
        println(io, "  N_HI = N^obs_s / q_s, q_s the share of varieties won by France (N^obs_s without imports).")
    end
end

##################### Run summaries ###################

# The numbered stage folders of an epoch (those holding a best_params.npy) and the
# epoch folders of a step, each as (number, path) in increasing order.
_numbered_dirs(folder) = sort([(n, joinpath(folder, d)) for d in readdir(folder)
                               for n in (tryparse(Int, d),) if n !== nothing &&
                               isfile(joinpath(folder, d, "best_params.npy"))], by = first)
_epoch_dirs(folder) = sort([(n, joinpath(folder, d)) for d in readdir(folder) if startswith(d, "epoch_")
                            for n in (tryparse(Int, replace(d, "epoch_" => "")),) if n !== nothing], by = first)

"""
    all_stage_folders(step_folder, max_loop=nothing) -> stage "0" then every epoch's stages, in order
"""
function all_stage_folders(step_folder::String, max_loop = nothing)
    out = String[]
    isfile(joinpath(step_folder, "0", "best_params.npy")) && push!(out, joinpath(step_folder, "0"))
    for (n, ep) in _epoch_dirs(step_folder)
        (max_loop === nothing || n <= max_loop) || continue
        append!(out, last.(_numbered_dirs(ep)))
    end
    return out
end

"""
    clear_stage_folders(step_folder)

Deletes the stage folders (`0/`, `epoch_k/`) a previous run left in `step_folder`; its
other files are kept. A previous version wrote a varying number of stages: a longer previous
run would otherwise leave stages that `run_reporting` reads as the last ones.
"""
function clear_stage_folders(step_folder::String)
    isdir(step_folder) || return nothing
    for name in readdir(step_folder)
        folder = joinpath(step_folder, name)
        isdir(folder) && occursin(r"^(0|epoch_\d+)$", name) && rm(folder; recursive = true)
    end
    return nothing
end

"""
    run_reporting(step_folder, max_loop=nothing; weight_matrix=nothing, moment_blocks=nothing)

Evaluates every stage of a step at its own parameters and writes
`best_simulated_moments.npy` (unmasked blocks 1–6 stacked, one column per stage),
`moment_blocks.txt` (the names of these blocks, in order: Python checks it),
`best_parameters_list.npy`, `empirical_moments.npy` and `score_history.npy` (loss and
block-5 RMSE as % of the first stage). The loss is the step's criterion: `weight_matrix`
on `moment_blocks`, as in `run_optimization`.
"""
function run_reporting(step_folder::String, max_loop = nothing;
                       weight_matrix::Union{Nothing, AbstractMatrix} = nothing,
                       moment_blocks::Union{Nothing, Vector{Int}} = nothing)
    folders = all_stage_folders(step_folder, max_loop)
    isempty(folders) && (println("No stage folders in $step_folder"); return nothing)
    params = [vec(NPZ.npzread(joinpath(f, "best_params.npy"))[:, 1]) for f in folders]
    results = pmap(stage_params -> safe_SMM(stage_params; W_override = weight_matrix, moment_blocks = moment_blocks), params)
    scores  = [result === nothing ? Inf : result[1][1] for result in results]
    regression_rmse = [result === nothing ? Inf : sqrt(mean((result[2][5] .- reg_coef) .^ 2)) for result in results]
    moments = [vcat([vec(b) for b in result[2]]...) for result in results if result !== nothing]
    isempty(moments) || npzwrite(joinpath(step_folder, "best_simulated_moments.npy"), hcat(moments...))
    write(joinpath(step_folder, "moment_blocks.txt"), join(BLOCK_NAMES, "\n") * "\n")
    npzwrite(joinpath(step_folder, "best_parameters_list.npy"), hcat(params...))
    npzwrite(joinpath(step_folder, "empirical_moments.npy"), empirical_moments)
    relative_to_first(values) = values[1] > 0 ? values ./ values[1] .* 100 : values
    npzwrite(joinpath(step_folder, "score_history.npy"),
             Dict("first_stage" => relative_to_first(scores), "min_dist_first" => relative_to_first(regression_rmse)))
    return nothing
end

##################### Granular diagnostics ###################

"""
    report_granular(theta, folder; industry="", label="")

Prints and writes (`granular_diagnostics.{npz,txt}`) N̂_s with its clamp, Ḡ_s(0)
fitted vs targeted, `N^count_s`, and block 5 as data / model `E[β̂(y)]` / sd across
networks / `β̂(E[y])`. Reporting only; never blocks estimation.
"""
function report_granular(theta::Vector{Float64}, folder::String; industry::String = "", label::String = "")
    try
        granular = granular_report(theta)
        mkpath(folder)
        lines = String[]
        push!(lines, "GRANULAR DIAGNOSTICS $(industry) $(label)")
        push!(lines, @sprintf("  %-8s %6s %6s %6s %6s %9s %9s %9s %7s %7s %7s", "sector", "N_LO", "N̂_s", "N_HI",
                              "clamp", "G0_fit", "G0_tgt", "N_count", "q_FR", "f_fit", "f_tgt"))
        for s in 1:S
            push!(lines, @sprintf("  %-8s %6d %6d %6d %6s %9.4f %9.4f %9.1f %7.3f %7.3f %7.3f", SECTOR_NAMES[s], granular.N_lo[s],
                                  granular.N_hat[s], granular.N_hi[s], string(granular.clamped[s]), granular.G0[s],
                                  G_TARGET[s], granular.N_count[s], granular.q_french[s], granular.foreign_share[s],
                                  FOREIGN_SHARE[s]))
        end
        push!(lines, "  N_LO = N^obs_s / (R_d q_FR), N_HI = N^obs_s / q_FR (q_FR: varieties won by France for ≥ 1 buyer); f: import share")
        push!(lines, rstrip(foreign_supplier_table(theta, granular.gamma_area)))
        push!(lines, "  Block 5 (R = $R_CELL_REG networks, $(granular.reg_fail) failed fits)")
        push!(lines, @sprintf("  %-10s %10s %12s %10s %12s", "coef", "data", "E[β̂(y)]", "sd_j", "β̂(E[y])"))
        for (i, lab) in enumerate(REG_COEF_LABELS)
            push!(lines, @sprintf("  %-10s %10.4f %12.4f %10.4f %12.4f", lab, reg_coef[i],
                                  granular.reg_coef[i], granular.reg_sd[i], granular.beta_expected[i]))
        end
        println("\n", join(lines, "\n"))
        write(joinpath(folder, "granular_diagnostics.txt"), join(lines, "\n") * "\n")
        NPZ.npzwrite(joinpath(folder, "granular_diagnostics.npz"),
            Dict("N_hat" => Float64.(granular.N_hat), "N_LO" => Float64.(granular.N_lo), "N_HI" => Float64.(granular.N_hi),
                 "N_obs" => Float64.(N_HI), "q_french" => Float64.(granular.q_french),
                 "foreign_share_fit" => Float64.(granular.foreign_share),
                 "foreign_share_target" => Float64.(collect(FOREIGN_SHARE)),
                 "clamped" => [clamp_state == :none ? 0.0 : (clamp_state == :lo ? -1.0 : 1.0) for clamp_state in granular.clamped],
                 "G0_fit" => Float64.(granular.G0), "G0_target" => Float64.(collect(G_TARGET)),
                 "n_draw" => [Float64(granular.n_draw)],
                 "N_count" => Float64.(granular.N_count), "q_hat" => Float64.(granular.q_hat),
                 "reg_coef_target" => Float64.(collect(reg_coef)), "reg_coef_model" => Float64.(granular.reg_coef), "reg_coef_sd_reps" => Float64.(granular.reg_sd),
                 "reg_coef_expected" => Float64.(granular.beta_expected),
                 "reg_fail" => [Float64(granular.reg_fail)], "EK" => Float64.(granular.EK)))
        return granular
    catch e
        @warn "granular diagnostics skipped: $e"
        return nothing
    end
end

"""
    foreign_supplier_table(params, gamma_simulated) -> String

The foreign suppliers sector by sector: the import share f_s (data f̂_s against the
simulated sum of the foreign columns of `gamma_simulated`, T_COL_DIM × S), then each
supplier's share, the target (f̂_s for the global Φ^F_s, f̂_s γ*_ps for a country) against the
simulated share, and its profiled scale (Φ^F_s or T_ps, in the units of the sector's
reference area).
"""
function foreign_supplier_table(params::AbstractVector, gamma_simulated::AbstractMatrix)
    T_area = unpack_T_area(params)
    simulated_import_share = sector_import_share(gamma_simulated)
    io = IOBuffer()
    @printf(io, "\n>> Import share f_s and the foreign suppliers (profiled with T; α* = %.4f held fixed):\n", ALPHA_FOREIGN)
    for s in 1:S
        FOREIGN_ACTIVE[s] || continue
        @printf(io, "%-10s f_s     Empirical: %8.3f | Simulated: %8.3f  (%s)\n", SECTOR_NAMES[s],
                FOREIGN_SHARE[s], simulated_import_share[s], FOREIGN_GEOGRAPHY[s] ? "by country" : "global Φ^F_s")
        for k in SECTOR_FOREIGN_SUPPLIERS[s]
            column = FOREIGN_SUPPLIER_COL[k]
            name = FOREIGN_SUPPLIER_COUNTRY[k] == 0 ? "Φ^F" : "T " * COUNTRY_NAMES[FOREIGN_SUPPLIER_COUNTRY[k]]
            @printf(io, "  %-16s target: %8.4f | Simulated: %8.4f | scale %10.4g\n", name,
                    EMP_GAMMA_T[column, s], gamma_simulated[column, s], T_area[s, column])
        end
    end
    return String(take!(io))
end

##################### Post-hoc firm-level economy ###################

const POST_HOC_REPLICATIONS = 50   # independent realisations of the N̂_s-variety economy

# The columns of suppliers.parquet, one vector each, filled row by row.

_empty_firm_cols() = (sirens = Int[], sectors = Int[], ze2010 = Int[], ze2010_downstream = Int[],
                      share = Float64[], downstream_purchase = Float64[],
                      intermediate_derivative = Float64[], productivity = Float64[],
                      sample_weight = Float64[], variety = Int[], replication = Int[])

_firm_cols_frame(c) = DataFrame(SIREN = c.sirens, A129 = c.sectors, ze2010 = c.ze2010,
                                ze2010_downstream = c.ze2010_downstream, share = c.share,
                                downstream_purchase = c.downstream_purchase,
                                intermediate_derivative = c.intermediate_derivative,
                                productivity = c.productivity, sample_weight = c.sample_weight,
                                variety = c.variety, replication = c.replication)

"""
    _firm_level_rows!(cols, network, siren_map, rep)

One row per realised (variety, cell, sector, buyer) linkage; zero-weight rows (varieties
past N̂_s) are dropped. A firm is keyed on (replication, cell, sector, variety).
"""
function _firm_level_rows!(cols, network, siren_map::Dict{NTuple{4,Int},Int}, replication::Int)
    for i in eachindex(network.firm_exp_rho)
        share_value = network.firm_exp_val[i]
        share_value == 0.0 && continue
        rho = network.firm_exp_rho[i]; s = network.firm_exp_s[i]
        g = network.firm_exp_g[i]; l = GOOD_R[g]; region = network.firm_exp_r[i]
        push!(cols.sirens, get!(siren_map, (replication, l, s, rho), length(siren_map) + 1))
        push!(cols.sectors, s); push!(cols.ze2010, l); push!(cols.ze2010_downstream, region)
        push!(cols.share, share_value); push!(cols.downstream_purchase, network.Y_r[region] * network.mu)
        push!(cols.intermediate_derivative, network.firm_deriv_val[i])
        push!(cols.productivity, network.z_flat[rho, g])
        push!(cols.sample_weight, network.sample_weights[rho, g])
        push!(cols.variety, rho); push!(cols.replication, replication)
    end
end

"""
    write_post_hoc(params, dest; n_rep=POST_HOC_REPLICATIONS, base_seed=8_100_000)

The economy the Python reporting checks against (`check_against_julia`):
  * `suppliers.parquet` — `n_rep` independent realisations (i.i.d. draws) of the
    N̂_s-variety economy (weights 1/N̂_s on rows ρ ≤ N̂_s, 0 beyond), with `replication`
    and `variety` columns; `post_hoc_u.npy` the cell draws (N_max × n_good × n_rep),
    `post_hoc_u_foreign.npy` the foreign suppliers' (N_max × N_FOREIGN_SUPPLIERS × n_rep, one column per supplier in `FOREIGN_SUPPLIER_SECTOR` order),
    `post_hoc_good_sr.npy` the (sector, cell) of each draw column, `post_hoc_N_hat.npy`.
    The rows are French linkages only: an imported variety creates none, so `share`
    sums to the DOMESTIC intermediate share of the buyer's cost and the printed D_r is
    1 + that share.
  * `suppliers_continuum.parquet` — the solve on the estimation draws (N_rho per cell,
    the N_s → ∞ benchmark); `w_srd_r.npy` and `suppliers.npy` from that solve.
"""
function write_post_hoc(params::Vector{Float64}, dest::AbstractString;
                        n_rep::Int = POST_HOC_REPLICATIONS, base_seed::Int = 8_100_000)
    mkpath(dest)
    network = solve_network(params; u_draws = U_DRAWS, sample_weights = SAMPLE_WEIGHTS,
                            return_firm_level = true)
    X_lrs = zeros(R, R, S)
    for i in eachindex(network.firm_exp_rho)
        X_lrs[GOOD_R[network.firm_exp_g[i]], network.firm_exp_r[i], network.firm_exp_s[i]] +=
            network.firm_exp_val[i] * network.mu * network.Y_r[network.firm_exp_r[i]]
    end
    w_srd_r = zeros(S, R, R)
    for s in 1:S, l in 1:R
        cell_sales = sum(X_lrs[l, :, s])
        cell_sales > 1e-10 && (w_srd_r[s, l, :] .= X_lrs[l, :, s] ./ cell_sales)
    end
    npzwrite(joinpath(dest, "w_srd_r.npy"), w_srd_r)
    n_draws = size(network.linkages_flat, 1)
    suppliers = zeros(Bool, S, n_draws, R)
    for g in 1:n_good, rho in 1:n_draws
        network.linkages_flat[rho, g] && (suppliers[GOOD_S[g], rho, GOOD_R[g]] = true)
    end
    npzwrite(joinpath(dest, "suppliers.npy"), suppliers)
    ref_cols = _empty_firm_cols()
    _firm_level_rows!(ref_cols, network, Dict{NTuple{4,Int},Int}(), 0)
    Parquet.write_parquet(joinpath(dest, "suppliers_continuum.parquet"), _firm_cols_frame(ref_cols))

    k_counts = vec(sum(network.linkages_flat; dims = 1))
    N_hat, clamped = concentrate_N_s(k_counts, n_draws; q = french_variety_share(network.linkages_flat))
    N_max = maximum(N_hat)
    npzwrite(joinpath(dest, "post_hoc_N_hat.npy"), N_hat)
    weights_granular = zeros(N_max, n_good)
    for g in 1:n_good
        weights_granular[1:N_hat[GOOD_S[g]], g] .= 1.0 / N_hat[GOOD_S[g]]
    end
    cols = _empty_firm_cols(); siren_map = Dict{NTuple{4,Int},Int}()
    u_stack = zeros(N_max, n_good, n_rep); u_foreign_stack = zeros(N_max, N_FOREIGN_SUPPLIERS, n_rep)
    for replication in 1:n_rep
        u_draws_rep = generate_draws(N_max, n_good, :mc; randomise = true, rng = MersenneTwister(base_seed + replication))[1]
        for g in 1:n_good, rho in (N_hat[GOOD_S[g]] + 1):N_max
            u_draws_rep[rho, g] = 0.5                # zero-weight rows: keep every price finite
        end
        u_stack[:, :, replication] .= u_draws_rep[:, 1:n_good]; u_foreign_stack[:, :, replication] .= u_draws_rep[:, (n_good + 1):(n_good + N_FOREIGN_SUPPLIERS)]
        network_rep = solve_network(params; u_draws = u_draws_rep, sample_weights = weights_granular, return_firm_level = true)
        _firm_level_rows!(cols, network_rep, siren_map, replication)
    end
    npzwrite(joinpath(dest, "post_hoc_u.npy"), u_stack)
    npzwrite(joinpath(dest, "post_hoc_u_foreign.npy"), u_foreign_stack)
    npzwrite(joinpath(dest, "post_hoc_good_sr.npy"), hcat(GOOD_S, GOOD_R))
    Parquet.write_parquet(joinpath(dest, "suppliers.parquet"), _firm_cols_frame(cols))
    @printf("  post-hoc -> %s: N̂_s %s (%d clamped), %d linkages over %d realisations; mean domestic D_r %.4f (granular) vs %.4f (N_s → ∞)\n",
            dest, string(N_hat), count(!=(:none), clamped),
            length(cols.share), n_rep, 1 + sum(cols.share) / (R_downstream * n_rep),
            1 + sum(ref_cols.share) / R_downstream)
end
