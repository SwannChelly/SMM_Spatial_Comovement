##### truth_test.jl — how far from the estimate can the true elasticities be? #####
#
# Appendix, "Inference: how far can the truth be from the estimate?". For a candidate truth
# μ₀ = (α, κ), the other parameters are calibrated on the data at μ₀, B networks are drawn
# from the resulting model, and each network is treated as if it were the data. The gap
#
#     e_b(μ₀) = β̂_b − β̄_b(μ₀)          (`_world_residual`, inference.jl, as in Step 2)
#
# is what chance alone produces when μ₀ is the truth. With J(e) = e' W e, the share of
# networks that lie at least as far from the model as the data do is
#
#     p(μ₀) = [1 + Σ_b 1{J(e_b(μ₀)) ≥ J(e(μ₀))}] / (B + 1),     e(μ₀) = β̂ − β̄(μ₀),
#
# and μ₀ is rejected when p(μ₀) < 5%. W is the Step-2 weight matrix, the same at every μ₀.
#
# The candidates move ONE elasticity at a time, by x% of its estimate. The other elasticities
# are re-estimated on the data under this constraint (`constrained_estimate`), so the data
# get their best chance at each x and the interval is conservative. No elasticity is
# re-estimated in the networks: a candidate costs B evaluations of the model.
#
# What matters for the counterfactuals is not the error on μ but what it does to them. So the
# outcomes of the last part of the paper (amplification, sourcing distance, local shares, under
# the three regimes) are also computed at every candidate: their range over the candidates that
# are not rejected is the uncertainty that the error on μ passes on to them.
#
# Seeds: network b uses the same draws at every candidate (common random numbers), so p moves
# along the grid because μ₀ moves. They are disjoint from the seeds of Steps 2 and 4.

using Printf
using Dates

const TRUTH_SEED_WORLD = 51_000_000
const TRUTH_SEED_SIM   = 52_000_000
const TRUTH_GRID_PCT   = [-90.0, -75.0, -60.0, -45.0, -30.0, -15.0,
                          15.0, 30.0, 45.0, 60.0, 80.0, 100.0, 130.0]

"""
    data_as_world() -> NamedTuple

The data in the form of a fake world (`draw_world`): the block-4 coefficients `beta`, the
empty-region shares `G` (S), the sourcing shares `gamma` (T_COL_DIM × S) and the targets of
blocks 1–3. The data and the simulated networks then go through the same functions.
"""
function data_as_world()
    targets = profile_targets()
    return (beta = vec(empirical_moments)[BLOCK_RANGES[4]], G = collect(G_TARGET), gamma = EMP_GAMMA_T_TILDE,
            labor_share = targets.labor_share, sector_shares = targets.sector_shares,
            sales_shares = targets.sales_shares)
end

"""
    data_gap(ref, alpha, kappa; data = data_as_world()) -> (e, theta_vec, N_hat), or `nothing`

e(μ₀) = β̂ − β̄(μ₀) on the estimation draws, with the other parameters calibrated on the data
at (α, κ): (T, χ^L, χ^s, A) by the profile, started at `ref.T`, and N_s on Ĝ_s(0). `nothing` when the
calibration fails.
"""
function data_gap(ref, alpha::AbstractVector, kappa::Real; data = data_as_world())
    data_profile = profile_world(ref, alpha, kappa, data)
    data_profile.converged || return nothing
    theta_vec = world_theta(ref, alpha, kappa, data_profile)
    beta_sim, N_hat, _ = simulate_beta(theta_vec, data.G, (u = U_DRAWS, w = SAMPLE_WEIGHTS, perms = nothing))
    all(isfinite, beta_sim) || return nothing
    return (e = data.beta .- beta_sim, theta_vec = theta_vec, N_hat = N_hat)
end

"""
    constrained_elasticities(free, moved, value) -> (alpha, kappa)

(α, κ) with element `moved` of [α ; κ] set to `value` and the others read from `free`. The
estimation imposes α_1 ≤ … ≤ α_K: the segments before a moved α_k are capped at its value,
those after are at least equal to it, and each side is read sorted.
"""
function constrained_elasticities(free::AbstractVector, moved::Int, value::Real)
    mu = vcat(free[1:(moved - 1)], value, free[moved:end])
    if moved <= N_TAU
        mu[1:(moved - 1)]     = sort(min.(mu[1:(moved - 1)], value))
        mu[(moved + 1):N_TAU] = sort(max.(mu[(moved + 1):N_TAU], value))
    else
        mu[1:N_TAU] = sort(mu[1:N_TAU])
    end
    return mu[1:N_TAU], mu[N_TAU + 1]
end

"""
    constrained_estimate(theta_hat, W, moved, value; max_iter = 150)
        -> (alpha, kappa, J, e, theta_vec, N_hat), or `nothing` if no candidate is feasible

The estimate of [α ; κ] on the DATA when element `moved` is held at `value`: Nelder–Mead on
e(μ)' W e(μ) over the other elements, from their estimate, restarted once at the optimum
because the criterion is a step function of μ at fixed draws. Same boxes as the estimation.
"""
function constrained_estimate(theta_hat::AbstractVector, W::AbstractMatrix, moved::Int, value::Real;
                              max_iter::Int = 150)
    ref = world_reference(theta_hat)
    function criterion(free)
        alpha, kappa = constrained_elasticities(free, moved, value)
        (KAPPA_LO <= kappa <= KAPPA_HI && all(a -> 1e-4 <= a <= ALPHA_MAX, alpha)) || return WORLD_PENALTY
        gap = try data_gap(ref, alpha, kappa) catch; nothing end
        return gap === nothing ? WORLD_PENALTY : dot(gap.e, W * gap.e)
    end
    mu_hat = vcat(ref.alpha, ref.kappa)
    others = setdiff(1:(N_TAU + 1), moved)
    steps  = vcat(0.1 .* max.(abs.(ref.alpha), 0.05), 0.1)[others]
    free = mu_hat[others]
    for step_scale in (1.0, 0.5)
        optimum = Optim.optimize(criterion, free, NelderMead(initial_simplex = WorldSimplexer(step_scale .* steps)),
                                 Optim.Options(iterations = max_iter))
        free = Optim.minimizer(optimum)
    end
    criterion(free) < WORLD_PENALTY || return nothing
    alpha, kappa = constrained_elasticities(free, moved, value)
    gap = data_gap(ref, alpha, kappa)
    return (alpha = alpha, kappa = kappa, J = dot(gap.e, W * gap.e), e = gap.e, theta_vec = gap.theta_vec,
            N_hat = gap.N_hat)
end

"""
    candidate_truths(theta_hat, grid_pct) -> Vector of (moved, deviation_pct, value)

The estimate itself (`moved = 0`), then every element of [α ; κ] moved by each deviation of
`grid_pct`. Values outside the search box of the estimation are left out.
"""
function candidate_truths(theta_hat::AbstractVector, grid_pct::AbstractVector{<:Real})
    mu_hat = vcat(theta_hat[alpha_range()], theta_hat[kappa_index()])
    candidates = [(moved = 0, deviation_pct = 0.0, value = NaN)]
    for moved in 1:(N_TAU + 1), deviation in sort(filter(!=(0), grid_pct))
        value = mu_hat[moved] * (1 + deviation / 100)
        in_box = moved <= N_TAU ? 1e-4 <= value <= ALPHA_MAX : KAPPA_LO <= value <= KAPPA_HI
        in_box && push!(candidates, (moved = moved, deviation_pct = Float64(deviation), value = value))
    end
    return candidates
end

"""
    network_p_value(J_data, J_networks) -> p(μ₀)

The Monte Carlo p-value of the header; networks whose J is not finite are excluded.
"""
function network_p_value(J_data::Real, J_networks::AbstractVector{<:Real})
    usable = filter(isfinite, J_networks)
    (isempty(usable) || !isfinite(J_data)) && return NaN
    return (1 + count(>=(J_data), usable)) / (length(usable) + 1)
end

"""
    counterfactual_outcomes(theta_vec) -> Vector of (regime, buyer, outcome, value)

The closed-form outcomes of `incidence_stats` in the regimes of `CF_REGIMES`, for every
downstream zone and for their average (`buyer = "average"`): `amplification` (D_r − 1),
`distance_km`, `local_share_100km`, `local_share_200km`.
"""
function counterfactual_outcomes(theta_vec::AbstractVector)
    buyers = [String(match(r"\[(.*)\]", label).captures[1]) for label in PARAM_LABELS[(1 + S) .+ (1:R_downstream)]]
    rows = NamedTuple{(:regime, :buyer, :outcome, :value), Tuple{String, String, String, Float64}}[]
    for regime in CF_REGIMES
        stats = incidence_stats(theta_vec; regime = regime)
        outcomes = (("amplification", stats.mean_amplification, stats.amplification_by_buyer),
                    ("distance_km", stats.mean_dist, stats.mean_dist_by_buyer),
                    ("local_share_100km", stats.mean_local[1], stats.local_share_by_buyer[1]),
                    ("local_share_200km", stats.mean_local[2], stats.local_share_by_buyer[2]))
        for (outcome, average, by_buyer) in outcomes
            push!(rows, (regime = string(regime), buyer = "average", outcome = outcome, value = average))
            append!(rows, [(regime = string(regime), buyer = buyers[dr], outcome = outcome, value = by_buyer[dr])
                          for dr in 1:R_downstream])
        end
    end
    return rows
end

"""
    interval_bound(deviations, p_values, level) -> (bound, status)

One side of the interval, `deviations` going outwards from 0. The bound is the farthest
deviation that is not rejected, interpolated linearly in p up to the next one, which is.
`status`: "ok"; "beyond_grid" when the last point of the grid is not rejected (the bound is
then only known to be farther); "empty" when every point is rejected.
"""
function interval_bound(deviations::AbstractVector, p_values::AbstractVector, level::Real)
    finite = findall(isfinite, p_values)
    x, p = deviations[finite], p_values[finite]
    last_kept = findlast(>=(level), p)
    last_kept === nothing && return (NaN, "empty")
    last_kept == length(p) && return (x[end], "beyond_grid")
    weight = (p[last_kept] - level) / (p[last_kept] - p[last_kept + 1])
    return (x[last_kept] + weight * (x[last_kept + 1] - x[last_kept]), "ok")
end

"""
    truth_test(theta_hat, W; B = 1000, grid_pct, level = 0.05, dest) -> (points, intervals, outcomes)

The test of the header at every candidate of `candidate_truths`. Writes under `dest`:
  * `truth_test_points.csv`    — one row per candidate: `parameter`, `deviation_pct`, `value`,
    `p_value`, `J_data`, `n_usable` networks, and the elasticities `mu_*` of the candidate;
  * `truth_test_intervals.csv` — one row per parameter: `estimate`, `lower_pct`, `upper_pct`,
    `lower`, `upper`, and the status of each bound (`interval_bound`);
  * `truth_test_outcomes.csv`  — `counterfactual_outcomes` at every candidate, with its
    `parameter`, `deviation_pct` and `p_value`;
  * `truth_test_draws.npz`     — `J_networks` (candidate × B, NaN when excluded), `e_data`
    (candidate × block 4), `N_hat` (candidate × S);
  * `truth_test_report.txt`.
The candidate `estimate` belongs to every parameter's curve (x = 0). Its p-value is a test
of fit: how often chance alone gives a gap as large as the one left at the estimate.
"""
function truth_test(theta_hat::Vector{Float64}, W::AbstractMatrix; B::Int = 1000,
                    grid_pct::AbstractVector{<:Real} = TRUTH_GRID_PCT, level::Float64 = 0.05,
                    dest::AbstractString)
    mkpath(dest)
    W = Matrix{Float64}(W)
    parameter_labels = PARAM_LABELS[vcat(collect(alpha_range()), kappa_index())]
    mu_hat = vcat(theta_hat[alpha_range()], theta_hat[kappa_index()])
    candidates = candidate_truths(theta_hat, grid_pct)

    # 1) Re-estimate the other elasticities on the data at every candidate.
    println("Truth test: $(length(candidates)) candidate truths, $B networks each"); flush(stdout)
    started = time()
    fits = pmap(candidates) do candidate
        candidate.moved > 0 && return constrained_estimate(theta_hat, W, candidate.moved, candidate.value)
        ref = world_reference(theta_hat)
        gap = data_gap(ref, ref.alpha, ref.kappa)
        gap === nothing && return nothing
        return (alpha = ref.alpha, kappa = ref.kappa, J = dot(gap.e, W * gap.e), e = gap.e,
                theta_vec = gap.theta_vec, N_hat = gap.N_hat)
    end
    fits[1] === nothing && error("truth_test: the calibration fails at the estimate itself")
    @printf("  re-estimation on the data done in %.1f min\n", (time() - started) / 60); flush(stdout)

    # 2) Draw the networks of every candidate, in one pool so that no worker waits for a candidate.
    tasks = [(i, b) for i in eachindex(candidates) if fits[i] !== nothing for b in 1:B]
    n_done = 0
    J_values = Float64[]
    failures = Dict{Symbol, Int}()
    chunk_size = max(length(tasks) ÷ 10, 1)
    for chunk in Iterators.partition(tasks, chunk_size)
        chunk_results = pmap(chunk; batch_size = 5) do (i, b)
            fit = fits[i]
            gap = _world_residual(fit.theta_vec, fit.N_hat, world_reference(fit.theta_vec),
                                  TRUTH_SEED_WORLD + b, TRUTH_SEED_SIM + b)
            return gap.ok ? (dot(gap.e, W * gap.e), :none) : (NaN, gap.reason)
        end
        append!(J_values, first.(chunk_results))
        for (_, reason) in chunk_results
            reason === :none || (failures[reason] = get(failures, reason, 0) + 1)
        end
        n_done += length(chunk)
        @printf("  networks: %d/%d (%.1f min)\n", n_done, length(tasks), (time() - started) / 60); flush(stdout)
    end
    J_networks = fill(NaN, length(candidates), B)
    for ((i, b), J_value) in zip(tasks, J_values)
        J_networks[i, b] = J_value
    end

    # 3) The p-value of every candidate.
    n_block4 = length(BLOCK_RANGES[4])
    mu_rows = [fit === nothing ? fill(NaN, N_TAU + 1) : vcat(fit.alpha, fit.kappa) for fit in fits]
    points = DataFrame(parameter = [c.moved == 0 ? "estimate" : parameter_labels[c.moved] for c in candidates],
                       deviation_pct = [c.deviation_pct for c in candidates],
                       value = [c.value for c in candidates],
                       p_value = [fits[i] === nothing ? NaN : network_p_value(fits[i].J, J_networks[i, :])
                                  for i in eachindex(candidates)],
                       J_data = [fit === nothing ? NaN : fit.J for fit in fits],
                       n_usable = [count(isfinite, J_networks[i, :]) for i in eachindex(candidates)])
    for (k, label) in enumerate(parameter_labels)
        points[!, "mu_" * label] = [mu[k] for mu in mu_rows]
    end

    # 4) The interval of every parameter: the deviations that are not rejected.
    p_at_estimate = points.p_value[1]
    interval_rows = map(enumerate(parameter_labels)) do (k, label)
        curve = sort(points[points.parameter .== label, :], :deviation_pct)
        above = curve[curve.deviation_pct .> 0, :]
        below = reverse(curve[curve.deviation_pct .< 0, :])
        upper_pct, upper_status = interval_bound(vcat(0.0, above.deviation_pct), vcat(p_at_estimate, above.p_value), level)
        lower_pct, lower_status = interval_bound(vcat(0.0, below.deviation_pct), vcat(p_at_estimate, below.p_value), level)
        (parameter = label, estimate = mu_hat[k], lower_pct = lower_pct, upper_pct = upper_pct,
         lower = mu_hat[k] * (1 + lower_pct / 100), upper = mu_hat[k] * (1 + upper_pct / 100),
         lower_status = lower_status, upper_status = upper_status, level = level)
    end
    intervals = DataFrame(interval_rows)

    CSV.write(joinpath(dest, "truth_test_points.csv"), points)
    CSV.write(joinpath(dest, "truth_test_intervals.csv"), intervals)

    # 5) What every candidate implies for the counterfactuals.
    outcomes = DataFrame(parameter = String[], deviation_pct = Float64[], p_value = Float64[],
                         regime = String[], buyer = String[], outcome = String[], value = Float64[])
    for (i, fit) in enumerate(fits)
        fit === nothing && continue
        for row in counterfactual_outcomes(fit.theta_vec)
            push!(outcomes, (points.parameter[i], points.deviation_pct[i], points.p_value[i], row...))
        end
    end
    CSV.write(joinpath(dest, "truth_test_outcomes.csv"), outcomes)
    rows_of(f, width) = permutedims(reduce(hcat, (fit === nothing ? fill(NaN, width) : Float64.(f(fit)) for fit in fits)))
    NPZ.npzwrite(joinpath(dest, "truth_test_draws.npz"),
                 Dict("J_networks" => J_networks, "e_data" => rows_of(fit -> fit.e, n_block4),
                      "N_hat" => rows_of(fit -> fit.N_hat, S)))
    open(joinpath(dest, "truth_test_report.txt"), "w") do io
        for out in (stdout, io)
            println(out, "="^72, "\nHOW FAR CAN THE TRUTH BE FROM THE ESTIMATE?  ", now(), "\n", "="^72)
            @printf(out, "  %d networks per candidate; excluded over all candidates: %s\n", B,
                    isempty(failures) ? "none" : join(["$reason $n" for (reason, n) in failures], ", "))
            @printf(out, "  p-value at the estimate (test of fit): %.3f\n", p_at_estimate)
            p_at_estimate < level && println(out, "  WARNING: the model is rejected at its own estimate; the intervals below\n",
                                             "  only collect the candidates that are not rejected.")
            @printf(out, "\n  %-10s %10s %10s %10s   %s\n", "parameter", "estimate", "lower %", "upper %", "bounds")
            for row in eachrow(intervals)
                @printf(out, "  %-10s %10.4f %10.1f %10.1f   %s / %s\n", row.parameter, row.estimate,
                        row.lower_pct, row.upper_pct, row.lower_status, row.upper_status)
            end
            too_few = count(<(ceil(Int, 1 / level) - 1), points.n_usable)
            too_few > 0 && @printf(out, "\n  WARNING: %d candidates keep too few networks to be rejected at %.0f%%, whatever the data.\n",
                                   too_few, 100 * level)
            println(out, "\n  Average outcomes at the estimate, and their range over the candidates not rejected:")
            for group in groupby(outcomes[outcomes.buyer .== "average", :], [:regime, :outcome])
                kept = group.value[(group.p_value .>= level) .| (group.parameter .== "estimate")]
                @printf(out, "  %-14s %-18s %10.4f   [%10.4f, %10.4f]\n", group.regime[1], group.outcome[1],
                        group.value[1], minimum(kept), maximum(kept))
            end
            println(out, "\n  p-value along each curve:")
            for row in eachrow(points)
                @printf(out, "  %-10s %8.1f%%   p = %6.3f   J = %10.4g   usable %d\n", row.parameter,
                        row.deviation_pct, row.p_value, row.J_data, row.n_usable)
            end
        end
    end
    return (points = points, intervals = intervals, outcomes = outcomes)
end
