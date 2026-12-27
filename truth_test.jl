##### truth_test.jl — how far from the estimate can the true elasticities be? #####
#
# Appendix, "Inference: how far can the truth be from the estimate?". Confidence interval of ONE
# elasticity μ_k of μ = (α, κ), whatever the others: a value v is imposed, and rejected when
# the observed network would be an unlikely outcome of the model with μ_k = v. With
# J(e) = e' W e and W the Step-2 weight matrix, the same at every v:
#
#   1. The observed network. D(v) = min_{μ: μ_k = v} J(β̂ − β̄(μ)), the other parameters being
#      calibrated at each μ (`constrained_estimate`). The solution is μ₀(v).
#   2. The simulated networks. B networks are drawn from the model at μ₀(v).
#   3. The gaps due to chance. Each network goes through step 1 as if it were the observed one:
#      D_b(v) = min_{μ: μ_k = v} J(β̂_b − β̄_b(μ)). Without this minimisation D_b would keep the
#      noise that the other elasticities absorb in D, and v would be rejected too rarely.
#   4. p(v) = [1 + Σ_b 1{D_b(v) ≥ D(v)}] / (B + 1). The interval is {v : p(v) ≥ 5%}.
#
# Step 3 uses the linear approximation of the model at μ₀(v), where the network was drawn:
# D_b(v) ≈ min_δ J(e_b − G δ), with e_b = β̂_b − β̄_b(μ₀) (`_world_residual`, as in Step 2), G the
# derivatives of β̄ with respect to the elasticities (`coefficient_derivatives`) and δ their
# change, zero for μ_k (`adjusted_gap`). A value costs B evaluations of the model.
#
# What matters for the counterfactuals is not the error on μ but what it does to them. So the
# outcomes of the last part of the paper (amplification, sourcing distance, local shares, under
# the three regimes) are also computed at every μ₀(v): their range over the candidates that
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
`on_iteration()` is called at every iteration of the search (at most 2 × `max_iter`).
"""
function constrained_estimate(theta_hat::AbstractVector, W::AbstractMatrix, moved::Int, value::Real;
                              max_iter::Int = 150, on_iteration = () -> nothing)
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
                                 Optim.Options(iterations = max_iter,
                                               callback = _ -> (on_iteration(); false)))
        free = Optim.minimizer(optimum)
    end
    criterion(free) < WORLD_PENALTY || return nothing
    alpha, kappa = constrained_elasticities(free, moved, value)
    gap = data_gap(ref, alpha, kappa)
    return (alpha = alpha, kappa = kappa, J = dot(gap.e, W * gap.e), e = gap.e, theta_vec = gap.theta_vec,
            N_hat = gap.N_hat)
end

"""
    coefficient_derivatives(theta_vec) -> Matrix (block 4 × [α ; κ]), or `nothing`

G = ∂β̄/∂μ at the elasticities of `theta_vec`, the other parameters being calibrated on the data at
each point. Central differences on the estimation draws, with the steps of the Nelder–Mead
simplex: β̄ is a step function of μ at fixed draws, so a small step would measure its jumps.
"""
function coefficient_derivatives(theta_vec::AbstractVector)
    ref = world_reference(theta_vec)
    mu0 = vcat(ref.alpha, ref.kappa)
    steps = vcat(0.1 .* max.(abs.(ref.alpha), 0.05), 0.1)
    derivatives = zeros(length(BLOCK_RANGES[4]), N_TAU + 1)
    gap_at(mu) = try data_gap(ref, mu[1:N_TAU], mu[N_TAU + 1]) catch; nothing end
    for k in 1:(N_TAU + 1)
        displaced(sign) = (mu = copy(mu0); mu[k] += sign * steps[k]; mu)
        above, below = gap_at(displaced(1)), gap_at(displaced(-1))
        (above === nothing || below === nothing) && return nothing
        derivatives[:, k] = (below.e .- above.e) ./ (2 * steps[k])     # e = β̂ − β̄
    end
    return derivatives
end

"""
    elasticity_constraints(mu0) -> (C, slack)

The search set of the estimation, written C δ + slack ≥ 0 for a change δ from `mu0`:
α_1 ≤ … ≤ α_K, α in [1e-4, ALPHA_MAX] and κ in [KAPPA_LO, KAPPA_HI].
"""
function elasticity_constraints(mu0::AbstractVector)
    n = N_TAU + 1
    unit(k) = Float64.((1:n) .== k)
    rows   = vcat([unit(k + 1) .- unit(k) for k in 1:(N_TAU - 1)], [unit(1), -unit(N_TAU), unit(n), -unit(n)])
    bounds = vcat(zeros(N_TAU - 1), [1e-4, -ALPHA_MAX, KAPPA_LO, -KAPPA_HI])
    C = permutedims(reduce(hcat, rows))
    return C, max.(C * mu0 .- bounds, 0.0)
end

"""
    adjusted_gap(e, W, derivatives, mu0, moved) -> D_b

min_δ J(e − G δ) over the changes δ of the elasticities other than `moved`, within
`elasticity_constraints`. A weighted least squares problem: solved freely first, and, when
the solution leaves the search set, over the sets of constraints that can bind (few of them:
at most as many as free elasticities), of which the best admissible solution is the minimum.
"""
function adjusted_gap(e::AbstractVector, W::AbstractMatrix, derivatives::AbstractMatrix,
                      mu0::AbstractVector, moved::Int)
    free = setdiff(1:(N_TAU + 1), moved)
    isempty(free) && return dot(e, W * e)
    G = derivatives[:, free]
    C, slack = elasticity_constraints(mu0)
    C = C[:, free]
    can_bind = findall(row -> any(!=(0), row), eachrow(C))
    hessian, gradient = G' * W * G, G' * W * e
    J_at(delta) = (residual = e .- G * delta; dot(residual, W * residual))
    admissible(delta) = all(C * delta .+ slack .>= -1e-8)

    delta = pinv(hessian) * gradient
    admissible(delta) && return J_at(delta)
    best = J_at(zeros(length(free)))
    for code in 1:(2^length(can_bind) - 1)
        count_ones(code) <= length(free) || continue
        binding = can_bind[[(code >> (i - 1)) & 1 == 1 for i in eachindex(can_bind)]]
        n_binding = length(binding)
        system = [hessian C[binding, :]'; C[binding, :] zeros(n_binding, n_binding)]
        delta = (pinv(system) * vcat(gradient, -slack[binding]))[1:length(free)]
        admissible(delta) && (best = min(best, J_at(delta)))
    end
    return best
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
    network_p_value(D, D_networks) -> p(v)

The Monte Carlo p-value of the header; networks whose D_b is not finite are excluded.
"""
function network_p_value(D::Real, D_networks::AbstractVector{<:Real})
    usable = filter(isfinite, D_networks)
    (isempty(usable) || !isfinite(D)) && return NaN
    return (1 + count(>=(D), usable)) / (length(usable) + 1)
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
    pmap_with_progress(task, items, label; steps_per_item = 1, batch_size = 1) -> Vector

`pmap(item -> task(item, advance), items)`, printing one line each time another percent of the work
is done: `  progress | <label> | <done>/<total> | <minutes> min`, which `report_lib.show_julia_progress`
turns into a bar. An item is worth `steps_per_item` steps: `task` may declare some with
`advance()`, and the others are counted when it returns, so the total is known from the start.
"""
function pmap_with_progress(task, items, label::AbstractString; steps_per_item::Int = 1, batch_size::Int = 1)
    total = length(items) * steps_per_item
    started = time()
    finished_steps = RemoteChannel(() -> Channel{Int}(1024))
    printer = @async begin
        n_done, last_percent = 0, -1
        while n_done < total
            n_done += take!(finished_steps)
            percent = 100 * n_done ÷ total
            if percent > last_percent
                last_percent = percent
                @printf("  progress | %s | %d/%d | %.1f min\n", label, n_done, total, (time() - started) / 60)
                flush(stdout)
            end
        end
    end
    results = pmap(items; batch_size = batch_size) do item
        n_declared = 0
        advance() = n_declared < steps_per_item && (n_declared += 1; put!(finished_steps, 1))
        result = task(item, advance)
        n_declared < steps_per_item && put!(finished_steps, steps_per_item - n_declared)
        return result
    end
    wait(printer)
    close(finished_steps)
    return results
end

"""
    truth_test(theta_hat, W; B = 100, grid_pct, level = 0.05, dest) -> (points, intervals, outcomes)

The test of the header at every candidate of `candidate_truths`. Writes under `dest`:
  * `truth_test_points.csv`    — one row per candidate: `parameter`, `deviation_pct`, `value`,
    `p_value`, `D`, `n_usable` networks, and the elasticities `mu_*` of μ₀(v);
  * `truth_test_intervals.csv` — one row per parameter: `estimate`, `lower_pct`, `upper_pct`,
    `lower`, `upper`, the status of each bound (`interval_bound`), and `p_at_estimate`;
  * `truth_test_outcomes.csv`  — `counterfactual_outcomes` at every candidate, with its
    `parameter`, `deviation_pct` and `p_value`;
  * `truth_test_draws.npz`     — `D_networks` (candidate × B, NaN when excluded), `e_networks`
    (candidate × B × block 4, before the adjustment), `e_data` (candidate × block 4),
    `derivatives` (candidate × block 4 × [α ; κ]), `N_hat` (candidate × S);
  * `truth_test_report.txt`.
The candidate `estimate` belongs to every parameter's curve (deviation 0). Its networks are
adjusted by every elasticity but the one of the curve, so it has one p-value per parameter:
`p_at_estimate` in the intervals, and the smallest of them in the points. A low value there means that
the model does not reproduce block 4 even at its own estimate.
"""
function truth_test(theta_hat::Vector{Float64}, W::AbstractMatrix; B::Int = 100,
                    grid_pct::AbstractVector{<:Real} = TRUTH_GRID_PCT, level::Float64 = 0.05,
                    dest::AbstractString)
    mkpath(dest)
    W = Matrix{Float64}(W)
    parameter_labels = PARAM_LABELS[vcat(collect(alpha_range()), kappa_index())]
    mu_hat = vcat(theta_hat[alpha_range()], theta_hat[kappa_index()])
    candidates = candidate_truths(theta_hat, grid_pct)

    # 1) The observed network: re-estimate the other elasticities at every imposed value, and
    #    measure how the coefficients respond to the elasticities there.
    println("Truth test: $(length(candidates)) imposed values, $B networks each"); flush(stdout)
    max_iter = 150
    fits = pmap_with_progress(candidates, "observed network"; steps_per_item = 2 * max_iter) do candidate, advance
        fit = if candidate.moved > 0
            constrained_estimate(theta_hat, W, candidate.moved, candidate.value;
                                 max_iter = max_iter, on_iteration = advance)
        else
            ref = world_reference(theta_hat)
            gap = data_gap(ref, ref.alpha, ref.kappa)
            gap === nothing ? nothing : (alpha = ref.alpha, kappa = ref.kappa, J = dot(gap.e, W * gap.e), e = gap.e,
                                         theta_vec = gap.theta_vec, N_hat = gap.N_hat)
        end
        fit === nothing && return nothing
        derivatives = coefficient_derivatives(fit.theta_vec)
        return derivatives === nothing ? nothing : (; fit..., derivatives = derivatives)
    end
    fits[1] === nothing && error("truth_test: the calibration fails at the estimate itself, or next to it")

    n_block4 = length(BLOCK_RANGES[4])

    # 2) Draw the networks of every candidate, in one pool so that no worker waits for a candidate.
    tasks = [(i, b) for i in eachindex(candidates) if fits[i] !== nothing for b in 1:B]
    network_results = pmap_with_progress(tasks, "simulated networks"; batch_size = 5) do (i, b), _
        fit = fits[i]
        gap = _world_residual(fit.theta_vec, fit.N_hat, world_reference(fit.theta_vec),
                              TRUTH_SEED_WORLD + b, TRUTH_SEED_SIM + b)
        return gap.ok ? (Vector{Float64}(gap.e), :none) : (fill(NaN, n_block4), gap.reason)
    end
    gaps = first.(network_results)
    failures = Dict{Symbol, Int}()
    for (_, reason) in network_results
        reason === :none || (failures[reason] = get(failures, reason, 0) + 1)
    end
    e_networks = fill(NaN, length(candidates), B, n_block4)
    for ((i, b), gap) in zip(tasks, gaps)
        e_networks[i, b, :] = gap
    end

    # 3) Adjust the other elasticities on every network, then the p-value of every candidate.
    function adjusted_gaps(i, moved)
        fits[i] === nothing && return fill(NaN, B)
        mu0 = vcat(fits[i].alpha, fits[i].kappa)
        return [all(isfinite, e_networks[i, b, :]) ?
                adjusted_gap(e_networks[i, b, :], W, fits[i].derivatives, mu0, moved) : NaN for b in 1:B]
    end
    p_at_estimate = [network_p_value(fits[1].J, adjusted_gaps(1, k)) for k in 1:(N_TAU + 1)]
    D_networks = fill(NaN, length(candidates), B)
    for i in 2:length(candidates)
        D_networks[i, :] = adjusted_gaps(i, candidates[i].moved)
    end
    D_networks[1, :] = adjusted_gaps(1, argmin(p_at_estimate))
    mu_rows = [fit === nothing ? fill(NaN, N_TAU + 1) : vcat(fit.alpha, fit.kappa) for fit in fits]
    points = DataFrame(parameter = [c.moved == 0 ? "estimate" : parameter_labels[c.moved] for c in candidates],
                       deviation_pct = [c.deviation_pct for c in candidates],
                       value = [c.value for c in candidates],
                       p_value = [fits[i] === nothing ? NaN : network_p_value(fits[i].J, D_networks[i, :])
                                  for i in eachindex(candidates)],
                       D = [fit === nothing ? NaN : fit.J for fit in fits],
                       n_usable = [count(isfinite, D_networks[i, :]) for i in eachindex(candidates)])
    for (k, label) in enumerate(parameter_labels)
        points[!, "mu_" * label] = [mu[k] for mu in mu_rows]
    end

    # 4) The interval of every parameter: the deviations that are not rejected.
    interval_rows = map(enumerate(parameter_labels)) do (k, label)
        curve = sort(points[points.parameter .== label, :], :deviation_pct)
        above = curve[curve.deviation_pct .> 0, :]
        below = reverse(curve[curve.deviation_pct .< 0, :])
        upper_pct, upper_status = interval_bound(vcat(0.0, above.deviation_pct), vcat(p_at_estimate[k], above.p_value), level)
        lower_pct, lower_status = interval_bound(vcat(0.0, below.deviation_pct), vcat(p_at_estimate[k], below.p_value), level)
        (parameter = label, estimate = mu_hat[k], lower_pct = lower_pct, upper_pct = upper_pct,
         lower = mu_hat[k] * (1 + lower_pct / 100), upper = mu_hat[k] * (1 + upper_pct / 100),
         lower_status = lower_status, upper_status = upper_status, level = level, p_at_estimate = p_at_estimate[k])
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
                 Dict("D_networks" => D_networks, "e_networks" => e_networks,
                      "derivatives" => permutedims(cat((fit === nothing ? fill(NaN, n_block4, N_TAU + 1) :
                                                        fit.derivatives for fit in fits)...; dims = 3), (3, 1, 2)),
                      "e_data" => rows_of(fit -> fit.e, n_block4),
                      "N_hat" => rows_of(fit -> fit.N_hat, S)))
    open(joinpath(dest, "truth_test_report.txt"), "w") do io
        for out in (stdout, io)
            println(out, "="^72, "\nHOW FAR CAN THE TRUTH BE FROM THE ESTIMATE?  ", now(), "\n", "="^72)
            @printf(out, "  %d networks per candidate; excluded over all candidates: %s\n", B,
                    isempty(failures) ? "none" : join(["$reason $n" for (reason, n) in failures], ", "))
            @printf(out, "  p-value at the estimate, one per parameter: %s\n", join([@sprintf("%.3f", p) for p in p_at_estimate], ", "))
            minimum(p_at_estimate) < level && println(out, "  WARNING: the model is rejected at its own estimate; the intervals below\n",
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
                @printf(out, "  %-10s %8.1f%%   p = %6.3f   D = %10.4g   usable %d\n", row.parameter,
                        row.deviation_pct, row.p_value, row.D, row.n_usable)
            end
        end
    end
    return (points = points, intervals = intervals, outcomes = outcomes)
end
