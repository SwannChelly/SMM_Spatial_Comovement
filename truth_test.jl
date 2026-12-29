##### truth_test.jl — how far from the estimate can the true elasticities be? #####
#
# Confidence interval of ONE elasticity μ_k of μ = (α, κ), whatever the others: a value v is
# imposed, and rejected when the network observed in the data would be an unlikely outcome of the
# model with μ_k = v. With J(e) = e' W e on block 5 and W the Step-2 weight matrix, the same at every v:
#
#   1. The observed network. LR(v) = min_{μ: μ_k = v} J(β̂ − β̄(μ)) − min_μ J(β̂ − β̄(μ)): how much the
#      fit worsens when v is imposed, the other parameters being calibrated at each μ
#      (`constrained_estimate`). The solution of the first minimum is μ₀(v).
#   2. The simulated networks. B networks are drawn from the model at μ₀(v).
#   3. The same loss of fit due to chance. Each network goes through step 1 as if it were the
#      observed one: LR_b(v), with its own two minima.
#   4. p(v) = [1 + Σ_b 1{LR_b(v) ≥ LR(v)}] / (B + 1). The interval is {v : p(v) ≥ 5%}.
#
# Block 5 has more coefficients than elasticities, so the model does not fit it exactly even at the
# estimate. That misfit is the object of the over-identification test. It is subtracted here:
# otherwise a badly fitted block 5 would shorten the interval and a well fitted one would lengthen it.
#
# Step 3 uses the linear approximation of the model at μ₀(v), where the network was drawn:
# min_δ J(e_b − G δ), with e_b = β̂_b − β̄_b(μ₀) (`_world_residual`, as in Step 2), G the derivatives
# of β̄ with respect to the elasticities (`coefficient_derivatives`) and δ their change
# (`adjusted_gap`), with δ_k = 0 for the first minimum. A value costs B evaluations of the model.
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
# Imposed values: deviations from the estimate, in standard errors of each elasticity (`elasticity_standard_errors`).
const TRUTH_GRID_SE    = [-4.0, -3.0, -2.5, -2.0, -1.5, -1.0, -0.5, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0]

"""
    data_as_world() -> NamedTuple

The data in the form of a fake world (`draw_world`): the block-5 coefficients `beta`, the
empty-region shares `G` (S), the sourcing shares `gamma` (T_COL_DIM × S) and the targets of
blocks 1–3. The data and the simulated networks then go through the same functions.
"""
function data_as_world()
    targets = profile_targets()
    return (beta = vec(empirical_moments)[BLOCK_RANGES[5]], G = collect(G_TARGET), gamma = EMP_GAMMA_T_TILDE,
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
        (KAPPA_LO <= kappa <= KAPPA_HI && all(a -> ALPHA_MIN <= a <= ALPHA_MAX, alpha)) || return WORLD_PENALTY
        gap = try data_gap(ref, alpha, kappa) catch; nothing end
        return gap === nothing ? WORLD_PENALTY : dot(gap.e, W * gap.e)
    end
    mu_hat = vcat(ref.alpha, ref.kappa)
    others = setdiff(1:(N_TAU + 1), moved)
    steps  = vcat(0.1 .* max.(abs.(ref.alpha), 0.05), 0.1)[others]
    free = mu_hat[others]
    # Optim's default coefficients depend on the dimension and are degenerate with one free element.
    search_method(first_steps) = NelderMead(initial_simplex = StepSimplexer(first_steps), parameters = Optim.FixedParameters())
    for step_scale in (1.0, 0.5)
        optimum = Optim.optimize(criterion, free, search_method(step_scale .* steps),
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
    coefficient_derivatives(theta_vec) -> Matrix (block 5 × [α ; κ]), or `nothing`

G = ∂β̄/∂μ at the elasticities of `theta_vec`, the other parameters being calibrated on the data at
each point. Central differences on the estimation draws, with the steps of the Nelder–Mead
simplex: β̄ is a step function of μ at fixed draws, so a small step would measure its jumps.
"""
function coefficient_derivatives(theta_vec::AbstractVector)
    ref = world_reference(theta_vec)
    mu0 = vcat(ref.alpha, ref.kappa)
    steps = vcat(0.1 .* max.(abs.(ref.alpha), 0.05), 0.1)
    derivatives = zeros(length(BLOCK_RANGES[5]), N_TAU + 1)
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
α_1 ≤ … ≤ α_K, α in [ALPHA_MIN, ALPHA_MAX] and κ in [KAPPA_LO, KAPPA_HI].
"""
function elasticity_constraints(mu0::AbstractVector)
    n = N_TAU + 1
    unit(k) = Float64.((1:n) .== k)
    rows   = vcat([unit(k + 1) .- unit(k) for k in 1:(N_TAU - 1)], [unit(1), -unit(N_TAU), unit(n), -unit(n)])
    bounds = vcat(zeros(N_TAU - 1), [ALPHA_MIN, -ALPHA_MAX, KAPPA_LO, -KAPPA_HI])
    C = permutedims(reduce(hcat, rows))
    return C, max.(C * mu0 .- bounds, 0.0)
end

"""
    adjusted_gap(e, W, derivatives, mu0, moved) -> min_δ J(e − G δ)

The minimum over the changes δ of the elasticities other than `moved` (0: all of them move), within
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
    elasticity_standard_errors(W, derivatives) -> Vector, one per element of [α ; κ]

Square root of the diagonal of (G'WG)⁻¹, G the derivatives of β̄ at the estimate. It only sets
the spacing of the grid: the interval itself comes from the simulated networks.
"""
elasticity_standard_errors(W::AbstractMatrix, derivatives::AbstractMatrix) =
    sqrt.(diag(pinv(Symmetric(derivatives' * W * derivatives))))

"""
    candidate_truths(theta_hat, standard_errors, grid_se) -> Vector of (moved, deviation_pct, value)

The estimate itself (`moved = 0`), then every element of [α ; κ] moved by each deviation of
`grid_se`, in standard errors. Values outside the search box of the estimation are left out.
"""
function candidate_truths(theta_hat::AbstractVector, standard_errors::AbstractVector, grid_se::AbstractVector{<:Real})
    mu_hat = vcat(theta_hat[alpha_range()], theta_hat[kappa_index()])
    candidates = [(moved = 0, deviation_pct = 0.0, value = NaN)]
    for moved in 1:(N_TAU + 1), deviation in sort(filter(!=(0), grid_se))
        value = mu_hat[moved] + deviation * standard_errors[moved]
        in_box = moved <= N_TAU ? ALPHA_MIN <= value <= ALPHA_MAX : KAPPA_LO <= value <= KAPPA_HI
        in_box && push!(candidates, (moved = moved, deviation_pct = 100 * (value / mu_hat[moved] - 1), value = value))
    end
    return candidates
end

"""
    network_p_value(LR, LR_networks) -> p(v)

The Monte Carlo p-value of the header; networks whose LR_b is not finite are excluded.
"""
function network_p_value(LR::Real, LR_networks::AbstractVector{<:Real})
    usable = filter(isfinite, LR_networks)
    (isempty(usable) || !isfinite(LR)) && return NaN
    return (1 + count(>=(LR), usable)) / (length(usable) + 1)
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
    truth_test(theta_hat, W; B = 199, grid_se, level = 0.05, dest) -> (points, intervals, outcomes)

The test of the header at every value of `candidate_truths`. Writes under `dest`:
  * `truth_test_points.csv`: one row per imposed value: `parameter`, `deviation_pct`, `value`,
    `p_value`, `LR`, `J` (the constrained minimum), `n_usable` networks, the elasticities `mu_*` of μ₀(v);
  * `truth_test_intervals.csv`: one row per parameter: `estimate`, `lower_pct`, `upper_pct`,
    `lower`, `upper` and the status of each bound (`interval_bound`);
  * `truth_test_outcomes.csv`: `counterfactual_outcomes` at every μ₀(v), with its
    `parameter`, `deviation_pct` and `p_value`;
  * `truth_test_draws.npz`: `LR_networks` (value × B, NaN when excluded), `e_networks`
    (value × B × block 5), `e_data` (value × block 5), `derivatives` (value × block 5 × [α ; κ]),
    `N_hat` (value × S);
  * `truth_test_report.txt`.
The row `estimate` belongs to every curve: LR = 0 there, hence p = 1, without any network.
"""
function truth_test(theta_hat::Vector{Float64}, W::AbstractMatrix; B::Int = 199,
                    grid_se::AbstractVector{<:Real} = TRUTH_GRID_SE, level::Float64 = 0.05,
                    dest::AbstractString)
    mkpath(dest)
    W = Matrix{Float64}(W)
    parameter_labels = PARAM_LABELS[vcat(collect(alpha_range()), kappa_index())]
    mu_hat = vcat(theta_hat[alpha_range()], theta_hat[kappa_index()])
    n_regression = length(BLOCK_RANGES[5])

    # 1) The estimate: its fit, and the standard errors that space the imposed values.
    with_derivatives(fit) = (derivatives = coefficient_derivatives(fit.theta_vec);
                             derivatives === nothing ? nothing : (; fit..., derivatives = derivatives))
    ref = world_reference(theta_hat)
    gap = data_gap(ref, ref.alpha, ref.kappa)
    gap === nothing && error("truth_test: the calibration fails at the estimate")
    estimate_fit = with_derivatives((alpha = ref.alpha, kappa = ref.kappa, J = dot(gap.e, W * gap.e), gap...))
    estimate_fit === nothing && error("truth_test: the calibration fails next to the estimate")
    standard_errors = elasticity_standard_errors(W, estimate_fit.derivatives)
    candidates = candidate_truths(theta_hat, standard_errors, grid_se)
    length(candidates) > 1 || error("truth_test: every imposed value is outside the search box; bring the grid closer to 0")

    # 2) The observed network: re-estimate the other elasticities at every imposed value, and
    #    measure how the coefficients respond to the elasticities there.
    println("Truth test: $(length(candidates) - 1) imposed values, $B networks each"); flush(stdout)
    constrained_fits = pmap_progress(candidates[2:end]; label = "observed network") do candidate
        fit = constrained_estimate(theta_hat, W, candidate.moved, candidate.value)
        return fit === nothing ? nothing : with_derivatives(fit)
    end
    fits = vcat(Any[estimate_fit], constrained_fits)
    # The unconstrained minimum: the estimate, unless a constrained search ends slightly lower.
    J_min = minimum(fit.J for fit in fits if fit !== nothing)

    # 3) Draw the networks of every value, in one pool so that no worker waits for a value.
    tasks = [(i, b) for i in 2:length(candidates) if fits[i] !== nothing for b in 1:B]
    network_results = pmap_progress(tasks; label = "simulated networks") do (i, b)
        fit = fits[i]
        gap = _world_residual(fit.theta_vec, fit.N_hat, world_reference(fit.theta_vec),
                              TRUTH_SEED_WORLD + b, TRUTH_SEED_SIM + b)
        return gap.ok ? (Vector{Float64}(gap.e), :none) : (fill(NaN, n_regression), gap.reason)
    end
    e_networks = fill(NaN, length(candidates), B, n_regression)
    failures = Dict{Symbol, Int}()
    for ((i, b), (gap, reason)) in zip(tasks, network_results)
        e_networks[i, b, :] = gap
        reason === :none || (failures[reason] = get(failures, reason, 0) + 1)
    end

    # 4) The same loss of fit on every network, then the p-value of every value.
    LR_networks = fill(NaN, length(candidates), B)
    for (i, b) in tasks
        e_b = e_networks[i, b, :]
        all(isfinite, e_b) || continue
        mu0 = vcat(fits[i].alpha, fits[i].kappa)
        smallest_gap(moved) = adjusted_gap(e_b, W, fits[i].derivatives, mu0, moved)
        LR_networks[i, b] = smallest_gap(candidates[i].moved) - smallest_gap(0)
    end
    LR = [fit === nothing ? NaN : fit.J - J_min for fit in fits]
    points = DataFrame(parameter = [c.moved == 0 ? "estimate" : parameter_labels[c.moved] for c in candidates],
                       deviation_pct = [c.deviation_pct for c in candidates],
                       value = [c.value for c in candidates],
                       p_value = [i == 1 ? 1.0 : network_p_value(LR[i], LR_networks[i, :]) for i in eachindex(candidates)],
                       LR = LR,
                       J = [fit === nothing ? NaN : fit.J for fit in fits],
                       n_usable = [count(isfinite, LR_networks[i, :]) for i in eachindex(candidates)])
    for (k, label) in enumerate(parameter_labels)
        points[!, "mu_" * label] = [fit === nothing ? NaN : vcat(fit.alpha, fit.kappa)[k] for fit in fits]
    end

    # 5) The interval of every parameter: the values that are not rejected.
    interval_rows = map(enumerate(parameter_labels)) do (k, label)
        curve = sort(points[points.parameter .== label, :], :value)
        above = curve[curve.value .> mu_hat[k], :]
        below = reverse(curve[curve.value .< mu_hat[k], :])
        upper, upper_status = interval_bound(vcat(mu_hat[k], above.value), vcat(1.0, above.p_value), level)
        lower, lower_status = interval_bound(vcat(mu_hat[k], below.value), vcat(1.0, below.p_value), level)
        (parameter = label, estimate = mu_hat[k], lower_pct = 100 * (lower / mu_hat[k] - 1),
         upper_pct = 100 * (upper / mu_hat[k] - 1), lower = lower, upper = upper,
         lower_status = lower_status, upper_status = upper_status, level = level)
    end
    intervals = DataFrame(interval_rows)

    # 6) What every imposed value implies for the counterfactuals.
    outcomes = DataFrame(parameter = String[], deviation_pct = Float64[], p_value = Float64[],
                         regime = String[], buyer = String[], outcome = String[], value = Float64[])
    for (i, fit) in enumerate(fits)
        fit === nothing && continue
        for row in counterfactual_outcomes(fit.theta_vec)
            push!(outcomes, (points.parameter[i], points.deviation_pct[i], points.p_value[i], row...))
        end
    end

    CSV.write(joinpath(dest, "truth_test_points.csv"), points)
    CSV.write(joinpath(dest, "truth_test_intervals.csv"), intervals)
    CSV.write(joinpath(dest, "truth_test_outcomes.csv"), outcomes)
    rows_of(f, width) = permutedims(reduce(hcat, (fit === nothing ? fill(NaN, width) : Float64.(f(fit)) for fit in fits)))
    NPZ.npzwrite(joinpath(dest, "truth_test_draws.npz"),
                 Dict("LR_networks" => LR_networks, "e_networks" => e_networks,
                      "derivatives" => permutedims(cat((fit === nothing ? fill(NaN, n_regression, N_TAU + 1) :
                                                        fit.derivatives for fit in fits)...; dims = 3), (3, 1, 2)),
                      "e_data" => rows_of(fit -> fit.e, n_regression),
                      "N_hat" => rows_of(fit -> fit.N_hat, S)))
    open(joinpath(dest, "truth_test_report.txt"), "w") do io
        for out in (stdout, io)
            println(out, "="^72, "\nWHICH VALUES OF EACH ELASTICITY DO THE DATA NOT REJECT?  ", now(), "\n", "="^72)
            @printf(out, "  %d networks per value; excluded over all values: %s\n", B,
                    isempty(failures) ? "none" : join(["$reason $n" for (reason, n) in failures], ", "))
            @printf(out, "  J at the estimate %.4g; smallest J found %.4g\n", estimate_fit.J, J_min)
            @printf(out, "\n  %-10s %10s %10s %10s   %s\n", "parameter", "estimate", "lower", "upper", "bounds")
            for row in eachrow(intervals)
                @printf(out, "  %-10s %10.4f %10.4f %10.4f   %s / %s\n", row.parameter, row.estimate,
                        row.lower, row.upper, row.lower_status, row.upper_status)
            end
            too_few = count(<(ceil(Int, 1 / level) - 1), points.n_usable[2:end])
            too_few > 0 && @printf(out, "\n  WARNING: %d values keep too few networks to be rejected at %.0f%%, whatever the data.\n",
                                   too_few, 100 * level)
            println(out, "\n  Average outcomes at the estimate, and their range over the values not rejected:")
            for group in groupby(outcomes[outcomes.buyer .== "average", :], [:regime, :outcome])
                kept = group.value[group.p_value .>= level]
                @printf(out, "  %-14s %-18s %10.4f   [%10.4f, %10.4f]\n", group.regime[1], group.outcome[1],
                        group.value[1], minimum(kept), maximum(kept))
            end
            println(out, "\n  p-value along each curve:")
            for row in eachrow(points)
                @printf(out, "  %-10s %8.1f%%   p = %6.3f   LR = %10.4g   usable %d\n", row.parameter,
                        row.deviation_pct, row.p_value, row.LR, row.n_usable)
            end
        end
    end
    return (points = points, intervals = intervals, outcomes = outcomes)
end
