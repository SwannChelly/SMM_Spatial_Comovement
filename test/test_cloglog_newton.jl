##### test_cloglog_newton.jl #####
# Gate for `_cloglog_newton` (model_CP.jl): the cloglog of block 5, fitted by Newton's method
# with one absorbed fixed effect. STANDALONE (no data, no worker pool). Run from anywhere:
#
#     julia SMM_Spatial_Comovement/test/test_cloglog_newton.jl
#
# At a maximum of the (concave) likelihood every score is zero. On simulated networks shaped
# like block 5 (rare to near-certain supply, distance dummies and ln n), on fractional
# outcomes and with weights, the gate recovers each fixed effect from its own score equation
# and checks that the scores of β̂ are zero, and that the fit stopped before the cap.

using Random, NPZ, DataFrames, CSV, Distributions, Statistics, QuasiMonteCarlo,
      LinearAlgebra, Printf, SpecialFunctions, Optim
include(joinpath(@__DIR__, "..", "model_CP.jl"))

const MAX_ITER = 100

"Largest |score| of β at `beta`, each fixed effect solving its own score equation (bisection)."
function max_abs_score(beta, y, X, w, fe_group)
    score_beta = zeros(length(beta))
    for group in unique(fe_group)
        rows = findall(==(group), fe_group)
        X_beta = X[rows, :] * beta
        score(a) = [w[i] * (y[i] * (u > 700 ? 0.0 : u / expm1(u)) - (1 - y[i]) * u)
                    for (i, u) in zip(rows, exp.(X_beta .+ a))]
        lower, upper = -40.0, 40.0
        for _ in 1:200
            middle = (lower + upper) / 2
            sum(score(middle)) > 0 ? (lower = middle) : (upper = middle)
        end
        score_beta .+= X[rows, :]' * score(lower)
    end
    return maximum(abs, score_beta)
end

rng = MersenneTwister(20261227)
n_groups, group_size = 60, 12
fe_group = repeat(1:n_groups, inner = group_size); n_rows = length(fe_group)
pass = true
for (name, mean_eta, fractional, weighted) in
        (("rare supply", -2.5, false, false), ("balanced", -0.4, false, false),
         ("near-certain supply", 1.2, false, false),
         ("fractional outcome", -0.4, true, false), ("weighted", -0.4, false, true))
    n_failed = 0; worst_score = 0.0; most_iterations = 0
    for _ in 1:200
        distance_class = rand(rng, 0:3, n_rows)
        X = hcat([Float64.(distance_class .== c) for c in 1:3]..., randn(rng, n_rows))
        eta = mean_eta .+ X * [-0.1, -0.3, -0.4, 1.0] .+ 0.5 .* randn(rng, n_groups)[fe_group]
        supply_probability = -expm1.(-exp.(eta))
        y = fractional ? clamp.(supply_probability .+ 0.1 .* randn(rng, n_rows), 0, 1) :
                         Float64.(rand(rng, n_rows) .< supply_probability)
        w = weighted ? 0.5 .+ rand(rng, n_rows) : ones(n_rows)
        # Groups without variation carry no information: dropped, as in `cell_cloglog_beta`.
        kept = [std(y[fe_group .== group]) > 0 for group in 1:n_groups][fe_group]
        y, X, w, group = y[kept], X[kept, :], w[kept], fe_group[kept]
        iterations = Ref(0)
        beta = _cloglog_newton(y, X, w, group; max_iter = MAX_ITER, iters_out = iterations)
        n_failed += !(all(isfinite, beta) && iterations[] < MAX_ITER)
        worst_score = max(worst_score, max_abs_score(beta, y, X, w, group))
        most_iterations = max(most_iterations, iterations[])
    end
    ok = n_failed == 0 && worst_score < 1e-7
    global pass &= ok
    @printf("  [%s] %-20s failed fits %d/200, max |score| %.1e, max iterations %d\n",
            ok ? "PASS" : "FAIL", name, n_failed, worst_score, most_iterations)
end
println(pass ? "GATE: PASS" : "GATE: FAIL")
exit(pass ? 0 : 1)
