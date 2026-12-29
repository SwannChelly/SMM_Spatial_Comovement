##### test_ppml_newton.jl #####
# Gate for `_poisson_newton` (model_CP.jl), the Poisson regression of block 5 with one
# absorbed fixed effect. STANDALONE (no data, no worker pool). Run from anywhere:
#
#     julia SMM_Spatial_Comovement/test/test_ppml_newton.jl
#
# On simulated counts shaped like block 5 (many zeros to large counts, distance dummies and
# ln n, groups without supplier, groups of one cell) it checks that
#   (1) the scores of β̂ and of every fixed effect are zero, with a_g = log(Y_g / Σ exp(x'β̂));
#   (2) groups without supplier or with one cell do not change β̂;
#   (3) a distance category without any supplier is reported as a failed fit (β̂ = −∞).

using Random, NPZ, DataFrames, CSV, Distributions, Statistics, QuasiMonteCarlo,
      LinearAlgebra, Printf, SpecialFunctions, Optim
include(joinpath(@__DIR__, "..", "model_CP.jl"))

const MAX_ITER = 100
pass = true
check(name, ok) = (global pass &= ok; @printf("  [%s] %s\n", ok ? "PASS" : "FAIL", name))

rng = MersenneTwister(20261227)
n_groups, group_size = 60, 12
fe_group = vcat(repeat(1:n_groups, inner = group_size), [n_groups + 1])     # the last group has one cell
n_rows = length(fe_group); group_rows = build_fe_group_rows(fe_group)
for (name, mean_eta) in (("rare suppliers", -2.0), ("about one per cell", 0.0), ("many suppliers", 3.0))
    n_failed = 0; worst_score = 0.0; worst_gap = 0.0; most_iterations = 0
    for _ in 1:200
        distance_class = rand(rng, 0:3, n_rows)
        X = hcat([Float64.(distance_class .== c) for c in 1:3]..., randn(rng, n_rows))
        eta = mean_eta .+ X * [-0.3, -0.7, -1.0, 0.8] .+ 0.8 .* randn(rng, n_groups + 1)[fe_group]
        y = Float64.(rand.(rng, Poisson.(exp.(eta))))
        y[group_rows[1]] .= 0.0                                             # a group without supplier
        iterations = Ref(0)
        beta = _poisson_newton(y, X, group_rows; max_iter = MAX_ITER, iters_out = iterations)
        n_failed += !(all(isfinite, beta) && iterations[] < MAX_ITER)
        fitted = exp.(X * beta)
        for rows in group_rows
            fitted[rows] .*= sum(y[rows]) / sum(fitted[rows])
        end
        worst_score = max(worst_score, maximum(abs, X' * (y .- fitted)))
        beta_informative = _poisson_newton(y, X, group_rows[2:n_groups]; max_iter = MAX_ITER)
        worst_gap = max(worst_gap, maximum(abs, beta .- beta_informative))
        most_iterations = max(most_iterations, iterations[])
    end
    check(@sprintf("%-19s failed fits %d/200, max |score| %.1e, uninformative groups move β̂ by %.1e, max iterations %d",
                   name, n_failed, worst_score, worst_gap, most_iterations),
          n_failed == 0 && worst_score < 1e-6 && worst_gap == 0)
end

distance_class = rand(rng, 0:3, n_rows)
X = hcat([Float64.(distance_class .== c) for c in 1:3]..., randn(rng, n_rows))
y = Float64.(rand(rng, Poisson(2.0), n_rows)); y[distance_class .== 3] .= 0.0
iterations = Ref(0)
separated = try
    beta = _poisson_newton(y, X, group_rows; max_iter = MAX_ITER, iters_out = iterations)
    !(all(isfinite, beta) && iterations[] < MAX_ITER)
catch e
    e isa LinearAlgebra.SingularException
end
check("a category without any supplier is a failed fit", separated)
println(pass ? "GATE: PASS" : "GATE: FAIL")
exit(pass ? 0 : 1)
