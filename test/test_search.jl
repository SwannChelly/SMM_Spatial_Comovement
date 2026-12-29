##### test_search.jl #####
# Gate for `tiktak` (optimizer.jl), the global search over (α, κ). STANDALONE (no data).
# Run from anywhere, with or without workers:
#
#     julia SMM_Spatial_Comovement/test/test_search.jl
#
# On criteria whose minimum is known it checks that the search
#   (1) finds the global minimum of a criterion with many local minima, rejected points included;
#   (2) finds a minimum lying on a bound of the box;
#   (3) never returns a loss above the loss at the start;
#   (4) gives the same result with and without workers.

using Distributed
@everywhere using Random, NPZ, DataFrames, CSV, Distributions, Statistics, QuasiMonteCarlo,
                  LinearAlgebra, Printf, SpecialFunctions, Optim
@everywhere include(joinpath($(joinpath(@__DIR__, "..")), "model_CP.jl"))
@everywhere include(joinpath($(joinpath(@__DIR__, "..")), "optimizer.jl"))

pass = true
check(name, ok) = (global pass &= ok; @printf("  [%s] %s\n", ok ? "PASS" : "FAIL", name))
lb, ub = [1e-4, -1.0], [1.5, 3.0]

# (1) A bowl with ripples: minima spaced by 0.25 (α) and 0.5 (κ), the global one at the
#     centre with loss 0; points with α > 1.3 are rejected, as when the profile fails.
#     An anonymous function, so that `pmap` can send it to workers added later.
const rippled = (x, centre) -> begin
    x[1] > 1.3 && return Inf
    gap = (x .- centre) ./ [0.25, 0.5]
    return sum(gap .^ 2) + 0.5 * sum(1 .- cos.(2π .* gap))
end
worst_loss = 0.0; best_not_above_start = true
rng = MersenneTwister(20261227)
for instance in 1:20
    centre = [0.1 + 1.1 * rand(rng), -0.8 + 3.6 * rand(rng)]
    start = lb .+ rand(rng, 2) .* (ub .- lb)
    search = tiktak(x -> rippled(x, centre), lb, ub; start = start, n_pretest = 200, n_local = 10, seed = instance)
    global worst_loss = max(worst_loss, search.best_loss)
    global best_not_above_start &= search.best_loss <= rippled(start, centre)
end
check(@sprintf("global minimum among many: worst loss %.1e over 20 criteria", worst_loss), worst_loss < 1e-6)
check("the loss is never above the loss at the start", best_not_above_start)

# (2) The minimum on the lower bound of α.
search = tiktak(x -> (x[1] + 0.2)^2 + (x[2] - 0.9)^2, lb, ub; start = [0.4, 0.2], n_pretest = 200, n_local = 10)
check(@sprintf("minimum on a bound: α = %.4f, κ = %.4f", search.best_x...),
      search.best_x[1] - lb[1] < 5e-3 && abs(search.best_x[2] - 0.9) < 5e-3)

# (4) The same search on this process alone and on two workers.
run_search() = tiktak(x -> rippled(x, [0.42, 0.25]), lb, ub; start = [0.4, 0.2], n_pretest = 200, n_local = 10)
first_run = run_search()
new_workers = addprocs(2)
@everywhere new_workers begin
    using Random, NPZ, DataFrames, CSV, Distributions, Statistics, QuasiMonteCarlo, LinearAlgebra, Printf, SpecialFunctions, Optim
end
for file in ("model_CP.jl", "optimizer.jl")
    path = joinpath(@__DIR__, "..", file)
    @everywhere new_workers include($path)
end
second_run = run_search()
check("same result with two more workers", first_run.best_x == second_run.best_x && first_run.local_loss == second_run.local_loss)

println(pass ? "GATE: PASS" : "GATE: FAIL")
exit(pass ? 0 : 1)
