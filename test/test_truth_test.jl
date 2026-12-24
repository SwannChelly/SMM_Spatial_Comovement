##### test_truth_test.jl #####
# Gate for truth_test.jl (how far from the estimate the true elasticities can be).
# STANDALONE + PRINT-ONLY. Run from the directory holding the baseline:
#
#     python3 SMM_Spatial_Comovement/test/make_synthetic_baseline.py ./baseline_syn
#     julia -p 3 SMM_Spatial_Comovement/test/test_truth_test.jl syn [n_coef] [n_tau]
#
#   (1) The data go through the test as they go through the estimation: e(μ̂) is the block-4
#       residual of `full_SMM` at the profiled estimate, with the same N̂_s.
#   (2) The constrained estimate holds the moved elasticity, keeps α_1 ≤ … ≤ α_K and does not
#       do worse than its starting point.
#   (3) The p-value and the interval bounds on hand-made curves.
#   (4) `truth_test` end to end: files written, x = 0 shared, two runs identical.

using Distributed
@everywhere using Random, NPZ, DataFrames, CSV, Distributions, Statistics, QuasiMonteCarlo,
                  LinearAlgebra, Printf, SpecialFunctions, Optim
const REPO = normpath(joinpath(@__DIR__, ".."))
@everywhere include(joinpath($REPO, "model_CP.jl"))
@everywhere include(joinpath($REPO, "profiling.jl"))
@everywhere include(joinpath($REPO, "inference.jl"))
@everywhere include(joinpath($REPO, "truth_test.jl"))

industry        = length(ARGS) >= 1 ? ARGS[1] : "syn"
n_coef          = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 4
n_tau           = length(ARGS) >= 3 ? parse(Int, ARGS[3]) : n_coef
n_rho_inference = 1000
relax_n_lo      = false
input_folder    = get(ENV, "INPUT_FOLDER", "./baseline_$industry")
output_folder   = mktempdir()
include(joinpath(REPO, "load_parameters.jl"))

pass = true
check(name, ok) = (global pass &= ok; @printf("  [%s] %s\n", ok ? "PASS" : "FAIL", name))

theta_start = vcat(agg_labor_share, agg_industry_share, ones(R_downstream), collect(TAU_PRIOR),
                   KAPPA_PRIOR, vec(permutedims(T_rs_init))[T_MASK])
theta_vec = profile_theta(theta_start).theta_vec
n_block4  = length(BLOCK_RANGES[4])
W = Matrix(1.0I, n_block4, n_block4)
ref = world_reference(theta_vec)

println("\n(1) The gap of the data at the estimate")
gap = data_gap(ref, ref.alpha, ref.kappa)
_, simulated = full_SMM(theta_vec)
residual = (vec(empirical_moments) .- moments_to_vec(simulated))[BLOCK_RANGES[4]]
check("e(μ̂) equals the block-4 residual of full_SMM (gap $(round(maximum(abs, gap.e .- residual), sigdigits = 2)))",
      maximum(abs, gap.e .- residual) < 1e-6)
check("N̂_s equals the estimation's", gap.N_hat == granular_report(theta_vec).N_hat)

println("\n(2) The constrained estimate")
for moved in 1:(N_TAU + 1)
    value = 1.3 * vcat(ref.alpha, ref.kappa)[moved]
    start_alpha, start_kappa = constrained_elasticities(vcat(ref.alpha, ref.kappa)[setdiff(1:(N_TAU + 1), moved)], moved, value)
    start_gap = data_gap(ref, start_alpha, start_kappa)
    fit = constrained_estimate(theta_vec, W, moved, value; max_iter = 20)
    check("element $moved: held at its value, increasing α",
          vcat(fit.alpha, fit.kappa)[moved] == value && issorted(fit.alpha))
    check("element $moved: J = $(round(fit.J, sigdigits = 4)) ≤ $(round(dot(start_gap.e, start_gap.e), sigdigits = 4)) at the start",
          fit.J <= dot(start_gap.e, start_gap.e))
end

println("\n(3) p-value and bounds")
check("p-value counts the networks at least as far, plus one", network_p_value(2.0, [1.0, 2.0, 3.0, NaN]) == 3 / 4)
check("bound interpolated at the level", interval_bound([0.0, 10.0, 20.0], [0.9, 0.10, 0.0], 0.05) == (15.0, "ok"))
check("bound beyond the grid", interval_bound([0.0, 10.0], [0.9, 0.5], 0.05) == (10.0, "beyond_grid"))
check("the farthest value that is not rejected sets the bound",
      interval_bound([0.0, 10.0, 20.0, 30.0], [0.9, 0.01, 0.10, 0.0], 0.05) == (25.0, "ok"))
check("empty set", interval_bound([0.0, 10.0], [0.01, 0.0], 0.05)[2] == "empty")

println("\n(4) End to end")
destinations = (mktempdir(), mktempdir())
results = [truth_test(theta_vec, W; B = 12, grid_pct = [-50.0, 50.0], dest = dest) for dest in destinations]
check("two runs identical", isequal(results[1].points, results[2].points))
check("one curve per elasticity, one shared estimate",
      nrow(results[1].points) == 1 + 2 * (N_TAU + 1) && count(==("estimate"), results[1].points.parameter) == 1)
check("every p-value in (0, 1]", all(p -> isnan(p) || 0 < p <= 1, results[1].points.p_value))
check("two runs give the same outcomes", isequal(results[1].outcomes, results[2].outcomes))
stats = incidence_stats(theta_vec)
prices_at(params) = begin
    chi_L, chi_s, A, alpha, T_vec, foreign_scale = unpack_params(params)
    compute_prices_analytical(chi_L, chi_s, A, reshape(collect(T_vec), S, R), build_tau(alpha);
                              PhiF = foreign_scale_by_buyer(foreign_scale)), chi_L
end
prices, chi_L = prices_at(theta_vec)
check("D_r − 1 lies between zero and the intermediate share of cost",
      all(0 .< stats.amplification_by_buyer .<= (1 - chi_L) .* (prices.P_r ./ prices.c_r) .^ (1 - lambda) .+ 1e-12))
check("files written", all(isfile(joinpath(destinations[1], name)) for name in
      ("truth_test_points.csv", "truth_test_intervals.csv", "truth_test_outcomes.csv", "truth_test_draws.npz", "truth_test_report.txt")))

println("\n", pass ? "ALL TRUTH-TEST GATES PASS" : "SOME TRUTH-TEST GATES FAILED")
exit(pass ? 0 : 1)
