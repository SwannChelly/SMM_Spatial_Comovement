##### Confidence interval of each elasticity, by inverting a test #####
# To run AFTER run.sh, from the repository's parent directory (truth_test.jl has the method):
#
#     julia SMM_Spatial_Comovement/main_truth_test.jl <industry> [relax_n_lo] [regression]
#
# It reads the finished run (θ̂_2 and the Step-2 weight matrix), with the specification of that
# run, and writes `step3/truth_test/`, which model_report.ipynb plots. Defaults: those of
# run.sh (true, ppml). ENV: N_WORKERS (50), TRUTH_B networks per imposed value (199), TRUTH_GRID, the
# imposed values as deviations from the estimate in standard errors, separated by commas.
# run.sh stops every Julia process: do not start it while this script runs.

using Distributed

n_workers = parse(Int, get(ENV, "N_WORKERS", "50"))
heap_hint = get(ENV, "WORKER_HEAP_HINT", "2G")
addprocs(max(n_workers - 1, 0); exeflags = isempty(heap_hint) ? `` : `--heap-size-hint=$heap_hint`)
println("Using $n_workers processes")

@everywhere using Random, NPZ, DataFrames, CSV, Distributions, Statistics, QuasiMonteCarlo,
                  LinearAlgebra, Printf, SpecialFunctions, Optim
@everywhere include("model_CP.jl")
@everywhere include("profiling.jl")
@everywhere include("optimizer.jl")
@everywhere include("inference.jl")
@everywhere include("truth_test.jl")

industry   = length(ARGS) >= 1 ? ARGS[1] : "auto"
relax_n_lo = length(ARGS) >= 2 ? lowercase(strip(ARGS[2])) in ("true", "1", "yes") : true
regression = length(ARGS) >= 3 ? String(strip(ARGS[3])) : "ppml"
n_rho_inference = 10_000   # unused, expected by load_parameters.jl

input_folder  = "./baseline_$industry"
output_folder = "./reporting_$(industry)_profiled_aa_gran_kappa" * (relax_n_lo ? "_nlo1" : "") *
                (regression == "ppml" ? "_ppml" : "") * "_pso"
step3_dir     = joinpath(output_folder, "step3")
for required in (joinpath(step3_dir, "theta_hat_2.npy"), joinpath(output_folder, "step2", "W_world.npy"),
                 joinpath(step3_dir, "granular_diagnostics.npz"))
    isfile(required) || error("$required not found: run run.sh on $industry first")
end

# The specification of the run: block 5, trade costs, and the bound on N_s, which also sets the draws.
read_scalar(name) = Int(first(NPZ.npzread(joinpath(output_folder, name))))
n_coef = read_scalar("n_reg_coef.npy")
n_tau  = read_scalar("n_tau.npy") == 1 ? 1 : n_coef
run_diagnostics = NPZ.npzread(joinpath(step3_dir, "granular_diagnostics.npz"))
n_draw_run = Int(first(run_diagnostics["n_draw"]))
if isfile(joinpath(output_folder, "n_max.npy"))
    ENV["N_MAX"] = string(read_scalar("n_max.npy"))
elseif !haskey(ENV, "N_MAX") && n_draw_run > 2000
    # A run older than n_max.npy: the automatic draw count never exceeds 2000, so this one is its --n_max.
    ENV["N_MAX"] = string(n_draw_run)
    println("n_max.npy not found: N_MAX = $n_draw_run, the number of varieties the run simulated")
end
include("load_parameters.jl")
N_rho == n_draw_run || error("this session simulates $N_rho varieties and the run used $n_draw_run: " *
                             "set the environment variable N_MAX to the --n_max of the run")
isapprox(vec(run_diagnostics["G0_target"]), collect(G_TARGET); atol = 1e-8) ||
    @warn "The run targeted other shares of cells without a supplier than this session (older code or " *
          "baseline): its estimate does not match these targets, re-run run.sh before reading the test"

theta_hat_2 = Vector{Float64}(vec(NPZ.npzread(joinpath(step3_dir, "theta_hat_2.npy"))))
length(theta_hat_2) == last(t_param_range()) ||
    error("theta_hat_2.npy does not have the layout of $input_folder: was the baseline changed since the run?")
W_world  = NPZ.npzread(joinpath(output_folder, "step2", "W_world.npy"))
grid_se  = haskey(ENV, "TRUTH_GRID") ? parse.(Float64, split(ENV["TRUTH_GRID"], ",")) : TRUTH_GRID_SE

truth_test(theta_hat_2, W_world; B = parse(Int, get(ENV, "TRUTH_B", "199")), grid_se = grid_se,
           dest = joinpath(step3_dir, "truth_test"))
println("\nDone. Results under $(joinpath(step3_dir, "truth_test"))")
