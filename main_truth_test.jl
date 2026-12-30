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

include("load_finished_run.jl")
grid_se  = haskey(ENV, "TRUTH_GRID") ? parse.(Float64, split(ENV["TRUTH_GRID"], ",")) : TRUTH_GRID_SE

truth_test(theta_hat_2, W_world; B = parse(Int, get(ENV, "TRUTH_B", "199")), grid_se = grid_se,
           dest = joinpath(step3_dir, "truth_test"))
println("\nDone. Results under $(joinpath(step3_dir, "truth_test"))")
