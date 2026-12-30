##### Confidence intervals of the moments, targeted and untargeted #####
# For a run finished before moment_intervals.jl existed (main.jl now calls it after Step 4). From the
# repository's parent directory:
#
#     julia SMM_Spatial_Comovement/main_moment_intervals.jl <industry> [relax_n_lo] [regression]
#
# Re-draws the worlds of Step 4 and evaluates the moments at their saved estimates; nothing is
# re-estimated. Writes `step3/inference_world/moment_intervals.npz`, read by model_report.ipynb.
# ENV: N_WORKERS (50). run.sh stops every Julia process: do not start it while this script runs.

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
@everywhere include("moment_intervals.jl")

include("load_finished_run.jl")

moment_intervals(theta_hat_2, W_world; dest = joinpath(step3_dir, "inference_world"))
