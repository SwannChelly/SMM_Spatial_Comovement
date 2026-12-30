##### Identification profiles of α and κ, for a finished run #####
# main.jl computes them after Step 4 (step 4b); this script is for a run finished before, or to
# change the grid. From the repository's parent directory:
#
#     julia SMM_Spatial_Comovement/main_identification_profiles.jl <industry> [relax_n_lo] [regression]
#
# Each elasticity is swept around θ̂_2 with the other held at the bounds of its Step-4 interval
# and at the estimate (sensitivity.jl, `identification_profiles`); nothing is re-estimated.
# Writes `step3/sensitivity/identification_*.npz`, read by model_report.ipynb.
# ENV: N_WORKERS (50), IDENT_G (15 grid points). run.sh stops every Julia process: do not start
# it while this script runs.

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
@everywhere include("sensitivity.jl")

include("load_finished_run.jl")

draws_path = joinpath(step3_dir, "inference_world", "world_inference_draws.npz")
isfile(draws_path) || error("$draws_path not found: Step 4 of run.sh gives the bounds of the intervals")
identification_profiles(theta_hat_2, NPZ.npzread(draws_path)["thetas"];
                        G = parse(Int, get(ENV, "IDENT_G", "15")),
                        dest = joinpath(step3_dir, "sensitivity"))
