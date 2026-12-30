##### Three-step SMM — main specification #####
# Granular varieties, comparative advantage T_{a(l)s} n_ls^κ at the attraction-area
# level, cell-level Poisson regression of the number of suppliers. The search runs over (α, κ); T and the
# aggregates (χ^L, χ^s, A) are profiled out of it (profiling.jl).
#
#   Step 1  identity-weighted search on [α ; κ], loss on block 5   → θ̂_1   (step1/)
#   Step 2  W = Cov(β_world − β_sim)⁻¹ over fake worlds at θ̂_1     (step2/), and
#           with INFERENCE_THETA1=1 only, inference at θ̂_1 from fake worlds, W = I as in
#           Step 1 (step2/inference_world/); no later step reads it
#   Step 3  W-weighted search on [α ; κ], loss on block 5      → θ̂_2   (step3/)
#   Step 4  inference from fake worlds at θ̂_2, whole chain re-estimated
#           in each                                         (step3/inference_world/)
#   Steps 2 and 4 end with the moment sensitivity at θ̂_1 / θ̂_2 (sensitivity.jl):
#           one-parameter profiles and a common-random-numbers Jacobian (<step>/sensitivity/);
#           after Step 4, the identification profiles (α at three values of κ and the reverse)
#   Post-hoc: the firm-level economy at θ̂_1 and θ̂_2 (suppliers.parquet, ...)
#
# Usage: julia main.jl <industry> <n_coef> <n_tau> <n_rho_inf> <relax_n_lo> <regression>
# (run.sh builds the call). No data covariance is used: W and the inference both come
# from worlds drawn from the model (inference.jl). World counts: ENV WORLD_B_W (1000),
# WORLD_B_INF (500). ENV INFERENCE_THETA1 (0): run the inference at θ̂_1 too.

using Distributed
using Dates

n_workers = parse(Int, get(ENV, "N_WORKERS", "50"))
# Each worker is a separate process sizing its GC against total memory: cap its heap.
heap_hint = get(ENV, "WORKER_HEAP_HINT", "2G")
addprocs(max(n_workers - 1, 0); exeflags = isempty(heap_hint) ? `` : `--heap-size-hint=$heap_hint`)
println("Using $n_workers processes")

using Random
seed = 1234
Random.seed!(seed)
@everywhere using Random
@everywhere Random.seed!($seed)
@everywhere using NPZ, DataFrames, CSV, Distributions, Plots, Statistics, Parquet,
                  QuasiMonteCarlo, LinearAlgebra, Printf, SpecialFunctions, Optim

@everywhere include("model_CP.jl")
@everywhere include("profiling.jl")
@everywhere include("optimizer.jl")
@everywhere include("reporting.jl")
@everywhere include("inference.jl")
@everywhere include("sensitivity.jl")
@everywhere include("moment_intervals.jl")

############## Arguments ##############

industry        = length(ARGS) >= 1 ? ARGS[1] : "auto"
n_coef          = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 4
n_tau           = length(ARGS) >= 3 && !isempty(strip(ARGS[3])) ? parse(Int, ARGS[3]) : 1
n_rho_inference = length(ARGS) >= 4 ? parse(Int, ARGS[4]) : 10_000   # unused since the fake-world inference
relax_n_lo      = length(ARGS) >= 5 ? lowercase(strip(ARGS[5])) in ("true", "1", "yes") : true
# n_coef names the block-5 specification and its input files: 1 = ln d, 4 = the distance
# categories against the downstream ZE (3 coefficients). n_tau = 1: one distance elasticity, τ = d^α (main specification);
# n_tau = n_coef: one α per distance segment.
regression          = length(ARGS) >= 6 && !isempty(strip(ARGS[6])) ? String(strip(ARGS[6])) : "ppml"
regression in ("ppml", "cloglog") || error("regression must be ppml or cloglog, got $regression")
n_coef in (1, 4) || error("n_coef must be 1 or 4, got $n_coef")
n_tau in (1, n_coef) || error("n_tau must be 1 (τ = d^α) or n_coef (one α per distance segment), got $n_tau")
n_rho_inference >= 1 || error("n_rho_inf must be ≥ 1")
println("Industry: $industry | n_coef: $n_coef | n_tau: $n_tau | n_rho_inf: $n_rho_inference | relax_n_lo: $relax_n_lo | regression: $regression")

run_step1 = true
run_step2 = true
run_step3 = true
run_step4 = true
B_w     = parse(Int, get(ENV, "WORLD_B_W", "1000"))    # fake worlds for W (Step 2)
B_inf   = parse(Int, get(ENV, "WORLD_B_INF", "500"))   # fake worlds for inference (Step 4)
run_inference_theta1 = get(ENV, "INFERENCE_THETA1", "0") == "1"   # Step 2b, optional: Step 4 is the inference reported
# Moment sensitivity (sensitivity.jl): one-parameter profiles + CRN Jacobian at θ̂_1
# (step2/sensitivity) and θ̂_2 (step3/sensitivity). SENS=0 skips it.
run_sens = get(ENV, "SENS", "1") != "0"
sens_K   = parse(Int, get(ENV, "SENS_K", "10"))     # independent draw sets
sens_G   = parse(Int, get(ENV, "SENS_G", "15"))     # profile grid points

input_folder  = "./baseline_$industry"
output_folder = "./reporting_$(industry)_profiled_aa_gran_kappa" * (relax_n_lo ? "_nlo1" : "") *
                (regression == "ppml" ? "_ppml" : "") * "_pso"
mkpath(output_folder)

include("load_parameters.jl")
NPZ.npzwrite(joinpath(output_folder, "n_reg_coef.npy"), n_coef)
NPZ.npzwrite(joinpath(output_folder, "n_tau.npy"), N_TAU)   # the number of α's (3 with bins)
NPZ.npzwrite(joinpath(output_folder, "n_max.npy"), N_MAX)   # the --n_max of the run, read by main_truth_test.jl
# θ of the run, read by Python. Without Step 1, the steps on disk must have been run at this θ.
theta_file = joinpath(output_folder, "theta.npy")
if run_step1
    NPZ.npzwrite(theta_file, theta)
else
    check_run_theta(output_folder)
end

step1_dir = joinpath(output_folder, "step1")
step3_dir = joinpath(output_folder, "step3")
read_params(path) = (stored = NPZ.npzread(path); ndims(stored) > 1 ? stored[:, 1] : stored)   # a vector, or the first column of a stored matrix

############## Step 1 — identity-weighted optimisation ##############

if run_step1
    println("\n" * "="^70 * "\nSTEP 1: identity-weighted optimisation\n" * "="^70)
    # α₀ from the data prior; with distance bins, the per-segment elasticities computed from
    # the bin coefficients in load_parameters.jl (ALPHA_BIN_INIT). The aggregates and T (with the
    # foreign scales) are placeholders: the profile overwrites them.
    alpha_init = N_TAU == 1 ? [P_alpha] : copy(ALPHA_BIN_INIT)
    warm_start = vcat(agg_labor_share, agg_industry_share, ones(R_downstream), alpha_init,
                      KAPPA_PRIOR, vec(permutedims(T_rs_init))[T_MASK])
    theta_hat_1, _ = run_optimization(; start = warm_start, output_subfolder = "step1")
    NPZ.npzwrite(joinpath(step1_dir, "theta_hat_1.npy"), theta_hat_1)
    report_granular(theta_hat_1, step1_dir; industry = industry, label = "theta_1")
end
theta_hat_1 = read_params(joinpath(step1_dir, "theta_hat_1.npy"))

############## Steps 2–4 — fake worlds drawn from the model ##############

if run_step2
    println("\n" * "="^70 * "\nSTEP 2: weight matrix from $B_w fake worlds at θ̂_1\n" * "="^70)
    world_weight_matrix(theta_hat_1; B = B_w, dest = joinpath(output_folder, "step2"))
    if run_inference_theta1
        # Inference on the Step-1 estimator: the same whole-chain re-estimation as Step 4, at
        # θ̂_1 and with Step 1's weighting (identity on block 5; γ, blocks 1–3 and G are matched
        # exactly in each world by the profile and the N bisection). Seeds disjoint from Step 4.
        println("\n" * "="^70 * "\nSTEP 2b: inference from $B_inf fake worlds at θ̂_1 (W = I)\n" * "="^70)
        world_inference(Vector{Float64}(theta_hat_1), Matrix(1.0I, length(BLOCK_RANGES[5]), length(BLOCK_RANGES[5]));
                        B = B_inf, dest = joinpath(output_folder, "step2", "inference_world"),
                        tcol_names = _tcol_names, sector_names = string.(SECTOR_NAMES),
                        seed_world = 31_000_000, seed_sim = 32_000_000, label = "θ̂_1, W = I")
    end
    report_granular(theta_hat_1, joinpath(output_folder, "step2"); industry = industry, label = "theta_1")
    if run_sens
        println("\n" * "="^70 * "\nSTEP 2c: moment sensitivity at θ̂_1\n" * "="^70)
        run_sensitivity(Vector{Float64}(theta_hat_1), joinpath(output_folder, "step2", "sensitivity");
                        K = sens_K, G = sens_G)
    end
end
W_world = NPZ.npzread(joinpath(output_folder, "step2", "W_world.npy"))

if run_step3
    println("\n" * "="^70 * "\nSTEP 3: W-weighted optimisation of [α ; κ] (block 5)\n" * "="^70)
    theta_hat_2, _ = run_optimization(; start = theta_hat_1, weight_matrix = W_world,
                                      output_subfolder = "step3")
    NPZ.npzwrite(joinpath(step3_dir, "theta_hat_2.npy"), theta_hat_2)
end

if run_step4
    println("\n" * "="^70 * "\nSTEP 4: inference from $B_inf fake worlds at θ̂_2\n" * "="^70)
    theta_hat_2 = read_params(joinpath(step3_dir, "theta_hat_2.npy"))
    world_inference(Vector{Float64}(theta_hat_2), W_world; B = B_inf,
                    dest = joinpath(step3_dir, "inference_world"),
                    tcol_names = _tcol_names, sector_names = string.(SECTOR_NAMES),
                    label = "θ̂_2, W = Ω̃⁻¹")
    # Moments predicted by each re-estimated world, and their gaps; the estimation is already saved.
    try
        moment_intervals(Vector{Float64}(theta_hat_2), W_world; dest = joinpath(step3_dir, "inference_world"))
    catch e
        @warn "moment intervals failed: $e. Run main_moment_intervals.jl"
    end
    report_granular(theta_hat_2, step3_dir; industry = industry, label = "theta_2")
    if run_sens
        println("\n" * "="^70 * "\nSTEP 4b: moment sensitivity at θ̂_2\n" * "="^70)
        run_sensitivity(Vector{Float64}(theta_hat_2), joinpath(step3_dir, "sensitivity");
                        K = sens_K, G = sens_G)
        # α swept at three values of κ and the reverse, the bounds taken from the Step-4 worlds.
        try
            world_thetas = NPZ.npzread(joinpath(step3_dir, "inference_world", "world_inference_draws.npz"))["thetas"]
            identification_profiles(Vector{Float64}(theta_hat_2), world_thetas; G = sens_G,
                                    dest = joinpath(step3_dir, "sensitivity"))
        catch e
            @warn "identification profiles failed: $e. Run main_identification_profiles.jl"
        end
    end
end

############## Post-hoc firm-level economy ##############

for (path, dest) in ((joinpath(step1_dir, "theta_hat_1.npy"), step1_dir),
                     (joinpath(step3_dir, "theta_hat_2.npy"), step3_dir))
    isfile(path) || continue
    try
        write_post_hoc(Vector{Float64}(read_params(path)), dest)
    catch e
        @warn "post-hoc failed for $dest: $e"
    end
end
println("\nDone. Results under $output_folder")
