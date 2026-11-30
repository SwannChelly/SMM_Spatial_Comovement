##### diagnose_import_targets.jl #####
# Are the buyers' import-share targets compatible with the sectors' import shares?
# Run from the directory holding the baseline:
#
#     julia SMM_Spatial_Comovement/test/diagnose_import_targets.jl aero [n_coef] [n_tau] [alpha_multiple]
#
# At the profile WITHOUT ψ (ψ ≡ 1, which always exists) and α = alpha_multiple × prior, it
# prints, buyer by buyer: the raw customs share, the logit target g_r^target, the floor below
# which no (ψ, Φ^F) can bring the buyer's import share g_r, and the sector that makes most of
# that floor. A sector s imports f̂_s of its purchases X_s; if the other buyers bought all
# they buy of s abroad, buyer r would still have to import X_s f̂_s − (X_s − ω_sr). With
# f̂_s close to one, every buyer must import nearly all its purchases of s, so the floor is
# about the share of s in its importable purchases. A target below its floor is infeasible:
# the profile with ψ then fails at every (α, κ).

using Random, NPZ, DataFrames, CSV, Distributions, Statistics, QuasiMonteCarlo,
      LinearAlgebra, Printf, SpecialFunctions, Optim
const REPO = normpath(joinpath(@__DIR__, ".."))
include(joinpath(REPO, "model_CP.jl")); include(joinpath(REPO, "profiling.jl"))

industry        = length(ARGS) >= 1 ? ARGS[1] : "aero"
n_coef          = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 4
n_tau           = length(ARGS) >= 3 ? parse(Int, ARGS[3]) : n_coef
alpha_multiple  = length(ARGS) >= 4 ? parse(Float64, ARGS[4]) : 1.0
n_rho_inference = 1000
relax_n_lo      = false
input_folder    = get(ENV, "INPUT_FOLDER", "./baseline_$industry")
output_folder   = mktempdir()
include(joinpath(REPO, "load_parameters.jl"))

# 1) The profile without ψ, and the spending of every buyer on every sector there.
PSI_CALIBRATED[] = false
x0 = vcat(agg_labor_share, agg_industry_share, ones(R_downstream), collect(TAU_PRIOR) .* alpha_multiple, KAPPA_PRIOR,
          vec(permutedims(T_rs_init))[T_MASK], ones(R_downstream))
profile = profile_theta(x0)
profile.converged || @warn "the profile without ψ did not converge at this α; the table below is at its last iterate"
chi_L, chi_s, A, alpha, T_vec, PhiF_s, psi = unpack_params(profile.theta_vec)
PhiF_sr = foreign_scale_by_buyer(PhiF_s, psi)
prices = compute_prices_analytical(chi_L, chi_s, A, reshape(collect(T_vec), S, R), build_tau(alpha); PhiF = PhiF_sr)
intermediate_r = (1 - chi_L) .* (prices.P_r ./ prices.c_r) .^ (1 - lambda)
omega_sr = [chi_s[s] * (prices.P_sr[s, dr] / prices.P_r[dr])^(1 - nu) * intermediate_r[dr] * prices.mu * prices.Y_r[dr]
            for s in 1:S, dr in 1:R_downstream]
import_share_s = [FOREIGN_ACTIVE[s] ? FOREIGN_SHARE[s] : 0.0 for s in 1:S]
fit = buyer_import_targets(omega_sr, PhiF_sr, prices.Phi, import_share_s, CUSTOMS_SHARE)

# 2) The floor of each buyer, sector by sector.
purchases_s = vec(sum(omega_sr; dims = 2))
floor_by_sector = [max(0.0, purchases_s[s] * import_share_s[s] - (purchases_s[s] - omega_sr[s, dr])) / fit.purchases[dr]
                   for s in 1:S, dr in 1:R_downstream]
importable_share = [import_share_s[s] > 0 ? omega_sr[s, dr] / fit.purchases[dr] : 0.0 for s in 1:S, dr in 1:R_downstream]

println("\n", "="^92, "\nBUYERS' IMPORT TARGETS AGAINST THE SECTORS' IMPORT SHARES — $industry, α = $(round.(alpha, digits = 3))\n", "="^92)
println("Sectors (f̂_s, share of the downstream industry's purchases):")
for s in 1:S
    @printf("  %-8s f̂ = %.3f   share of purchases %.3f   share of importable purchases (mean over buyers) %.3f\n",
            SECTOR_NAMES[s], import_share_s[s], purchases_s[s] / sum(purchases_s), mean(importable_share[s, :]))
end
@printf("\nlogit shift b = %.3f\n", fit.logit_shift)
@printf("  %-8s %7s %10s %9s %8s  %-10s %s\n", "buyer", "π̂_r", "IS_customs", "g_target", "floor", "main sector", "")
infeasible = count(fit.target .<= fit.floor)
for dr in 1:R_downstream
    main_sector = argmax(floor_by_sector[:, dr])
    violated = fit.target[dr] <= fit.floor[dr]
    @printf("  %-8s %7.3f %10.4f %9.4f %8.4f  %-10s %s\n", BUYER_NAMES[dr], emp_pi_r[dr], CUSTOMS_SHARE[dr], fit.target[dr],
            fit.floor[dr], fit.floor[dr] > 0 ? SECTOR_NAMES[main_sector] : "-", violated ? "<-- TARGET BELOW FLOOR" : "")
end
println("\n$infeasible of $R_downstream buyers have a target below their floor",
        infeasible > 0 ? ": the targets are infeasible whatever (ψ, Φ^F)." :
        ": no buyer violates its own floor (joint infeasibility across buyers remains possible).")
