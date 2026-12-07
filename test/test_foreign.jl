##### test_foreign.jl #####
# Gate for the foreign suppliers: the global competitor Φ^F_s (T column FOREIGN_COL, target
# f̂_s) in a sector without a foreign geography, and one supplier per country p, T_ps (T column
# FOREIGN_COL + p, target f̂_s γ*_ps), seen by buyer r at T_ps K_rps, K_rps = d_{e(r,s,p),r}^{−θα*},
# in a sector with one. STANDALONE + PRINT-ONLY. Run from the directory holding the baseline:
#
#     python3 SMM_Spatial_Comovement/test/make_synthetic_baseline.py ./baseline_syn
#     julia SMM_Spatial_Comovement/test/test_foreign.jl syn [n_coef]
#
# INPUT_FOLDER overrides ./baseline_<industry>. The default synthetic tree has two sectors
# with a foreign geography (4 countries, one with γ* = 0 in the first) and one global sector.
#
#   (1) LAYOUT: the γ target sums to one per sector over the T columns; the global column is
#       f̂_s, a country's column f̂_s γ*_ps; each sector takes ONE branch; one parameter per
#       foreign moment; the kernel is d^{−θα*} on the entry distances, and a country with
#       γ*_ps = 0 has no supplier.
#   (2) ROUND-TRIP: γ and blocks 1–3 generated in closed form at a planted (T, Φ^F, T_ps, χ, A)
#       are profiled back to it from the cold start T_rs_init.
#   (3) EXACTNESS at the data: at the profile the closed-form foreign shares are f̂_s and
#       f̂_s γ*_ps, and the area shares are γ̂.
#   (4) RICARDIAN CONSISTENCY: on 20 000 i.i.d. draws the simulated import share of every
#       (sector, buyer) is Φ^F_rs/Φ_rs, and every country's share of the buyer's purchases is
#       T_ps K_rps/Φ_rs.
#   (5) SIMULATED MOMENTS at the profile on the estimation draws: γ sums to one, the import
#       shares are on target up to Monte-Carlo error, and the variety bounds hold.
#   (6) FAKE WORLDS: a world equal to the closed-form model returns (T̂, Φ̂^F, T̂_ps, Â);
#       worlds drawn at the profile have γ summing to one and are profiled.
#   (7) COUNTERFACTUALS hold every buyer's import share at its estimate.

using Distributed
@everywhere using Random, NPZ, DataFrames, CSV, Distributions, Statistics, QuasiMonteCarlo,
                  LinearAlgebra, Printf, SpecialFunctions, Optim
const REPO = normpath(joinpath(@__DIR__, ".."))
@everywhere include(joinpath($REPO, "model_CP.jl"))
@everywhere include(joinpath($REPO, "profiling.jl"))
@everywhere include(joinpath($REPO, "inference.jl"))

industry        = length(ARGS) >= 1 ? ARGS[1] : "syn"
n_coef          = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 4
n_tau           = 1
n_rho_inference = 1000
relax_n_lo      = false
input_folder    = get(ENV, "INPUT_FOLDER", "./baseline_$industry")
output_folder   = mktempdir()
include(joinpath(REPO, "load_parameters.jl"))

pass = true
check(name, ok) = (global pass &= ok; @printf("  [%s] %s\n", ok ? "PASS" : "FAIL", name))
F   = FOREIGN_COL
act = T_ACTIVE
imp = findall(FOREIGN_ACTIVE)
spatial = findall(FOREIGN_GEOGRAPHY)
global_sectors = setdiff(imp, spatial)
foreign_columns = F:T_COL_DIM
println("\n", "="^78, "\nFOREIGN SUPPLIERS GATE — S=$S  R_d=$R_downstream  P=$N_COUNTRIES  θα* = $THETA_ALPHA_FOREIGN")
println("f̂_s = ", round.(FOREIGN_SHARE, digits = 4), " ; by country: ", spatial, " ; global: ", global_sectors, "\n", "="^78)
isempty(imp) && error("no sector imports in this baseline: nothing to test")

# ── (1) Layout ──────────────────────────────────────────────────────────────
println("\n(1) Layout")
colsum = vec(sum(EMP_GAMMA_T; dims = 1))
check("γ target sums to one per sector (max |Σ − 1| = $(round(maximum(abs.(colsum .- 1)), sigdigits = 2)))",
      maximum(abs.(colsum .- 1)) < 1e-10)
check("foreign columns of the target sum to f̂_s", maximum(abs.(vec(sum(EMP_GAMMA_T[foreign_columns, :]; dims = 1)) .- FOREIGN_SHARE)) < 1e-14)
check("global column = f̂_s in the global sectors, 0 elsewhere",
      all(EMP_GAMMA_T[F, s] == (s in global_sectors ? FOREIGN_SHARE[s] : 0.0) for s in 1:S))
check("country column = f̂_s γ*_ps in the spatial sectors",
      isempty(spatial) || maximum(abs.(EMP_GAMMA_T[(F + 1):end, spatial] .- (GAMMA_STAR[spatial, :] .* FOREIGN_SHARE[spatial])')) < 1e-14)
check("each sector takes ONE branch (global or by country)",
      all(!(act[s, F] && any(act[s, (F + 1):end])) for s in 1:S))
check("one parameter per foreign moment",
      count(l -> startswith(l, "PhiF[") || startswith(l, "TF["), PARAM_LABELS) ==
      count(l -> startswith(l, "f_foreign[") || startswith(l, "gamma_F["), MOMENT_LABELS) == N_FOREIGN_SUPPLIERS)
check("the reference area is domestic", all(T_REF_REGION .< F))
entry_distance = NPZ.npzread(joinpath(input_folder, "entry_distance.npy"))[DOWNSTREAM_REGIONS, :, :]
kernel_error = maximum(begin
    s, p = FOREIGN_SUPPLIER_SECTOR[k], FOREIGN_SUPPLIER_COUNTRY[k]
    p == 0 ? maximum(abs.(FOREIGN_KERNEL[k, :] .- 1)) :
             maximum(abs.(FOREIGN_KERNEL[k, :] ./ entry_distance[:, s, p] .^ (-THETA_ALPHA_FOREIGN) .- 1))
end for k in 1:N_FOREIGN_SUPPLIERS)
check("kernel = d^{−θα*} (1 for a global supplier), rel. error $(round(kernel_error, sigdigits = 2))", kernel_error < 1e-12)
check("a country with γ*_ps = 0 has no supplier",
      all((GAMMA_STAR[FOREIGN_SUPPLIER_SECTOR[k], FOREIGN_SUPPLIER_COUNTRY[k]] > 0) for k in 1:N_FOREIGN_SUPPLIERS
          if FOREIGN_SUPPLIER_COUNTRY[k] > 0) &&
      count(>(0), GAMMA_STAR[spatial, :]) == count(>(0), FOREIGN_SUPPLIER_COUNTRY))

# ── (2) Round-trip ──────────────────────────────────────────────────────────
println("\n(2) Round-trip from a planted (T, Φ^F, T_ps)")
rng = MersenneTwister(3)
alpha0, kappa0 = collect(TAU_PRIOR), KAPPA_PRIOR
chi_L0 = agg_labor_share
chi_s0 = agg_industry_share ./ sum(agg_industry_share)
A0  = exp.(0.2 .* randn(rng, R_downstream)); A0 ./= A0[1]
T0  = T_rs_init .* exp.(0.5 .* randn(rng, S, T_COL_DIM)) .* (T_rs_init .> 0)
for s in 1:S
    T0[s, :] ./= T0[s, T_REF_REGION[s]]
end
tau0 = build_tau(alpha0)
gamma0   = gamma_T_analytical(chi_L0, chi_s0, A0, T0, kappa0, tau0)
@printf("  planted import shares: %s (data %s)\n", string(round.(sector_import_share(gamma0), digits = 4)),
        string(round.(FOREIGN_SHARE, digits = 4)))
# blocks 1–3 of the planted model, as `profile_ge` targets them (total purchases)
prices0  = compute_prices_analytical(chi_L0, chi_s0, A0, gather_T_to_ze(T0, kappa0), tau0;
                                     PhiF = foreign_scale_by_buyer(foreign_supplier_scale(T0)))
ell0 = chi_L0 .* (regional_wages[DOWNSTREAM_REGIONS] ./ prices0.c_r) .^ (1 - lambda)
pi0  = prices0.Y_r ./ sum(prices0.Y_r)
s_rs0   = chi_s0 .* (prices0.P_sr ./ reshape(prices0.P_r, 1, :)) .^ (1 - nu)
intermediate_bill0  = pi0 .* (1 .- ell0)
targets0  = profile_targets(labor_share = sum(pi0 .* ell0), sector_shares = (s_rs0 * intermediate_bill0) ./ sum(intermediate_bill0), sales_shares = pi0)
round_trip = profile_ge(alpha0; kappa = kappa0, gamma_target = gamma0, targets = targets0, tol = 1e-12, max_iter = 5000)
T_error = maximum(abs.(log.(round_trip.T[act]) .- log.(T0[act])))
foreign_mask = falses(S, T_COL_DIM); foreign_mask[:, foreign_columns] .= act[:, foreign_columns]
foreign_error = maximum(abs.(log.(round_trip.T[foreign_mask]) .- log.(T0[foreign_mask])))
@printf("  iters=%d converged=%s  max|Δlog T| = %.1e  max|Δlog foreign scale| = %.1e\n",
        round_trip.iterations, round_trip.converged, T_error, foreign_error)
A_error = maximum(abs.(log.(round_trip.A) .- log.(A0))); e_chi = max(abs(round_trip.chi_L - chi_L0), maximum(abs.(round_trip.chi_s .- chi_s0)))
@printf("  max|Δlog A| = %.1e  max|Δχ| = %.1e\n", A_error, e_chi)
check("round-trip recovers T, Φ^F, T_ps, χ and A to 1e-7", round_trip.converged && max(T_error, foreign_error, A_error, e_chi) < 1e-7)

# ── (3) Exactness at the data ───────────────────────────────────────────────
println("\n(3) Profile at the data (α, κ at their priors)")
x0 = vcat(agg_labor_share, agg_industry_share, ones(R_downstream), alpha0, kappa0,
          vec(permutedims(T_rs_init))[T_MASK])
profile = profile_theta(x0)
theta_vec  = profile.theta_vec
chi_L, chi_s, A, alpha, _, foreign_scale = unpack_params(theta_vec)
kappa = unpack_kappa(theta_vec)
T_profiled = unpack_T_area(theta_vec)
g_theta = gamma_T_analytical(chi_L, chi_s, A, T_profiled, kappa, build_tau(alpha))
PhiF_profiled = foreign_scale_by_buyer(foreign_scale)
import_error = maximum(abs.(sector_import_share(g_theta)[imp] .- FOREIGN_SHARE[imp]))
gamma_error = maximum(abs.(g_theta[act'] .- EMP_GAMMA_T[act']))
@printf("  converged=%s iters=%d | max|f − f̂| = %.1e  max|γ − γ̂| (areas and foreign columns) = %.1e\n",
        profile.converged, profile.iterations, import_error, gamma_error)
for k in 1:N_FOREIGN_SUPPLIERS
    s, p = FOREIGN_SUPPLIER_SECTOR[k], FOREIGN_SUPPLIER_COUNTRY[k]
    @printf("  sector %d %-8s scale %10.4g  share %.4f (target %.4f)\n", s, p == 0 ? "global" : COUNTRY_NAMES[p],
            foreign_scale[k], g_theta[FOREIGN_SUPPLIER_COL[k], s], EMP_GAMMA_T[FOREIGN_SUPPLIER_COL[k], s])
end
check("closed-form foreign and area shares on target (1e-7)", profile.converged && max(import_error, gamma_error) < 1e-7)
fit = buyer_import_fit(theta_vec)
@printf("  buyers' import shares g_r: %s (sd %.4f)\n", string(round.(fit.model, digits = 3)), std(fit.model))

# ── (4) Ricardian consistency ───────────────────────────────────────────────
println("\n(4) Simulated import shares per (sector, buyer) and (country, buyer) vs closed form (20 000 i.i.d. draws)")
Nbig = 20_000
u, w = generate_draws(Nbig, n_good, :mc; randomise = true, rng = MersenneTwister(77))
net  = solve_network(theta_vec; u_draws = u, sample_weights = w, return_firm_level = true)
D_sr = zeros(S, R_downstream)
pos  = Dict(r => i for (i, r) in enumerate(DOWNSTREAM_REGIONS))
for i in eachindex(net.firm_exp_val)
    D_sr[net.firm_exp_s[i], pos[net.firm_exp_r[i]]] += net.firm_exp_val[i]
end
total_sr = net.X_F_by_r .+ D_sr
f_sim = net.X_F_by_r ./ total_sr
phi_all = compute_Phi(gather_T_to_ze(T_profiled, kappa), build_tau(alpha); PhiF = PhiF_profiled)
import_share_closed_form  = [PhiF_profiled[s, dr] / phi_all[s, dr] for s in 1:S, dr in 1:R_downstream]
max_deviation   = maximum(abs.(f_sim[imp, :] .- import_share_closed_form[imp, :]))
for s in imp
    @printf("  sector %d: f_rs closed form in [%.3f, %.3f], simulated in [%.3f, %.3f]\n", s,
            minimum(import_share_closed_form[s, :]), maximum(import_share_closed_form[s, :]), minimum(f_sim[s, :]), maximum(f_sim[s, :]))
end
@printf("  max |f_sim − f_closed_form| = %.2e  (binomial sd at N = %d: ≤ %.1e)\n", max_deviation, Nbig, 0.5 / sqrt(Nbig))
check("simulated f_rs = Φ^F_rs/Φ_rs within 5 binomial sd", max_deviation < 5 * 0.5 / sqrt(Nbig))
country_deviation = 0.0
for k in 1:N_FOREIGN_SUPPLIERS
    s = FOREIGN_SUPPLIER_SECTOR[k]
    closed = foreign_scale[k] .* FOREIGN_KERNEL[k, :] ./ phi_all[s, :]
    simulated = net.X_F_supplier_by_r[k, :] ./ total_sr[s, :]
    global country_deviation = max(country_deviation, maximum(abs.(simulated .- closed)))
end
@printf("  max |share_sim − T_k K_kr/Φ_rs| over suppliers and buyers = %.2e\n", country_deviation)
check("simulated supplier shares = T_k K_kr/Φ_rs within 5 binomial sd", country_deviation < 5 * 0.5 / sqrt(Nbig))
check("supplier flows add up to the sector's imports",
      maximum(abs.([sum(net.X_F_supplier_by_r[k, dr] for k in SECTOR_FOREIGN_SUPPLIERS[s]; init = 0.0) - net.X_F_by_r[s, dr]
                    for s in 1:S, dr in 1:R_downstream])) < 1e-10 * max(1.0, maximum(net.X_F_by_r)))
nonimp = setdiff(1:S, imp)
check("no import where the sector does not import", isempty(nonimp) || all(net.X_F_by_r[nonimp, :] .== 0))

# ── (5) Simulated moments on the estimation draws ───────────────────────────
println("\n(5) Simulated moments at the profile (N_rho = $N_rho)")
_, m = full_SMM(theta_vec; return_full = true)
gs = m.gamma_ls
check("simulated γ sums to one per sector over the T columns",
      maximum(abs.(vec(sum(gs; dims = 1)) .- 1)) < 1e-12)
check("industry shares (total purchases) sum to one", abs(sum(m.agg_industry_share) - 1) < 1e-12)
@printf("  import share: simulated %s | target %s\n", string(round.(m.foreign_share, digits = 4)),
        string(round.(FOREIGN_SHARE, digits = 4)))
check("simulated import share within 0.05 of f̂ (Monte-Carlo gap of the realised prices)",
      maximum(abs.(m.foreign_share[imp] .- FOREIGN_SHARE[imp])) < 0.05)
check("simulated foreign shares by supplier within 0.05 of target",
      maximum(abs.(gs[FOREIGN_SUPPLIER_COL[k], FOREIGN_SUPPLIER_SECTOR[k]] - EMP_GAMMA_T[FOREIGN_SUPPLIER_COL[k], FOREIGN_SUPPLIER_SECTOR[k]])
              for k in 1:N_FOREIGN_SUPPLIERS) < 0.05)
granular = granular_report(theta_vec)
@printf("  q_FR = %s ; 1 − f̂ = %s\n", string(round.(granular.q_french, digits = 3)),
        string(round.(1 .- FOREIGN_SHARE, digits = 3)))
@printf("  N_hi = %s (N^obs %s, N_HI_CAP %s) ; N̂ = %s, clamps %s\n", string(granular.N_hi), string(N_HI),
        string(N_HI_CAP), string(granular.N_hat), string(granular.clamped))
check("1 − f̂ − 0.05 ≤ q_s ≤ 1", all(granular.q_french .<= 1) && all(granular.q_french .>= 1 .- FOREIGN_SHARE .- 0.05))
check("N_lo = max(N_LO, ⌈N^obs/(R_d q)⌉), capped by N_hi",
      all(granular.N_lo[s] == min(max(N_LO[s], ceil(Int, N_HI[s] / (R_downstream * granular.q_french[s]) - 1e-9)), granular.N_hi[s])
          for s in imp) && all(granular.N_lo .>= N_LO .|| granular.N_lo .== granular.N_hi))

# ── (6) Fake worlds ─────────────────────────────────────────────────────────
println("\n(6) Fake worlds")
ref = world_reference(theta_vec)
pr  = compute_prices_analytical(ref.chi_L, ref.chi_s, ref.A, gather_T_to_ze(ref.T, ref.kappa),
                                build_tau(ref.alpha); PhiF = foreign_scale_by_buyer(foreign_supplier_scale(ref.T)))
ell_model = ref.chi_L .* (regional_wages[DOWNSTREAM_REGIONS] ./ pr.c_r) .^ (1 - lambda)
pi_model = pr.Y_r ./ sum(pr.Y_r)
s_rs_model  = ref.chi_s .* (pr.P_sr ./ reshape(pr.P_r, 1, :)) .^ (1 - nu)
model_world = (gamma = gamma_T_analytical(ref.chi_L, ref.chi_s, ref.A, ref.T, ref.kappa, build_tau(ref.alpha)),
               sales_shares = pi_model, labor_share = sum(pi_model .* ell_model),
               sector_shares = (s_rs_model * (pi_model .* (1 .- ell_model))) ./ sum(pi_model .* (1 .- ell_model)))
model_world_profile = profile_world(ref, ref.alpha, ref.kappa, model_world)
max_deviation_model = max(maximum(abs.(log.(model_world_profile.T[act]) .- log.(ref.T[act]))),
                          maximum(abs.(log.(model_world_profile.A) .- log.(ref.A))))
@printf("  world = closed-form model: converged=%s  max deviation (log T, log foreign scales, log A) = %.1e\n",
        model_world_profile.converged, max_deviation_model)
check("a world equal to the model returns (T̂, Φ̂^F, T̂_ps, Â) to 1e-6", model_world_profile.converged && max_deviation_model < 1e-6)
for b in 1:3
    world = draw_world(theta_vec, granular.N_hat, 51_000_000 + b)
    c  = world.ref_empty ? nothing : profile_world(ref, ref.alpha, ref.kappa, world)
    @printf("  world %d: Σγ − 1 = %.1e  f_b = %s  profile %s\n", b,
            maximum(abs.(vec(sum(world.gamma; dims = 1)) .- 1)), string(round.(sector_import_share(world.gamma), digits = 3)),
            c === nothing ? "skipped (empty reference)" :
            @sprintf("converged=%s, foreign scale / estimate = %s", c.converged,
                     string(round.(foreign_supplier_scale(c.T) ./ foreign_supplier_scale(ref.T), digits = 3))))
    check("world $b: γ sums to one", maximum(abs.(vec(sum(world.gamma; dims = 1)) .- 1)) < 1e-12)
    c === nothing || check("world $b: profile converges", c.converged)
end

# ── (7) Counterfactuals hold the import shares ─────────────────────────────
println("\n(7) Counterfactuals: every buyer's import share held at its estimate")
cf_est = incidence_stats(theta_vec; regime = :estimate)
for rg in (:equal_T, :no_trade_cost)
    cf = incidence_stats(theta_vec; regime = rg)
    cf_deviation = maximum(abs.(cf.import_share[imp, :] .- cf_est.import_share[imp, :]))
    @printf("  %-14s max |f_rs − f̂_rs| = %.1e ; mean dist %.1f km (estimate %.1f)\n", rg, cf_deviation,
            cf.mean_dist, cf_est.mean_dist)
    check("$rg holds f_rs at the estimate (1e-12)", cf_deviation < 1e-12)
end
check("the estimate's import share is Φ^F_rs/Φ_rs",
      maximum(abs.(cf_est.import_share[imp, :] .- import_share_closed_form[imp, :])) < 1e-12)

println("\n", pass ? "GATE: PASS" : "GATE: FAIL")
