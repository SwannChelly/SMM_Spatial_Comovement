# Data loading and constant distribution — main specification only:
# granular varieties (finite N_s), comparative advantage at the attraction-area level
# with T_ls = T_{a(l)s} · n_ls^κ, cell-level Poisson regression of the number of suppliers, T and the
# aggregates (χ^L, χ^s, A) profiled, (α, κ) searched.
#
# Expects in the calling scope: input_folder, output_folder, n_coef, n_tau,
# n_rho_inference, relax_n_lo, regression ("ppml" or "cloglog"). Everything is broadcast to the workers with `@everywhere const`.
#
# Parameter vector: [χ^L(1) | χ^s(S) | A(R_downstream) | α(N_TAU) | κ(1) | T(sum(T_MASK))]
#   the T block holds the areas' T, the global foreign scale Φ^F_s of the sectors without a
#   foreign geography and the countries' T_ps of the sectors with one (section 5).
# Moment vector   : [labor | industry(S) | π_r(R_d) | [β_d ; β_κ] | γ_{s,a} | Ḡ_s(0)(S)]

# ═══════════════════════════════════════════════════════════════════════════
# 1 — RAW DATA
# ═══════════════════════════════════════════════════════════════════════════

stats_df = CSV.read(joinpath(input_folder, "stats.csv"), DataFrame)

"""
    _require_stat(df, name) -> Float64

stats.csv is read BY NAME: a column `name`, else a row whose label column is `name`
with the number in `value`. Errors when the entry is missing.
"""
function _require_stat(df, name::AbstractString)
    if name in names(df)
        values = collect(skipmissing(df[!, name]))
        isempty(values) || return Float64(values[1])
    end
    if "value" in names(df)
        for column in names(df)
            row = findfirst(x -> x isa AbstractString && lowercase(strip(x)) == name, df[!, column])
            row === nothing || return Float64(df[row, "value"])
        end
    end
    error("stats.csv has no `$name` entry")
end

distances_local               = NPZ.npzread(joinpath(input_folder, "distances.npy"))
filter_N_upstream_local       = NPZ.npzread(joinpath(input_folder, "filter_N_upstream.npy"))
w_rs_local                    = NPZ.npzread(joinpath(input_folder, "w_rs.npy"))
regional_wages_local          = NPZ.npzread(joinpath(input_folder, "regional_wages.npy"))
# Wages are normalised to 1 wherever observed (upstream and downstream alike).
w_rs_local .= ifelse.(w_rs_local .!= 0, w_rs_local ./ w_rs_local, w_rs_local)
regional_wages_local .= ifelse.(regional_wages_local .!= 0, regional_wages_local ./ regional_wages_local, regional_wages_local)
N_downstream_per_region_local = NPZ.npzread(joinpath(input_folder, "N_downstream_per_region.npy"))
agg_industry_share_local      = NPZ.npzread(joinpath(input_folder, "input_share.npy"))
domestic_share_local          = NPZ.npzread(joinpath(input_folder, "domestic_share.npy"))

# ═══════════════════════════════════════════════════════════════════════════
# 2 — CALIBRATION
# ═══════════════════════════════════════════════════════════════════════════

S_, R_full = size(filter_N_upstream_local)
R_down_    = count(!=(0), N_downstream_per_region_local)
@everywhere const S = $(S_)
@everywhere const R = $(R_full)
@everywhere const R_downstream        = $(R_down_)
@everywhere const agg_industry_share  = $(agg_industry_share_local)
@everywhere const agg_labor_share     = $(_require_stat(stats_df, "labor_share"))
@everywhere const domestic_share      = $(domestic_share_local)
@everywhere const regional_wages      = $(regional_wages_local)
@everywhere const distances           = $(distances_local)
@everywhere const N_downstream_per_region = $(N_downstream_per_region_local)
@everywhere const epsilon             = $(_require_stat(stats_df, "epsilon"))
@everywhere const lambda              = $(0.5)
@everywhere const nu                  = $(0.2)
@everywhere const nu_s                = $(ones(S_) .* 1.5)
# Read by the Python reporting (utils._theta_from_julia): keep the `const theta = $(…)` form.
@everywhere const theta               = $(1.768)
@everywhere const delta_r             = $(ones(R_full))

# Γ((θ+1−ν_s)/θ)^{1/(1−ν_s)}: constant of the closed-form sector price index used by the
# Sinkhorn inversion (profiling.jl).
@assert all(theta + 1 .> nu_s) "ν_s must be < θ+1 for the closed-form P_sr"
_gamma_factor_local = [SpecialFunctions.gamma((theta + 1 - nu_s[s]) / theta)^(1 / (1 - nu_s[s])) for s in 1:S_]
@everywhere const GAMMA_FACTOR = $_gamma_factor_local

# κ: one density elasticity, T_ls = T_{a(l)s} n_ls^κ, searched jointly with α in an
# absolute box. Block 5 is averaged over R_CELL_REG nested networks.
@everywhere const RELAX_N_LO     = $(Bool(relax_n_lo))
@everywhere const R_CELL_REG     = 100
@everywhere const CELL_PERM_SEED = 4_242_000
@everywhere const KAPPA_LO = -1.0
@everywhere const KAPPA_HI =  3.0

# Block 5: Poisson on the number of suppliers (main) or cloglog on their presence (robustness).
regression in ("ppml", "cloglog") || error("regression must be ppml or cloglog, got $regression")
@everywhere const REGRESSION_PPML = $(regression == "ppml")

println("\n lambda = $lambda, epsilon = $epsilon, nu = $nu, nu_s = $(nu_s[1]), theta = $theta")
RELAX_N_LO && println(" RELAX_N_LO = true: N_LO forced to 1 (the model's bound N^obs_s/R_downstream is NOT imposed)")

# ═══════════════════════════════════════════════════════════════════════════
# 3 — GEOGRAPHY
# ═══════════════════════════════════════════════════════════════════════════

downstream_regions_local        = findall(N_downstream_per_region_local .> 0)
distances_downstream_local      = distances_local[:, downstream_regions_local]
closest_plant_dist_local        = vec(minimum(distances_downstream_local, dims=2))
closest_downstream_region_local = vec(getindex.(argmin(distances_downstream_local, dims=2), 2))

# A ZE is the downstream ZE of its own attraction area when its nearest downstream region
# is itself. A downstream ZE closer to another downstream ZE than to itself belongs to
# that other area and is binned by distance, as in the data notebook.
is_area_downstream_ze_local = [downstream_regions_local[closest_downstream_region_local[l]] == l for l in 1:R_full]

"""
    distance_category(distance, is_area_downstream_ze) -> category (0 = the reference)

Distance categories of the extensive-margin regression with bins (`n_coef = 4`): 0 for a
cell in the downstream ZE of its attraction area (the reference, whatever its internal
distance), then 1 = ]0, 50] km, 2 = ]50, 100] km, 3 = > 100 km for the other cells, by the
distance to the nearest downstream region. The bins are DISTANCE_EDGES_KM, closed on the right.
"""
const DISTANCE_EDGES_KM = (50.0, 100.0)
function distance_category(distance, is_area_downstream_ze)
    is_area_downstream_ze && return 0
    category = 1
    for edge in DISTANCE_EDGES_KM
        distance > edge && (category += 1)
    end
    return category
end
_n_distance_categories = length(DISTANCE_EDGES_KM) + 1     # non-reference categories

# ═══════════════════════════════════════════════════════════════════════════
# 4 — COUNT MOMENT TARGET Ḡ_s(0) AND VARIETY-COUNT BOUNDS (G_K.csv)
# N_supplier_s / R_downstream ≤ N_s ≤ N_supplier_s (finite_sample2.tex §3.3).
# ═══════════════════════════════════════════════════════════════════════════

count_curve_df = CSV.read(joinpath(input_folder, "G_K.csv"), DataFrame)
_count_curve_column(cands) = (nm = names(count_curve_df); i = findfirst(c -> lowercase(c) in cands, nm);
                  i === nothing && error("G_K.csv is missing a column among $cands; has $nm"); nm[i])
col_sector = _count_curve_column(["a129", "sector"])
col_K      = _count_curve_column(["k"])
col_G      = _count_curve_column(["g(k)", "g_k", "gk", "g"])
col_N_supplier      = _count_curve_column(["n_supplier_s", "n_supplier", "n_suppliers"])
count_curve_sectors = sort(unique(count_curve_df[!, col_sector]))
@assert length(count_curve_sectors) == S_ "G_K.csv covers $(length(count_curve_sectors)) sectors, expected S=$S_"
G_target_local = fill(NaN, S_)
N_LO_local     = zeros(Int, S_)
N_HI_local     = zeros(Int, S_)
for (s, a129) in enumerate(count_curve_sectors)
    rows = findall(==(a129), count_curve_df[!, col_sector])
    n_supplier_values = unique(count_curve_df[rows, col_N_supplier])
    @assert length(n_supplier_values) == 1 "G_K.csv: N_supplier_s is not constant within A129=$a129"
    n_obs = Int(round(Float64(n_supplier_values[1])))
    @assert n_obs >= 1 "G_K.csv: N_supplier_s = $n_obs for A129=$a129"
    row_K0 = findfirst(i -> Int(round(Float64(count_curve_df[i, col_K]))) == 0, rows)
    row_K0 === nothing && error("G_K.csv has no K=0 row for A129=$a129")
    G_target_local[s] = Float64(count_curve_df[rows[row_K0], col_G])
    N_HI_local[s]     = n_obs
    N_LO_local[s]     = RELAX_N_LO ? 1 : max(1, cld(n_obs, R_down_))
end
@assert all(0 .<= G_target_local .<= 1) "G_K.csv: G(0) must lie in [0,1]"
println(" Ḡ_s(0) in the data (French cells only): ", round.(G_target_local, digits=4))
println(" variety-count bounds N_LO = $N_LO_local, N_HI = $N_HI_local")
# The targeted Ḡ_s(0) is the share of FRENCH regions without a supplier, as G_K.csv: no
# foreign supplier is observed at the firm level, so the count runs over domestic regions
# only; foreign competition enters through each region's win probability p_r's.
@everywhere const G_TARGET = $G_target_local
@everywhere const N_LO     = $N_LO_local
@everywhere const N_HI     = $N_HI_local

# ── The foreign competitor ──────────────────────────────────────────────────────────
# f̂_s = 1 − domestic_share[s]: the import share of the downstream industry's purchases
# from sector s (TES of the downstream column). One foreign competitor per sector, with
# a cost common to every buyer, enters each variety's Ricardian competition with Fréchet
# scale Φ^F_s (no wage, no trade cost): Φ_rs = Σ_l T_ls (w_l τ_lr)^{−θ} + Φ^F_s. Φ^F_s is
# a T-column parameter and f̂_s its γ moment (see section 5). A sector with f̂_s = 0 has no
# foreign competitor and the model reduces to the domestic one.
foreign_share_local = clamp.(1 .- vec(Float64.(domestic_share_local)), 0.0, 1.0)
length(foreign_share_local) == S_ || error("domestic_share.npy has $(length(foreign_share_local)) entries, expected S=$S_")
any(>=(1.0 - 1e-9), foreign_share_local) &&
    error("a sector has domestic_share = 0: no domestic sourcing share to match")
foreign_active_local = foreign_share_local .> 1e-12
@everywhere const FOREIGN_SHARE  = $foreign_share_local
@everywhere const FOREIGN_ACTIVE = $foreign_active_local
println(" foreign share f̂_s = 1 − domestic_share: ", round.(foreign_share_local, digits = 4))

# ── The geography of foreign supply (build_moments, section "Foreign block") ────────
# A goods sector with group imports (`foreign_geography_sector.npy` = 1) gets one foreign
# supplier per country p, of Fréchet scale T_ps, whose goods enter France at a zone
# e(r, s, p) and travel to the buyer r at the cost d^{α*}, d the domestic distance from the
# entry zone (`entry_distance.npy`, R × S × P): buyer r sees it at scale T_ps K_rps,
# K_rps = d^{−θα*}, so Φ_rs = Φ^dom_rs + Σ_p T_ps K_rps. Its target is the country's share
# of the sector's purchases, f̂_s γ*_ps (`gamma_ps.npy`, S × P, Σ_p γ*_ps = 1). The other
# importing sectors (services, goods without group imports) keep ONE global supplier Φ^F_s,
# common to every buyer, on f̂_s. Each sector takes one branch, never both. θα* (the PPML
# elasticity of imports to the domestic distance, `foreign_parameters.csv`) is calibrated:
# α* = θα*/θ is held fixed in the estimation, the fake worlds and the counterfactuals.
foreign_parameters_df = CSV.read(joinpath(input_folder, "foreign_parameters.csv"), DataFrame)
theta_alpha_foreign_local = _require_stat(foreign_parameters_df, "theta_alpha_foreign")
(isfinite(theta_alpha_foreign_local) && theta_alpha_foreign_local >= 0) ||
    error("foreign_parameters.csv: θα* = $theta_alpha_foreign_local must be finite and non-negative")
country_names_local = string.(CSV.read(joinpath(input_folder, "foreign_countries.csv"), DataFrame).PYOD)
P_ = length(country_names_local)
gamma_star_local = Float64.(NPZ.npzread(joinpath(input_folder, "gamma_ps.npy")))
P_ == 0 && (gamma_star_local = zeros(S_, 0))
ndims(gamma_star_local) == 1 && (gamma_star_local = reshape(gamma_star_local, S_, :))
size(gamma_star_local) == (S_, P_) ||
    error("gamma_ps.npy is $(size(gamma_star_local)), expected (S, P) = ($S_, $P_) (sectors as input_share.npy, countries as foreign_countries.csv)")
geography_file_local = vec(NPZ.npzread(joinpath(input_folder, "foreign_geography_sector.npy"))) .== 1
length(geography_file_local) == S_ || error("foreign_geography_sector.npy has $(length(geography_file_local)) entries, expected S = $S_")
entry_distance_local = Float64.(NPZ.npzread(joinpath(input_folder, "entry_distance.npy")))
P_ == 0 && (entry_distance_local = zeros(R_full, S_, 0))
size(entry_distance_local) == (R_full, S_, P_) ||
    error("entry_distance.npy is $(size(entry_distance_local)), expected (R, S, P) = ($R_full, $S_, $P_)")
for s in findall(geography_file_local .& .!foreign_active_local)
    @warn "sector $s has a foreign geography but f̂_s = 0 (domestic_share = 1): it has no foreign supplier"
end
foreign_geography_local = geography_file_local .& foreign_active_local
for s in findall(foreign_geography_local)
    total = sum(gamma_star_local[s, :])
    abs(total - 1) < 1e-6 || error("gamma_ps.npy: the country shares of sector $s sum to $total, not 1")
    gamma_star_local[s, :] ./= total
end
gamma_star_local[.!foreign_geography_local, :] .= 0.0
country_active_local = [foreign_geography_local[s] && gamma_star_local[s, p] > 0 for s in 1:S_, p in 1:P_]
# The kernel is masked: K = 0 where γ*_ps = 0, so a NaN distance never enters a sum.
entry_distance_down_local = entry_distance_local[downstream_regions_local, :, :]     # R_d × S × P
for s in 1:S_, p in 1:P_
    country_active_local[s, p] || continue
    distances_sp = entry_distance_down_local[:, s, p]
    all(d -> isfinite(d) && d > 0, distances_sp) ||
        error("entry_distance.npy: sector $s, country $(country_names_local[p]) has a missing or non-positive " *
              "distance for a downstream zone although γ*_ps > 0")
end
alpha_foreign_local = theta_alpha_foreign_local / theta
@printf(" foreign geography: θα* = %.4f (α* = %.4f, held fixed); %d countries; spatial sectors %s, global sectors %s\n",
        theta_alpha_foreign_local, alpha_foreign_local, P_, string(findall(foreign_geography_local)),
        string(findall(foreign_active_local .& .!foreign_geography_local)))
@everywhere const N_COUNTRIES         = $P_
@everywhere const COUNTRY_NAMES       = $country_names_local
@everywhere const THETA_ALPHA_FOREIGN = $theta_alpha_foreign_local
@everywhere const ALPHA_FOREIGN       = $alpha_foreign_local
@everywhere const FOREIGN_GEOGRAPHY   = $foreign_geography_local
@everywhere const GAMMA_STAR          = $gamma_star_local
@everywhere const COUNTRY_ACTIVE      = $country_active_local
# Informative only: entry points at the buyer's own zone (the domestic leg is then the
# intra-zone distance and the kernel is large; relevant mostly for air freight).
if any(country_active_local) && size(distances_local, 2) == R_full
    _pi_hat_buyer = let x = CSV.read(joinpath(input_folder, "X_dr.csv"), DataFrame).X_dr[N_downstream_per_region_local .!= 0]; x ./ sum(x) end
    for s in findall(foreign_geography_local)
        on_site_weight = 0.0; n_on_site = 0
        for (dr, r) in enumerate(downstream_regions_local), p in 1:P_
            country_active_local[s, p] || continue
            if abs(entry_distance_down_local[dr, s, p] - distances_local[r, r]) <= 1e-9 * max(1.0, distances_local[r, r])
                n_on_site += 1; on_site_weight += _pi_hat_buyer[dr] * gamma_star_local[s, p]
            end
        end
        n_on_site > 0 && @printf("   sector %d: %d (buyer, country) entry points on site (entry zone = buyer zone), %.1f%% of f̂_s γ* weighted by π̂_r\n",
                                 s, n_on_site, 100 * on_site_weight)
    end
end

# Variety-count bounds with a foreign competitor. N_HI[s] = N^obs_s bounds the varieties
# won by FRANCE for at least one buyer, i.e. N_s q_s ≤ N^obs_s with q_s that share of the
# varieties, so the bound on N_s is N^obs_s / q_s (`concentrate_N_s`, q_s from the draws).
# N_LO is the bound without imports; with them the bisection uses N^obs_s / (R_d q_s) ≥ N_LO
# (`n_lo_bound`). N_HI_CAP caps the bound and sizes the draws (N_rho, the continuum):
#  • N_MAX (ENV) > 0, the user's choice: the data bound N^obs_s / q_s is DROPPED, the
#    bisection searches up to N_MAX in every sector (`n_hi_bound`), and N_rho = N_MAX;
#  • N_MAX unset (or 0): N^obs_s / (1 − f̂_s), which bounds N^obs_s / q_s at the profile
#    (q_s ≥ max_r (1 − f_rs) ≥ 1 − f̂_s), the draw count clamped at N_RHO_AUTO_MAX = 2000.
N_MAX_local = parse(Int, get(ENV, "N_MAX", "0"))
N_MAX_local >= 0 || error("N_MAX = $N_MAX_local must be a non-negative integer (0: automatic)")
if N_MAX_local > 0
    N_HI_CAP_local = fill(N_MAX_local, S_)
    N_rho_local = max(100, N_MAX_local)
    _binding = findall(>(N_MAX_local), N_HI_local)
    isempty(_binding) || @warn "N_MAX = $N_MAX_local is below N^obs_s in sectors $_binding"
    println(" N_MAX = $N_MAX_local: N_s ≤ N_MAX in every sector (the data bound N^obs_s/q_s is not imposed), " *
            "N_rho = $N_rho_local draws")
else
    N_RHO_AUTO_MAX = 2000
    N_HI_CAP_local = [ceil(Int, N_HI_local[s] / (1 - foreign_share_local[s]) - 1e-9) for s in 1:S_]
    N_rho_local = max(100, maximum(N_HI_CAP_local))
    if N_rho_local > N_RHO_AUTO_MAX
        @warn "N^obs_s/(1 − f̂_s) reaches $N_rho_local draws; capped at $N_RHO_AUTO_MAX " *
              "(sectors $(findall(>(N_RHO_AUTO_MAX), N_HI_CAP_local)) have their N_s upper bound clamped; " *
              "set N_MAX to raise it)"
        N_rho_local = N_RHO_AUTO_MAX
    end
    N_HI_CAP_local = min.(N_HI_CAP_local, N_rho_local)
    println(" N_s upper bound with imports, N^obs/(1 − f̂_s): $N_HI_CAP_local")
end
@everywhere const N_HI_CAP = $N_HI_CAP_local
@everywhere const N_MAX    = $N_MAX_local       # > 0: upper bound on N_s replacing N^obs_s / q_s

# Draws per (sector, cell). Must cover the largest candidate variety count.
@everywhere const N_rho           = $(N_rho_local)
@everywhere const N_RHO_INFERENCE = $(Int(n_rho_inference))
println(" N_rho (optimisation) = $N_rho ; N_RHO_INFERENCE = $N_RHO_INFERENCE")

# ═══════════════════════════════════════════════════════════════════════════
# 5 — SOURCING SHARES, ATTRACTION AREAS, CELLS AND THE T-COLUMN SPACE
#
# Two index spaces:
#  • CELLS  — the simulated (sector, ZE) cells, CELL_MASK = filter == 1 inside active
#    areas (control cells included: they inherit T_{s,a} > 0). Drives n_good, GOOD_S/R.
#  • T COLUMNS — attraction areas: the columns of the T parameter matrix AND of the γ
#    moment block (T[s,a] column ↔ γ[s,a] row, both s-major). T[s,l] = T_area[s, AA_OF_ZE[l]] n_ls^κ.
#    Then the foreign suppliers: FOREIGN_COL = n_AA + 1 is the GLOBAL one, T_area[s, F] = Φ^F_s
#    and γ[s, F] = f̂_s, active in the importing sectors without a foreign geography; the
#    columns n_AA + 1 + p (`country_col(p)`) are the countries, T_area[s, n_AA+1+p] = T_ps and
#    γ = f̂_s γ*_ps, active where COUNTRY_ACTIVE. T_COL_DIM = n_AA + 1 + P; no ZE maps to them.
# ═══════════════════════════════════════════════════════════════════════════

emp_gamma_ls_local = permutedims(NPZ.npzread(joinpath(input_folder, "emp_gamma_ls.npy")))  # (R, S)
@everywhere const emp_gamma_ls = $(emp_gamma_ls_local)
observed_supplier_local = permutedims(emp_gamma_ls_local) .> 0                               # (S, R)
size(observed_supplier_local) == size(filter_N_upstream_local) ||
    error("emp_gamma_ls.npy and filter_N_upstream.npy are not on the same (sector, ZE) grid.")
supplier_cells_local = (filter_N_upstream_local .== 1) .& observed_supplier_local

# ZE → attraction area, anchored on the ZE's closest downstream region. The model fixed
# effect and the empirical grouping must be the SAME partition.
AA_link_local = NPZ.npzread(joinpath(input_folder, "attraction_area_linkages.npy"))
@assert size(AA_link_local) == (R_full, R_down_) "attraction_area_linkages.npy must be (R, R_downstream)"
@assert all(sum(AA_link_local, dims=2) .== 1) "every ZE must belong to exactly one attraction area"
aa_of_ze_local = vec(getindex.(argmax(AA_link_local, dims=2), 2))
@assert aa_of_ze_local == closest_downstream_region_local (
    "attraction_area_linkages.npy disagrees with the closest downstream region for " *
    "$(count(aa_of_ze_local .!= closest_downstream_region_local)) ZE")
n_AA_local = R_down_
n_Tcol_local = n_AA_local + 1 + P_             # + the global foreign column + one per country
foreign_col_local = n_AA_local + 1
@everywhere const AA_OF_ZE    = $aa_of_ze_local
@everywhere const n_AA        = $n_AA_local
@everywhere const FOREIGN_COL = $foreign_col_local

# 𝒜⁺_s: (sector, area) pairs hosting at least one observed supplier, and the foreign
# columns of every sector that imports: the global one or its countries.
aa_active_local = falses(S_, n_Tcol_local)
for s in 1:S_, l in 1:R_full
    supplier_cells_local[s, l] && (aa_active_local[s, aa_of_ze_local[l]] = true)
end
for s in 1:S_
    has_area = any(view(aa_active_local, s, 1:n_AA_local))
    aa_active_local[s, foreign_col_local] = foreign_active_local[s] && !foreign_geography_local[s] && has_area
    for p in 1:P_
        aa_active_local[s, foreign_col_local + p] = country_active_local[s, p] && has_area
    end
end

cell_mask_local = filter_N_upstream_local .== 1
_n_cells_outside = count(cell_mask_local[s, l] && !aa_active_local[s, aa_of_ze_local[l]] for s in 1:S_, l in 1:R_full)
if _n_cells_outside > 0
    @warn "filter_N_upstream keeps $_n_cells_outside cells whose area hosts no supplier in that sector; dropped."
    for s in 1:S_, l in 1:R_full
        aa_active_local[s, aa_of_ze_local[l]] || (cell_mask_local[s, l] = false)
    end
end
@everywhere const CELL_MASK = $cell_mask_local
@everywhere const T_COL_DIM = $n_Tcol_local
@everywhere const T_ACTIVE  = $aa_active_local
@everywhere const T_GATHER  = $aa_of_ze_local

T_mask_local = vec(permutedims(aa_active_local))       # s-major over (S, n_AA)
@everywhere const T_MASK = $T_mask_local
@everywhere const N_T_PARAMS = $(count(T_mask_local))   # length of the T block of the parameter vector

# Simulated cells ("goods"), region-major (findall over (S, R): s fastest).
good_indices_local        = findall(cell_mask_local)
n_good_local              = length(good_indices_local)
GOOD_S_local              = [ci[1] for ci in good_indices_local]
GOOD_R_local              = [ci[2] for ci in good_indices_local]
SECTOR_GOOD_INDICES_local = [findall(GOOD_S_local .== s) for s in 1:S_]
SECTOR_GOOD_REGIONS_local = [GOOD_R_local[idx] for idx in SECTOR_GOOD_INDICES_local]
W_RS_FLAT_local = [w_rs_local[GOOD_R_local[g]] for g in 1:n_good_local]
# A zero wage would make a cell win every variety: control ZE without a wage
# observation get the normalised wage 1.
let cells_without_wage = findall(<=(0), W_RS_FLAT_local)
    isempty(cells_without_wage) || (@warn "$(length(cells_without_wage)) simulated cells have no wage; set to 1.";
                                    W_RS_FLAT_local[cells_without_wage] .= 1.0)
end
@everywhere const n_good              = $n_good_local
@everywhere const GOOD_S              = $GOOD_S_local
@everywhere const GOOD_R              = $GOOD_R_local
@everywhere const SECTOR_GOOD_INDICES = $SECTOR_GOOD_INDICES_local
@everywhere const SECTOR_GOOD_REGIONS = $SECTOR_GOOD_REGIONS_local
@everywhere const W_RS_FLAT           = $W_RS_FLAT_local
@everywhere const CELLS_OF_SECTOR     = $SECTOR_GOOD_INDICES_local
SECTOR_T_COLS_local   = [findall(view(aa_active_local, s, :)) for s in 1:S_]          # foreign included
SECTOR_DOM_COLS_local = [filter(<=(n_AA_local), c) for c in SECTOR_T_COLS_local]    # areas only
@everywhere const SECTOR_T_COLS   = $SECTOR_T_COLS_local
@everywhere const SECTOR_DOM_COLS = $SECTOR_DOM_COLS_local

# ── The foreign suppliers: one per active foreign T column, s-major ──────────────────
# Supplier k sells sector FOREIGN_SUPPLIER_SECTOR[k], its scale is T_area[s, FOREIGN_SUPPLIER_COL[k]]
# (Φ^F_s for the global one, T_ps for country p), it draws one cost per variety (draw column
# n_good + k) and delivers to buyer r at FOREIGN_DELIVERY_COST[k, r] times its bid: d^{α*}
# from its entry zone for a country, 1 for the global supplier. FOREIGN_KERNEL = that cost
# to the power −θ, K_rps = d^{−θα*} (1 for the global supplier).
_foreign_sector = Int[]; _foreign_col = Int[]; _foreign_country = Int[]
for s in 1:S_, c in (foreign_col_local):n_Tcol_local
    aa_active_local[s, c] || continue
    push!(_foreign_sector, s); push!(_foreign_col, c); push!(_foreign_country, c - foreign_col_local)
end
_n_foreign = length(_foreign_sector)
_foreign_delivery = ones(Float64, _n_foreign, R_down_)
_foreign_kernel   = ones(Float64, _n_foreign, R_down_)
for k in 1:_n_foreign
    p = _foreign_country[k]; p == 0 && continue
    for dr in 1:R_down_
        log_distance = log(entry_distance_down_local[dr, _foreign_sector[k], p])
        _foreign_delivery[k, dr] = exp(alpha_foreign_local * log_distance)
        _foreign_kernel[k, dr]   = exp(-theta_alpha_foreign_local * log_distance)
    end
end
@everywhere const N_FOREIGN_SUPPLIERS      = $_n_foreign
@everywhere const FOREIGN_SUPPLIER_SECTOR  = $_foreign_sector
@everywhere const FOREIGN_SUPPLIER_COL     = $_foreign_col
@everywhere const FOREIGN_SUPPLIER_COUNTRY = $_foreign_country     # 0: the global supplier
@everywhere const SECTOR_FOREIGN_SUPPLIERS = $([findall(==(s), _foreign_sector) for s in 1:S_])
@everywhere const FOREIGN_DELIVERY_COST    = $_foreign_delivery
@everywhere const FOREIGN_KERNEL           = $_foreign_kernel

println("\nEstimated set per sector:")
@printf("  %-8s %10s %10s %10s %10s\n", "sector", "ZE supply", "ZE control", "ZE total", "AA active")
for s in 1:S_
    n_sup = count(view(supplier_cells_local, s, :)); n_cell = count(view(cell_mask_local, s, :))
    @printf("  %-8d %10d %10d %10d %10d\n", s, n_sup, n_cell - n_sup, n_cell, length(SECTOR_DOM_COLS_local[s]))
    n_sup <= 1 && @warn "sector $s has $n_sup supplier cell(s): no free γ moment / T column."
end
println(" simulated cells: $n_good_local ; T columns: $(count(T_mask_local)) " *
        "(of which $(count(aa_active_local[:, foreign_col_local])) global Φ^F_s and " *
        "$(count(aa_active_local[:, (foreign_col_local + 1):end])) country T_ps)")

# γ target at the area level, summed over every cell of the area (control cells
# contribute 0 in the data and a positive share in the model — the unbiased match).
for s in 1:S_, l in 1:R_full
    (!cell_mask_local[s, l] && emp_gamma_ls_local[l, s] != 0) &&
        error("emp_gamma_ls[$l, $s] ≠ 0 for a cell outside CELL_MASK")
end
emp_gamma_T_local = zeros(Float64, n_Tcol_local, S_)
for s in 1:S_, l in 1:R_full
    cell_mask_local[s, l] && (emp_gamma_T_local[aa_of_ze_local[l], s] += emp_gamma_ls_local[l, s])
end
# The data notebook builds γ̂ as shares of TOTAL purchases, imports included, so the
# domestic entries sum to 1 − f̂_s. A gap means the two files disagree: the domestic
# entries are rescaled to 1 − f̂_s (their profile is kept) and the gap reported.
let domestic_total = vec(sum(emp_gamma_T_local[1:n_AA_local, :]; dims = 1))
    gap = maximum(abs.(domestic_total .- (1 .- foreign_share_local)))
    gap > 1e-6 && @warn "Σ_a γ̂_{s,a} ≠ domestic_share (max gap $(round(gap, sigdigits = 3))): " *
                        "domestic γ̂ rescaled to 1 − f̂_s per sector"
    for s in 1:S_
        (domestic_total[s] > 0 && abs(domestic_total[s] - (1 - foreign_share_local[s])) > 1e-12) &&
            (emp_gamma_T_local[1:n_AA_local, s] .*= (1 - foreign_share_local[s]) / domestic_total[s])
        emp_gamma_T_local[foreign_col_local, s] = aa_active_local[s, foreign_col_local] ? foreign_share_local[s] : 0.0
        for p in 1:P_
            emp_gamma_T_local[foreign_col_local + p, s] =
                aa_active_local[s, foreign_col_local + p] ? foreign_share_local[s] * gamma_star_local[s, p] : 0.0
        end
    end
end
# Area AND foreign shares (global or by country) of total purchases: Σ over the T columns = 1 per sector, the
# Sinkhorn row margin (the model's γ is computed on the same base). EMP_GAMMA_T_TILDE is
# the same array, kept under its name for the inversion's default target.
emp_gamma_T_tilde_local = copy(emp_gamma_T_local)
@everywhere const EMP_GAMMA_T       = $emp_gamma_T_local
@everywhere const EMP_GAMMA_T_TILDE = $emp_gamma_T_tilde_local

# Reference area per sector (T = 1, γ moment dropped): the largest empirical DOMESTIC
# share (never the foreign column: Φ^F_s is measured against a domestic area).
T_REF_REGION_local = [isempty(c) ? 0 : c[argmax(emp_gamma_T_local[c, s])]
                      for (s, c) in enumerate(SECTOR_DOM_COLS_local)]
@everywhere const T_REF_REGION = $T_REF_REGION_local

# ═══════════════════════════════════════════════════════════════════════════
# 6 — CELLS: n_ls AND THE CELL-LEVEL REGRESSION SET (cells_ls.csv)
#   LOG_N_LS (S, R)  ln n_ls on every simulated cell (enters T through n_ls^κ).
#   REG_CELL_*       regression set 𝒜 = CELL_MASK ∩ {d > 0}: good index, regressors
#                    [distance bins or ln d | ln n], sector × AA fixed effect, and the data
#                    outcome K_ls, the number of suppliers.
# ZE keys are normalised to 4-character strings so "51" and "0051" match.
# ═══════════════════════════════════════════════════════════════════════════

_ze_key(x) = (t = strip(string(x)); v = tryparse(Int, t); v === nothing ? t : lpad(string(v), 4, '0'))

_cells_df = CSV.read(joinpath(input_folder, "cells_ls.csv"), DataFrame)
for c in ("A129", "ze2010", "n_ls", "K_ls", "has_sup")
    c in names(_cells_df) || error("cells_ls.csv has no `$c` column")
end
filter_N_upstream_df = CSV.read(joinpath(input_folder, "filter_N_upstream.csv"), DataFrame)
_sec_keys = sort(unique(string.(filter_N_upstream_df.A129)))
_ze_keys  = sort(unique(_ze_key.(filter_N_upstream_df.ze2010)))
(length(_sec_keys) == S_ && length(_ze_keys) == R_full) ||
    error("filter_N_upstream.csv does not match filter_N_upstream.npy ($S_ × $R_full)")
_sector_index_of = Dict(k => i for (i, k) in enumerate(_sec_keys))
_ze_index_of = Dict(k => i for (i, k) in enumerate(_ze_keys))

log_n_ls_local = zeros(Float64, S_, R_full)
_has_n_ls  = falses(S_, R_full)
_n_suppliers_data = fill(NaN, S_, R_full)
for row in eachrow(_cells_df)
    sector_key = string(row.A129); ze_key = _ze_key(row.ze2010)
    (haskey(_sector_index_of, sector_key) && haskey(_ze_index_of, ze_key)) || continue
    s = _sector_index_of[sector_key]; l = _ze_index_of[ze_key]
    cell_mask_local[s, l] || continue
    n_firms = Float64(row.n_ls)
    n_firms >= 1 || error("cells_ls.csv: n_ls = $n_firms < 1 for cell ($sector_key, $ze_key)")
    log_n_ls_local[s, l] = log(n_firms)
    _has_n_ls[s, l] = true
    _n_suppliers_data[s, l] = Float64(row.K_ls)
    (row.K_ls > 0) == (row.has_sup > 0) || error("cells_ls.csv: K_ls and has_sup disagree for cell ($sector_key, $ze_key)")
end
_n_missing_n_ls = count(cell_mask_local .& .!_has_n_ls)
_n_missing_n_ls == 0 || error("$_n_missing_n_ls simulated cells have no n_ls in cells_ls.csv (T_ls = T_a n_ls^κ needs it).")

# n_coef names the block-5 specification: 1 = ln d, 4 = the distance categories against the
# downstream ZE, i.e. 3 distance coefficients (N_REG).
n_distance_coef = n_coef == 1 ? 1 : _n_distance_categories
n_reg = n_distance_coef + 1
distance_category_local = [distance_category(closest_plant_dist_local[l], is_area_downstream_ze_local[l]) for l in 1:R_full]

# Each cell's regressors: the distance to its nearest downstream plant (ln d, or the
# category dummies with the downstream ZE of the area as reference) and ln n_ls, which
# identifies κ.
reg_cell_g_local = [g for g in 1:n_good_local
                    if closest_plant_dist_local[GOOD_R_local[g]] > 0 &&
                       isfinite(_n_suppliers_data[GOOD_S_local[g], GOOD_R_local[g]])]
reg_cell_zone_local = GOOD_R_local[reg_cell_g_local]
reg_cell_n_suppliers_local = [_n_suppliers_data[GOOD_S_local[g], GOOD_R_local[g]] for g in reg_cell_g_local]
_fe_group_id = Dict{Tuple{Int,Int},Int}()
reg_cell_fe_local = [get!(_fe_group_id, (GOOD_S_local[g], aa_of_ze_local[GOOD_R_local[g]]), length(_fe_group_id) + 1)
                     for g in reg_cell_g_local]
_reg_cell_log_n = [log_n_ls_local[GOOD_S_local[g], GOOD_R_local[g]] for g in reg_cell_g_local]
_reg_cell_log_distance_X = hcat(log.(closest_plant_dist_local[reg_cell_zone_local]), _reg_cell_log_n)
_reg_cell_category = distance_category_local[reg_cell_zone_local]
reg_cell_X_local = n_coef == 1 ? _reg_cell_log_distance_X :
    hcat([Float64.(_reg_cell_category .== c) for c in 1:n_distance_coef]..., _reg_cell_log_n)
@everywhere const LOG_N_LS        = $log_n_ls_local
@everywhere const REG_CELL_G      = $reg_cell_g_local
@everywhere const REG_CELL_FE     = $reg_cell_fe_local
@everywhere const REG_CELL_X      = $reg_cell_X_local
@everywhere const REG_CELL_N_FE   = $(maximum(reg_cell_fe_local))
@everywhere const REG_CELL_FE_ROWS = build_fe_group_rows(REG_CELL_FE)
println(" regression set 𝒜: $(length(reg_cell_g_local)) cells ($(count(>(0), reg_cell_n_suppliers_local)) with a supplier, " *
        "$(Int(sum(reg_cell_n_suppliers_local))) suppliers), $(length(_fe_group_id)) sector × AA groups")
if n_coef != 1
    # The reference holds at most one cell per sector × AA group. Under the cloglog, a network
    # where every kept reference cell supplies is quasi-separated and its fit fails (reg_fail).
    _reference_cells = _reg_cell_category .== 0
    @printf(" distance categories in 𝒜 (reference = downstream ZE of the area, ]0,50], ]50,100], >100): %s ; data supply rate of the reference cells %.3f\n",
            string([count(==(c), _reg_cell_category) for c in 0:n_distance_coef]),
            any(_reference_cells) ? count(>(0), reg_cell_n_suppliers_local[_reference_cells]) / count(_reference_cells) : NaN)
end

# ═══════════════════════════════════════════════════════════════════════════
# 7 — REMAINING TARGETS AND PARAMETER COUNTS
# Block 5 = [β_d (N_REG) ; β_κ (1)]: the cell-level regression on the distance regressor(s)
# and ln n_ls, sector × AA fixed effect. Poisson on the number of suppliers K_ls: the target
# is computed here from cells_ls.csv by the function applied to the simulated networks.
# Cloglog (robustness): the target is the data notebook's, `beta_{d,kappa}_<n_coef>.npy`.
# ═══════════════════════════════════════════════════════════════════════════

X_dr_local = CSV.read(joinpath(input_folder, "X_dr.csv"), DataFrame).X_dr
X_dr_local = X_dr_local[N_downstream_per_region_local .!= 0]
emp_pi_r_local = X_dr_local ./ sum(X_dr_local)
@everywhere const emp_pi_r_full = $(emp_pi_r_local)
@everywhere const emp_pi_r      = $(emp_pi_r_local)

if REGRESSION_PPML
    reg_coef_local, _target_ok = cell_ppml_beta(reg_cell_n_suppliers_local)
    _log_distance_coef, _prior_ok = cell_ppml_beta(reg_cell_n_suppliers_local; X = _reg_cell_log_distance_X)
    (_target_ok && _prior_ok) || error("the Poisson regression of K_ls (cells_ls.csv) does not converge: " *
                                       "check that every distance category has a supplier.")
    # When the data notebook has exported its own Poisson estimate, both must agree: same
    # cells, regressors, fixed effect and group-drop rule. The target stays the one computed here.
    _ppml_files = [joinpath(input_folder, "beta_$(name)_ppml_$(n_coef).npy") for name in ("d", "kappa")]
    if all(isfile, _ppml_files)
        _notebook_coef = reduce(vcat, [vec(Float64.(NPZ.npzread(file))) for file in _ppml_files])
        _gap = length(_notebook_coef) == n_reg ? maximum(abs.(_notebook_coef .- reg_coef_local)) : Inf
        println(" Poisson target against the data notebook's export: max gap $(round(_gap, sigdigits=3))")
        _gap < 1e-3 || @warn "beta_d_ppml/beta_kappa_ppml differ from the target computed from cells_ls.csv: " *
            "check that the exports come from the same run of the notebook."
    end
else
    _read_coef(name) = vec(Float64.(NPZ.npzread(joinpath(input_folder, "$name.npy"))))
    reg_coef_local = vcat(_read_coef("beta_d_$(n_coef)"), _read_coef("beta_kappa_$(n_coef)"))
    length(reg_coef_local) == n_reg ||
        error("beta_d_$(n_coef).npy and beta_kappa_$(n_coef).npy have $(length(reg_coef_local)) entries, expected $n_reg " *
              "(n_coef = 4: ]0,50], ]50,100], >100 km against the downstream ZE, then ln n)")
    _log_distance_coef = vcat(_read_coef("beta_d_1"),
                              _read_coef(isfile(joinpath(input_folder, "beta_kappa_1.npy")) ? "beta_kappa_1" : "beta_kappa_$(n_coef)"))
    # The Julia kernel on the DATA outcome must reproduce the notebook's targets: same cells,
    # regressors, fixed effect and group-drop rule on both sides.
    let (beta_data, ok) = cell_regression_beta(reg_cell_n_suppliers_local), gap = maximum(abs.(beta_data .- reg_coef_local))
        println(" cell cloglog on the data outcome (Julia): $(round.(beta_data, digits=4))")
        (ok && gap < 1e-3) || @warn "the Julia cell cloglog does not reproduce beta_d/beta_kappa " *
            "(max gap $(round(gap, sigdigits=3)), converged = $ok): check the regression set."
    end
end
# Priors, from the ln d specification: its slope is −θα, its ln n coefficient is κ.
@everywhere const P_alpha = $(-_log_distance_coef[1] / theta)
kappa_prior_local = clamp(_log_distance_coef[2], -0.9, 2.9)
@everywhere const reg_coef    = $reg_coef_local
n_tau_params = n_tau == 1 ? 1 : n_distance_coef     # one α per distance segment
@everywhere const N_REG       = $(n_distance_coef) # number of DISTANCE coefficients
@everywhere const N_TAU       = $(n_tau_params)    # number of trade-cost parameters
@everywhere const KAPPA_PRIOR = $(kappa_prior_local)
_dist_labels = n_coef == 4 ? ["]0,50]", "]50,100]", ">100"] : ["ln d"]
@everywhere const REG_COEF_LABELS = $(vcat(_dist_labels, "ln n"))
println(" block 5 target ($(REGRESSION_PPML ? "Poisson on the number of suppliers" : "cloglog")): " *
        "β_d = $(round.(reg_coef_local[1:n_distance_coef], digits=4)), β_κ = $(round(reg_coef_local[end], digits=4)) ; " *
        "priors α₀ = $(round(P_alpha, digits=4)), κ₀ = $(round(kappa_prior_local, digits=4))")

# ═══════════════════════════════════════════════════════════════════════════
# 8 — MOMENT VECTOR, MOMENT_MASK, BLOCK_RANGES
# Six blocks, in the order of the paper's appendix: labour share, industry shares, π_r, γ,
# the regression [β_d ; β_κ], Ḡ_s(0).
# Dropped: the first industry share and the first π_r (sum-to-one), the inactive
# (sector, area) γ entries and each sector's reference γ.
# ═══════════════════════════════════════════════════════════════════════════

n_labor, n_industry, n_pi = 1, S_, length(emp_pi_r_local)
n_gamma = S_ * n_Tcol_local
n_G0    = S_
off_gamma = n_labor + n_industry + n_pi
empirical_moments_local = vcat([agg_labor_share], vec(agg_industry_share_local), emp_pi_r_local,
                               vec(emp_gamma_T_local), reg_coef_local, G_target_local)
moment_mask_local = trues(length(empirical_moments_local))
moment_mask_local[n_labor + 1] = false
moment_mask_local[n_labor + n_industry + 1] = false
for idx in 1:n_gamma
    T_mask_local[idx] || (moment_mask_local[off_gamma + idx] = false)
end
for s in 1:S_
    T_REF_REGION_local[s] > 0 && (moment_mask_local[off_gamma + (s - 1) * n_Tcol_local + T_REF_REGION_local[s]] = false)
end
empirical_moments_local = reshape(empirical_moments_local[moment_mask_local], 1, :)
N_moments = length(empirical_moments_local)

_block_sizes = [n_labor, n_industry, n_pi, n_gamma, n_reg, n_G0]
_block_cuts = cumsum(vcat(0, _block_sizes))
BLOCK_RANGES_local = ntuple(6) do k
    n_before = count(moment_mask_local[1:_block_cuts[k]])
    (n_before + 1):(n_before + count(moment_mask_local[(_block_cuts[k] + 1):_block_cuts[k + 1]]))
end
@everywhere const MOMENT_MASK          = $moment_mask_local
@everywhere const empirical_moments    = $(empirical_moments_local)
@everywhere const BLOCK_RANGES         = $BLOCK_RANGES_local
@everywhere const BLOCK_NAMES          = ("labor", "industry", "pi_r", "gamma_ls", "reg_coef", "G0")
@everywhere const Weight_matrix_custom = $(Diagonal(ones(N_moments)))

# ═══════════════════════════════════════════════════════════════════════════
# 9 — OPTIMISATION DRAWS (frozen per-sector Sobol nets: the criterion is a
# deterministic function of θ). Inference resamples with i.i.d. draws.
# ═══════════════════════════════════════════════════════════════════════════

u_draws_local, sample_weights_local = generate_draws(N_rho, n_good_local, :sobol)
@everywhere const U_DRAWS        = $u_draws_local
@everywhere const SAMPLE_WEIGHTS = $sample_weights_local
# The parameter-free part of the cells' Fréchet draws on U_DRAWS, computed once per process
# (`frechet_draws`): `solve_network` reads it whenever it is called on U_DRAWS.
@everywhere const FRECHET_U_DRAWS = frechet_draws(U_DRAWS)

# ═══════════════════════════════════════════════════════════════════════════
# 10 — GEOGRAPHY BROADCASTS
# ═══════════════════════════════════════════════════════════════════════════

LOG_DIST_DOWNSTREAM_local = log.(max.(distances_downstream_local, 1.0))
@everywhere const DOWNSTREAM_REGIONS        = $(downstream_regions_local)
@everywhere const CLOSEST_PLANT_DIST        = $(closest_plant_dist_local)
@everywhere const CLOSEST_DOWNSTREAM_REGION = $(closest_downstream_region_local)
@everywhere const LOG_DIST_DOWNSTREAM       = $LOG_DIST_DOWNSTREAM_local
println(" N_moments = $N_moments, n_good = $n_good_local")

# ═══════════════════════════════════════════════════════════════════════════
# 11 — T STARTING VALUE: closed-form Sinkhorn inversion of γ at the priors (α₀, κ₀),
# wages ≡ 1 and destination expenditure proxied by π̂_r. T is ref-normalised per sector.
# ═══════════════════════════════════════════════════════════════════════════

"""
    invert_T_from_gamma(alpha0, kappa0; max_iter=1000, tol=1e-11, damping=0.5) -> T (S × T_COL_DIM)

The starting value of T: for each sector, the area-level scales that make the
closed-form domestic sourcing shares match γ̂ at the priors (α₀, κ₀), with wages ≡ 1
and each buyer's spending proxied by its sales share π̂_r. It is a damped Sinkhorn
iteration on `T_a ∝ γ̂_a / Σ_{l∈a} n_ls^κ Σ_r τ_lr^{−θ} π̂_r / Φ_r`, normalised to the
reference area (T[s, ref] = 1). The foreign scales then follow in closed form from the
import share: the global Φ^F_s, or each country's T_ps from f̂_s γ*_ps against the kernel.
"""
function invert_T_from_gamma(alpha0::Real, kappa0::Real; max_iter::Int=1000,
                             tol::Float64=1e-11, damping::Float64=0.5)
    n_ls_power    = exp.(kappa0 .* log_n_ls_local)                       # n_ls^κ (S × R)
    tau_neg_theta = exp.((-theta * alpha0) .* LOG_DIST_DOWNSTREAM_local)  # τ^{−θ} (R × R_d)
    spending_hat  = emp_pi_r_local ./ sum(emp_pi_r_local)
    T = zeros(Float64, S_, n_Tcol_local)
    for s in 1:S_
        sector_zones = SECTOR_GOOD_REGIONS_local[s]; sector_areas = SECTOR_DOM_COLS_local[s]
        (isempty(sector_zones) || isempty(sector_areas)) && continue
        reference_area = T_REF_REGION_local[s]
        for a in sector_areas
            T[s, a] = max(emp_gamma_T_tilde_local[a, s], 1e-12)
        end
        T[s, sector_areas] ./= T[s, reference_area]
        for _ in 1:max_iter
            # Each buyer's price index Φ_r at the current T.
            Phi = zeros(Float64, R_down_)
            for l in sector_zones, dr in 1:R_down_
                Phi[dr] += T[s, aa_of_ze_local[l]] * n_ls_power[s, l] * tau_neg_theta[l, dr]
            end
            # The demand an area would receive per unit of T: its market access.
            market_access_area = zeros(Float64, n_AA_local)
            for l in sector_zones
                market_access = 0.0
                for dr in 1:R_down_
                    Phi[dr] > 1e-300 && (market_access += tau_neg_theta[l, dr] * spending_hat[dr] / Phi[dr])
                end
                market_access_area[aa_of_ze_local[l]] += n_ls_power[s, l] * market_access
            end
            # The T that would deliver γ̂ at this market access, reached with damping.
            T_new = Dict{Int,Float64}()
            for a in sector_areas
                T_target = market_access_area[a] > 1e-300 ? max(emp_gamma_T_tilde_local[a, s], 1e-12) / market_access_area[a] : T[s, a]
                T_new[a] = exp((1 - damping) * log(T[s, a]) + damping * log(T_target))
            end
            max_log_change = 0.0
            for a in sector_areas
                T_normalised = T_new[a] / T_new[reference_area]
                max_log_change = max(max_log_change, abs(log(T_normalised) - log(T[s, a])))
                T[s, a] = T_normalised
            end
            max_log_change < tol && break
        end
        # Foreign start: with Φ̃_rs common across buyers, f = Φ^F/(Φ̃ + Φ^F), so
        # Φ^F_s = f̂_s/(1 − f̂_s) · Σ_r Ê_r Φ̃_rs at the converged domestic T; a country gets
        # the share γ*_ps of it, divided by its mean kernel Σ_r Ê_r K_rps (the Sinkhorn of
        # the profile then matches the shares exactly).
        Phi = zeros(Float64, R_down_)
        for l in sector_zones, dr in 1:R_down_
            Phi[dr] += T[s, aa_of_ze_local[l]] * n_ls_power[s, l] * tau_neg_theta[l, dr]
        end
        import_share = foreign_share_local[s]
        for k in findall(==(s), _foreign_sector)
            foreign_scale = import_share / (1 - import_share) * sum(spending_hat .* Phi)
            p = _foreign_country[k]
            p > 0 && (foreign_scale *= gamma_star_local[s, p] / sum(spending_hat .* _foreign_kernel[k, :]))
            T[s, _foreign_col[k]] = foreign_scale
        end
    end
    return T
end
# ── Binned trade costs: one distance elasticity per segment between category knots ──
# The categories are the regression's: the downstream ZE of the area (reference), then
# ]0,50], ]50,100] and >100 km. The reference is not a distance interval, so each knot
# d̄_c is the geometric mean of the distance to the nearest downstream region over the
# cells of category c in the data estimation sample: 𝒜 without the sector × AA groups that
# carry no information (no supplier, or a single cell; for the cloglog, no variation in the
# presence of a supplier): ln d̄_c = mean ln d. The
# knots d̄_0 < … < d̄_K are those of build_tau. Starting values from the data:
# ln τ(d̄_0) = 0, ln τ(d̄_c) = −β_c/θ, slopes Δ ln τ / Δ ln d̄ between successive knots.
# The first two segments start at the same α, the slope from ]0,50] to ]50,100] (as if
# the reference still pooled the downstream ZE with ]0,50]); the scalar prior
# α₀ = −β_d/θ replaces it when it is non-positive. α_k is increasing (ln τ convex in
# ln d), so the later starting values are a running maximum.
_tau_log_knots  = Float64[]
_alpha_bin_init = Float64[]
_tau_knot_counts = Int[]
if n_tau > 1
    n_tau == n_coef || error("n_tau must be 1 or n_coef ($n_coef), got $n_tau")
    let n_supplying = zeros(REG_CELL_N_FE), n_cells = zeros(REG_CELL_N_FE)
        for (i, group) in enumerate(reg_cell_fe_local)
            n_supplying[group] += reg_cell_n_suppliers_local[i] > 0; n_cells[group] += 1
        end
        informative = REGRESSION_PPML ? (n_supplying .> 0) .& (n_cells .> 1) : (n_supplying .> 0) .& (n_supplying .< n_cells)
        estimation_cells = findall(i -> informative[reg_cell_fe_local[i]], eachindex(reg_cell_g_local))
        cell_zones = GOOD_R_local[reg_cell_g_local[estimation_cells]]
        for c in 0:N_TAU
            zones_in_category = cell_zones[distance_category_local[cell_zones] .== c]
            isempty(zones_in_category) && error("distance category $c has no cell in the estimation sample: " *
                                                "its knot of the binned τ is not defined.")
            push!(_tau_knot_counts, length(zones_in_category))
            push!(_tau_log_knots, sum(log.(closest_plant_dist_local[zones_in_category])) / length(zones_in_category))
        end
    end
    all(diff(_tau_log_knots) .> 0) || error("the knots of the binned τ are not increasing: " *
        "d̄ = $(round.(exp.(_tau_log_knots), digits=1)) km (reference = downstream ZE of the area first).")
    _log_tau_at_knots = vcat(0.0, -reg_coef_local[1:N_REG] ./ theta)
    _segment_slope  = diff(_log_tau_at_knots) ./ diff(_tau_log_knots)
    let previous = _segment_slope[2] > 0 ? _segment_slope[2] : P_alpha
        push!(_alpha_bin_init, previous, previous)
        for k in 3:N_TAU
            previous = max(_segment_slope[k], previous)
            push!(_alpha_bin_init, previous)
        end
    end
    _knot_km = exp.(_tau_log_knots)
    println(" binned τ: knots d̄ = $(round.(_knot_km, digits=1)) km (geometric means; cells $(_tau_knot_counts))")
    for k in 1:N_TAU
        @printf("   segment %5.1f → %5.1f km: Δln τ = %7.4f  slope %7.4f  α_k init %6.4f%s\n",
                _knot_km[k], _knot_km[k + 1], _log_tau_at_knots[k + 1] - _log_tau_at_knots[k], _segment_slope[k], _alpha_bin_init[k],
                _alpha_bin_init[k] == _segment_slope[k] ? "" : k == 1 ? "  (set to segment 2)" : "  (floor)")
    end
    any(_alpha_bin_init .> 1.5) && @warn "an α_k starting value exceeds ALPHA_MAX = 1.5; the search box caps it"
end
@everywhere const TAU_LOG_KNOTS  = $_tau_log_knots
@everywhere const ALPHA_BIN_INIT = $_alpha_bin_init

T_init_local = invert_T_from_gamma(P_alpha, kappa_prior_local)
let positive_T = T_init_local[T_init_local .> 0]
    (isempty(positive_T) || !all(isfinite, positive_T)) && error("γ-inversion produced a non-finite T starting value")
    @printf(" T init (γ-inversion at α₀): range [%.3g, %.3g]\n", minimum(positive_T), maximum(positive_T))
end
@everywhere const T_rs_init = $(T_init_local)

# Starting values of α: the scalar prior (N_TAU == 1) or the per-segment values (bins).
# Search box, the same for the estimation and for every fake world: every α_k in
# [ALPHA_MIN, ALPHA_MAX], κ in [KAPPA_LO, KAPPA_HI].
@everywhere const TAU_PRIOR = $(N_TAU == 1 ? [P_alpha] : _alpha_bin_init)
@everywhere const ALPHA_MIN = 1e-4
@everywhere const ALPHA_MAX = 1.5

# ═══════════════════════════════════════════════════════════════════════════
# 12 — LABELS AND INFERENCE BOOKKEEPING
# ═══════════════════════════════════════════════════════════════════════════

_sector_names = _sec_keys
_ze_names     = _ze_keys
_tcol_names   = vcat(["AA" * _ze_names[downstream_regions_local[a]] for a in 1:n_AA_local], "Foreign",
                     ["F" * c for c in country_names_local])

_moment_labels = String["labor"]
for s in 2:S_;            push!(_moment_labels, "chi_s[$(_sector_names[s])]"); end
for j in 2:n_pi;          push!(_moment_labels, "pi_r[$(_ze_names[downstream_regions_local[j]])]"); end
for s in 1:S_, c in 1:n_Tcol_local
    moment_mask_local[off_gamma + (s - 1) * n_Tcol_local + c] &&
        push!(_moment_labels, c == foreign_col_local ? "f_foreign[$(_sector_names[s])]" :
                              c > foreign_col_local ? "gamma_F[$(_sector_names[s])-$(country_names_local[c - foreign_col_local])]" :
                              "gamma[$(_sector_names[s])-$(_tcol_names[c])]")
end
for b in 1:n_reg;         push!(_moment_labels, b <= N_REG ? "beta_d[$(REG_COEF_LABELS[b])]" : "beta_kappa"); end
for s in 1:S_;            push!(_moment_labels, "G0[$(_sector_names[s])]"); end
@assert length(_moment_labels) == N_moments
@everywhere const MOMENT_LABELS = $_moment_labels
@everywhere const SECTOR_NAMES  = $_sector_names
@everywhere const BUYER_NAMES   = $([_ze_names[r] for r in downstream_regions_local])   # ZE code of each buyer

# Parameter labels over the FULL layout, and the identified T columns (reference
# areas dropped) — the T block the inference reports.
_param_labels = vcat(["chi_L"], ["chi_s[$s]" for s in _sector_names],
                     ["A[$(_ze_names[r])]" for r in downstream_regions_local],
                     [N_TAU == 1 ? "alpha" : "alpha_$b" for b in 1:N_TAU], ["kappa"],
                     [begin
                          sector_name = _sector_names[(p - 1) ÷ n_Tcol_local + 1]; column = (p - 1) % n_Tcol_local + 1
                          column == foreign_col_local ? "PhiF[$sector_name]" :
                          column > foreign_col_local ? "TF[$sector_name-$(country_names_local[column - foreign_col_local])]" :
                          "T[$sector_name-$(_tcol_names[column])]"
                      end for p in findall(T_mask_local)])
_T_ref_reduced = [count(T_mask_local[1:((s - 1) * n_Tcol_local + T_REF_REGION_local[s])])
                  for s in 1:S_ if T_REF_REGION_local[s] > 0]
@everywhere const PARAM_LABELS   = $_param_labels
@everywhere const T_ID_REDUCED   = $([i for i in 1:count(T_mask_local) if i ∉ _T_ref_reduced])

# Per sector: positions of its retained γ moments inside the γ block, the sector total
# c_s and the empirical reference share — to rebuild the dropped reference γ.
_gamma_ref_map = NamedTuple{(:sector, :local_positions, :c_s, :emp_ref), Tuple{Int, Vector{Int}, Float64, Float64}}[]
let position_in_block = Dict{Int,Int}(), n_kept = 0
    for slot in 1:n_gamma
        moment_mask_local[off_gamma + slot] && (n_kept += 1; position_in_block[slot] = n_kept)
    end
    for s in 1:S_
        reference_area = T_REF_REGION_local[s]; reference_area == 0 && continue
        positions = [position_in_block[(s - 1) * n_Tcol_local + c] for c in 1:n_Tcol_local
                     if haskey(position_in_block, (s - 1) * n_Tcol_local + c)]
        isempty(positions) || push!(_gamma_ref_map, (sector = s, local_positions = positions,
                                    c_s = 1.0, emp_ref = emp_gamma_T_local[reference_area, s]))
    end
end
@everywhere const GAMMA_REF_MAP = $_gamma_ref_map

println(" constants distributed.")
