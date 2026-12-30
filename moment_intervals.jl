##### moment_intervals.jl — intervals of the moments, from the worlds of Step 4 #####
#
# Step 4 draws B networks at θ̂_2 and re-estimates the whole model on each. This file re-draws
# the same networks (same seeds) and computes, for each network b, two versions of each moment:
#
#   predicted  M̄(θ̂_b), the expected moment of the model re-estimated on network b;
#   world      M̂_b, the moment observed on network b.
#
# The 2.5/97.5% quantiles of M̄(θ̂_b) are the confidence interval of the predicted moment: the error
# on the parameters carried over to the prediction, without linearising the model. The quantiles
# of the gaps M̂_b − M̄(θ̂_b) say how far an observed moment can be from the prediction when the
# model is true: the data gap is read against them.
#
# Moments: block 5 (targeted), the share of cells with exactly K suppliers (K = 0 targeted,
# K ≥ 1 not), the purchases from each ZE (untargeted). Nothing is re-estimated: one Ricardian
# solve per network. The check is the criterion: e_b' W e_b must be the loss saved by Step 4.

using Printf
using Statistics

"""
    count_shares(n_suppliers) -> (S × |COUNT_CURVE_K|), the share of a sector's cells with
    exactly K suppliers, on one network
"""
function count_shares(n_suppliers::AbstractVector)
    shares = zeros(S, length(COUNT_CURVE_K))
    for s in 1:S, (i, K) in enumerate(COUNT_CURVE_K)
        cells = CELLS_OF_SECTOR[s]
        isempty(cells) || (shares[s, i] = count(g -> n_suppliers[g] == K, cells) / length(cells))
    end
    return shares
end

"""
    expected_count_shares(linkages, N_hat) -> (S × |COUNT_CURVE_K|), the expected share of
    cells with exactly K suppliers when sector s has N̂_s varieties (`gbar_sector_K`)
"""
function expected_count_shares(linkages::AbstractMatrix, N_hat::Vector{Int})
    n_draws = size(linkages, 1)
    k_counts = vec(sum(linkages; dims = 1))
    log_factorial = gbar_logfact_table(n_draws)
    return [gbar_sector_K(CELLS_OF_SECTOR[s], k_counts, n_draws, N_hat[s], K, log_factorial)
            for s in 1:S, K in COUNT_CURVE_K]
end

"""
    purchases_by_ze(purchases_flat) -> Vector (R), the purchases from each ZE, sectors summed
"""
function purchases_by_ze(purchases_flat::AbstractVector)
    purchases = zeros(R)
    for g in 1:n_good
        purchases[GOOD_R[g]] += purchases_flat[g]
    end
    return purchases
end

# Whether world b entered the re-estimation of Step 4 (the two exclusions before the search).
function _world_enters(theta_hat, N_hat, seed_world::Int)
    world = draw_world(theta_hat, N_hat, seed_world)
    return world.ok && !world.ref_empty
end

# The moments of world b, observed and predicted at its own estimate `theta_world`.
function _world_moments(theta_hat, N_hat, theta_world, W, seed_world::Int, seed_sim::Int)
    world = draw_world(theta_hat, N_hat, seed_world)
    simulator = world_simulator(seed_sim)
    network = solve_network(theta_world; u_draws = simulator.u, sample_weights = simulator.w,
                            frechet = simulator.frechet)
    linkages = network.linkages_flat
    N_world, _ = concentrate_N_s(vec(sum(linkages; dims = 1)), size(linkages, 1); target = world.G,
                                 q = french_variety_share(linkages))
    beta_predicted, _, _ = cell_regression_moment(linkages, N_world; perms = simulator.perms)
    gap = world.beta .- beta_predicted
    return (beta_world = world.beta, beta_predicted = beta_predicted, loss = dot(gap, W * gap),
            count_world = count_shares(world.n_suppliers),
            count_predicted = expected_count_shares(linkages, N_world),
            purchases_world = purchases_by_ze(world.purchases_flat),
            purchases_predicted = incidence_stats(theta_world).purchases_by_ze)
end

"""
    moment_intervals(theta_hat, W; dest, seed_world, seed_sim) -> n_worlds

`dest` is the folder of `world_inference`, whose estimates (`thetas`, `loss`) are read; `W` and the
seeds must be those of that call (the defaults are). Writes `moment_intervals.npz` there, one
row per world: `beta_{world,predicted}` (B × block 5), `count_{world,predicted}` (B × S × K),
`purchases_{world,predicted}` (B × R), and `purchases_estimate` (R) at `theta_hat`.
"""
function moment_intervals(theta_hat::Vector{Float64}, W::AbstractMatrix; dest::AbstractString,
                          seed_world::Int = 21_000_000, seed_sim::Int = 22_000_000)
    # 1) The estimates of Step 4, and the worlds they belong to: Step 4 saves the usable worlds
    #    only, in order, and the number drawn is in its report.
    saved = NPZ.npzread(joinpath(dest, "world_inference_draws.npz"))
    thetas, saved_loss = saved["thetas"], saved["loss"]
    n_worlds = size(thetas, 1)
    drawn = match(r"worlds: (\d+) drawn", read(joinpath(dest, "world_inference.txt"), String))
    n_drawn = drawn === nothing ? n_worlds : parse(Int, drawn[1])
    N_hat = granular_report(theta_hat).N_hat
    W = Matrix{Float64}(W)
    worlds = collect(1:n_drawn)
    if n_drawn > n_worlds
        enters = pmap_progress(b -> _world_enters(theta_hat, N_hat, seed_world + b), worlds; label = "worlds, exclusions")
        worlds = worlds[enters]
    end
    length(worlds) == n_worlds ||
        error("Step 4 saved $n_worlds worlds and $(length(worlds)) can be re-drawn: some failed in the " *
              "search, and their numbers were not saved")

    # 2) Observed and predicted moments, world by world.
    results = pmap_progress(i -> _world_moments(theta_hat, N_hat, thetas[i, :], W, seed_world + worlds[i], seed_sim + worlds[i]),
                            1:n_worlds; label = "worlds, moments")

    # 3) The criterion of each world must be the one Step 4 minimised. Small differences are
    #    possible: T is solved to a tolerance, and the simulated moment jumps with the winners.
    loss_gap = [abs(r.loss - l) / max(l, 1e-2) for (r, l) in zip(results, saved_loss)]
    share_equal = mean(loss_gap .< 0.05)
    @printf("  criterion equal to Step 4's (within 5%%) in %.1f%% of the worlds, median gap %.1e\n",
            100 * share_equal, median(loss_gap))
    share_equal > 0.9 || error("the re-drawn worlds are not those of Step 4 (another version of the code, " *
                               "of Julia or of the baseline?): re-run Step 4")

    stack_worlds(field) = permutedims(stack([getfield(r, field) for r in results]),
                                      (ndims(getfield(results[1], field)) + 1, 1:ndims(getfield(results[1], field))...))
    fields = (:beta_world, :beta_predicted, :count_world, :count_predicted, :purchases_world, :purchases_predicted)
    output = Dict{String, Any}(string(field) => stack_worlds(field) for field in fields)
    output["purchases_estimate"] = incidence_stats(theta_hat).purchases_by_ze
    output["theta_hat"] = theta_hat
    output["count_K"] = collect(COUNT_CURVE_K)
    NPZ.npzwrite(joinpath(dest, "moment_intervals.npz"), output)
    println("  written: $(joinpath(dest, "moment_intervals.npz")) ($n_worlds worlds)")
    return n_worlds
end
