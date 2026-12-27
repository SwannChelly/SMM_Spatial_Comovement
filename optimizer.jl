##### optimizer.jl — global search over (α, κ): Sobol pre-test, then local searches #####
#
# The search runs over (α, κ) only. T and the aggregates (χ^L, χ^s, A) are never
# searched: every objective evaluation profiles them at the point (profiling.jl). A
# point whose profile does not converge is REJECTED (loss Inf), never scored at a T the
# model does not imply.
#
# The algorithm is TikTak (Arnoud, Guvenen and Kleineberg, "Benchmarking Global
# Optimizers", NBER WP 26340). With one α there are two coordinates and the criterion is
# smooth up to small steps (integer N_s, sampled networks): a few hundred evaluations
# locate the minimum. The output folder keeps its `_pso` suffix, the name the Python
# reporting reads.

using Distributed
using Random
using Statistics
using NPZ
using Printf
using Optim

##################### Local search ###################

# Nelder–Mead start: one vertex per coordinate, displaced by `steps`.
struct StepSimplexer <: Optim.Simplexer
    steps::Vector{Float64}
end
function Optim.simplexer(step_simplexer::StepSimplexer, x0::AbstractArray)
    vertices = [copy(x0) for _ in 1:(length(x0) + 1)]
    for i in eachindex(x0)
        vertices[i + 1][i] += step_simplexer.steps[i]
    end
    return vertices
end

"""
    local_search(objective, z_start; step, max_iter) -> (z, loss, evaluations)

Nelder–Mead from `z_start` in the unit cube, with a first simplex of side `step` that
stays inside it; a point outside the cube has loss `Inf`.
"""
function local_search(objective::Function, z_start::Vector{Float64}; step::Float64, max_iter::Int)
    evaluations = Ref(0)
    function criterion(z)
        all(coordinate -> 0 <= coordinate <= 1, z) || return Inf
        evaluations[] += 1
        return objective(z)
    end
    steps = [coordinate + step > 1 ? -step : step for coordinate in z_start]
    optimum = Optim.optimize(criterion, z_start, NelderMead(initial_simplex = StepSimplexer(steps)),
                             Optim.Options(iterations = max_iter))
    return (z = Optim.minimizer(optimum), loss = Optim.minimum(optimum), evaluations = evaluations[])
end

##################### Global search ###################

"""
    tiktak(objective, lb, ub; start, n_pretest, n_local, batch_size, step, max_iter, seed)
        -> (best_x, best_loss, pretest_x, pretest_loss, local_x, local_loss, evaluations)

Minimise `objective` over the box `[lb, ub]`.

1. Pre-test: `start` and `n_pretest` Sobol points of the box are scored.
2. Local searches: a Nelder–Mead starts from each of the `n_local` best points, in batches
   of `batch_size`. The i-th start is `(1 − w_i) · point_i + w_i · incumbent`, w_i =
   √(i/n_local) clamped to [0.1, 0.995] and the incumbent the best point after the previous
   batch: the early searches explore the box, the later ones refine the best minimum found.

`batch_size` is fixed, not set to the number of workers, so that the result does not depend
on the machine. The returned loss is never above the loss at `start`.

# Arguments
- `objective`: the loss at a point of the box, evaluated in parallel with `pmap`; `Inf` marks a rejected point.
- `start`: a point that joins the pre-test (clamped to the box).
- `step`: the side of the first simplex, as a share of the box.
- `max_iter`: the maximum number of Nelder–Mead iterations of one local search.
- `seed`: the seed of the Sobol scramble.

# Returns
- `pretest_x` (points × d), `pretest_loss`: the pre-test, `start` first.
- `local_x` (searches × d), `local_loss`: the end point of each local search. Their spread says whether the criterion has several minima.
- `evaluations`: the total number of evaluations of `objective`.
"""
function tiktak(objective::Function, lb::Vector{Float64}, ub::Vector{Float64};
                start::Vector{Float64}, n_pretest::Int, n_local::Int,
                batch_size::Int = 5, step::Float64 = 0.05, max_iter::Int = 100, seed::Int = 1234)
    n_dims = length(lb)
    to_box(z) = lb .+ z .* (ub .- lb)                  # unit cube → box
    unit_objective(z) = objective(to_box(z))

    # 1) Pre-test: the start and a scrambled Sobol net.
    net = sobol_scrambled_net(n_pretest, n_dims, MersenneTwister(seed))
    points = vcat([(clamp.(start, lb, ub) .- lb) ./ (ub .- lb)], [net[i, :] for i in 1:n_pretest])
    pretest_loss = Vector{Float64}(pmap(unit_objective, points))
    ranked = filter(i -> isfinite(pretest_loss[i]), sortperm(pretest_loss))
    isempty(ranked) && error("every point of the pre-test is rejected: the profile converges nowhere in the box")
    n_local = min(n_local, length(ranked))
    best_z, best_loss = points[ranked[1]], pretest_loss[ranked[1]]
    n_rejected = count(!isfinite, pretest_loss)
    @printf("[search] pre-test: %d points, %d rejected, best loss %.6g\n", length(points), n_rejected, best_loss)

    # 2) Local searches, batch by batch; the incumbent is updated between batches.
    local_z, local_loss, evaluations = Vector{Float64}[], Float64[], length(points)
    for first_search in 1:batch_size:n_local
        searches = first_search:min(first_search + batch_size - 1, n_local)
        starts = map(searches) do i
            weight = n_local == 1 ? 0.0 : clamp(sqrt(i / n_local), 0.1, 0.995)
            (1 - weight) .* points[ranked[i]] .+ weight .* best_z
        end
        for result in pmap(z -> local_search(unit_objective, z; step = step, max_iter = max_iter), starts)
            push!(local_z, result.z); push!(local_loss, result.loss)
            evaluations += result.evaluations
            result.loss < best_loss && ((best_z, best_loss) = (result.z, result.loss))
        end
        @printf("[search] local searches %d-%d of %d: best loss %.6g\n", first(searches), last(searches), n_local, best_loss)
        flush(stdout)
    end
    stack_points(z_list) = permutedims(reduce(hcat, to_box.(z_list)))
    return (best_x = to_box(best_z), best_loss = best_loss, pretest_x = stack_points(points), pretest_loss = pretest_loss,
            local_x = stack_points(local_z), local_loss = local_loss, evaluations = evaluations)
end

##################### Estimation of one step ###################

"""
    run_optimization(; start, weight_matrix, loss_blocks, output_subfolder, n_pretest, n_local)
        -> (best_params, best_loss)

One estimation step: the global search over (α, κ) in the whole box (every α_k in
`[ALPHA_MIN, ALPHA_MAX]`, κ in `[KAPPA_LO, KAPPA_HI]`), T and the aggregates (χ^L, χ^s, A)
being profiled at every point (`profile_theta`). Writes `<step>/0/` (the best point of the
pre-test) and `<step>/epoch_1/1/` (the estimate), each with `best_params.npy` and its
report, and `<step>/search_history.npz` (every pre-test point and the end of every local
search, coordinates [α ; κ]).

# Arguments
- `start`: a full level vector whose (α, κ) joins the pre-test; its other entries are placeholders.
- `weight_matrix`: the weighting matrix of the loss; `nothing` means the identity.
- `loss_blocks`: the moment blocks in the loss, block 4 alone in both steps. Blocks 1–3 and γ (block 5) are matched by the profile and Ḡ_s(0) (block 6) by the choice of N_s at every (α, κ): what is left in blocks 5 and 6 is simulation noise, the integer N_s or a sector the model cannot fit, none of which identifies (α, κ).
- `output_subfolder`: the step folder under `output_folder`.
- `n_pretest`, `n_local`: the size of the pre-test and the number of local searches (by default 100 and 5 per searched coordinate).

# Returns
- `best_params`: the full level vector `[χ^L | χ^s | A | α | κ | T]` at the optimum, profiled there.
- `best_loss`: its loss.
"""
function run_optimization(; start::Vector{Float64},
                          weight_matrix::Union{Nothing, AbstractMatrix} = nothing,
                          loss_blocks::Vector{Int} = [4],
                          output_subfolder::String = "step1",
                          n_pretest::Int = 100 * (N_TAU + 1),
                          n_local::Int = 5 * (N_TAU + 1))
    step_folder = joinpath(output_folder, output_subfolder)
    mkpath(step_folder)
    clear_stage_folders(step_folder)

    # 1) Map a point (α, κ) to a full level vector. Binned α must be increasing
    #    (α_1 ≤ … ≤ α_K): the α block is evaluated sorted, so the estimate is increasing.
    function to_full(x)
        theta_vec = copy(start)
        theta_vec[alpha_range()] = sort(x[1:N_TAU])
        theta_vec[kappa_index()] = x[end]
        return theta_vec
    end
    # 2) Score a point: profile T and the aggregates, then the loss on `loss_blocks`; Inf if the profile fails.
    function objective(x)
        profile = profile_theta(to_full(x))
        profile.converged || return Inf
        result = safe_SMM(profile.theta_vec; W_override = weight_matrix, moment_blocks = loss_blocks)
        return (result === nothing || !isfinite(result[1][1])) ? Inf : result[1][1]
    end

    # 3) Search the whole box.
    println("\n[$output_subfolder] search over (α, κ): $n_pretest Sobol points, $n_local local searches")
    search = tiktak(objective, vcat(fill(ALPHA_MIN, N_TAU), KAPPA_LO), vcat(fill(ALPHA_MAX, N_TAU), KAPPA_HI);
                    start = vcat(start[alpha_range()], unpack_kappa(start)), n_pretest = n_pretest, n_local = n_local)
    @printf("[%s] loss %.6g after %d evaluations; local searches end between %.6g and %.6g\n", output_subfolder,
            search.best_loss, search.evaluations, minimum(search.local_loss), maximum(search.local_loss))
    NPZ.npzwrite(joinpath(step_folder, "search_history.npz"),
                 Dict("pretest_x" => search.pretest_x, "pretest_loss" => search.pretest_loss,
                      "local_x" => search.local_x, "local_loss" => search.local_loss,
                      "evaluations" => [Float64(search.evaluations)]))

    # 4) Profile once more at the two points kept, because the search returns only (α, κ), and report them.
    function save_stage(folder, x, label)
        profile = profile_theta(to_full(x))
        profile.converged || @warn "the profile did not converge at the point kept ($label): T is the last iterate." max_residual=profile.max_residual iterations=profile.iterations
        mkpath(folder)
        NPZ.npzwrite(joinpath(folder, "best_params.npy"), reshape(profile.theta_vec, :, 1))
        generate_report(folder, profile.theta_vec; variable = label, weight_matrix = weight_matrix, moment_blocks = loss_blocks)
        return profile.theta_vec
    end
    save_stage(joinpath(step_folder, "0"), search.pretest_x[argmin(search.pretest_loss), :], "(α, κ), best point of the pre-test")
    best_params = save_stage(joinpath(step_folder, "epoch_1", "1"), search.best_x, "(α, κ), estimate")
    run_reporting(step_folder; weight_matrix = weight_matrix, moment_blocks = loss_blocks)
    return best_params, search.best_loss
end
