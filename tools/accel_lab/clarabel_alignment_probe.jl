#!/usr/bin/env julia

"""Two-lane NC16 CPU Clarabel settings/version alignment probe.

The script is intentionally CPU-only.  It can run under the frozen
CuClarabel 0.11.0 project or an isolated registered Clarabel.jl 0.11.1
project, producing the same small CSV/TOML contract for Python comparison.
"""

using Clarabel
using DelimitedFiles
using LinearAlgebra
using SparseArrays
using TOML


read_matrix(path) = Matrix{Float64}(readdlm(path, ',', Float64))
read_vector(path) = vec(Float64.(readdlm(path, ',', Float64)))


function arguments()
    length(ARGS) == 2 || error("usage: clarabel_alignment_probe.jl INPUT_DIR OUTPUT_DIR")
    return abspath(ARGS[1]), abspath(ARGS[2])
end


function setting_variants()
    return (
        ("julia_default", Clarabel.Settings{Float64}(verbose=false)),
        (
            "python_common_defaults",
            Clarabel.Settings{Float64}(
                verbose=false,
                min_switch_step_length=0.1,
                iterative_refinement_reltol=1e-13,
            ),
        ),
        (
            "python_min_switch_only",
            Clarabel.Settings{Float64}(
                verbose=false,
                min_switch_step_length=0.1,
            ),
        ),
        (
            "python_refinement_reltol_only",
            Clarabel.Settings{Float64}(
                verbose=false,
                iterative_refinement_reltol=1e-13,
            ),
        ),
    )
end


function relevant_settings(settings)
    names = (
        :max_iter,
        :tol_gap_abs,
        :tol_gap_rel,
        :tol_feas,
        :tol_infeas_abs,
        :tol_infeas_rel,
        :tol_ktratio,
        :equilibrate_enable,
        :equilibrate_max_iter,
        :equilibrate_min_scaling,
        :equilibrate_max_scaling,
        :linesearch_backtrack_step,
        :min_switch_step_length,
        :min_terminate_step_length,
        :direct_kkt_solver,
        :direct_solve_method,
        :static_regularization_enable,
        :static_regularization_constant,
        :static_regularization_proportional,
        :dynamic_regularization_enable,
        :dynamic_regularization_eps,
        :dynamic_regularization_delta,
        :iterative_refinement_enable,
        :iterative_refinement_reltol,
        :iterative_refinement_abstol,
        :iterative_refinement_max_iter,
        :iterative_refinement_stop_ratio,
        :presolve_enable,
        :input_sparse_dropzeros,
    )
    result = Dict{String,Any}()
    for name in names
        hasproperty(settings, name) || continue
        value = getproperty(settings, name)
        result[string(name)] = value isa Symbol ? string(value) : value
    end
    return result
end


function objective(solution)
    return hasproperty(solution, :obj_val) ?
        Float64(solution.obj_val) : Float64(solution.objective)
end


function main()
    LinearAlgebra.BLAS.set_num_threads(1)
    input, output = arguments()
    mkpath(output)
    G = sparse(read_matrix(joinpath(input, "G.csv")))
    h = read_vector(joinpath(input, "h.csv"))
    cones = [Clarabel.NonnegativeConeT(length(h))]
    variants = Any[]
    for (variant_name, settings) in setting_variants()
        lane_records = Any[]
        for lane in 0:1
            P_dense = read_matrix(joinpath(input, "P$(lane).csv"))
            q = read_vector(joinpath(input, "q$(lane).csv"))
            P = triu(sparse(P_dense))
            solver = Clarabel.Solver(P, q, G, h, cones, deepcopy(settings))
            solution = Clarabel.solve!(solver)
            prefix = "$(variant_name)_lane$(lane)"
            writedlm(joinpath(output, "$(prefix)_x.csv"), Vector{Float64}(solution.x), ',')
            writedlm(joinpath(output, "$(prefix)_z.csv"), Vector{Float64}(solution.z), ',')
            writedlm(joinpath(output, "$(prefix)_s.csv"), Vector{Float64}(solution.s), ',')
            push!(lane_records, Dict(
                "lane" => lane,
                "status" => string(solution.status),
                "iterations" => Int(solution.iterations),
                "objective" => objective(solution),
                "r_prim" => Float64(solution.r_prim),
                "r_dual" => Float64(solution.r_dual),
                "P_nnz" => nnz(P),
                "G_nnz" => nnz(G),
            ))
        end
        push!(variants, Dict(
            "name" => variant_name,
            "settings" => relevant_settings(settings),
            "lanes" => lane_records,
        ))
    end
    metadata = Dict(
        "schema" => "dexonomy-clarabel-julia-alignment-v1",
        "clarabel_version" => string(pkgversion(Clarabel)),
        "julia_version" => string(VERSION),
        "blas_threads" => LinearAlgebra.BLAS.get_num_threads(),
        "input" => input,
        "variants" => variants,
    )
    open(joinpath(output, "results.toml"), "w") do io
        TOML.print(io, metadata)
    end
    println("CLARABEL_ALIGNMENT_DONE version=$(pkgversion(Clarabel)) output=$(output)")
end


main()
