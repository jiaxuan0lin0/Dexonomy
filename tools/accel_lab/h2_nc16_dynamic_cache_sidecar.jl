#!/usr/bin/env julia

"""Lab-only NC16 B32 exact dynamic-cache sidecar.

This file layers a deliberately tiny state machine on the frozen H2 Unix
sidecar.  It accepts exactly three sequential solve requests:

1. cache_init_step0: build a fully fresh aligned H2 batch, retain its prepared
   problem/system/context/workspaces, and solve it;
2. cache_update_step1: build fresh *CPU* Clarabel solvers/equilibration, verify
   every structural pattern, copy every fresh numeric field into the retained
   device buffers, then numerically refactor and solve;
3. fresh_control_step1: solve the bitwise-identical step-1 payload through the
   original fully fresh construction path as the independent H2 control.

The third solve is mathematically necessary to compare a dynamic cache update
against fresh H2 on the same P/q.  It is untimed as a deployment candidate and
runs after the cached candidate so its throw-away allocations cannot create a
false cache-update stall.  The scientific data scope remains two distinct real
NC16 lanes repeated to B32 for two recurrent steps.

Nothing here is imported by production.  The frozen server/backend/coordinator
are included read-only and all diagnostics are written below the caller's
explicit crane5_accel_lab output directory.
"""

const FROZEN_SERVER = normpath(joinpath(
    @__DIR__, "..", "..", "output", "optimization", "crane5_62438",
    "cupiqp_sandbox", "h2_runtime_bridge", "h2_sidecar_server.jl",
))
include(FROZEN_SERVER)

using SHA
using UUIDs

# JSON3 is frozen in the existing Julia Manifest as a transitive dependency,
# but intentionally is not added to the shared Project.toml for this lab gate.
# Load that exact manifest entry without mutating the environment.
const JSON3 = Base.require(Base.PkgId(
    UUID("0f8b85d8-7281-11e9-16c2-39a750bddbf1"), "JSON3",
))

const CACHE_NC = 16
const CACHE_WIDTH = 32
const CACHE_STEPS = 2
const MAX_SOLVE_REQUESTS = 3
const CACHE_SEQUENCE = (
    :cache_init_step0,
    :cache_update_step1,
    :fresh_control_step1,
)
const SOLVE_REQUEST_INDEX = Ref(0)
const DYNAMIC_CACHE = Ref{Any}(nothing)
const STEP1_INPUT_SHA256 = Ref("")
const FRESH_CONTROL_HOLD = Any[]


"""Match the production Python/Rust Clarabel settings already aligned by r6."""
function fresh_solver(request::PendingRequest, lane::Int, A, b)
    P = Matrix(@view request.P[lane, :, :])
    q = Vector(@view request.q[lane, :])
    cone = [Clarabel.NonnegativeConeT(length(b))]
    settings = Clarabel.Settings{Float64}(
        verbose=false,
        min_switch_step_length=0.1,
        iterative_refinement_reltol=1e-13,
    )
    return Clarabel.Solver(triu(sparse(P)), q, A, b, cone, settings)
end


mutable struct ExactDynamicCache
    problem::Any
    products::Any
    system::Any
    context::Any
    reset_workspace::Any
    structural_arrays::Dict{String,Any}
    structural_hashes::Dict{String,String}
    object_ids::Dict{String,String}
    generation::Int
end


function array_sha256(array)
    host = array isa Array ? array : Array(array)
    header = codeunits(string(eltype(host), ":", join(size(host), "x"), ":"))
    payload = reinterpret(UInt8, vec(host))
    return bytes2hex(SHA.sha256(vcat(collect(header), payload)))
end


function request_sha256(request::PendingRequest)
    components = String[
        string(request.nc), string(request.batch),
        array_sha256(request.P), array_sha256(request.q),
        array_sha256(request.G), array_sha256(request.h),
    ]
    return bytes2hex(SHA.sha256(codeunits(join(components, "|"))))
end


function pending_finalizer_flag()
    pointer = cglobal(:jl_gc_have_pending_finalizers, Cint)
    return Int(unsafe_load(pointer))
end


function cuda_allocation_snapshot()
    stats = copy(CUDA.alloc_stats)
    used = CUDA.used_memory()
    reserved = CUDA.cached_memory()
    return Dict{String,Any}(
        "pool_used_bytes" => ismissing(used) ? -1 : Int(used),
        "pool_reserved_bytes" => ismissing(reserved) ? -1 : Int(reserved),
        "allocation_count" => Int(stats.alloc_count),
        "allocation_bytes" => Int(stats.alloc_bytes),
        "free_count" => Int(stats.free_count),
        "free_bytes" => Int(stats.free_bytes),
        "memory_management_time_seconds" => Float64(stats.total_time),
        "pending_finalizer_flag" => pending_finalizer_flag(),
        "currently_in_finalizer" => GC.in_finalizer(),
    )
end


function subtract_snapshots(after::Dict{String,Any}, before::Dict{String,Any})
    result = Dict{String,Any}()
    for name in (
        "pool_used_bytes", "pool_reserved_bytes", "allocation_count",
        "allocation_bytes", "free_count", "free_bytes",
        "memory_management_time_seconds",
    )
        result[name] = after[name] - before[name]
    end
    result["pending_finalizer_flag_before"] = before["pending_finalizer_flag"]
    result["pending_finalizer_flag_after"] = after["pending_finalizer_flag"]
    result["currently_in_finalizer_before"] = before["currently_in_finalizer"]
    result["currently_in_finalizer_after"] = after["currently_in_finalizer"]
    return result
end


function gc_diff_record(after, before)
    difference = Base.GC_Diff(after, before)
    return Dict{String,Any}(
        "allocated_bytes" => Int(difference.allocd),
        "allocation_events" => Int(Base.gc_alloc_count(difference)),
        "malloc_events" => Int(difference.malloc),
        "realloc_events" => Int(difference.realloc),
        "pool_allocation_events" => Int(difference.poolalloc),
        "big_allocation_events" => Int(difference.bigalloc),
        "free_events" => Int(difference.freecall),
        "gc_time_ms" => Float64(difference.total_time) / 1e6,
        "gc_pauses" => Int(difference.pause),
        "full_sweeps" => Int(difference.full_sweep),
    )
end


"""Intrusive synchronized phase timer used only by this diagnostic gate."""
function measured_phase(callable; synchronize_gpu::Bool=false)
    synchronize_gpu && CUDA.synchronize()
    gc_before = Base.gc_num()
    cuda_before = cuda_allocation_snapshot()
    started = time_ns()
    value = callable()
    synchronize_gpu && CUDA.synchronize()
    elapsed_ms = (time_ns() - started) / 1e6
    cuda_after = cuda_allocation_snapshot()
    gc_after = Base.gc_num()
    return value, Dict{String,Any}(
        "wall_ms" => elapsed_ms,
        "synchronized_boundary" => synchronize_gpu,
        "gc" => gc_diff_record(gc_after, gc_before),
        "cuda" => Dict(
            "before" => cuda_before,
            "after" => cuda_after,
            "delta" => subtract_snapshots(cuda_after, cuda_before),
        ),
    )
end


"""Fresh host numerical payload without constructing throw-away GPU arrays."""
function pack_fresh_host_payload(solvers)
    batch = length(solvers)
    batch == CACHE_WIDTH || error("dynamic cache requires B$CACHE_WIDTH")
    n, m = solvers[1].data.n, solvers[1].data.m
    matrices = Vector{SparseMatrixCSC{Float64,Int}}(undef, batch)
    for lane in 1:batch
        solver = solvers[lane]
        solver.data.n == n && solver.data.m == m || error("lane shape changed")
        isnothing(solver.data.presolver) || error("presolver contract changed")
        length(solver.data.cones) == 1 || error("cone count changed")
        first(solver.data.cones) isa Clarabel.NonnegativeConeT ||
            error("cone family changed")
        matrices[lane] = identity_kkt(solver)
    end
    rowptr, colval, values, diag_index, kkt_structure =
        union_csr_arrays(matrices)
    hs_index = diag_index[n+1:n+m]
    dsigns = vcat(ones(Cint, n), -ones(Cint, m))

    q = reduce(hcat, [Vector{Float64}(s.data.q) for s in solvers])
    b = reduce(hcat, [Vector{Float64}(s.data.b) for s in solvers])
    d = reduce(hcat, [Vector{Float64}(s.data.equilibration.d) for s in solvers])
    dinv = reduce(hcat, [Vector{Float64}(s.data.equilibration.dinv) for s in solvers])
    e = reduce(hcat, [Vector{Float64}(s.data.equilibration.e) for s in solvers])
    einv = reduce(hcat, [Vector{Float64}(s.data.equilibration.einv) for s in solvers])
    c = Float64[s.data.equilibration.c[] for s in solvers]
    normq = Float64[s.data.normq for s in solvers]
    normb = Float64[s.data.normb for s in solvers]
    regularizers = zeros(Float64, batch)
    for lane in 1:batch
        settings = solvers[lane].settings
        if settings.static_regularization_enable
            diagonal = @view values[Int.(diag_index), lane]
            regularizers[lane] = settings.static_regularization_constant +
                settings.static_regularization_proportional * norm(diagonal, Inf)
        end
    end

    Ps = [sparse(solver.data.P) for solver in solvers]
    As = [sparse(solver.data.A) for solver in solvers]
    Ats = [sparse(transpose(solver.data.A)) for solver in solvers]
    P_colptr, P_rowidx, P_values, P_structure = _union_csc_rect(Ps, n, n)
    A_rowptr, A_colidx, A_values, A_structure = _union_csr_rect(As, m, n)
    At_rowptr, At_colidx, At_values, At_structure = _union_csr_rect(Ats, n, m)
    P_diag_absmax = Float64[
        maximum(abs, diag(solver.data.P); init=0.0) for solver in solvers
    ]
    return (
        n=n, m=m, batch=batch,
        rowptr=rowptr, colval=colval, values=values,
        hs_index=hs_index, diag_index=diag_index, dsigns=dsigns,
        regularizers=regularizers,
        q=q, b=b, d=d, dinv=dinv, e=e, einv=einv,
        c=c, normq=normq, normb=normb,
        settings=[deepcopy(s.settings) for s in solvers],
        kkt_structure=kkt_structure,
        P_colptr=P_colptr, P_rowidx=P_rowidx, P_values=P_values,
        A_rowptr=A_rowptr, A_colidx=A_colidx, A_values=A_values,
        At_rowptr=At_rowptr, At_colidx=At_colidx, At_values=At_values,
        P_diag_absmax=P_diag_absmax,
        product_structure=Dict(
            "P" => P_structure, "A" => A_structure, "At" => At_structure,
        ),
    )
end


function host_structural_arrays(payload)
    return Dict{String,Any}(
        "kkt_rowptr" => copy(payload.rowptr),
        "kkt_colval" => copy(payload.colval),
        "kkt_hs_index" => copy(payload.hs_index),
        "kkt_diag_index" => copy(payload.diag_index),
        "kkt_dsigns" => copy(payload.dsigns),
        "P_colptr" => copy(payload.P_colptr),
        "P_rowidx" => copy(payload.P_rowidx),
        "A_rowptr" => copy(payload.A_rowptr),
        "A_colidx" => copy(payload.A_colidx),
        "At_rowptr" => copy(payload.At_rowptr),
        "At_colidx" => copy(payload.At_colidx),
    )
end


function device_structural_arrays(problem, products)
    return Dict{String,Any}(
        "kkt_rowptr" => Array(problem.rowptr),
        "kkt_colval" => Array(problem.colval),
        "kkt_hs_index" => Array(problem.hs_index),
        "kkt_diag_index" => Array(problem.diag_index),
        "kkt_dsigns" => Array(problem.dsigns),
        "P_colptr" => Array(products.P_colptr),
        "P_rowidx" => Array(products.P_rowidx),
        "A_rowptr" => Array(products.A_rowptr),
        "A_colidx" => Array(products.A_colidx),
        "At_rowptr" => Array(products.At_rowptr),
        "At_colidx" => Array(products.At_colidx),
    )
end


function structural_hashes(arrays::Dict{String,Any})
    return Dict(name => array_sha256(array) for (name, array) in arrays)
end


function cache_object_ids(problem, products, system, context, reset_workspace)
    backend = SparseBatchKKT.raw_backend(system)
    return Dict{String,String}(
        "problem" => string(objectid(problem)),
        "problem_values" => string(objectid(problem.values_unregularized)),
        "problem_q" => string(objectid(problem.q)),
        "problem_d" => string(objectid(problem.d)),
        "products" => string(objectid(products)),
        "products_P_values" => string(objectid(products.P_values)),
        "system" => string(objectid(system)),
        "backend" => string(objectid(backend)),
        "backend_values_unregularized" => string(objectid(backend.values_unregularized)),
        "backend_values_factored" => string(objectid(backend.values_factored)),
        "cudss_solver" => string(objectid(backend.cudss_solver)),
        "context" => string(objectid(context)),
        "h1_context" => string(objectid(context.h1)),
        "reset_workspace" => string(objectid(reset_workspace)),
    )
end


function fresh_solvers_for(request::PendingRequest)
    A = sparse(request.G)
    b = copy(request.h)
    return [fresh_solver(request, lane, A, b) for lane in 1:request.batch]
end


function response_from_candidates(
    request::PendingRequest,
    candidates,
    metrics_base::Vector{Float64},
    started::UInt64,
)
    n = 6 * request.nc
    m = 7 * request.nc + 1
    response_build_started = time_ns()
    solved = UInt8[c.status == Clarabel.SOLVED ? 1 : 0 for c in candidates]
    iterations = Int32[Int(c.iterations) for c in candidates]
    statuses = Int32[Int(c.status) for c in candidates]
    x = reduce(vcat, [reshape(Vector{Float64}(c.x), 1, n) for c in candidates])
    z = reduce(vcat, [reshape(Vector{Float64}(c.z), 1, m) for c in candidates])
    metrics = copy(metrics_base)
    metrics[1] = (request.enqueued_ns - request.connection_ns) / 1e6
    metrics[2] = (started - request.enqueued_ns) / 1e6
    metrics[12] = (time_ns() - response_build_started) / 1e6
    ready_ns = now_ns()
    return request => SuccessResponse(
        request.request_id, request.nc, request.batch, metrics, solved,
        iterations, statuses, x, z, request.connection_ns, ready_ns,
    )
end


function h2_diagnostics(profile, reset_stats, context)
    boundary = H2_DEVICE_IR.boundary_stats(context)
    return Dict{String,Any}(
        "profile" => profile_dict(profile),
        "reset" => G_RESET.reset_stats_dict(reset_stats),
        "ir_boundary" => Dict(
            String(name) => value for (name, value) in pairs(boundary)
        ),
    )
end


function solve_prepared(problem, products, system, context, reset_workspace)
    profile = ThinProfile()
    extra = OptimizedExtraProfile()
    reset_stats = G_RESET.ResetBoundaryStats()
    output = h2_solve_prepared!(
        problem, products, system, context;
        reset_workspace=reset_workspace,
        reset_stats=reset_stats,
        profile=profile,
        extra=extra,
    )
    result, candidates = output[1], output[2]
    SparseBatchKKT.cudss_info(system) == 0 || error("H2 cuDSS failure")
    return result, candidates, profile, extra, reset_stats
end


function build_cache_init(request::PendingRequest)
    phases = Dict{String,Any}()
    solvers, phases["fresh_cpu_solver_setup"] = measured_phase() do
        fresh_solvers_for(request)
    end
    host_payload, phases["fresh_host_payload_audit"] = measured_phase() do
        pack_fresh_host_payload(solvers)
    end
    problem, phases["persistent_problem_pack_h2d"] = measured_phase(
        synchronize_gpu=true,
    ) do
        pack_fresh_equilibrated_batch_any(solvers)
    end
    products, phases["persistent_products_pack_h2d"] = measured_phase(
        synchronize_gpu=true,
    ) do
        pack_sparse_products(solvers)
    end
    system, phases["persistent_kkt_construct"] = measured_phase(
        synchronize_gpu=true,
    ) do
        construct_kkt_without_analysis(problem)
    end
    _, phases["persistent_kkt_symbolic_analyze"] = measured_phase(
        synchronize_gpu=true,
    ) do
        SparseBatchKKT.analyze!(system)
    end
    _, phases["persistent_kkt_initial_factor"] = measured_phase(
        synchronize_gpu=true,
    ) do
        SparseBatchKKT.factorize!(system)
        SparseBatchKKT.cudss_info(system) == 0 || error("initial factor failed")
    end
    context_and_reset, phases["persistent_context_workspaces"] = measured_phase(
        synchronize_gpu=true,
    ) do
        backend = SparseBatchKKT.raw_backend(system)
        context = build_h2_context(backend, problem; generation=1)
        H2_DEVICE_IR.set_detail_mode!(context, :on_failure)
        H2_DEVICE_IR.enable_active_parity_audit!(context, false)
        reset_workspace = G_RESET.BatchedResetWorkspace(system, problem)
        (context, reset_workspace)
    end
    context, reset_workspace = context_and_reset
    structural = device_structural_arrays(problem, products)
    expected = host_structural_arrays(host_payload)
    structural == expected || error("cache-init host/device structure mismatch")
    cache = ExactDynamicCache(
        problem, products, system, context, reset_workspace,
        structural, structural_hashes(structural),
        cache_object_ids(problem, products, system, context, reset_workspace),
        1,
    )
    solve_output, phases["cache_init_h2_solve"] = measured_phase(
        synchronize_gpu=true,
    ) do
        solve_prepared(problem, products, system, context, reset_workspace)
    end
    return cache, solvers, solve_output, phases
end


function verify_cache_structure(cache::ExactDynamicCache, payload)
    candidate = host_structural_arrays(payload)
    hashes = structural_hashes(candidate)
    mismatches = sort([
        name for name in keys(cache.structural_arrays)
        if candidate[name] != cache.structural_arrays[name] ||
           hashes[name] != cache.structural_hashes[name]
    ])
    isempty(mismatches) || error(
        "dynamic cache structural mismatch: " * join(mismatches, ","),
    )
    return Dict{String,Any}(
        "passed" => true,
        "checked_arrays" => sort(collect(keys(candidate))),
        "hashes" => hashes,
    )
end


function copy_numeric_payload!(cache::ExactDynamicCache, payload)
    problem = cache.problem
    products = cache.products
    payload.n == problem.n && payload.m == problem.m &&
        payload.batch == problem.batch || error("dynamic cache shape changed")

    copyto!(problem.values_unregularized, payload.values)
    for lane in 1:problem.batch
        # Copy from the already-updated device batch.  `copyto!` from a host
        # SubArray falls back to scalar `setindex!` in this CUDA.jl release,
        # which is intentionally forbidden by CUDA.allowscalar(false).
        @views problem.unregularized_matrices[lane].nzVal .=
            problem.values_unregularized[:, lane]
    end
    copyto!(problem.q, payload.q)
    copyto!(problem.b, payload.b)
    copyto!(problem.d, payload.d)
    copyto!(problem.dinv, payload.dinv)
    copyto!(problem.e, payload.e)
    copyto!(problem.einv, payload.einv)
    copyto!(problem.c, payload.c)
    copyto!(problem.normq, payload.normq)
    copyto!(problem.normb, payload.normb)
    problem.regularizers .= payload.regularizers
    problem.settings .= payload.settings

    copyto!(products.P_values, payload.P_values)
    copyto!(products.A_values, payload.A_values)
    copyto!(products.At_values, payload.At_values)
    copyto!(products.P_diag_absmax, payload.P_diag_absmax)

    reset = cache.reset_workspace
    reset.regularizers_host .= payload.regularizers
    copyto!(reset.regularizers_device, payload.regularizers)

    backend = SparseBatchKKT.raw_backend(cache.system)
    SparseBatchKKT.SparseBatchKKTBackend.update_full_values!(
        backend, problem.values_unregularized, problem.regularizers,
    )
    cache.generation += 1
    H2_DEVICE_IR.configure_ir!(
        cache.context, ir_controls(problem); generation=cache.generation,
    )
    return nothing
end


function numeric_copy_exact_audit(cache::ExactDynamicCache, payload)
    problem = cache.problem
    products = cache.products
    backend = SparseBatchKKT.raw_backend(cache.system)
    checks = Dict{String,Bool}(
        "problem_values" => Array(problem.values_unregularized) == payload.values,
        "backend_unregularized_values" =>
            Array(backend.values_unregularized) == payload.values,
        "q" => Array(problem.q) == payload.q,
        "b" => Array(problem.b) == payload.b,
        "d" => Array(problem.d) == payload.d,
        "dinv" => Array(problem.dinv) == payload.dinv,
        "e" => Array(problem.e) == payload.e,
        "einv" => Array(problem.einv) == payload.einv,
        "c" => Array(problem.c) == payload.c,
        "normq" => Array(problem.normq) == payload.normq,
        "normb" => Array(problem.normb) == payload.normb,
        "regularizers_host" => problem.regularizers == payload.regularizers,
        "regularizers_device" =>
            Array(cache.reset_workspace.regularizers_device) == payload.regularizers,
        "P_values" => Array(products.P_values) == payload.P_values,
        "A_values" => Array(products.A_values) == payload.A_values,
        "At_values" => Array(products.At_values) == payload.At_values,
        "P_diag_absmax" =>
            Array(products.P_diag_absmax) == payload.P_diag_absmax,
        "unregularized_matrix_views" => all(
            Array(problem.unregularized_matrices[lane].nzVal) ==
                @view(payload.values[:, lane])
            for lane in 1:problem.batch
        ),
    )
    all(values(checks)) || error(
        "numeric copy audit failed: " *
        join(sort([name for (name, value) in checks if !value]), ","),
    )
    return Dict{String,Any}(
        "passed" => true,
        "bitwise_checks" => checks,
    )
end


function run_cache_update(request::PendingRequest, cache::ExactDynamicCache)
    phases = Dict{String,Any}()
    ids_before = cache_object_ids(
        cache.problem, cache.products, cache.system, cache.context,
        cache.reset_workspace,
    )
    ids_before == cache.object_ids || error("cache object identity changed pre-update")
    solvers, phases["fresh_cpu_solver_setup"] = measured_phase() do
        fresh_solvers_for(request)
    end
    payload, phases["fresh_host_payload_no_gpu_allocation"] = measured_phase() do
        pack_fresh_host_payload(solvers)
    end
    structure_audit, phases["fail_closed_pattern_hash"] = measured_phase() do
        verify_cache_structure(cache, payload)
    end
    _, phases["numeric_h2d_and_persistent_buffer_update"] = measured_phase(
        synchronize_gpu=true,
    ) do
        copy_numeric_payload!(cache, payload)
    end
    numeric_audit, phases["numeric_copy_bitwise_audit"] = measured_phase(
        synchronize_gpu=true,
    ) do
        numeric_copy_exact_audit(cache, payload)
    end
    ids_after_update = cache_object_ids(
        cache.problem, cache.products, cache.system, cache.context,
        cache.reset_workspace,
    )
    ids_after_update == cache.object_ids || error("cache object identity changed")
    solve_output, phases["cached_h2_numeric_refactor_and_solve"] = measured_phase(
        synchronize_gpu=true,
    ) do
        solve_prepared(
            cache.problem, cache.products, cache.system, cache.context,
            cache.reset_workspace,
        )
    end
    return solvers, solve_output, phases, structure_audit, numeric_audit
end


function run_fresh_control(
    request::PendingRequest;
    pre_solve_hook::Union{Nothing,Function}=nothing,
)
    phases = Dict{String,Any}()
    solvers, phases["fresh_cpu_solver_setup"] = measured_phase() do
        fresh_solvers_for(request)
    end
    problem, phases["fresh_problem_pack_h2d"] = measured_phase(
        synchronize_gpu=true,
    ) do
        pack_fresh_equilibrated_batch_any(solvers)
    end
    products, phases["fresh_products_pack_h2d"] = measured_phase(
        synchronize_gpu=true,
    ) do
        pack_sparse_products(solvers)
    end
    system, phases["fresh_kkt_construct"] = measured_phase(
        synchronize_gpu=true,
    ) do
        construct_kkt_without_analysis(problem)
    end
    _, phases["fresh_kkt_symbolic_analyze"] = measured_phase(
        synchronize_gpu=true,
    ) do
        SparseBatchKKT.analyze!(system)
    end
    _, phases["fresh_kkt_initial_factor"] = measured_phase(
        synchronize_gpu=true,
    ) do
        SparseBatchKKT.factorize!(system)
        SparseBatchKKT.cudss_info(system) == 0 || error("fresh factor failed")
    end
    context_and_reset, phases["fresh_context_workspaces"] = measured_phase(
        synchronize_gpu=true,
    ) do
        backend = SparseBatchKKT.raw_backend(system)
        context = build_h2_context(backend, problem; generation=1)
        H2_DEVICE_IR.set_detail_mode!(context, :on_failure)
        H2_DEVICE_IR.enable_active_parity_audit!(context, false)
        (context, G_RESET.BatchedResetWorkspace(system, problem))
    end
    context, reset_workspace = context_and_reset
    if !isnothing(pre_solve_hook)
        pre_solve_hook(SparseBatchKKT.raw_backend(system))
    end
    solve_output, phases["fresh_h2_solve"] = measured_phase(
        synchronize_gpu=true,
    ) do
        solve_prepared(problem, products, system, context, reset_workspace)
    end
    assets = (
        solvers=solvers, problem=problem, products=products, system=system,
        context=context, reset_workspace=reset_workspace,
    )
    return assets, solve_output, phases
end


function audit_output_dir()
    raw = get(ENV, "H2_DYNAMIC_CACHE_AUDIT_DIR", "")
    isempty(raw) && error("H2_DYNAMIC_CACHE_AUDIT_DIR is required")
    directory = normpath(abspath(raw))
    allowed = normpath(joinpath(
        @__DIR__, "..", "..", "output", "optimization", "crane5_accel_lab",
    ))
    startswith(directory, allowed * "/") ||
        error("audit output must stay below crane5_accel_lab")
    isdir(directory) || error("audit output directory must already exist")
    return directory
end


function write_server_audit(index::Int, mode::Symbol, record::Dict{String,Any})
    directory = audit_output_dir()
    path = joinpath(directory, "server_call_$(index)_$(mode).json")
    ispath(path) && error("refusing to overwrite server audit $path")
    temporary = path * ".tmp.$(getpid())"
    open(temporary, "w") do io
        JSON3.pretty(io, record)
        println(io)
    end
    mv(temporary, path)
    return path
end


function metrics_vector(
    mode::Symbol,
    phases::Dict{String,Any},
    profile,
    reset_stats,
    started::UInt64,
)
    getms(name) = haskey(phases, name) ? Float64(phases[name]["wall_ms"]) : 0.0
    cpu_setup = getms("fresh_cpu_solver_setup")
    problem_pack = mode == :cache_init_step0 ?
        getms("persistent_problem_pack_h2d") :
        mode == :cache_update_step1 ?
            getms("numeric_h2d_and_persistent_buffer_update") :
            getms("fresh_problem_pack_h2d")
    products_pack = mode == :cache_init_step0 ?
        getms("persistent_products_pack_h2d") :
        mode == :fresh_control_step1 ? getms("fresh_products_pack_h2d") : 0.0
    construct = mode == :cache_init_step0 ? getms("persistent_kkt_construct") :
        mode == :fresh_control_step1 ? getms("fresh_kkt_construct") : 0.0
    analyze = mode == :cache_init_step0 ?
        getms("persistent_kkt_symbolic_analyze") :
        mode == :fresh_control_step1 ? getms("fresh_kkt_symbolic_analyze") : 0.0
    factor = mode == :cache_init_step0 ? getms("persistent_kkt_initial_factor") :
        mode == :fresh_control_step1 ? getms("fresh_kkt_initial_factor") : 0.0
    context = mode == :cache_init_step0 ? getms("persistent_context_workspaces") :
        mode == :fresh_control_step1 ? getms("fresh_context_workspaces") : 0.0
    solve = mode == :cache_init_step0 ? getms("cache_init_h2_solve") :
        mode == :cache_update_step1 ?
            getms("cached_h2_numeric_refactor_and_solve") :
            getms("fresh_h2_solve")
    total = (now_ns() - started) / 1e6
    return Float64[
        0.0, 0.0, cpu_setup, problem_pack, products_pack,
        construct, analyze, factor, context, solve, total,
        0.0, 0.0, 0.0,
        reset_stats.total_ms,
        profile.allocate_ms,
        profile.default_ms,
        profile.ipm_ms,
        profile.postprocess_ms,
        profile.explicit_sync_ms,
        profile.ir_ms,
        CACHE_WIDTH, 1.0, 0.0,
    ]
end


"""Override only the lab process's solve boundary; transport stays frozen."""
function solve_group(requests::Vector{PendingRequest})
    length(requests) == 1 || error("dynamic-cache gate forbids broker coalescing")
    request = only(requests)
    request.nc == CACHE_NC || error("dynamic-cache gate requires NC$CACHE_NC")
    request.batch == CACHE_WIDTH || error("dynamic-cache gate requires B$CACHE_WIDTH")
    SOLVE_REQUEST_INDEX[] += 1
    index = SOLVE_REQUEST_INDEX[]
    index <= MAX_SOLVE_REQUESTS || error("dynamic-cache solve budget exhausted")
    mode = CACHE_SEQUENCE[index]
    started = now_ns()
    input_hash = request_sha256(request)

    phases = Dict{String,Any}()
    structure_audit = Dict{String,Any}("not_applicable" => true)
    numeric_audit = Dict{String,Any}("not_applicable" => true)
    if mode == :cache_init_step0
        isnothing(DYNAMIC_CACHE[]) || error("cache already initialized")
        cache, solvers, solve_output, phases = build_cache_init(request)
        DYNAMIC_CACHE[] = cache
        push!(FRESH_CONTROL_HOLD, solvers)
    elseif mode == :cache_update_step1
        cache = DYNAMIC_CACHE[]
        cache isa ExactDynamicCache || error("cache was not initialized")
        STEP1_INPUT_SHA256[] = input_hash
        solvers, solve_output, phases, structure_audit, numeric_audit =
            run_cache_update(request, cache)
        push!(FRESH_CONTROL_HOLD, solvers)
    else
        isempty(STEP1_INPUT_SHA256[]) || input_hash == STEP1_INPUT_SHA256[] ||
            error("fresh step1 control input differs from cached step1 input")
        assets, solve_output, phases = run_fresh_control(request)
        push!(FRESH_CONTROL_HOLD, assets)
    end

    _result, candidates, profile, extra, reset_stats = solve_output
    all(candidate.status == Clarabel.SOLVED for candidate in candidates) ||
        error("one or more H2 lanes did not solve")
    cache_ids = DYNAMIC_CACHE[] isa ExactDynamicCache ?
        cache_object_ids(
            DYNAMIC_CACHE[].problem, DYNAMIC_CACHE[].products,
            DYNAMIC_CACHE[].system, DYNAMIC_CACHE[].context,
            DYNAMIC_CACHE[].reset_workspace,
        ) : Dict{String,String}()
    identity_stable = DYNAMIC_CACHE[] isa ExactDynamicCache &&
        cache_ids == DYNAMIC_CACHE[].object_ids
    diagnostics = h2_diagnostics(profile, reset_stats,
        mode == :fresh_control_step1 ? last(FRESH_CONTROL_HOLD).context :
            DYNAMIC_CACHE[].context)
    audit = Dict{String,Any}(
        "schema" => "dexonomy-h2-nc16-dynamic-cache-server-v1",
        "call_index" => index,
        "mode" => String(mode),
        "request_id" => string(request.request_id),
        "request_input_sha256" => input_hash,
        "nc" => request.nc,
        "logical_width" => request.batch,
        "unique_real_lane_contract" => 2,
        "recurrent_step_contract" => mode == :cache_init_step0 ? 0 : 1,
        "cache_identity_stable" => identity_stable,
        "cache_object_ids" => cache_ids,
        "cache_generation" => DYNAMIC_CACHE[] isa ExactDynamicCache ?
            DYNAMIC_CACHE[].generation : 0,
        "structure_audit" => structure_audit,
        "numeric_copy_audit" => numeric_audit,
        "phases" => phases,
        "h2" => diagnostics,
        "extra_profile" => extra_profile_dict(extra),
        "candidate_iterations" => Int[c.iterations for c in candidates],
        "candidate_statuses" => String[string(c.status) for c in candidates],
        "fresh_control_assets_held_until_process_exit" => true,
        "algorithm_changes" => String[],
        "ir_disabled" => false,
        "thresholds_widened" => false,
    )
    audit_path = write_server_audit(index, mode, audit)
    println(
        "H2_DYNAMIC_CACHE_CALL index=$index mode=$mode audit=$audit_path " *
        "input_sha256=$input_hash identity_stable=$identity_stable",
    )
    flush(stdout)

    metrics = metrics_vector(mode, phases, profile, reset_stats, started)
    return [response_from_candidates(request, candidates, metrics, started)]
end


if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
