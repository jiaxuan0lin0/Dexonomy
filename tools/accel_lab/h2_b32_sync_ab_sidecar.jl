#!/usr/bin/env julia

"""Five-call NC16/B32 fresh-H2 synchronization A/A/B/B/A sidecar.

Call 1 is cold blocking and excluded from timing/science, but it is the sole
source of the observed invocation-category signature.  No cuDSS solve count is
assumed to equal a coordinator profile count: device IR legitimately performs
additional `solve_batch!` calls that the outer KKT counter does not include.
"""

include(joinpath(@__DIR__, "h2_nc16_dynamic_cache_sidecar.jl"))
include(joinpath(@__DIR__, "h2_b32_sync_ab_adapter.jl"))

# Install both dispatch branches at top level, before `solve_group`,
# `run_fresh_control`, or any numerical path can be compiled/called.
H2B32SyncABAdapter.install_dispatch!()

const SYNC_AB_INDEX = Ref(0)
const SYNC_AB_INPUT = Ref("")
const SYNC_AB_HOLD = Any[]
const SYNC_AB_MODES = (
    :blocking, :blocking, :event_async, :event_async, :blocking,
)
const SYNC_AB_CALL_NAMES = (:cold_a, :a1, :b1, :b2, :a2)
const SYNC_AB_COLD_A_SIGNATURE = Ref{Any}(nothing)
const SYNC_AB_A1_SIGNATURE = Ref{Any}(nothing)
const SYNC_AB_B1_SIGNATURE = Ref{Any}(nothing)


function profile_call_counts(profile)
    counts = Dict{String,Int}()
    for field in fieldnames(typeof(profile))
        name = String(field)
        if endswith(name, "_calls")
            counts[name] = Int(getfield(profile, field))
        end
    end
    return counts
end


function invocation_signature(adapter::Dict{String,Any}, profile)
    profile_counts = profile_call_counts(profile)
    mechanism_names = String[
        "adapter.full_device_waits",
        "adapter.event_waits",
        "adapter.blocking_cudss_solves",
        "adapter.async_cudss_solves",
    ]
    mechanism_counts = Int[
        adapter["full_device_waits"],
        adapter["event_waits"],
        adapter["blocking_cudss_solves"],
        adapter["async_cudss_solves"],
    ]
    profile_names = sort(collect(keys(profile_counts)))
    category_names = vcat(
        mechanism_names,
        ["profile.$name" for name in profile_names],
    )
    category_counts = vcat(
        mechanism_counts,
        [profile_counts[name] for name in profile_names],
    )
    solve_total = adapter["blocking_cudss_solves"] +
        adapter["async_cudss_solves"]
    wait_total = adapter["full_device_waits"] + adapter["event_waits"]
    topology_names = vcat(
        String[
            "adapter.device_wait_calls_total",
            "adapter.cudss_solve_calls_total",
            "derived.cudss_solves_outside_profile_kkt",
            "derived.waits_outside_profile_explicit_sync",
        ],
        ["profile.$name" for name in profile_names],
    )
    topology_counts = vcat(
        Int[
            wait_total,
            solve_total,
            solve_total - get(profile_counts, "kkt_solve_calls", 0),
            wait_total - get(profile_counts, "explicit_sync_calls", 0),
        ],
        [profile_counts[name] for name in profile_names],
    )
    return Dict{String,Any}(
        "category_names" => category_names,
        "category_counts" => category_counts,
        "topology_names" => topology_names,
        "topology_counts" => topology_counts,
        "profile_call_counts" => profile_counts,
        "adapter_cudss_solve_calls_total" => solve_total,
        "adapter_device_wait_calls_total" => wait_total,
        "cudss_solves_outside_profile_kkt" =>
            solve_total - get(profile_counts, "kkt_solve_calls", 0),
        "waits_outside_profile_explicit_sync" =>
            wait_total - get(profile_counts, "explicit_sync_calls", 0),
    )
end


function substituted_b_counts(reference::Dict{String,Any})
    mapping = Dict(
        name => count for (name, count) in zip(
            reference["category_names"],
            reference["category_counts"],
        )
    )
    mapping["adapter.event_waits"] = mapping["adapter.full_device_waits"]
    mapping["adapter.full_device_waits"] = 0
    mapping["adapter.async_cudss_solves"] =
        mapping["adapter.blocking_cudss_solves"]
    mapping["adapter.blocking_cudss_solves"] = 0
    return Int[mapping[name] for name in reference["category_names"]]
end


function validate_invocation_signature(
    index::Int,
    selected_mode::Symbol,
    adapter::Dict{String,Any},
    signature::Dict{String,Any};
    all_candidates_solved::Bool,
)
    checks = Dict{String,Bool}(
        "all_candidate_lanes_solved" => all_candidates_solved,
        "adapter_installed" => Bool(adapter["installed"]),
        "owner_task_unchanged" => Bool(adapter["owner_task_unchanged"]),
        "owner_stream_unchanged" => Bool(adapter["owner_stream_unchanged"]),
        "adapter_mode_matches_requested" =>
            adapter["mode"] == String(selected_mode),
        "all_category_counts_nonnegative" =>
            all(count >= 0 for count in signature["category_counts"]),
        "observed_at_least_one_cudss_solve" =>
            signature["adapter_cudss_solve_calls_total"] > 0,
        "observed_at_least_one_explicit_boundary" =>
            signature["adapter_device_wait_calls_total"] > 0,
        "profile_kkt_is_subset_of_observed_cudss_solves" =>
            signature["cudss_solves_outside_profile_kkt"] >= 0,
    )
    if selected_mode === :blocking
        checks["blocking_branch_has_no_event_wait"] =
            adapter["event_waits"] == 0
        checks["blocking_branch_has_no_async_solve"] =
            adapter["async_cudss_solves"] == 0
    else
        checks["event_branch_has_no_full_device_wait"] =
            adapter["full_device_waits"] == 0
        checks["event_branch_has_no_blocking_solve"] =
            adapter["blocking_cudss_solves"] == 0
    end

    reference_call = nothing
    expected_counts = nothing
    if index == 1
        SYNC_AB_COLD_A_SIGNATURE[] = deepcopy(signature)
        reference_call = "cold_a_self_derived"
    elseif index == 2
        cold = SYNC_AB_COLD_A_SIGNATURE[]
        checks["a1_full_vector_equals_cold_a"] =
            cold !== nothing &&
            signature["category_names"] == cold["category_names"] &&
            signature["category_counts"] == cold["category_counts"]
        checks["a1_topology_equals_cold_a"] =
            cold !== nothing &&
            signature["topology_names"] == cold["topology_names"] &&
            signature["topology_counts"] == cold["topology_counts"]
        SYNC_AB_A1_SIGNATURE[] = deepcopy(signature)
        reference_call = "cold_a"
        expected_counts = cold === nothing ? nothing : cold["category_counts"]
    elseif index == 3
        a1 = SYNC_AB_A1_SIGNATURE[]
        expected_counts = a1 === nothing ? nothing : substituted_b_counts(a1)
        checks["b1_topology_equals_a1"] =
            a1 !== nothing &&
            signature["topology_names"] == a1["topology_names"] &&
            signature["topology_counts"] == a1["topology_counts"]
        checks["a1_to_b1_only_one_for_one_mechanism_substitution"] =
            expected_counts !== nothing &&
            signature["category_names"] == a1["category_names"] &&
            signature["category_counts"] == expected_counts
        checks["a1_to_b1_cudss_call_total_conserved"] =
            a1 !== nothing &&
            signature["adapter_cudss_solve_calls_total"] ==
                a1["adapter_cudss_solve_calls_total"]
        checks["a1_to_b1_wait_call_total_conserved"] =
            a1 !== nothing &&
            signature["adapter_device_wait_calls_total"] ==
                a1["adapter_device_wait_calls_total"]
        SYNC_AB_B1_SIGNATURE[] = deepcopy(signature)
        reference_call = "a1_substituted"
    elseif index == 4
        b1 = SYNC_AB_B1_SIGNATURE[]
        checks["b2_full_vector_equals_b1"] =
            b1 !== nothing &&
            signature["category_names"] == b1["category_names"] &&
            signature["category_counts"] == b1["category_counts"]
        checks["b2_topology_equals_b1"] =
            b1 !== nothing &&
            signature["topology_names"] == b1["topology_names"] &&
            signature["topology_counts"] == b1["topology_counts"]
        reference_call = "b1"
        expected_counts = b1 === nothing ? nothing : b1["category_counts"]
    elseif index == 5
        a1 = SYNC_AB_A1_SIGNATURE[]
        checks["a2_full_vector_equals_a1"] =
            a1 !== nothing &&
            signature["category_names"] == a1["category_names"] &&
            signature["category_counts"] == a1["category_counts"]
        checks["a2_topology_equals_a1"] =
            a1 !== nothing &&
            signature["topology_names"] == a1["topology_names"] &&
            signature["topology_counts"] == a1["topology_counts"]
        reference_call = "a1"
        expected_counts = a1 === nothing ? nothing : a1["category_counts"]
    else
        error("sync A/B validation received impossible call index")
    end
    failures = sort(String[name for (name, passed) in checks if !passed])
    return Dict{String,Any}(
        "passed" => isempty(failures),
        "checks" => checks,
        "failures" => failures,
        "reference_call" => reference_call,
        "expected_category_counts" => expected_counts,
        "cold_a_is_only_numeric_count_source" => true,
        "profile_kkt_count_is_not_assumed_equal_to_total_cudss_solves" => true,
    )
end


function write_numerical_error_snapshot(
    index::Int,
    selected_mode::Symbol,
    request,
    input_hash::String,
    before,
    error_value,
)
    after = H2B32SyncABAdapter.snapshot()
    mode = selected_mode === :blocking ?
        "fresh_full_device" : "fresh_event_async"
    record = Dict{String,Any}(
        "schema" => "dexonomy-h2-b32-sync-ab-error-v2",
        "call_index" => index,
        "call_name" => String(SYNC_AB_CALL_NAMES[index]),
        "stage" => "fresh_control_build_or_numerical_solve",
        "mode" => mode,
        "request" => Dict(
            "nc" => request.nc,
            "batch" => request.batch,
            "input_sha256" => input_hash,
        ),
        "adapter_before" => H2B32SyncABAdapter.snapshot_dict(before),
        "adapter_after" => H2B32SyncABAdapter.snapshot_dict(after),
        "adapter_delta" => H2B32SyncABAdapter.difference(after, before),
        "profile_available" => false,
        "phases_available" => false,
        "error_type" => string(typeof(error_value)),
        "error" => sprint(showerror, error_value),
    )
    write_server_audit(index, Symbol("error_" * mode), record)
end


function write_signature_error_snapshot(
    index::Int,
    mode::String,
    request,
    input_hash::String,
    before,
    after,
    adapter,
    profile,
    phases,
    signature,
    validation,
    candidates,
)
    record = Dict{String,Any}(
        "schema" => "dexonomy-h2-b32-sync-ab-error-v2",
        "call_index" => index,
        "call_name" => String(SYNC_AB_CALL_NAMES[index]),
        "stage" => "post_solve_invocation_signature_validation",
        "mode" => mode,
        "request" => Dict(
            "nc" => request.nc,
            "batch" => request.batch,
            "input_sha256" => input_hash,
        ),
        "adapter_before" => H2B32SyncABAdapter.snapshot_dict(before),
        "adapter_after" => H2B32SyncABAdapter.snapshot_dict(after),
        "adapter_delta" => adapter,
        "profile" => profile_dict(profile),
        "profile_call_counts" => profile_call_counts(profile),
        "phase_names" => sort(collect(keys(phases))),
        "phases" => phases,
        "invocation_signature" => signature,
        "signature_validation" => validation,
        "candidate_iterations" => Int[c.iterations for c in candidates],
        "candidate_statuses" =>
            String[string(c.status) for c in candidates],
        "error" => "fail-closed invocation-category signature mismatch",
    )
    write_server_audit(index, Symbol("error_" * mode), record)
end


function solve_group(requests::Vector{PendingRequest})
    length(requests) == 1 || error("sync A/B forbids broker coalescing")
    request = only(requests)
    request.nc == 16 || error("sync A/B requires NC16")
    request.batch == 32 || error("sync A/B requires B32")
    SYNC_AB_INDEX[] += 1
    index = SYNC_AB_INDEX[]
    1 <= index <= length(SYNC_AB_MODES) ||
        error("sync A/B call budget exhausted")
    input_hash = request_sha256(request)
    if index == 1
        SYNC_AB_INPUT[] = input_hash
    else
        input_hash == SYNC_AB_INPUT[] ||
            error("A/B wire inputs are not identical")
    end

    started = now_ns()
    selected_mode = SYNC_AB_MODES[index]
    before = H2B32SyncABAdapter.snapshot()
    hook = backend -> H2B32SyncABAdapter.select_mode!(backend, selected_mode)
    assets = nothing
    output = nothing
    phases = nothing
    try
        assets, output, phases = run_fresh_control(
            request; pre_solve_hook=hook,
        )
    catch error_value
        try
            write_numerical_error_snapshot(
                index, selected_mode, request, input_hash, before, error_value,
            )
        catch snapshot_error
            @error "failed to persist sync A/B numerical error snapshot" exception=(
                snapshot_error, catch_backtrace(),
            )
        end
        rethrow()
    end
    after = H2B32SyncABAdapter.snapshot()
    push!(SYNC_AB_HOLD, assets)
    _result, candidates, profile, extra, reset_stats = output
    mode = selected_mode === :blocking ?
        "fresh_full_device" : "fresh_event_async"
    adapter_audit = H2B32SyncABAdapter.difference(after, before)
    signature = invocation_signature(adapter_audit, profile)
    validation = validate_invocation_signature(
        index,
        selected_mode,
        adapter_audit,
        signature;
        all_candidates_solved=all(
            candidate.status == Clarabel.SOLVED for candidate in candidates
        ),
    )
    if !validation["passed"]
        write_signature_error_snapshot(
            index, mode, request, input_hash, before, after, adapter_audit,
            profile, phases, signature, validation, candidates,
        )
        error(
            "sync A/B invocation signature mismatch: " *
            join(validation["failures"], ","),
        )
    end

    audit = Dict{String,Any}(
        "schema" => "dexonomy-h2-b32-sync-ab-server-v2",
        "call_index" => index,
        "call_name" => String(SYNC_AB_CALL_NAMES[index]),
        "mode" => mode,
        "request_input_sha256" => input_hash,
        "fresh_candidate_objects" => true,
        "phases" => phases,
        "h2" => h2_diagnostics(profile, reset_stats, assets.context),
        "extra_profile" => extra_profile_dict(extra),
        "cold_compile_excluded" => index == 1,
        "adapter" => adapter_audit,
        "invocation_signature" => signature,
        "signature_validation" => validation,
        "candidate_iterations" => Int[c.iterations for c in candidates],
        "candidate_statuses" => String[string(c.status) for c in candidates],
        "ir_disabled" => false,
        "thresholds_widened" => false,
        "statement_order_changed" => false,
    )
    audit_path = write_server_audit(index, Symbol(mode), audit)
    println(
        "H2_SYNC_AB_CALL index=$index name=$(SYNC_AB_CALL_NAMES[index]) " *
        "mode=$mode audit=$audit_path category_counts=" *
        join(signature["category_counts"], ","),
    )
    flush(stdout)
    metrics = metrics_vector(
        :fresh_control_step1, phases, profile, reset_stats, started,
    )
    return [response_from_candidates(request, candidates, metrics, started)]
end


main()
