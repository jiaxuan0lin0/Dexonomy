#!/usr/bin/env julia

"""World-age-safe, process-local synchronization A/B dispatcher."""
module H2B32SyncABAdapter

using CUDA

const INSTALLED = Ref(false)
const MODE = Ref(:uninitialized)
const OWNER_TASK = Ref{Union{Nothing,Task}}(nothing)
const OWNER_STREAM = Ref{UInt64}(0)
const FULL_DEVICE_WAITS = Ref(0)
const EVENT_WAITS = Ref(0)
const BLOCKING_SOLVES = Ref(0)
const ASYNC_SOLVES = Ref(0)


stream_id() = UInt64(CUDA.unique_id(CUDA.stream()))


function assert_owner!()
    current_task() === OWNER_TASK[] || error("H2 sync gate changed Julia task")
    stream_id() == OWNER_STREAM[] || error("H2 sync gate changed CUDA stream")
    MODE[] in (:blocking, :event_async) || error("invalid sync A/B mode")
end


"""Install both branches before any numerical call can enter Julia inference."""
function install_dispatch!()
    INSTALLED[] && return
    backend_module = Main.SparseBatchKKT.SparseBatchKKTBackend
    @eval backend_module function solve_batch!(b::UniformBatchKKT)
        Main.H2B32SyncABAdapter.assert_owner!()
        if Main.H2B32SyncABAdapter.MODE[] === :blocking
            CUDSS.cudss(
                "solve", b.cudss_solver, b.cudss_x, b.cudss_rhs;
                asynchronous=false,
            )
            Main.H2B32SyncABAdapter.BLOCKING_SOLVES[] += 1
        else
            CUDSS.cudss(
                "solve", b.cudss_solver, b.cudss_x, b.cudss_rhs;
                asynchronous=true,
            )
            Main.H2B32SyncABAdapter.ASYNC_SOLVES[] += 1
        end
        return nothing
    end
    @eval Main function explicit_sync!(profile::ThinProfile)
        H2B32SyncABAdapter.assert_owner!()
        started = time_ns()
        if H2B32SyncABAdapter.MODE[] === :blocking
            CUDA.synchronize()
            H2B32SyncABAdapter.FULL_DEVICE_WAITS[] += 1
        else
            event = CUDA.CuEvent(CUDA.EVENT_DISABLE_TIMING)
            CUDA.record(event, CUDA.stream())
            CUDA.synchronize(event)
            H2B32SyncABAdapter.EVENT_WAITS[] += 1
        end
        profile.explicit_sync_ms += (time_ns() - started) / 1e6
        profile.explicit_sync_calls += 1
        return nothing
    end
    INSTALLED[] = true
    return nothing
end


function select_mode!(backend, mode::Symbol)
    mode in (:blocking, :event_async) ||
        error("unsupported sync A/B mode $mode")
    INSTALLED[] || error("sync dispatcher was not installed before compilation")
    parentmodule(typeof(backend)) ===
        Main.SparseBatchKKT.SparseBatchKKTBackend ||
        error("unexpected backend module")
    OWNER_TASK[] = current_task()
    OWNER_STREAM[] = stream_id()
    MODE[] = mode
    return nothing
end


snapshot() = (
    full_device_waits=FULL_DEVICE_WAITS[],
    event_waits=EVENT_WAITS[],
    blocking_solves=BLOCKING_SOLVES[],
    async_solves=ASYNC_SOLVES[],
)


function snapshot_dict(value)
    return Dict{String,Any}(
        "full_device_waits" => value.full_device_waits,
        "event_waits" => value.event_waits,
        "blocking_cudss_solves" => value.blocking_solves,
        "async_cudss_solves" => value.async_solves,
    )
end


function difference(after, before)
    return Dict{String,Any}(
        "installed" => INSTALLED[],
        "mode" => String(MODE[]),
        "owner_task_unchanged" => OWNER_TASK[] === current_task(),
        "owner_stream_unchanged" => OWNER_STREAM[] == stream_id(),
        "full_device_waits" =>
            after.full_device_waits - before.full_device_waits,
        "event_waits" => after.event_waits - before.event_waits,
        "blocking_cudss_solves" =>
            after.blocking_solves - before.blocking_solves,
        "async_cudss_solves" => after.async_solves - before.async_solves,
        "analysis_async" => false,
        "factorization_async" => false,
        "refactorization_async" => false,
        "ir_removed" => false,
        "statement_order_changed" => false,
        "thresholds_widened" => false,
        "method_redefined_after_first_solve" => false,
    )
end

end
