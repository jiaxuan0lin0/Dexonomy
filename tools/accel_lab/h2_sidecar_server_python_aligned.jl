#!/usr/bin/env julia

"""Isolated H2 sidecar with the two Python/Rust common defaults aligned.

The frozen bridge is included read-only.  Only fresh solver construction is
overridden; H2, cuDSS, packing, IPC, validation, and failure isolation remain
the frozen implementation.  This file is never imported by production.
"""

const FROZEN_SERVER = normpath(joinpath(
    @__DIR__, "..", "..", "output", "optimization", "crane5_62438",
    "cupiqp_sandbox", "h2_runtime_bridge", "h2_sidecar_server.jl",
))
include(FROZEN_SERVER)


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


main()
