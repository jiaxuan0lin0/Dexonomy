import numpy as np
import torch
import clarabel
from qpsolvers import solve_qp
import scipy
import time
import warnings
from qpsolvers.exceptions import ProblemError
# import cvxpy as cp
# from cvxpylayers.torch import CvxpyLayer

from dexonomy.util.np_util import np_normalize_vector, np_normal_to_rot
_PROCESS_CONSTRAINT_CACHE = {}

QP_BACKENDS = ("clarabel_cpu", "clarabel_direct", "clarabel_shadow")
RUNTIME_BACKENDS = ("baseline", "exact_cache")
_QP_CUDA_GRAPH_MAX_CONTACT_GRAPHS = 12


class QPShadowMismatch(RuntimeError):
    """Hard validation failure propagated through multiprocessing workers.

    This must remain an ``Exception`` subclass: ``multiprocessing.Pool`` only
    serializes exceptions caught by its worker loop.  ``strict_worker_errors``
    makes ``safe_wrapper`` re-raise it, after which the pool can reliably
    deliver it to the parent instead of silently losing the task result.
    """


class QPExactCudaGraphFailure(RuntimeError):
    """Internal failure from an exact CUDA-Graph primitive.

    ``ContactQPTorch.solve`` catches this together with deferred CUDA replay
    errors and recomputes the affected island through the historical eager
    single-sample path.  Lower-level validation/prototype callers may still
    use the exception to identify a graph failure precisely.
    """


class ContactQP:
    def __init__(self, miu_coef, solver_type="clarabel"):
        self.miu_coef = miu_coef
        self.solver_type = solver_type
        self.num_contact = -1
        return

    def build_constraint(self):
        """
        Build G matrix and h matrix for constraints Gx <= h,
        using soft contact model with pyramid discretization.

        """
        num_f_strength = self.num_contact * 6
        G_matrix = np.zeros((num_f_strength + self.num_contact + 1, num_f_strength))
        h_matrix = np.zeros((num_f_strength + self.num_contact + 1))

        # - force <= 0
        G_matrix[range(0, num_f_strength), range(0, num_f_strength)] = -1.0

        # pressure <= 1
        for i in range(self.num_contact):
            G_matrix[num_f_strength + i, 6 * i : 6 * i + 6] = 1.0
        h_matrix[-self.num_contact - 1 : -1] = 1.0

        # - sum pressure <= -0.1
        G_matrix[-1, :] = -1.0
        h_matrix[-1] = -1.0

        # https://mujoco.readthedocs.io/en/stable/_images/contact_frame.svg
        E_matrix = np.zeros((self.num_contact, 6, 6))
        E_matrix[:, 0, :] = 1
        E_matrix[:, 1, 0] = E_matrix[:, 2, 2] = self.miu_coef[0]
        E_matrix[:, 1, 1] = E_matrix[:, 2, 3] = -self.miu_coef[0]
        E_matrix[:, 3, 4] = self.miu_coef[1]
        E_matrix[:, 3, 5] = -self.miu_coef[1]

        return G_matrix, h_matrix, E_matrix

    def solve(
        self,
        pos,
        normal,
        gravity,
        gravity_center,
        retract_force=None,
        retract_weight=1.0,
    ):
        """
        Parameters
        -------------------
        pos: np.array [n, 3]. If n is different from self.num_contact, update self.num_contact=n and initialize again.
        normal: np.array [n, 3]. Direction is from the object to hand
        gravity: np.array [6]
        gravity_center: np.array [6]
        retract_force: np.array [n, 3]. The solved force part of contact_wrenches should be close to it.
        retract_weight: float.

        Returns
        -------------------
        contact_wrenches: np.array [n, 6]
        wrench_error: np.array [6]
        """
        if pos.shape[0] != self.num_contact:
            self.num_contact = pos.shape[0]
            self.G_matrix, self.h_matrix, self.E_matrix = self.build_constraint()

        rot = np_normal_to_rot(normal)
        axis_0, axis_1, axis_2 = rot[..., 0], rot[..., 1], rot[..., 2]
        # TODO: Do we need obb length to balance force and torque here?
        relative_pos = pos - gravity_center[None]
        grasp_matrix = np.zeros((self.num_contact, 6, 6))
        grasp_matrix[:, :3, 0] = grasp_matrix[:, 3:, 3] = axis_0
        grasp_matrix[:, :3, 1] = grasp_matrix[:, 3:, 4] = axis_1
        grasp_matrix[:, :3, 2] = grasp_matrix[:, 3:, 5] = axis_2
        grasp_matrix[:, 3:, 0] = np.cross(relative_pos, axis_0, axis=-1)
        grasp_matrix[:, 3:, 1] = np.cross(relative_pos, axis_1, axis=-1)
        grasp_matrix[:, 3:, 2] = np.cross(relative_pos, axis_2, axis=-1)

        param2force = grasp_matrix @ self.E_matrix  # [n, 6, 6]

        # [n, 6, 6] -> [6, n, 6] -> [6, 6n]
        flatten_param2force = np.transpose(param2force, (1, 0, 2)).reshape(6, -1)

        if retract_force is None:
            P_matrix = flatten_param2force.T @ flatten_param2force
            q_matrix = gravity @ flatten_param2force
        else:
            semi_P_matrix = np.zeros((3 * self.num_contact + 6, 6 * self.num_contact))
            for i in range(self.num_contact):
                semi_P_matrix[3 * i : 3 * i + 3, 6 * i : 6 * i + 6] = (
                    retract_weight
                ) * param2force[i, :3, :]
            semi_P_matrix[-6:, :] = flatten_param2force

            q_part = np.concatenate(
                [-retract_weight * retract_force.reshape(-1), gravity]
            )

            P_matrix = semi_P_matrix.T @ semi_P_matrix
            q_matrix = q_part @ semi_P_matrix

        # Minimize_x 1/2*x^T @ P_matrix @ x + q_matrix^T @ x
        # Subject to G_matrix @ x <= h_matrix
        # print(
        #     np.linalg.norm(P_matrix),
        #     np.linalg.norm(q_matrix),
        #     np.linalg.norm(self.G_matrix),
        #     np.linalg.norm(self.h_matrix),
        # )
        # print(
        #     np.sum(P_matrix),
        #     np.sum(q_matrix),
        #     np.sum(self.G_matrix),
        #     np.sum(self.h_matrix),
        # )
        solution = solve_qp(
            P=scipy.sparse.csc.csc_matrix(P_matrix),
            q=q_matrix,
            G=scipy.sparse.csc.csc_matrix(self.G_matrix),
            h=self.h_matrix,
            solver=self.solver_type,
        )
        # print(solution)
        if solution is None:
            return None, 1.0

        solution = solution.reshape(-1, 6)
        contact_wrenches = (param2force @ solution[..., None]).squeeze(
            axis=-1
        )  # [n, 6]
        wrench_error = np.linalg.norm(np.sum(contact_wrenches, axis=0) + gravity)
        return contact_wrenches, wrench_error


def torch_normal_to_rot(normals: torch.Tensor):
    """
    Input: (N, 3) normals
    Output: (N, 3, 3) rotation matrices where col 0 is normal
    """
    z_axis = normals / (torch.norm(normals, dim=-1, keepdim=True) + 1e-8)

    tangent_guess = torch.zeros_like(z_axis)
    tangent_guess[..., 0] = 1.0
    mask = torch.abs(z_axis[..., 0]) > 0.9
    tangent_guess[mask] = torch.tensor(
        [0.0, 1.0, 0.0], dtype=normals.dtype, device=normals.device
    )
    
    y_axis = torch.linalg.cross(z_axis, tangent_guess)
    y_axis = y_axis / (torch.norm(y_axis, dim=-1, keepdim=True) + 1e-8)
    
    x_axis = torch.linalg.cross(y_axis, z_axis)
    
    rot = torch.stack([z_axis, x_axis, y_axis], dim=-1) 
    return rot

def _solve_qp_qpsolvers_reference(
        P_matrix, q_matrix, G_matrix, h_matrix, solver_type,
    ):
    """Historical qpsolvers adapter retained only as a validation oracle."""

    return solve_qp(
        P=scipy.sparse.csc_matrix(P_matrix),
        q=q_matrix,
        G=scipy.sparse.csc_matrix(G_matrix),
        h=h_matrix,
        solver=solver_type,
    )


def _solve_qp_clarabel_fresh(
        P_matrix, q_matrix, G_matrix, h_matrix, solver_type,
        G_matrix_sparse=None,
    ):
    """Fresh direct Clarabel solve matching the historical adapter exactly."""

    if solver_type != "clarabel":
        raise ValueError(
            "The direct Clarabel production backend requires solver_type='clarabel'"
        )
    # Clarabel reads only the upper triangle of P.  Passing the explicit
    # triangle reproduces qpsolvers' Clarabel problem exactly while avoiding
    # its generic Problem/Solution conversion layer.
    P_upper = scipy.sparse.triu(
        scipy.sparse.csc_matrix(P_matrix), format="csc"
    )
    if G_matrix_sparse is None:
        G_matrix_sparse = scipy.sparse.csc_matrix(G_matrix)
    settings = clarabel.DefaultSettings()
    settings.verbose = False
    try:
        solver = clarabel.DefaultSolver(
            P_upper,
            q_matrix,
            G_matrix_sparse,
            h_matrix,
            [clarabel.NonnegativeConeT(h_matrix.shape[0])],
            settings,
        )
    except BaseException as error:
        # qpsolvers wraps Clarabel's PyO3 panic exception so callers can
        # handle it through the ordinary Exception path.  Preserve its exact
        # public exception type and message in the direct implementation.
        raise ProblemError("Solver failed to build problem") from error
    result = solver.solve()
    if result.status != clarabel.SolverStatus.Solved:
        # Match qpsolvers' observable diagnostic behavior as well as its
        # ``None`` control-flow result for every non-Solved status.
        warnings.warn(f"Clarabel.rs terminated with status {result.status}")
        return None
    return np.asarray(result.x)


def solve_qp_reference_numpy_interface(
        grasp_matrix, gravity,
        G_matrix, E_matrix, h_matrix, solver_type,
    ):
    """Run the pre-optimization qpsolvers path for tests and shadow checks."""

    param2force = grasp_matrix @ E_matrix
    flatten_param2force = np.transpose(param2force, (1, 0, 2)).reshape(6, -1)
    P_matrix = flatten_param2force.T @ flatten_param2force
    q_matrix = gravity @ flatten_param2force
    return _solve_qp_qpsolvers_reference(
        P_matrix, q_matrix, G_matrix, h_matrix, solver_type
    )


def solve_qp_numpy_interface(
        grasp_matrix, gravity, 
        G_matrix, E_matrix, h_matrix, solver_type,
        backend="clarabel_cpu", G_matrix_sparse=None,
    ):
    param2force = grasp_matrix @ E_matrix 
    flatten_param2force = np.transpose(param2force, (1, 0, 2)).reshape(6, -1)
    
    P_matrix = flatten_param2force.T @ flatten_param2force
    q_matrix = gravity @ flatten_param2force
    
    if backend in ("clarabel_cpu", "clarabel_direct"):
        # ``clarabel_cpu`` is the stable production profile name recorded in
        # existing resume markers.  Its implementation is now the fully
        # validated fresh direct path; ``clarabel_direct`` remains an alias for
        # older diagnostics, not a production feature switch.
        solution = _solve_qp_clarabel_fresh(
            P_matrix,
            q_matrix,
            G_matrix,
            h_matrix,
            solver_type,
            G_matrix_sparse,
        )
    else:
        raise ValueError(f"Unknown QP backend: {backend}")
    
    return solution

class ContactQPTorch:
    def __init__(
        self,
        miu_coef,
        solver_type="clarabel",
        backend="clarabel_cpu",
        runtime_backend="baseline",
        runtime=None,
    ):
        if backend not in QP_BACKENDS:
            raise ValueError(f"Unknown qp_backend={backend!r}; expected one of {QP_BACKENDS}")
        if runtime_backend not in RUNTIME_BACKENDS:
            raise ValueError(
                f"Unknown runtime_backend={runtime_backend!r}; "
                f"expected one of {RUNTIME_BACKENDS}"
            )
        self.miu_coef = miu_coef
        self.solver_type = solver_type
        self.backend = backend
        self.runtime_backend = runtime_backend
        self.runtime = runtime
        self.num_contact = -1
        self.G_matrix = None
        self.h_matrix = None
        self.E_matrix = None
        self._constraint_cache = {}
        self._device_cache = {}
        self._direct_constraint_cache = {}
        self._qp_gpu_glue = None

    def _cache_cpu_static(self) -> bool:
        return self.runtime_backend == "exact_cache"

    def _cache_cuda_static(self) -> bool:
        return self.runtime_backend == "exact_cache"

    def _exact_cuda_graph_glue(self, device: torch.device):
        if self._qp_gpu_glue is None:
            # Lazy import avoids qp_single -> prototype -> qp_single import
            # recursion and, more importantly, constructs CUDA state only
            # after the worker has pinned its process-local device.
            from dexonomy.qp.qp_cuda_graph_exact import (
                get_process_exact_cuda_graph_qp_glue,
            )

            self._qp_gpu_glue = get_process_exact_cuda_graph_qp_glue(
                device,
                max_contact_graphs=_QP_CUDA_GRAPH_MAX_CONTACT_GRAPHS,
            )
        return self._qp_gpu_glue

    @staticmethod
    def _uses_exact_cuda_graph(
        pos: torch.Tensor,
        normal: torch.Tensor,
    ) -> bool:
        """Use the validated graph only for Sharpa's FP64 CUDA inputs.

        Existing callers may still supply FP32 CUDA tensors.  Their eager
        arithmetic is part of the compatibility surface and must not be
        changed merely because a CUDA device is in use.
        """

        return (
            pos.device.type == "cuda"
            and normal.device == pos.device
            and pos.dtype == torch.float64
            and normal.dtype == torch.float64
        )

    def _record_graph_cache_delta(
        self,
        before,
        after,
        *,
        num_contacts: int,
    ) -> None:
        runtime = self.runtime
        if runtime is None:
            return
        hit_delta = after[0] - before[0]
        miss_delta = after[1] - before[1]
        eviction_delta = after[2] - before[2]
        capture_seconds = after[3] - before[3]
        if hit_delta:
            runtime.increment("qp_cuda_graph_cache_hit_count", hit_delta)
        if miss_delta:
            runtime.increment("qp_cuda_graph_cache_miss_count", miss_delta)
            for _ in range(miss_delta):
                runtime.observe_int(
                    "qp_cuda_graph_cache_miss_nc", num_contacts
                )
        if eviction_delta:
            runtime.increment(
                "qp_cuda_graph_cache_eviction_count", eviction_delta
            )
        if capture_seconds:
            runtime.add_time(
                "qp_cuda_graph_capture_seconds", capture_seconds
            )
        runtime.observe_int(
            "qp_cuda_graph_cache_entries", after[4]
        )

    def _graph_preprocess(
        self,
        pos: torch.Tensor,
        normal: torch.Tensor,
        gravity_center: torch.Tensor,
    ) -> torch.Tensor:
        glue = None
        before = None
        try:
            glue = self._exact_cuda_graph_glue(pos.device)
            before = (
                glue.metric_snapshot() if self.runtime is not None else None
            )
            return glue.preprocess(
                pos, normal, gravity_center
            )
        except Exception as error:
            raise QPExactCudaGraphFailure(
                "Exact CUDA-Graph QP preprocess failed"
            ) from error
        finally:
            if glue is not None and before is not None:
                self._record_graph_cache_delta(
                    before,
                    glue.metric_snapshot(),
                    num_contacts=pos.shape[0],
                )

    def _graph_residual(
        self,
        grasp_matrix: torch.Tensor,
        solution: torch.Tensor,
        e_matrix: torch.Tensor,
        gravity: torch.Tensor,
    ) -> torch.Tensor:
        glue = None
        before = None
        try:
            glue = self._exact_cuda_graph_glue(grasp_matrix.device)
            before = (
                glue.metric_snapshot() if self.runtime is not None else None
            )
            return glue.residual(
                grasp_matrix, solution, e_matrix, gravity
            )
        except Exception as error:
            raise QPExactCudaGraphFailure(
                "Exact CUDA-Graph QP residual failed"
            ) from error
        finally:
            if glue is not None and before is not None:
                self._record_graph_cache_delta(
                    before,
                    glue.metric_snapshot(),
                    num_contacts=grasp_matrix.shape[0],
                )
        
    def _build_constraint(self):
        """
        Build G matrix and h matrix for constraints Gx <= h,
        using soft contact model with pyramid discretization.
        """
        num_f_strength = self.num_contact * 6
        G_matrix = np.zeros((num_f_strength + self.num_contact + 1, num_f_strength))
        h_matrix = np.zeros((num_f_strength + self.num_contact + 1))

        # - force <= - eps
        G_matrix[range(0, num_f_strength), range(0, num_f_strength)] = -1.0
        h_matrix[range(0, num_f_strength)] = - 1e-2

        # pressure <= 1
        for i in range(self.num_contact):
            G_matrix[num_f_strength + i, 6 * i : 6 * i + 6] = 1.0
        h_matrix[-self.num_contact - 1 : -1] = 1.0

        # - sum pressure <= -0.1
        G_matrix[-1, :] = -1.0
        h_matrix[-1] = -1.0

        # https://mujoco.readthedocs.io/en/stable/_images/contact_frame.svg  
        E_matrix = np.zeros((self.num_contact, 6, 6))
        E_matrix[:, 0, :] = 1
        E_matrix[:, 1, 0] = E_matrix[:, 2, 2] = self.miu_coef[0]
        E_matrix[:, 1, 1] = E_matrix[:, 2, 3] = -self.miu_coef[0]
        E_matrix[:, 3, 4] = self.miu_coef[1]
        E_matrix[:, 3, 5] = -self.miu_coef[1]

        return G_matrix, h_matrix, E_matrix
    
    def set_num_contact(self, num_contact):
        self.num_contact = num_contact
        process_key = (num_contact, tuple(float(value) for value in self.miu_coef))
        if process_key in _PROCESS_CONSTRAINT_CACHE:
            self._constraint_cache[num_contact] = _PROCESS_CONSTRAINT_CACHE[process_key]
            if self.runtime is not None:
                self.runtime.increment("qp_constraint_cache_hit")
        elif num_contact not in self._constraint_cache:
            self._constraint_cache[num_contact] = self._build_constraint()
            _PROCESS_CONSTRAINT_CACHE[process_key] = self._constraint_cache[num_contact]
            if self.runtime is not None:
                self.runtime.increment("qp_constraint_cache_miss")
        else:
            if self.runtime is not None:
                self.runtime.increment("qp_constraint_cache_hit")
        self.G_matrix, self.h_matrix, self.E_matrix = self._constraint_cache[num_contact]
        if self.backend in ("clarabel_cpu", "clarabel_direct", "clarabel_shadow") and num_contact not in self._direct_constraint_cache:
            self._direct_constraint_cache[num_contact] = scipy.sparse.csc_matrix(
                self.G_matrix
            )

    def solve(
        self,
        pos: torch.Tensor,  # (N, 3)
        normal: torch.Tensor,  # (N, 3)
        gravity, # (6,) np.ndarray
        gravity_center, # (3,) np.ndarray
    ):
        call_start = time.perf_counter()
        self.set_num_contact(pos.shape[0])
        device = pos.device
        uses_exact_cuda_graph = self._uses_exact_cuda_graph(pos, normal)
        runtime = self.runtime
        if runtime is not None:
            runtime.increment("qp_call_count")
            runtime.observe_int("qp_nc", pos.shape[0])
            runtime.observe_int("qp_variable_count", pos.shape[0] * 6)
            runtime.observe_int("qp_constraint_count", pos.shape[0] * 7 + 1)

        def gpu_start():
            return time.perf_counter()

        def gpu_done(name, start):
            if runtime is not None:
                runtime.add_time(name, time.perf_counter() - start)

        def record_graph_fallback(stage):
            if runtime is not None:
                runtime.increment("qp_cuda_graph_fallback_count")
                runtime.increment(f"qp_cuda_graph_{stage}_fallback_count")
                runtime.observe_int("qp_cuda_graph_fallback_nc", pos.shape[0])

        def eager_axes():
            start = gpu_start()
            eager_rot = torch_normal_to_rot(normal)  # Shape: (N, 3, 3)
            gpu_done("qp_normal_to_rot_seconds", start)
            return eager_rot[..., 0], eager_rot[..., 1], eager_rot[..., 2]

        if not uses_exact_cuda_graph:
            axis_0, axis_1, axis_2 = eager_axes()
        
        start = gpu_start()
        center_key = ("gravity_center", str(device), np.asarray(gravity_center).tobytes())
        cache_cuda_static = self._cache_cuda_static()
        if cache_cuda_static and center_key in self._device_cache:
            g_center_torch = self._device_cache[center_key]
            center_h2d = False
        else:
            g_center_torch = torch.from_numpy(gravity_center).to(dtype=torch.float32, device=device)
            center_h2d = True
            if cache_cuda_static:
                self._device_cache[center_key] = g_center_torch
        gpu_done("qp_gravity_center_h2d_seconds", start)
        if runtime is not None and center_h2d:
            runtime.increment("qp_gravity_center_h2d_count")
            runtime.increment("qp_gravity_center_h2d_bytes", g_center_torch.numel() * g_center_torch.element_size())
        N = pos.shape[0]

        def eager_preprocess(eager_axis_0, eager_axis_1, eager_axis_2):
            relative_pos = pos - g_center_torch[None, :3]
            # relative_pos = relative_pos / 1e-1

            eager_start = gpu_start()
            eager_grasp_matrix = torch.zeros(
                (N, 6, 6), dtype=torch.float32, device=device
            )

            eager_grasp_matrix[:, :3, 0] = eager_axis_0
            eager_grasp_matrix[:, 3:, 3] = eager_axis_0

            eager_grasp_matrix[:, :3, 1] = eager_axis_1
            eager_grasp_matrix[:, 3:, 4] = eager_axis_1

            eager_grasp_matrix[:, :3, 2] = eager_axis_2
            eager_grasp_matrix[:, 3:, 5] = eager_axis_2

            eager_grasp_matrix[:, 3:, 0] = torch.linalg.cross(
                relative_pos, eager_axis_0
            )
            eager_grasp_matrix[:, 3:, 1] = torch.linalg.cross(
                relative_pos, eager_axis_1
            )
            eager_grasp_matrix[:, 3:, 2] = torch.linalg.cross(
                relative_pos, eager_axis_2
            )
            gpu_done("qp_grasp_matrix_build_seconds", eager_start)
            return eager_grasp_matrix

        if uses_exact_cuda_graph:
            start = gpu_start()
            try:
                grasp_matrix = self._graph_preprocess(
                    pos, normal, g_center_torch
                )
            except Exception:
                gpu_done("qp_cuda_graph_preprocess_seconds", start)
                record_graph_fallback("preprocess")
                uses_exact_cuda_graph = False
                axis_0, axis_1, axis_2 = eager_axes()
                grasp_matrix = eager_preprocess(axis_0, axis_1, axis_2)
            else:
                gpu_done("qp_cuda_graph_preprocess_seconds", start)
                if runtime is not None:
                    runtime.increment("qp_cuda_graph_preprocess_count")
        else:
            grasp_matrix = eager_preprocess(axis_0, axis_1, axis_2)

        transfer_start = time.perf_counter()
        try:
            # This D2H is the first mandatory synchronization after graph
            # preprocess replay.  CUDA launch failures can therefore surface
            # here rather than inside ``preprocess`` itself.
            grasp_matrix_np = grasp_matrix.detach().cpu().numpy()
        except Exception:
            if uses_exact_cuda_graph:
                record_graph_fallback("preprocess_sync")
                uses_exact_cuda_graph = False
                axis_0, axis_1, axis_2 = eager_axes()
                grasp_matrix = eager_preprocess(axis_0, axis_1, axis_2)
                grasp_matrix_np = grasp_matrix.detach().cpu().numpy()
            else:
                raise
        if runtime is not None:
            runtime.add_time("qp_grasp_matrix_d2h_seconds", time.perf_counter() - transfer_start)
            runtime.increment("qp_grasp_matrix_d2h_count")
            runtime.increment("qp_grasp_matrix_d2h_bytes", grasp_matrix.numel() * grasp_matrix.element_size())
            runtime.increment("qp_cuda_sync_count")
        wrapper_start = time.perf_counter()
        solve_kwargs = (
            grasp_matrix_np,
            gravity,
            self.G_matrix,
            self.E_matrix,
            self.h_matrix,
            self.solver_type,
        )
        if self.backend == "clarabel_shadow":
            solution_np = solve_qp_reference_numpy_interface(
                *solve_kwargs
            )
            direct_solution = solve_qp_numpy_interface(
                *solve_kwargs,
                backend="clarabel_cpu",
                G_matrix_sparse=self._direct_constraint_cache.get(N),
            )
            if (solution_np is None) != (direct_solution is None):
                raise QPShadowMismatch(
                    "Clarabel direct/reference solver-status mismatch"
                )
            if solution_np is not None and not np.array_equal(
                solution_np, direct_solution
            ):
                max_error = float(np.max(np.abs(solution_np - direct_solution)))
                raise QPShadowMismatch(
                    f"Clarabel direct/reference solution mismatch: {max_error}"
                )
            if runtime is not None:
                runtime.increment("qp_shadow_match_count")
        else:
            solution_np = solve_qp_numpy_interface(
                *solve_kwargs,
                backend=self.backend,
                G_matrix_sparse=self._direct_constraint_cache.get(N),
            )
        if runtime is not None:
            runtime.add_time(
                (
                    "qp_clarabel_shadow_seconds"
                    if self.backend == "clarabel_shadow"
                    else "qp_clarabel_direct_seconds"
                ),
                time.perf_counter() - wrapper_start,
            )
        if solution_np is None:
            if runtime is not None:
                runtime.increment("qp_solution_none_count")
                runtime.add_time("qp_total_seconds", time.perf_counter() - call_start)
            return None
        start = gpu_start()
        solution = torch.from_numpy(solution_np.reshape(-1, 6)).to(
            dtype=torch.float32, device=device
        ).detach()
        gpu_done("qp_solution_h2d_seconds", start)
        if runtime is not None:
            runtime.increment("qp_solution_h2d_count")
            runtime.increment("qp_solution_h2d_bytes", solution.numel() * solution.element_size())

        start = gpu_start()
        downstream_key = ("downstream32", str(device), int(N), np.asarray(gravity).tobytes())
        if cache_cuda_static and downstream_key in self._device_cache:
            E_matrix_torch, gravity_torch = self._device_cache[downstream_key]
            downstream_h2d = False
        else:
            E_matrix_torch = torch.from_numpy(self.E_matrix).to(dtype=torch.float32, device=device)
            gravity_torch = torch.from_numpy(gravity).to(dtype=torch.float32, device=device)
            downstream_h2d = True
            if cache_cuda_static:
                self._device_cache[downstream_key] = (E_matrix_torch, gravity_torch)
        gpu_done("qp_e_gravity_h2d_seconds", start)
        if runtime is not None and downstream_h2d:
            runtime.increment("qp_e_gravity_h2d_count", 2)
            runtime.increment(
                "qp_e_gravity_h2d_bytes",
                E_matrix_torch.numel() * E_matrix_torch.element_size()
                + gravity_torch.numel() * gravity_torch.element_size(),
            )

        def eager_residual():
            eager_start = gpu_start()
            param2force = torch.matmul(grasp_matrix, E_matrix_torch) # (N, 6, 6)

            # contact_wrenches = param2force @ solution
            # solution 需要增加一维: (N, 6, 1)
            contact_wrenches = torch.matmul(param2force, solution.unsqueeze(-1)).squeeze(-1) # (N, 6)
            gpu_done("qp_contact_wrenches_seconds", eager_start)

            # E. 计算 Error
            eager_start = gpu_start()
            total_wrench = torch.sum(contact_wrenches, dim=0) + gravity_torch
            eager_wrench_error = torch.norm(total_wrench)
            gpu_done("qp_wrench_error_seconds", eager_start)
            return eager_wrench_error

        if uses_exact_cuda_graph:
            start = gpu_start()
            try:
                wrench_error = self._graph_residual(
                    grasp_matrix, solution, E_matrix_torch, gravity_torch
                )
            except Exception:
                gpu_done("qp_cuda_graph_residual_seconds", start)
                record_graph_fallback("residual")
                wrench_error = eager_residual()
            else:
                gpu_done("qp_cuda_graph_residual_seconds", start)
                if runtime is not None:
                    runtime.increment("qp_cuda_graph_residual_count")
        else:
            wrench_error = eager_residual()
        if runtime is not None:
            runtime.record_dtype("qp_G", self.G_matrix)
            runtime.record_dtype("qp_h", self.h_matrix)
            runtime.add_time("qp_total_seconds", time.perf_counter() - call_start)

        return wrench_error


if __name__ == "__main__":

    miu_coef = [0.01, 0.002]
    contactqp = ContactQP(miu_coef)

    for i in range(10):
        print(i, "#" * 20)
        # pos = np.random.rand(num_contact, 3)
        # normal = np_normalize_vector(np.random.rand(num_contact, 3))
        pos = np.array([[0.1, 0.0, 0.0], [-0.1, 0.0, 0.0]])
        normal = np_normalize_vector(np.array([[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]))
        gravity = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        gravity_center = np.array([0.0, 0, 0.0])

        contact_wrenches, wrench_error = contactqp.solve(
            pos,
            normal,
            gravity,
            gravity_center,
            # retract_force=old_contact_wrenches[:, :3],
            # retract_weight=1.0,
        )
        print(contact_wrenches)
        print("error", wrench_error.mean())
