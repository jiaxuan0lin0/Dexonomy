import warnings
from unittest import mock

import clarabel
import numpy as np
from qpsolvers.exceptions import ProblemError

from dexonomy.qp.qp_single import (
    ContactQPTorch,
    solve_qp_numpy_interface,
    solve_qp_reference_numpy_interface,
)


def test_clarabel_direct_matches_qpsolvers_on_contact_qps():
    rng = np.random.default_rng(12)
    for num_contact in (2, 3, 4, 5, 6, 7, 10, 11, 12, 13, 15, 16):
        contact_qp = ContactQPTorch([0.1, 0.0], runtime_backend="exact_cache")
        contact_qp.set_num_contact(num_contact)
        sparse_constraint = contact_qp._direct_constraint_cache[num_contact]

        for _ in range(4):
            grasp_matrix = rng.standard_normal((num_contact, 6, 6)).astype(
                np.float32
            )
            gravity = rng.standard_normal(6)
            reference = solve_qp_reference_numpy_interface(
                grasp_matrix,
                gravity,
                contact_qp.G_matrix,
                contact_qp.E_matrix,
                contact_qp.h_matrix,
                "clarabel",
            )
            for backend in ("clarabel_cpu", "clarabel_direct"):
                candidate = solve_qp_numpy_interface(
                    grasp_matrix,
                    gravity,
                    contact_qp.G_matrix,
                    contact_qp.E_matrix,
                    contact_qp.h_matrix,
                    "clarabel",
                    backend=backend,
                    G_matrix_sparse=sparse_constraint,
                )

                assert (reference is None) == (candidate is None)
                if reference is not None:
                    np.testing.assert_array_equal(candidate, reference)


def test_clarabel_direct_matches_reference_non_solved_warning_and_none():
    contact_qp = ContactQPTorch([0.1, 0.0], runtime_backend="exact_cache")
    contact_qp.set_num_contact(2)
    result = mock.Mock(
        status=clarabel.SolverStatus.PrimalInfeasible,
        x=np.zeros(12),
    )
    solver = mock.Mock()
    solver.solve.return_value = result

    with mock.patch(
        "dexonomy.qp.qp_single.clarabel.DefaultSolver",
        return_value=solver,
    ), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        solution = solve_qp_numpy_interface(
            np.zeros((2, 6, 6), dtype=np.float32),
            np.zeros(6),
            contact_qp.G_matrix,
            contact_qp.E_matrix,
            contact_qp.h_matrix,
            "clarabel",
            G_matrix_sparse=contact_qp._direct_constraint_cache[2],
        )

    assert solution is None
    assert len(caught) == 1
    assert str(caught[0].message) == (
        "Clarabel.rs terminated with status PrimalInfeasible"
    )


def test_clarabel_direct_matches_reference_build_exception_type():
    contact_qp = ContactQPTorch([0.1, 0.0], runtime_backend="exact_cache")
    contact_qp.set_num_contact(2)
    panic = KeyboardInterrupt("stand-in for a PyO3 panic")

    with mock.patch(
        "dexonomy.qp.qp_single.clarabel.DefaultSolver",
        side_effect=panic,
    ):
        try:
            solve_qp_numpy_interface(
                np.zeros((2, 6, 6), dtype=np.float32),
                np.zeros(6),
                contact_qp.G_matrix,
                contact_qp.E_matrix,
                contact_qp.h_matrix,
                "clarabel",
                G_matrix_sparse=contact_qp._direct_constraint_cache[2],
            )
        except ProblemError as error:
            assert str(error) == "Solver failed to build problem"
            assert error.__cause__ is panic
        else:
            raise AssertionError("direct Clarabel did not preserve ProblemError")
