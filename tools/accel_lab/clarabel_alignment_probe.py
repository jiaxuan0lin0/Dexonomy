#!/usr/bin/env python3
"""Production Python Clarabel side and three-way NC16 alignment comparison."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import re
import socket
from pathlib import Path
from typing import Any

import clarabel
import numpy as np
import scipy
import scipy.sparse


REPO = Path(__file__).resolve().parents[2]
INPUT = (
    REPO
    / "output/optimization/crane5_62438/cupiqp_sandbox/"
    "cuclarabel_h2_official_nc_gate/inputs/nc16"
)


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--phase", choices=("python", "compare"), required=True)
    parser.add_argument(
        "--julia",
        action="append",
        default=[],
        metavar="LABEL=DIR",
        help="repeatable Julia result directory used by compare",
    )
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def csv(path: Path, shape: tuple[int, ...]) -> np.ndarray:
    return np.asarray(np.loadtxt(path, delimiter=","), dtype=np.float64).reshape(shape)


def array_sha(value: np.ndarray) -> str:
    value = np.ascontiguousarray(value)
    digest = hashlib.sha256()
    digest.update(str(value.dtype).encode())
    digest.update(repr(value.shape).encode())
    digest.update(value.tobytes())
    return digest.hexdigest()


def difference(reference: np.ndarray, candidate: np.ndarray) -> dict[str, Any]:
    reference = np.asarray(reference)
    candidate = np.asarray(candidate)
    delta = candidate.astype(np.float64) - reference.astype(np.float64)
    ref_l2 = float(np.linalg.norm(reference.reshape(-1)))
    cand_l2 = float(np.linalg.norm(candidate.reshape(-1)))
    cosine = None
    if ref_l2 > 0.0 and cand_l2 > 0.0:
        cosine = float(
            np.dot(reference.reshape(-1), candidate.reshape(-1))
            / (ref_l2 * cand_l2)
        )
    return {
        "bitwise_equal": bool(
            reference.dtype == candidate.dtype and np.array_equal(reference, candidate)
        ),
        "max_abs": float(np.max(np.abs(delta), initial=0.0)),
        "l2": float(np.linalg.norm(delta)),
        "relative_l2": float(
            np.linalg.norm(delta) / max(ref_l2, np.finfo(np.float64).eps)
        ),
        "cosine_similarity": cosine,
        "reference_l2": ref_l2,
    }


def settings_values(settings: Any) -> dict[str, Any]:
    values = {}
    for name in dir(settings):
        if name.startswith("_"):
            continue
        value = getattr(settings, name)
        if callable(value):
            continue
        if isinstance(value, (str, bool, int, float)):
            values[name] = value if not isinstance(value, float) or math.isfinite(value) else str(value)
    return values


def python_variants() -> tuple[tuple[str, dict[str, Any]], ...]:
    return (
        ("python_default", {}),
        (
            "julia_common_defaults",
            {
                "min_switch_step_length": 0.01,
                "iterative_refinement_reltol": 1.0e-12,
            },
        ),
        ("julia_min_switch_only", {"min_switch_step_length": 0.01}),
        (
            "julia_refinement_reltol_only",
            {"iterative_refinement_reltol": 1.0e-12},
        ),
    )


def solve_python(output: Path) -> dict[str, Any]:
    output.mkdir(parents=True, exist_ok=True)
    nc = 16
    n = 6 * nc
    m = 7 * nc + 1
    G = csv(INPUT / "G.csv", (m, n))
    h = csv(INPUT / "h.csv", (m,))
    G_sparse = scipy.sparse.csc_matrix(G)
    records = []
    for variant, overrides in python_variants():
        settings = clarabel.DefaultSettings()
        settings.verbose = False
        for name, value in overrides.items():
            setattr(settings, name, value)
        lanes = []
        for lane in (0, 1):
            P = csv(INPUT / f"P{lane}.csv", (n, n))
            q = csv(INPUT / f"q{lane}.csv", (n,))
            P_upper = scipy.sparse.triu(scipy.sparse.csc_matrix(P), format="csc")
            result = clarabel.DefaultSolver(
                P_upper,
                q,
                G_sparse,
                h,
                [clarabel.NonnegativeConeT(m)],
                settings,
            ).solve()
            prefix = f"{variant}_lane{lane}"
            x = np.asarray(result.x, dtype=np.float64)
            z = np.asarray(result.z, dtype=np.float64)
            s = np.asarray(result.s, dtype=np.float64)
            np.savetxt(output / f"{prefix}_x.csv", x, delimiter=",", fmt="%.17g")
            np.savetxt(output / f"{prefix}_z.csv", z, delimiter=",", fmt="%.17g")
            np.savetxt(output / f"{prefix}_s.csv", s, delimiter=",", fmt="%.17g")
            lanes.append(
                {
                    "lane": lane,
                    "status": str(result.status),
                    "iterations": int(result.iterations),
                    "objective": float(result.obj_val),
                    "r_prim": float(result.r_prim),
                    "r_dual": float(result.r_dual),
                    "P_nnz": int(P_upper.nnz),
                    "G_nnz": int(G_sparse.nnz),
                    "P_indptr_sha256": array_sha(P_upper.indptr),
                    "P_indices_sha256": array_sha(P_upper.indices),
                    "P_data_sha256": array_sha(P_upper.data),
                    "G_indptr_sha256": array_sha(G_sparse.indptr),
                    "G_indices_sha256": array_sha(G_sparse.indices),
                    "G_data_sha256": array_sha(G_sparse.data),
                }
            )
        records.append(
            {
                "name": variant,
                "overrides": overrides,
                "settings": settings_values(settings),
                "lanes": lanes,
            }
        )
    result = {
        "schema": "dexonomy-clarabel-python-alignment-v1",
        "clarabel_version": clarabel.__version__,
        "input": str(INPUT),
        "input_manifest_sha256": sha256(INPUT / "manifest.json"),
        "variants": records,
        "environment": {
            "host": socket.gethostname(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
    }
    (output / "python_results.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n"
    )
    return result


def load_python(output: Path) -> dict[str, Any]:
    return json.loads((output / "python_results.json").read_text())


def parse_julia_specs(values: list[str]) -> dict[str, Path]:
    result = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"invalid --julia {value!r}")
        label, path = value.split("=", 1)
        result[label] = Path(path).resolve()
    return result


def compare(output: Path, julia_specs: dict[str, Path]) -> dict[str, Any]:
    python = load_python(output)
    n, m = 96, 113
    flat = [csv(INPUT / f"flat{lane}.csv", (6, n)) for lane in (0, 1)]
    gravity = [csv(INPUT / f"gravity{lane}.csv", (6,)) for lane in (0, 1)]
    sources: dict[str, dict[str, Any]] = {
        "python": {"path": output, "metadata": python}
    }
    for label, path in julia_specs.items():
        text = (path / "results.toml").read_text()
        version_match = re.search(r'(?m)^clarabel_version = "([^"]+)"$', text)
        if version_match is None:
            raise RuntimeError(f"missing Clarabel version in {path / 'results.toml'}")
        names = sorted(
            file.name[: -len("_lane0_x.csv")]
            for file in path.glob("*_lane0_x.csv")
        )
        metadata = {
            "clarabel_version": version_match.group(1),
            "variants": [{"name": name} for name in names],
        }
        sources[label] = {"path": path, "metadata": metadata}

    def variants(source: dict[str, Any]) -> list[str]:
        return [item["name"] for item in source["metadata"]["variants"]]

    comparisons = []
    python_default = output
    for label, source in sources.items():
        if label == "python":
            names = [name for name in variants(source) if name != "python_default"]
        else:
            names = variants(source)
        for name in names:
            for lane in (0, 1):
                ref_x = csv(python_default / f"python_default_lane{lane}_x.csv", (n,))
                ref_z = csv(python_default / f"python_default_lane{lane}_z.csv", (m,))
                cand_x = csv(source["path"] / f"{name}_lane{lane}_x.csv", (n,))
                cand_z = csv(source["path"] / f"{name}_lane{lane}_z.csv", (m,))
                reference_wrench = flat[lane] @ ref_x + gravity[lane]
                candidate_wrench = flat[lane] @ cand_x + gravity[lane]
                comparisons.append(
                    {
                        "candidate_source": label,
                        "candidate_variant": name,
                        "lane": lane,
                        "x": difference(ref_x, cand_x),
                        "z": difference(ref_z, cand_z),
                        "fp64_wrench": difference(reference_wrench, candidate_wrench),
                    }
                )
    result = {
        "schema": "dexonomy-clarabel-three-way-alignment-v1",
        "reference": "Python/Rust Clarabel 0.11.1 production defaults",
        "sources": {
            label: {
                "path": str(source["path"]),
                "version": source["metadata"].get("clarabel_version"),
                "variants": variants(source),
            }
            for label, source in sources.items()
        },
        "comparisons": comparisons,
    }
    report_path = output / "alignment_report.json"
    report_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"report": str(report_path), "comparisons": len(comparisons)}))
    return result


def main() -> None:
    args = arguments()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.phase == "python":
        result = solve_python(args.output_dir)
        print(
            json.dumps(
                {
                    "version": result["clarabel_version"],
                    "output": str(args.output_dir / "python_results.json"),
                }
            )
        )
    else:
        compare(args.output_dir, parse_julia_specs(args.julia))


if __name__ == "__main__":
    main()
