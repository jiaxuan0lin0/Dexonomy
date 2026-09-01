#!/usr/bin/env python3
"""Topology-aware adapter for the pinned four-lane crane7 queue.

The generic queue slices sorted logical CPU IDs.  On crane7, SMT siblings are
numbered in separate halves, so that policy makes lanes 0/2 and 1/3 contend
for the same physical cores.  This adapter changes only lane CPU affinity:
each H200 receives sixteen complete physical cores (32 logical CPUs), chosen
from the GPU's NUMA node when PCI locality is available.
"""

from __future__ import annotations

from collections import defaultdict
import hashlib
import os
from pathlib import Path
import subprocess
import sys
from typing import Sequence

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from tools import run_template_parallel_queue as queue


EXPECTED_QUEUE_SHA256 = (
    "9672d4c109f870bccaba64e7406820c7c0014571bcf7ac1276c3993474c4cfa7"
)
_ORIGINAL_ALLOCATION_LANES = queue.allocation_lanes


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_int(path: Path) -> int:
    return int(path.read_text(encoding="ascii").strip())


def _cpu_node(cpu: int) -> int:
    cpu_root = Path(f"/sys/devices/system/cpu/cpu{cpu}")
    nodes = sorted(cpu_root.glob("node[0-9]*"))
    if len(nodes) == 1:
        return int(nodes[0].name[4:])
    return _read_int(cpu_root / "topology/physical_package_id")


def _gpu_numa_by_visible_token(tokens: tuple[str, ...]) -> dict[str, int]:
    result = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=index,uuid,pci.bus_id",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        text=True,
        capture_output=True,
    )
    token_to_node: dict[str, int] = {}
    for raw in result.stdout.splitlines():
        pieces = [piece.strip() for piece in raw.split(",")]
        if len(pieces) != 3:
            raise RuntimeError(f"unexpected nvidia-smi topology row: {raw!r}")
        index, uuid, bus = pieces
        bus_parts = bus.lower().split(":")
        if len(bus_parts) == 3:
            domain, bus_id, device_id = bus_parts
            normalized_bus = f"{domain[-4:]}:{bus_id}:{device_id}"
        elif len(bus_parts) == 2:
            normalized_bus = f"0000:{bus.lower()}"
        else:
            raise RuntimeError(f"unexpected GPU PCI bus ID: {bus!r}")
        device = Path("/sys/bus/pci/devices") / normalized_bus
        numa_path = device / "numa_node"
        if not numa_path.is_file():
            continue
        node = _read_int(numa_path)
        if node < 0:
            continue
        token_to_node[index] = node
        token_to_node[uuid] = node
    return {token: token_to_node[token] for token in tokens if token in token_to_node}


def _topology_aware_lanes(args: object) -> tuple[tuple[str, tuple[int, ...]], ...]:
    if "SLURM_JOB_ID" not in os.environ:
        raise RuntimeError("crane7 queue requires a Slurm allocation")
    if getattr(args, "slots") != 4 or getattr(args, "cpus_per_template") != 32:
        raise RuntimeError("crane7 topology adapter requires 4 slots x 32 CPUs")

    affinity = tuple(sorted(os.sched_getaffinity(0)))
    if len(affinity) != 128:
        raise RuntimeError(f"crane7 adapter expected 128 CPUs, found {len(affinity)}")
    visible = tuple(
        token.strip()
        for token in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
        if token.strip()
    )
    if len(visible) != 4:
        raise RuntimeError(f"crane7 adapter expected 4 GPUs, found {len(visible)}")

    cores_by_node: dict[int, dict[tuple[int, int], list[int]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for cpu in affinity:
        cpu_root = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
        package = _read_int(cpu_root / "physical_package_id")
        core = _read_int(cpu_root / "core_id")
        cores_by_node[_cpu_node(cpu)][(package, core)].append(cpu)

    for node, cores in cores_by_node.items():
        if any(len(cpus) != 2 for cpus in cores.values()):
            raise RuntimeError(f"NUMA node {node} does not expose complete SMT pairs")

    gpu_nodes = _gpu_numa_by_visible_token(visible)
    reported_distribution: dict[int, int] = defaultdict(int)
    for node in gpu_nodes.values():
        reported_distribution[node] += 1
    if len(gpu_nodes) != 4 or sorted(reported_distribution.values()) != [2, 2]:
        # crane7 currently reports every H200 PCI function as NUMA 0 even
        # though its CPUs span two sockets.  Use two GPUs per socket in
        # physical-index order so all 64 physical CPU cores remain usable.
        nodes = sorted(cores_by_node)
        if len(nodes) != 2:
            raise RuntimeError("cannot derive crane7 GPU/CPU NUMA locality")
        gpu_nodes = {
            visible[index]: nodes[0 if index < 2 else 1] for index in range(4)
        }

    gpus_per_node: dict[int, list[str]] = defaultdict(list)
    for token in visible:
        node = gpu_nodes[token]
        if node not in cores_by_node:
            raise RuntimeError(f"GPU {token} reports unavailable NUMA node {node}")
        gpus_per_node[node].append(token)
    if sorted(len(tokens) for tokens in gpus_per_node.values()) != [2, 2]:
        raise RuntimeError(f"unexpected crane7 GPU NUMA distribution: {gpu_nodes}")

    lanes_by_gpu: dict[str, tuple[int, ...]] = {}
    for node, tokens in sorted(gpus_per_node.items()):
        cores = sorted(cores_by_node[node].items())
        if len(cores) != 32:
            raise RuntimeError(f"NUMA node {node} expected 32 cores, found {len(cores)}")
        for lane_index, token in enumerate(tokens):
            selected = cores[lane_index * 16 : (lane_index + 1) * 16]
            cpus = tuple(sorted(cpu for _key, siblings in selected for cpu in siblings))
            if len(cpus) != 32:
                raise RuntimeError(f"GPU {token} lane has {len(cpus)} logical CPUs")
            lanes_by_gpu[token] = cpus

    lanes = tuple((token, lanes_by_gpu[token]) for token in visible)
    flattened = [cpu for _gpu, cpus in lanes for cpu in cpus]
    if len(flattened) != 128 or set(flattened) != set(affinity):
        raise RuntimeError("crane7 topology lanes do not exactly cover the allocation")
    print(
        "crane7 topology lanes: "
        + "; ".join(
            f"gpu={gpu} numa={gpu_nodes[gpu]} cpus={','.join(map(str, cpus))}"
            for gpu, cpus in lanes
        ),
        flush=True,
    )
    return lanes


def main(argv: Sequence[str] | None = None) -> int:
    queue_path = Path(queue.__file__).resolve()
    actual = _sha256(queue_path)
    if actual != EXPECTED_QUEUE_SHA256:
        print(
            "ERROR: pinned queue runner changed: "
            f"{actual} != {EXPECTED_QUEUE_SHA256}",
            file=sys.stderr,
        )
        return 2
    if queue.allocation_lanes is not _ORIGINAL_ALLOCATION_LANES:
        print("ERROR: queue lane allocator was already modified", file=sys.stderr)
        return 2
    queue.allocation_lanes = _topology_aware_lanes
    try:
        return queue.main(argv)
    finally:
        queue.allocation_lanes = _ORIGINAL_ALLOCATION_LANES


if __name__ == "__main__":
    raise SystemExit(main())
