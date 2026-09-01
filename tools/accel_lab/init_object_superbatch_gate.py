#!/usr/bin/env python3
"""Exact lab gate for increasing Sharpa init's outer object batch.

Production consumes canonical, consecutive B=10 object blocks.  This lab keeps
those blocks as the semantic RNG/filter/output unit and combines them only for
the 100-step matcher.  In particular, it never samples templates from a key
made from 20/40/80 scenes and it never filters a merged object-id namespace.

The first recommended run uses 40 real scenes and audits B20 then B40.  B80 is
available only in a fresh 80-scene run.  Every run uses the official H=8192 and
100 matcher steps; neither may be reduced by CLI flags.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import inspect
import json
import os
import statistics
import sys
import time
import traceback
from collections import OrderedDict
from pathlib import Path
from typing import Any, Iterable, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch

from dexonomy.util.torch_util import (
    torch_matrix_to_quaternion,
    torch_multiply_pose,
    torch_normalize_vector,
    torch_quaternion_to_matrix,
    torch_transform_points,
)
from tools.accel_lab.init_exact_lab import (
    ALLOWED_OUTPUT_ROOT,
    StageBook,
    _base_cfg,
    _build_payloads,
    _environment_report,
    _family_sample_key,
    _import_production,
    _load_object_cache,
    _new_template_loader,
    _object_block_fingerprint,
    _serialize_payload,
    _to_device,
    _validate_output_root,
    _value_equal,
    _variant_telemetry,
    _write_json_create,
)


DEFAULT_FAMILY = "12_Precision_Disk"
DEFAULT_GPU_UUID = "GPU-72c40760-0a8c-35d5-450a-de42413b0031"
CANONICAL_B = 10
OFFICIAL_H = 8192
OFFICIAL_OPT_STEPS = 100
CHECKPOINT_STEPS = (0, 1, 49, 98)


def _normal_uuid(value: object) -> str:
    return str(value).strip().lower().removeprefix("gpu-")


def _assert_gpu(expected_uuid: str) -> dict[str, object]:
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("gate requires exactly one visible CUDA device")
    # Slurm exposes the one physical GPU assigned to this child step as
    # logical device 0.  Pin the physical board with the UUID check below;
    # requiring the parent's physical ordinal (1) would hide the device from
    # this step's cgroup-relative namespace.
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0":
        raise RuntimeError(
            "fail-closed child-step pin requires CUDA_VISIBLE_DEVICES=0, got "
            f"{os.environ.get('CUDA_VISIBLE_DEVICES')!r}"
        )
    props = torch.cuda.get_device_properties(0)
    actual = str(props.uuid)
    if _normal_uuid(actual) != _normal_uuid(expected_uuid):
        raise RuntimeError(f"GPU UUID mismatch: {actual} != {expected_uuid}")
    return {
        "logical_device": 0,
        "actual_uuid": actual,
        "expected_uuid": expected_uuid,
        "name": props.name,
        "total_memory_bytes": int(props.total_memory),
    }


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _raw_tensor(value: torch.Tensor) -> tuple[dict[str, object], bytes]:
    host = value.detach().cpu().contiguous()
    raw = host.numpy().tobytes(order="C")
    return (
        {
            "shape": list(host.shape),
            "dtype": str(host.dtype),
            "bytes": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest(),
        },
        raw,
    )


def _mapping_fingerprint(mapping: dict[str, Any]) -> str:
    digest = hashlib.sha256(b"DEXONOMY-OBJECT-SUPERBATCH-MAPPING-V1\0")
    for key in sorted(mapping):
        key_raw = key.encode("utf-8")
        digest.update(len(key_raw).to_bytes(4, "little"))
        digest.update(key_raw)
        value = mapping[key]
        if isinstance(value, torch.Tensor):
            meta, raw = _raw_tensor(value)
            encoded = json.dumps(meta, sort_keys=True).encode("utf-8")
            digest.update(b"T" + len(encoded).to_bytes(4, "little") + encoded)
            digest.update(raw)
        else:
            raw = repr(value).encode("utf-8")
            digest.update(b"R" + len(raw).to_bytes(8, "little") + raw)
    return digest.hexdigest()


def _block_size(block: dict[str, Any]) -> int:
    paths = block.get("scene_path")
    if not isinstance(paths, (list, tuple)):
        raise TypeError("object block scene_path must be a list/tuple")
    return len(paths)


def _combine_object_blocks(blocks: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Concatenate consecutive canonical blocks without re-sampling anything."""
    if not blocks:
        raise ValueError("cannot combine zero object blocks")
    sizes = [_block_size(block) for block in blocks]
    if any(size != CANONICAL_B for size in sizes):
        raise ValueError(f"all semantic blocks must be B10, got {sizes}")
    keys = list(blocks[0])
    if any(list(block) != keys for block in blocks[1:]):
        raise ValueError("object block key/order differs")
    result: dict[str, Any] = {}
    for key in keys:
        values = [block[key] for block in blocks]
        if all(value is None for value in values):
            result[key] = None
        elif any(value is None for value in values):
            raise ValueError(f"mixed None/non-None object field {key}")
        elif all(isinstance(value, torch.Tensor) for value in values):
            for size, value in zip(sizes, values):
                if value.ndim < 1 or int(value.shape[0]) != size:
                    raise ValueError(
                        f"tensor field {key} does not have object leading axis: "
                        f"{tuple(value.shape)} vs B={size}"
                    )
            result[key] = torch.cat(values, dim=0).contiguous()
        elif all(isinstance(value, (list, tuple)) for value in values):
            for size, value in zip(sizes, values):
                if len(value) != size:
                    raise ValueError(
                        f"sequence field {key} length {len(value)} != B={size}"
                    )
            result[key] = [item for value in values for item in value]
        elif all(value == values[0] for value in values[1:]):
            result[key] = values[0]
        else:
            raise ValueError(f"unsupported/non-identical object field {key}")
    return result


def _slice_object_block(
    block: dict[str, Any], start: int, stop: int
) -> dict[str, Any]:
    total = _block_size(block)
    if not (0 <= start < stop <= total):
        raise ValueError(f"invalid object slice {start}:{stop} for B={total}")
    result: dict[str, Any] = {}
    for key, value in block.items():
        if value is None:
            result[key] = None
        elif isinstance(value, torch.Tensor):
            if value.ndim < 1 or int(value.shape[0]) != total:
                raise ValueError(f"cannot slice object tensor field {key}")
            result[key] = value[start:stop]
        elif isinstance(value, (list, tuple)):
            if len(value) != total:
                raise ValueError(f"cannot slice object sequence field {key}")
            result[key] = list(value[start:stop])
        else:
            result[key] = value
    return result


def _combine_template_blocks(samples: Sequence[dict[str, Any]]) -> dict[str, Any]:
    if not samples:
        raise ValueError("cannot combine zero template samples")
    keys = list(samples[0])
    if any(list(sample) != keys for sample in samples[1:]):
        raise ValueError("template sample key/order differs")
    result: dict[str, Any] = {}
    for key in keys:
        values = [sample[key] for sample in samples]
        if all(isinstance(value, torch.Tensor) for value in values):
            if any(value.ndim < 2 for value in values):
                raise ValueError(f"template tensor {key} lacks B,H axes")
            if any(int(value.shape[0]) != CANONICAL_B for value in values):
                raise ValueError(f"template tensor {key} is not sampled per B10")
            if any(value.shape[1:] != values[0].shape[1:] for value in values[1:]):
                raise ValueError(f"template tensor tail differs for {key}")
            result[key] = torch.cat(values, dim=0).contiguous()
        elif all(value == values[0] for value in values[1:]):
            result[key] = values[0]
        else:
            raise ValueError(f"non-tensor template metadata differs for {key}")
    return result


def _split_matcher_result(
    matched: dict[str, torch.Tensor],
    *,
    total_b: int,
    start_b: int,
    width_b: int = CANONICAL_B,
    h: int = OFFICIAL_H,
) -> dict[str, torch.Tensor]:
    result: dict[str, torch.Tensor] = {}
    for key, value in matched.items():
        if int(value.shape[0]) != total_b * h:
            raise ValueError(
                f"matcher field {key} has leading {value.shape[0]}, "
                f"expected {total_b*h}"
            )
        tail = value.shape[1:]
        local = value.reshape(total_b, h, *tail)[
            start_b : start_b + width_b
        ].contiguous().reshape(width_b * h, *tail)
        if key == "obj_id":
            local = local - int(start_b)
        result[key] = local
    return result


class MemoryPayloadSink:
    """Serialize complete .npy payloads but avoid lab NFS small-file noise."""

    def __init__(self):
        self.records: list[tuple[str, bytes]] = []
        self._paths: set[str] = set()
        self.record_count = 0
        self.payload_bytes = 0

    def emit(self, logical_path: str, payload: dict) -> None:
        if logical_path in self._paths:
            raise FileExistsError(f"duplicate logical init output {logical_path}")
        raw = _serialize_payload(payload)
        self._paths.add(logical_path)
        self.records.append((logical_path, raw))
        self.record_count += 1
        self.payload_bytes += len(raw)


def _record_identity(records: Sequence[tuple[str, bytes]]) -> dict[str, object]:
    path_digest = hashlib.sha256(b"DEXONOMY-OBJECT-BATCH-PATH-BYTES-V1\0")
    payload_digest = hashlib.sha256()
    for path, raw in records:
        encoded = path.encode("utf-8")
        path_digest.update(len(encoded).to_bytes(4, "little"))
        path_digest.update(encoded)
        path_digest.update(len(raw).to_bytes(8, "little"))
        path_digest.update(raw)
        payload_digest.update(raw)
    return {
        "record_count": len(records),
        "payload_bytes": sum(len(raw) for _, raw in records),
        "path_bound_content_sha256": path_digest.hexdigest(),
        "payload_sha256": payload_digest.hexdigest(),
    }


def _compare_payload_records(
    reference: Sequence[tuple[str, bytes]],
    candidate: Sequence[tuple[str, bytes]],
) -> dict[str, object]:
    reference_paths = [path for path, _ in reference]
    candidate_paths = [path for path, _ in candidate]
    path_order_exact = reference_paths == candidate_paths
    reference_map = OrderedDict(reference)
    candidate_map = OrderedDict(candidate)
    common = sorted(set(reference_map) & set(candidate_map))
    raw_mismatch = []
    field_mismatch = []
    field_counts: dict[str, dict[str, int]] = {}
    for path in common:
        left_raw = reference_map[path]
        right_raw = candidate_map[path]
        if left_raw != right_raw and len(raw_mismatch) < 16:
            raw_mismatch.append(
                {
                    "path": path,
                    "reference_sha256": hashlib.sha256(left_raw).hexdigest(),
                    "candidate_sha256": hashlib.sha256(right_raw).hexdigest(),
                }
            )
        left = np.load(io.BytesIO(left_raw), allow_pickle=True).item()
        right = np.load(io.BytesIO(right_raw), allow_pickle=True).item()
        if list(left) != list(right):
            field_mismatch.append({"path": path, "field": "<keys>"})
            continue
        for field in left:
            stats = field_counts.setdefault(
                str(field), {"checked": 0, "exact": 0, "mismatch": 0}
            )
            stats["checked"] += 1
            exact, reason = _value_equal(left[field], right[field])
            stats["exact" if exact else "mismatch"] += 1
            if not exact and len(field_mismatch) < 32:
                field_mismatch.append(
                    {"path": path, "field": str(field), "reason": str(reason)}
                )
    raw_exact = sum(reference_map[path] == candidate_map[path] for path in common)
    missing = [path for path in reference_paths if path not in candidate_map]
    extra = [path for path in candidate_paths if path not in reference_map]
    passed = (
        path_order_exact
        and not missing
        and not extra
        and raw_exact == len(common)
        and not field_mismatch
    )
    return {
        "passed": passed,
        "path_order_exact": path_order_exact,
        "reference_identity": _record_identity(reference),
        "candidate_identity": _record_identity(candidate),
        "common_count": len(common),
        "raw_exact_count": raw_exact,
        "raw_mismatch_count": len(common) - raw_exact,
        "raw_mismatch_examples": raw_mismatch,
        "missing_count": len(missing),
        "missing": missing[:16],
        "extra_count": len(extra),
        "extra": extra[:16],
        "fields": dict(sorted(field_counts.items())),
        "field_mismatch_examples": field_mismatch,
    }


class RawCheckpointRecorder:
    """Retain raw per-canonical-block q/t/gradient bytes for an audit pass."""

    def __init__(self, block_ids: Sequence[int], block_width: int = CANONICAL_B):
        self.block_ids = tuple(int(value) for value in block_ids)
        self.block_width = int(block_width)
        self.raw: dict[int, dict[str, dict[str, tuple[dict, bytes]]]] = {
            block_id: {} for block_id in self.block_ids
        }

    def capture(self, label: str, **fields: torch.Tensor) -> None:
        expected_b = len(self.block_ids) * self.block_width
        for field, value in fields.items():
            if int(value.shape[0]) != expected_b:
                raise ValueError(
                    f"checkpoint {label}/{field} B={value.shape[0]} != {expected_b}"
                )
        for lane, block_id in enumerate(self.block_ids):
            start = lane * self.block_width
            stop = start + self.block_width
            bucket = self.raw[block_id].setdefault(label, {})
            for field, value in fields.items():
                bucket[field] = _raw_tensor(value[start:stop])

    def report_identity(self) -> dict[str, object]:
        result: dict[str, object] = {}
        for block_id, checkpoints in self.raw.items():
            result[str(block_id)] = {
                label: {field: meta for field, (meta, _raw) in fields.items()}
                for label, fields in checkpoints.items()
            }
        return result


def _merge_checkpoint_recorders(
    recorders: Iterable[RawCheckpointRecorder],
) -> dict[int, dict[str, dict[str, tuple[dict, bytes]]]]:
    result: dict[int, dict[str, dict[str, tuple[dict, bytes]]]] = {}
    for recorder in recorders:
        overlap = set(result) & set(recorder.raw)
        if overlap:
            raise ValueError(f"duplicate checkpoint blocks {sorted(overlap)}")
        result.update(recorder.raw)
    return result


def _checkpoint_identity(
    raw: dict[int, dict[str, dict[str, tuple[dict, bytes]]]]
) -> dict[str, object]:
    return {
        str(block_id): {
            label: {field: meta for field, (meta, _bytes) in fields.items()}
            for label, fields in checkpoints.items()
        }
        for block_id, checkpoints in sorted(raw.items())
    }


def _compare_checkpoints(
    reference: dict[int, dict[str, dict[str, tuple[dict, bytes]]]],
    candidate: dict[int, dict[str, dict[str, tuple[dict, bytes]]]],
) -> dict[str, object]:
    missing_blocks = sorted(set(reference) - set(candidate))
    extra_blocks = sorted(set(candidate) - set(reference))
    comparisons = 0
    exact = 0
    first_difference = None
    structure_exact = not missing_blocks and not extra_blocks
    for block_id in sorted(set(reference) & set(candidate)):
        left_checkpoints = reference[block_id]
        right_checkpoints = candidate[block_id]
        if list(left_checkpoints) != list(right_checkpoints):
            structure_exact = False
            if first_difference is None:
                first_difference = {
                    "block": block_id,
                    "reason": "checkpoint labels differ",
                }
            continue
        for label, left_fields in left_checkpoints.items():
            right_fields = right_checkpoints[label]
            if list(left_fields) != list(right_fields):
                structure_exact = False
                if first_difference is None:
                    first_difference = {
                        "block": block_id,
                        "checkpoint": label,
                        "reason": "fields differ",
                    }
                continue
            for field, (left_meta, left_raw) in left_fields.items():
                right_meta, right_raw = right_fields[field]
                comparisons += 1
                this_exact = left_meta == right_meta and left_raw == right_raw
                exact += int(this_exact)
                if not this_exact and first_difference is None:
                    left_u8 = np.frombuffer(left_raw, dtype=np.uint8)
                    right_u8 = np.frombuffer(right_raw, dtype=np.uint8)
                    ids = np.flatnonzero(left_u8 != right_u8)
                    first_difference = {
                        "block": block_id,
                        "checkpoint": label,
                        "field": field,
                        "reference": left_meta,
                        "candidate": right_meta,
                        "first_byte": int(ids[0]) if len(ids) else None,
                        "mismatch_bytes": int(len(ids)),
                    }
    passed = structure_exact and comparisons > 0 and exact == comparisons
    return {
        "passed": passed,
        "structure_exact": structure_exact,
        "comparison_count": comparisons,
        "raw_exact_count": exact,
        "missing_blocks": missing_blocks,
        "extra_blocks": extra_blocks,
        "first_difference": first_difference,
        "candidate_identity": _checkpoint_identity(candidate),
    }


class AuditedMatcher:
    """Line-for-line matcher graph with observation-only raw checkpoints."""

    def __init__(self, cfg: Any, device: torch.device, coll_env: Any):
        self.cfg = cfg
        self.device = device
        self.coll_env = coll_env

    def forward(
        self,
        tmpl_sample: dict[str, Any],
        obj_sample: dict[str, Any],
        recorder: RawCheckpointRecorder | None = None,
    ) -> dict[str, torch.Tensor]:
        opt_q = torch_matrix_to_quaternion(obj_sample["rot_o2c_init"])
        opt_t = obj_sample["trans_o2c_init"]
        opt_q.requires_grad_()
        opt_t.requires_grad_()
        optimizer = torch.optim.Adam(
            [{"params": opt_q, "lr": 1e-2}, {"params": opt_t, "lr": 1e-2}]
        )
        if recorder is not None:
            recorder.capture("initial", q=opt_q, t=opt_t)

        b, h = opt_t.shape[:-1]
        if int(h) != OFFICIAL_H:
            raise RuntimeError(f"official H changed: {h} != {OFFICIAL_H}")
        obj_scale = obj_sample["obj_scale"].view(b, 1, 1, 3)
        h_cpn_c = tmpl_sample["hand_cpn_c"]

        for step in range(self.cfg.opt_step):
            optimizer.zero_grad()
            opt_r = torch_quaternion_to_matrix(opt_q)
            h_cpn_o = torch_transform_points(
                h_cpn_c, opt_r, opt_t.view(b, h, 1, 3), 1 / obj_scale
            )
            o_cp_o, o_cn_o = self.coll_env.query_point(h_cpn_o[..., :3])
            loss_dist = ((obj_scale * (o_cp_o - h_cpn_o[..., :3])) ** 2).sum(
                dim=-1
            )
            loss_normal = ((o_cn_o - h_cpn_o[..., 3:]) ** 2).sum(dim=-1)
            loss = (1000 * loss_dist + loss_normal).mean(dim=-1).mean(
                dim=-1
            ).sum()
            if step == self.cfg.opt_step - 1:
                if recorder is not None:
                    recorder.capture(
                        "final_step_99",
                        q=opt_q,
                        t=opt_t,
                        loss_dist=loss_dist,
                        loss_normal=loss_normal,
                    )
                break

            loss.backward()
            if recorder is not None and step in CHECKPOINT_STEPS:
                recorder.capture(
                    f"step_{step:02d}_grad",
                    q_grad=opt_q.grad,
                    t_grad=opt_t.grad,
                )
            optimizer.step()
            if recorder is not None and step in CHECKPOINT_STEPS:
                recorder.capture(f"step_{step:02d}_post", q=opt_q, t=opt_t)

        quat_so2c = torch_normalize_vector(opt_q)
        rot_so2c = torch_quaternion_to_matrix(quat_so2c)
        trans_so2c = opt_t.view(b, h, 1, 3) * obj_scale
        pose_w2so = obj_sample["pose_w2so"]
        rot_w2so = torch_quaternion_to_matrix(pose_w2so[..., 3:]).view(
            b, 1, 3, 3
        )
        trans_w2so = pose_w2so[..., :3].view(b, 1, 1, 3)
        rot_w2c, trans_w2c = torch_multiply_pose(
            rot_w2so, trans_w2so, rot_so2c, trans_so2c
        )
        h_cpn_w = torch_transform_points(
            h_cpn_o, rot_w2so, trans_w2so, obj_scale
        )
        o_cp_w = torch_transform_points(o_cp_o, rot_w2so, trans_w2so, obj_scale)
        o_cn_w = torch_transform_points(o_cn_o, rot_w2so)
        rot_c2h = tmpl_sample["rot_c2h"]
        trans_c2h = tmpl_sample["trans_c2h"].unsqueeze(-2)
        rot_w2h, trans_w2h = torch_multiply_pose(
            rot_w2c, trans_w2c, rot_c2h, trans_c2h
        )
        quat_w2h = torch_matrix_to_quaternion(rot_w2h)
        trans_w2h = trans_w2h.squeeze(-2)
        return {
            "loss_normal": loss_normal.view(b * h, -1),
            "loss_dist": loss_dist.view(b * h, -1),
            "grasp_pose": torch.cat([trans_w2h, quat_w2h], dim=-1).view(
                b * h, 7
            ),
            "hand_cpn_w": h_cpn_w.view(b * h, -1, 6),
            "hand_skt_h": tmpl_sample["hand_skt_h"].view(b * h, -1, 3),
            "grasp_qpos": tmpl_sample["grasp_qpos"][..., 7:].view(b * h, -1),
            "n_evo": tmpl_sample["n_evo"].view(b * h),
            "obj_cp_w": o_cp_w.view(b * h, -1, 3),
            "obj_cn_w": o_cn_w.view(b * h, -1, 3),
            "obj_scale": obj_scale.repeat(1, h, 1, 1).view(b * h, 3),
            "obj_id": torch.arange(b * h, device=self.device) // h,
            "obj_pose": pose_w2so.repeat_interleave(h, dim=0),
            "ext_center": obj_sample["ext_center"].repeat_interleave(h, dim=0),
            "ext_wrench": obj_sample["ext_wrench"].repeat_interleave(h, dim=0),
        }


def _stable_sample_ids(
    *, seed: int, sample_key: str, shape: tuple[int, int], upper: int
) -> torch.Tensor:
    if upper <= 0:
        raise ValueError("template buffer length must be positive")
    payload = f"dexonomy-hand-loader-v1\0{seed}\0sample\0{sample_key}".encode(
        "utf-8"
    )
    sample_seed = int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")
    generator = torch.Generator(device="cpu")
    generator.manual_seed(sample_seed)
    return torch.randint(0, upper, shape, generator=generator)


def _rng_partition_audit(
    *,
    seed: int,
    original_keys: Sequence[str],
    merged_key: str,
    synthetic_buffer_length: int = 1024,
    h: int = OFFICIAL_H,
) -> dict[str, object]:
    independent = torch.cat(
        [
            _stable_sample_ids(
                seed=seed,
                sample_key=key,
                shape=(CANONICAL_B, h),
                upper=synthetic_buffer_length,
            )
            for key in original_keys
        ],
        dim=0,
    )
    naive = _stable_sample_ids(
        seed=seed,
        sample_key=merged_key,
        shape=(len(original_keys) * CANONICAL_B, h),
        upper=synthetic_buffer_length,
    )
    independent_raw = independent.numpy().tobytes(order="C")
    naive_raw = naive.numpy().tobytes(order="C")
    mismatch = int((independent != naive).sum().item())
    return {
        "passed": mismatch > 0,
        "meaning": (
            "naive enlarged sample_key is proven different; candidate must "
            "concatenate independently sampled original-B10 tensors"
        ),
        "synthetic_buffer_length": synthetic_buffer_length,
        "shape": list(independent.shape),
        "mismatch_elements": mismatch,
        "independent_sha256": hashlib.sha256(independent_raw).hexdigest(),
        "naive_merged_key_sha256": hashlib.sha256(naive_raw).hexdigest(),
    }


def _static_source_audit() -> dict[str, object]:
    paths = {
        "gen_init": REPO_ROOT / "dexonomy" / "op" / "gen_init.py",
        "obj_loader": REPO_ROOT / "dexonomy" / "data" / "obj_loader.py",
        "hand_loader": REPO_ROOT / "dexonomy" / "data" / "hand_loader.py",
        "init_config": REPO_ROOT / "dexonomy" / "config" / "op" / "init.yaml",
        "init_exact_lab": REPO_ROOT / "tools" / "accel_lab" / "init_exact_lab.py",
        "h_shard_gate": REPO_ROOT
        / "tools"
        / "accel_lab"
        / "init_hypothesis_shard_gate.py",
    }
    texts = {name: path.read_text() for name, path in paths.items()}
    checks = {
        "official_object_batch_10": "batch_size: 10" in texts["init_config"],
        "official_opt_step_100": "opt_step: 100" in texts["init_config"],
        "sample_key_contains_scene_paths": "*(str(path) for path in scene_paths)"
        in texts["gen_init"],
        "template_rng_hashes_full_sample_key": 'self._stable_digest("sample", str(sample_key))'
        in texts["hand_loader"],
        "filter_has_private_torch_rng": "torch.Generator(device=\"cpu\")"
        in texts["gen_init"],
        "filter_has_private_python_rng": "random.Random(int(deterministic_seed))"
        in texts["gen_init"],
        "matcher_keeps_full_h_mean": ".mean(dim=-1).mean(dim=-1).sum()"
        in texts["gen_init"],
        "matcher_runs_configured_opt_steps": "for i in range(self.cfg.opt_step)"
        in texts["gen_init"],
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "source_sha256": {name: _sha256_file(path) for name, path in paths.items()},
        "semantic_boundary": {
            "unchanged": [
                "canonical consecutive B10 scene grouping",
                "one sample_key and template RNG stream per original B10",
                "H=8192 per object without H sharding",
                "100-step Adam graph",
                "one filter RNG stream per original B10",
                "filter/FPS/order/output count and logical path order",
            ],
            "candidate_only": "concatenate B10 tensors on B before matcher",
        },
    }


def _cpu_smoke() -> dict[str, object]:
    blocks = []
    for block_id in range(4):
        start = block_id * CANONICAL_B
        blocks.append(
            {
                "scene_path": [f"scene-{i}" for i in range(start, start + 10)],
                "scene_cfg": [{"scene_id": f"s{i}"} for i in range(start, start + 10)],
                "col_mesh": [(f"o{i}", object()) for i in range(start, start + 10)],
                "col_plane": torch.arange(start * 7, (start + 10) * 7).reshape(10, 7),
                "rot_o2c_init": torch.arange(
                    start * 6, (start + 10) * 6, dtype=torch.float32
                ).reshape(10, 2, 3),
                "trans_o2c_init": torch.arange(
                    start * 6, (start + 10) * 6, dtype=torch.float32
                ).reshape(10, 2, 3),
            }
        )
    merged = _combine_object_blocks(blocks)
    reconstructed = [_slice_object_block(merged, i * 10, (i + 1) * 10) for i in range(4)]
    object_exact = all(
        original["scene_path"] == rebuilt["scene_path"]
        and torch.equal(original["rot_o2c_init"], rebuilt["rot_o2c_init"])
        and torch.equal(original["col_plane"], rebuilt["col_plane"])
        for original, rebuilt in zip(blocks, reconstructed)
    )

    h = 3
    total_b = 20
    flat = torch.arange(total_b * h * 2).reshape(total_b * h, 2)
    obj_id = torch.arange(total_b * h) // h
    split = _split_matcher_result(
        {"x": flat, "obj_id": obj_id},
        total_b=total_b,
        start_b=10,
        width_b=10,
        h=h,
    )
    split_exact = torch.equal(
        split["x"], flat.reshape(total_b, h, 2)[10:].reshape(10 * h, 2)
    ) and torch.equal(split["obj_id"], torch.arange(10 * h) // h)

    sink_a = MemoryPayloadSink()
    sink_b = MemoryPayloadSink()
    payload = {"a": np.arange(7, dtype=np.float32), "name": "same"}
    sink_a.emit("f/s/0_0_grasp.npy", payload)
    sink_b.emit("f/s/0_0_grasp.npy", payload)
    payload_exact = _compare_payload_records(sink_a.records, sink_b.records)["passed"]

    rng_audit = _rng_partition_audit(
        seed=12,
        original_keys=("block-a", "block-b"),
        merged_key="merged-a-b",
        synthetic_buffer_length=1024,
        h=64,
    )

    # This isolates the only B reduction in the production loss.  Its scalar
    # value may reduce in another order, but backward broadcasts the same
    # constant 1/H to every independent q/t element and Adam stays raw exact.
    generator = torch.Generator(device="cpu")
    generator.manual_seed(713)
    source = torch.randn((20, 64, 7), generator=generator)

    def one_step(parts: Sequence[torch.Tensor]) -> tuple[bytes, bytes]:
        outputs = []
        gradients = []
        for part in parts:
            parameter = part.clone().requires_grad_(True)
            optimizer = torch.optim.Adam([parameter], lr=1e-2)
            loss = (parameter.square()).mean(dim=-1).mean(dim=-1).sum()
            loss.backward()
            gradients.append(parameter.grad.detach())
            optimizer.step()
            outputs.append(parameter.detach())
        grad = torch.cat(gradients, dim=0).contiguous().numpy().tobytes()
        out = torch.cat(outputs, dim=0).contiguous().numpy().tobytes()
        return grad, out

    grad10, adam10 = one_step((source[:10], source[10:]))
    grad20, adam20 = one_step((source,))
    adam_exact = grad10 == grad20 and adam10 == adam20
    checks = {
        "object_merge_roundtrip": object_exact,
        "matcher_split_and_obj_id_remap": split_exact,
        "complete_payload_raw_compare": bool(payload_exact),
        "naive_merged_key_differs": bool(rng_audit["passed"]),
        "cpu_loss_gradient_and_adam_raw_exact": adam_exact,
    }
    return {"passed": all(checks.values()), "checks": checks, "rng": rng_audit}


class PipelineRunner:
    def __init__(
        self,
        *,
        cfg: Any,
        family: str,
        blocks: Sequence[dict[str, Any]],
        template_blocks: Sequence[dict[str, Any]],
        sample_keys: Sequence[str],
        prod: dict[str, Any],
    ):
        self.cfg = cfg
        self.family = family
        self.blocks = tuple(blocks)
        self.template_blocks = tuple(template_blocks)
        self.sample_keys = tuple(sample_keys)
        self.prod = prod
        self.device = "cuda:0"
        self.coll_env = prod["WarpCollisionEnv"](self.device)
        self.prod_matcher = prod["HandObjMatcher"](
            cfg.op.matcher, self.device, self.coll_env
        )
        self.audit_matcher = AuditedMatcher(
            cfg.op.matcher, self.device, self.coll_env
        )
        self.init_filter = prod["InitFilter"](
            cfg.op.filter, self.device, self.coll_env
        )

    def execute(
        self,
        *,
        object_batch: int,
        audited: bool,
        capture: bool,
    ) -> tuple[dict[str, object], MemoryPayloadSink, dict]:
        if object_batch % CANONICAL_B:
            raise ValueError("object batch must be a multiple of canonical B10")
        blocks_per_group = object_batch // CANONICAL_B
        if len(self.blocks) % blocks_per_group:
            raise ValueError(
                f"{len(self.blocks)} B10 blocks not divisible by B{object_batch}"
            )
        book = StageBook()
        sink = MemoryPayloadSink()
        checkpoint_recorders: list[RawCheckpointRecorder] = []
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        for first in range(0, len(self.blocks), blocks_per_group):
            block_ids = tuple(range(first, first + blocks_per_group))
            source_blocks = [self.blocks[index] for index in block_ids]
            source_templates = [self.template_blocks[index] for index in block_ids]
            with book.measure("assemble_and_h2d", synchronize=True):
                combined_obj_cpu = _combine_object_blocks(source_blocks)
                combined_tmpl_cpu = _combine_template_blocks(source_templates)
                obj_sample = _to_device(combined_obj_cpu, self.device)
                tmpl_sample = _to_device(combined_tmpl_cpu, self.device)
            total_b = _block_size(combined_obj_cpu)
            if tuple(obj_sample["trans_o2c_init"].shape[:2]) != (
                total_b,
                OFFICIAL_H,
            ):
                raise RuntimeError(
                    "matcher input shape differs from exact Bx8192 contract: "
                    f"{tuple(obj_sample['trans_o2c_init'].shape)}"
                )
            with book.measure("matcher_collision_load", synchronize=True):
                self.coll_env.load(obj_sample["col_plane"], obj_sample["col_mesh"])
            recorder = (
                RawCheckpointRecorder(block_ids) if capture else None
            )
            with book.measure("matcher_100step", synchronize=True):
                if audited:
                    matched = self.audit_matcher.forward(
                        tmpl_sample, obj_sample, recorder=recorder
                    )
                else:
                    matched = self.prod_matcher.forward(tmpl_sample, obj_sample)
            if recorder is not None:
                checkpoint_recorders.append(recorder)
            for lane, block_id in enumerate(block_ids):
                start = lane * CANONICAL_B
                local_obj = _slice_object_block(
                    obj_sample, start, start + CANONICAL_B
                )
                with book.measure("filter_collision_reload_b10", synchronize=True):
                    self.coll_env.load(local_obj["col_plane"], local_obj["col_mesh"])
                local_matched = _split_matcher_result(
                    matched,
                    total_b=total_b,
                    start_b=start,
                    width_b=CANONICAL_B,
                    h=OFFICIAL_H,
                )
                filter_seed = self.prod["stable_seed"](
                    int(self.cfg.tmpl_snapshot_seed),
                    "filter",
                    self.sample_keys[block_id],
                )
                with book.measure("filter_independent_b10", synchronize=True):
                    filtered = self.init_filter.forward(
                        local_matched, deterministic_seed=filter_seed
                    )
                with book.measure("complete_payload_serialize"):
                    _build_payloads(
                        cfg=self.cfg,
                        family=self.family,
                        extra=self.template_blocks[block_id],
                        filtered=filtered,
                        obj_sample=local_obj,
                        sink=sink,
                        prod=self.prod,
                        book=book,
                    )
                del local_matched, filtered, local_obj
            del matched, tmpl_sample, obj_sample, combined_obj_cpu, combined_tmpl_cpu
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        peak_allocated = int(torch.cuda.max_memory_allocated())
        peak_reserved = int(torch.cuda.max_memory_reserved())
        expected_records = len(self.blocks) * CANONICAL_B * int(
            self.cfg.op.filter.general.n_final
        )
        if sink.record_count != expected_records:
            raise RuntimeError(
                f"complete output count {sink.record_count} != {expected_records}"
            )
        checkpoints = (
            _merge_checkpoint_recorders(checkpoint_recorders) if capture else {}
        )
        return (
            {
                "object_batch": object_batch,
                "blocks_per_matcher": blocks_per_group,
                "matcher_calls": len(self.blocks) // blocks_per_group,
                "elapsed_s": elapsed,
                "stages": book.summary(),
                "peak_allocated_bytes": peak_allocated,
                "peak_reserved_bytes": peak_reserved,
                "record_identity": _record_identity(sink.records),
            },
            sink,
            checkpoints,
        )


def _matcher_seconds(variant: dict[str, Any]) -> float:
    return float(variant["stages"]["matcher_100step"]["total_s"])


def _memory_preflight(
    *, baseline_peak: int, candidate_batch: int, total_memory: int
) -> dict[str, object]:
    # Tensor workspaces scale approximately with B.  Add 1 GiB rather than
    # silently relying on allocator luck and reserve 15% of the device.
    estimate = int(baseline_peak * (candidate_batch / CANONICAL_B) + 2**30)
    cap = int(total_memory * 0.85)
    return {
        "passed": estimate <= cap,
        "baseline_peak_bytes": int(baseline_peak),
        "linear_estimate_plus_1gib_bytes": estimate,
        "safety_cap_bytes": cap,
        "device_total_bytes": int(total_memory),
    }


def _amdal_table(init_speedup: float, matcher_fraction: float) -> dict[str, object]:
    fractions = (0.10, 0.25, 0.50, 0.75, 1.00)
    epoch = {
        f"{fraction:.2f}": 1.0 / ((1.0 - fraction) + fraction / init_speedup)
        for fraction in fractions
    }
    matcher_zero_limit = 1.0 / max(1e-12, 1.0 - matcher_fraction)
    return {
        "measured_full_init_speedup": init_speedup,
        "measured_baseline_matcher_fraction_of_cached_init": matcher_fraction,
        "cached_init_speedup_if_matcher_were_free": matcher_zero_limit,
        "complete_epoch_speedup_by_init_wall_fraction": epoch,
        "formula": "1 / ((1 - init_fraction) + init_fraction / init_speedup)",
    }


def _launchers() -> dict[str, str]:
    python = REPO_ROOT.parent.parent / "miniconda3" / "envs" / "dexonomy-gpu" / "bin" / "python"
    tool = REPO_ROOT / "tools" / "accel_lab" / "init_object_superbatch_gate.py"
    base = (
        "srun --jobid=62495 --overlap --exact -w crane5 -N1 -n1 "
        "--cpus-per-task=12 --mem=160G --gres=gpu:1 "
        "bash -lc '"
    )
    return {
        "first_scan_b20_b40": (
            f"{base}{python} {tool} --output-root "
            f"{ALLOWED_OUTPUT_ROOT}/init_object_batch_b20_b40_job62495_runtime_r1 "
            "--scenes 40 --workers 12 --candidate-batches 20 40'"
        ),
        "conditional_b80_fresh": (
            f"{base}{python} {tool} --output-root "
            f"{ALLOWED_OUTPUT_ROOT}/init_object_batch_b80_job62495_runtime_r1 "
            "--scenes 80 --workers 12 --candidate-batches 80'"
        ),
    }


def _run_static(args: argparse.Namespace) -> int:
    output_root = _validate_output_root(args.output_root)
    output_root.mkdir(parents=True, exist_ok=False)
    static = _static_source_audit()
    cpu = _cpu_smoke()
    report = {
        "status": "static_pass" if static["passed"] and cpu["passed"] else "static_fail",
        "kind": "dexonomy_init_object_superbatch_static_gate",
        "static_source_audit": static,
        "cpu_smoke": cpu,
        "recommended_launchers_not_executed": _launchers(),
        "estimated_one_gpu_wall": {
            "first_40_scene_scan": "4-8 minutes",
            "conditional_80_scene_B80": "5-10 minutes",
            "basis": (
                "r9 warm matcher ~2.745 s for 4 families x 8 scenes, plus "
                "one object-cache build, full checkpoint/output audit and A/B/B/A timings"
            ),
        },
    }
    _write_json_create(output_root / "report.json", report)
    return 0 if report["status"] == "static_pass" else 2


def run(args: argparse.Namespace) -> int:
    if args.static_only:
        return _run_static(args)
    output_root = _validate_output_root(args.output_root)
    if args.scenes % CANONICAL_B or args.scenes < 20 or args.scenes > 80:
        raise ValueError("runtime scenes must be a B10 multiple in [20,80]")
    candidates = tuple(args.candidate_batches)
    if not candidates or tuple(sorted(set(candidates))) != candidates:
        raise ValueError("candidate batches must be unique and ascending")
    if any(value not in (20, 40, 80) for value in candidates):
        raise ValueError("candidate batches are limited to B20/B40/B80")
    if any(value > args.scenes or args.scenes % value for value in candidates):
        raise ValueError("every candidate B must divide the selected scene count")
    if args.workers < 1 or args.workers > 30:
        raise ValueError("workers must stay in 1..30")

    gpu = _assert_gpu(args.expected_gpu_uuid)
    init_tmpl = (
        REPO_ROOT / "assets" / "hand" / "sharpa" / "init_tmpl" / f"{args.family}.npy"
    )
    if not init_tmpl.is_file():
        raise ValueError(f"unknown Sharpa template {args.family}")
    protected_paths = [
        init_tmpl,
        REPO_ROOT / "dexonomy" / "op" / "gen_init.py",
        REPO_ROOT / "dexonomy" / "data" / "obj_loader.py",
        REPO_ROOT / "dexonomy" / "data" / "hand_loader.py",
    ]
    protected_before = {str(path): _sha256_file(path) for path in protected_paths}

    output_root.mkdir(parents=True, exist_ok=False)
    _write_json_create(output_root / "environment.json", _environment_report(args))
    report: dict[str, Any] = {
        "status": "running",
        "kind": "dexonomy_init_object_superbatch_exact_gate",
        "family": args.family,
        "scenes": args.scenes,
        "canonical_object_batch": CANONICAL_B,
        "candidates": list(candidates),
        "h": OFFICIAL_H,
        "opt_steps": OFFICIAL_OPT_STEPS,
        "gpu": gpu,
        "static_source_audit": _static_source_audit(),
        "variants": {},
        "gates": {},
        "timing_order": [],
    }
    try:
        if not report["static_source_audit"]["passed"]:
            raise RuntimeError("production source contract changed; static gate failed")
        prod = _import_production()
        cfg = _base_cfg(
            scenes=args.scenes,
            workers=args.workers,
            seed=args.seed,
            output_root=output_root,
        )
        cfg.tmpl_name = args.family
        if int(cfg.op.object.batch_size) != CANONICAL_B:
            raise RuntimeError("semantic object batch is no longer B10")
        if int(cfg.op.matcher.opt_step) != OFFICIAL_OPT_STEPS:
            raise RuntimeError("matcher opt_step is no longer exactly 100")

        cache_book = StageBook()
        with _variant_telemetry("object_cache", output_root) as telemetry:
            blocks, object_fingerprints = _load_object_cache(cfg, prod, cache_book)
        telemetry["stages"] = cache_book.summary()
        telemetry["fingerprints"] = object_fingerprints
        report["variants"]["object_cache"] = telemetry
        expected_blocks = args.scenes // CANONICAL_B
        if len(blocks) != expected_blocks:
            raise RuntimeError(f"object block count {len(blocks)} != {expected_blocks}")
        if any(_block_size(block) != CANONICAL_B for block in blocks):
            raise RuntimeError("all selected real object blocks must be full B10")

        loader = _new_template_loader(cfg, args.family, prod)
        template_blocks = []
        sample_keys = []
        try:
            for block in blocks:
                key = _family_sample_key(cfg, args.family, block, prod)
                sample = loader.get_batched_data(
                    block["rot_o2c_init"].shape[:2], "cpu", sample_key=key
                )
                if tuple(sample["hand_cpn_c"].shape[:2]) != (
                    CANONICAL_B,
                    OFFICIAL_H,
                ):
                    raise RuntimeError("template sample is not exact B10x8192")
                sample_keys.append(key)
                template_blocks.append(sample)
            actual_template_count = int(loader.template_loaded_count)
        finally:
            loader.stop()
        report["sample"] = {
            "sample_keys": sample_keys,
            "object_fingerprints": object_fingerprints,
            "template_fingerprints": [
                _mapping_fingerprint(sample) for sample in template_blocks
            ],
            "template_loaded_count": actual_template_count,
        }
        rng_gates = {}
        for candidate in candidates:
            group_blocks = candidate // CANONICAL_B
            first_blocks = blocks[:group_blocks]
            merged_paths = [
                str(path) for block in first_blocks for path in block["scene_path"]
            ]
            merged_key = prod["_init_sample_key"](
                int(cfg.op.epoch_offset), args.family, merged_paths
            )
            rng_gates[f"b{candidate}"] = _rng_partition_audit(
                seed=int(cfg.tmpl_snapshot_seed),
                original_keys=sample_keys[:group_blocks],
                merged_key=merged_key,
            )
        report["gates"]["rng_partition"] = {
            "passed": all(gate["passed"] for gate in rng_gates.values()),
            "candidates": rng_gates,
        }
        if not report["gates"]["rng_partition"]["passed"]:
            raise RuntimeError("failed to prove merged sample_key differs")

        runner = PipelineRunner(
            cfg=cfg,
            family=args.family,
            blocks=blocks,
            template_blocks=template_blocks,
            sample_keys=sample_keys,
            prod=prod,
        )

        # Warm every selected mesh, matcher path and filter kernel.  This also
        # removes the one-time 20-30 s Warp/JIT compilation seen in r9.
        report["timing_order"].append("warmup_b10_all_scenes")
        with _variant_telemetry("warmup_b10", output_root) as warm_telemetry:
            warm, warm_sink, _ = runner.execute(
                object_batch=CANONICAL_B, audited=False, capture=False
            )
        warm_telemetry["result"] = warm
        report["variants"]["warmup_b10"] = warm_telemetry
        del warm_sink

        report["timing_order"].append("audit_baseline_b10")
        with _variant_telemetry("audit_baseline_b10", output_root) as audit_telemetry:
            audit_base, baseline_sink, baseline_checkpoints = runner.execute(
                object_batch=CANONICAL_B, audited=True, capture=True
            )
        audit_telemetry["result"] = audit_base
        audit_telemetry["checkpoint_identity"] = _checkpoint_identity(
            baseline_checkpoints
        )
        report["variants"]["audit_baseline_b10"] = audit_telemetry

        audit_pass = {}
        memory_preflights = {}
        for candidate in candidates:
            memory = _memory_preflight(
                baseline_peak=int(audit_base["peak_allocated_bytes"]),
                candidate_batch=candidate,
                total_memory=int(gpu["total_memory_bytes"]),
            )
            memory_preflights[f"b{candidate}"] = memory
            if not memory["passed"]:
                audit_pass[candidate] = False
                report["variants"][f"audit_b{candidate}"] = {
                    "status": "memory_preflight_fail_closed"
                }
                continue
            report["timing_order"].append(f"audit_b{candidate}")
            try:
                with _variant_telemetry(
                    f"audit_b{candidate}", output_root
                ) as candidate_telemetry:
                    candidate_result, candidate_sink, checkpoints = runner.execute(
                        object_batch=candidate, audited=True, capture=True
                    )
            except (torch.OutOfMemoryError, RuntimeError) as exc:
                if "out of memory" not in str(exc).lower():
                    raise
                torch.cuda.empty_cache()
                audit_pass[candidate] = False
                report["variants"][f"audit_b{candidate}"] = {
                    "status": "runtime_oom_fail_closed",
                    "error": str(exc),
                }
                continue
            payload_gate = _compare_payload_records(
                baseline_sink.records, candidate_sink.records
            )
            checkpoint_gate = _compare_checkpoints(
                baseline_checkpoints, checkpoints
            )
            candidate_telemetry["result"] = candidate_result
            candidate_telemetry["payload_exact"] = payload_gate
            candidate_telemetry["matcher_checkpoint_exact"] = checkpoint_gate
            report["variants"][f"audit_b{candidate}"] = candidate_telemetry
            audit_pass[candidate] = bool(
                payload_gate["passed"] and checkpoint_gate["passed"]
            )
            del candidate_sink, checkpoints
        report["gates"]["memory_preflight"] = {
            "passed": all(value["passed"] for value in memory_preflights.values()),
            "candidates": memory_preflights,
        }
        report["gates"]["audit_exact"] = {
            "passed": all(audit_pass.values()),
            "candidates": {f"b{k}": v for k, v in audit_pass.items()},
        }

        # Timed production matcher A/B/B/A.  Each exact candidate is measured
        # twice and bracketed by two B10 runs.  Every timed output is also
        # compared with the audited full-output oracle.
        timed: dict[str, dict[str, Any]] = {}

        def timed_variant(name: str, batch: int) -> dict[str, Any]:
            report["timing_order"].append(name)
            with _variant_telemetry(name, output_root) as variant_telemetry:
                result, sink, _ = runner.execute(
                    object_batch=batch, audited=False, capture=False
                )
            variant_telemetry["result"] = result
            variant_telemetry["payload_exact"] = _compare_payload_records(
                baseline_sink.records, sink.records
            )
            if not variant_telemetry["payload_exact"]["passed"]:
                raise RuntimeError(f"timed variant {name} output changed")
            report["variants"][name] = variant_telemetry
            timed[name] = result
            return result

        previous_baseline_name = "timing_baseline_a"
        previous_baseline = timed_variant(previous_baseline_name, CANONICAL_B)
        timing_summary = {}
        for index, candidate in enumerate(candidates):
            if not audit_pass.get(candidate, False):
                timing_summary[f"b{candidate}"] = {
                    "status": "not_timed_exact_or_memory_gate_failed"
                }
                continue
            candidate_a = timed_variant(f"timing_b{candidate}_a", candidate)
            candidate_b = timed_variant(f"timing_b{candidate}_b", candidate)
            next_baseline_name = f"timing_baseline_{chr(ord('b') + index)}"
            next_baseline = timed_variant(next_baseline_name, CANONICAL_B)
            baseline_elapsed = statistics.mean(
                [
                    float(previous_baseline["elapsed_s"]),
                    float(next_baseline["elapsed_s"]),
                ]
            )
            candidate_elapsed = statistics.median(
                [float(candidate_a["elapsed_s"]), float(candidate_b["elapsed_s"])]
            )
            baseline_matcher = statistics.mean(
                [_matcher_seconds(previous_baseline), _matcher_seconds(next_baseline)]
            )
            candidate_matcher = statistics.median(
                [_matcher_seconds(candidate_a), _matcher_seconds(candidate_b)]
            )
            full_speedup = baseline_elapsed / candidate_elapsed
            matcher_speedup = baseline_matcher / candidate_matcher
            matcher_fraction = baseline_matcher / baseline_elapsed
            timing_summary[f"b{candidate}"] = {
                "status": "exact_timed",
                "baseline_bracket": [previous_baseline_name, next_baseline_name],
                "candidate_pair": [
                    f"timing_b{candidate}_a",
                    f"timing_b{candidate}_b",
                ],
                "baseline_bracket_mean_elapsed_s": baseline_elapsed,
                "candidate_median_elapsed_s": candidate_elapsed,
                "full_cached_init_speedup": full_speedup,
                "baseline_bracket_mean_matcher_s": baseline_matcher,
                "candidate_median_matcher_s": candidate_matcher,
                "matcher_speedup": matcher_speedup,
                "candidate_peak_allocated_bytes": max(
                    int(candidate_a["peak_allocated_bytes"]),
                    int(candidate_b["peak_allocated_bytes"]),
                ),
                "amdal": _amdal_table(full_speedup, matcher_fraction),
                "promotion": bool(full_speedup > 1.02 and matcher_speedup > 1.02),
            }
            previous_baseline_name = next_baseline_name
            previous_baseline = next_baseline
        report["timings"] = timing_summary

        object_after = [_object_block_fingerprint(block) for block in blocks]
        template_after = [_mapping_fingerprint(sample) for sample in template_blocks]
        protected_after = {str(path): _sha256_file(path) for path in protected_paths}
        invariants = {
            "object_cache_immutable": object_after == object_fingerprints,
            "template_samples_immutable": template_after
            == report["sample"]["template_fingerprints"],
            "production_and_original_template_immutable": protected_after
            == protected_before,
            "gpu_uuid_still_expected": _normal_uuid(
                torch.cuda.get_device_properties(0).uuid
            )
            == _normal_uuid(args.expected_gpu_uuid),
        }
        report["gates"]["invariants"] = {
            "passed": all(invariants.values()),
            **invariants,
        }
        report["protected_sha256_before"] = protected_before
        report["protected_sha256_after"] = protected_after
        report["status"] = (
            "scientific_complete"
            if all(invariants.values())
            else "no_go_invariant_failure"
        )
        return 0 if report["status"] == "scientific_complete" else 4
    except BaseException as exc:
        report["status"] = "error"
        report["error"] = {
            "type": type(exc).__name__,
            "message": str(exc),
            "traceback": traceback.format_exc(),
        }
        raise
    finally:
        _write_json_create(output_root / "report.json", report)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--static-only", action="store_true")
    parser.add_argument("--family", default=DEFAULT_FAMILY)
    parser.add_argument("--scenes", type=int, default=40)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--seed", type=int, default=12)
    parser.add_argument(
        "--candidate-batches", nargs="+", type=int, default=(20, 40)
    )
    parser.add_argument("--expected-gpu-uuid", default=DEFAULT_GPU_UUID)
    return parser


def main() -> int:
    args = _parser().parse_args()
    args.output_root = args.output_root.resolve()
    args.candidate_batches = tuple(args.candidate_batches)
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
