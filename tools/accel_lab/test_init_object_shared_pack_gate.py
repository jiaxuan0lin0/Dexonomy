#!/usr/bin/env python3
"""CPU contract tests for the shared deterministic object-pack gate."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import trimesh

from tools.accel_lab.init_exact_lab import _object_block_fingerprint
from tools.accel_lab.init_object_shared_pack_gate import (
    _encode_block,
    _logical_path,
    _projection,
    _read_sequence,
)
from tools.exact_npy_pack import create_bundle_from_raw_records


class SharedObjectPackTest(unittest.TestCase):
    @staticmethod
    def _block(offset: float) -> dict:
        mesh = trimesh.Trimesh(
            vertices=np.array(
                [[offset, 0.0, 0.0], [1.0 + offset, 0.0, 0.0], [offset, 1.0, 0.0]],
                dtype=np.float64,
            ),
            faces=np.array([[0, 1, 2]], dtype=np.int64),
            process=False,
        )
        # Force the same lazy mesh properties that the production fingerprint
        # and Warp collision loader consume before serializing the fixture.
        _ = mesh.face_normals, mesh.vertex_normals
        return {
            "scene_path": [f"scene-{offset}"],
            "scene_cfg": [{"scene_id": f"scene-{offset}"}],
            "col_plane": None,
            "col_mesh": [(f"mesh-{offset}", mesh)],
            "rot_o2c_init": torch.arange(9, dtype=torch.float32).reshape(1, 1, 3, 3),
            "trans_o2c_init": torch.tensor([[[offset, 2.0, 3.0]]], dtype=torch.float32),
        }

    def test_pack_roundtrip_and_aba(self) -> None:
        left = self._block(0.0)
        right = self._block(2.0)
        with tempfile.TemporaryDirectory(prefix="shared_object_pack_") as raw_root:
            bundle = Path(raw_root) / "objects.dxnp"
            create_bundle_from_raw_records(
                [
                    (_logical_path(0), _encode_block(left)),
                    (_logical_path(1), _encode_block(right)),
                ],
                bundle,
            )
            restored, _elapsed, summary = _read_sequence(
                bundle,
                (_logical_path(0), _logical_path(1), _logical_path(0)),
            )
        self.assertEqual(summary["record_count"], 2)
        self.assertEqual(
            [_object_block_fingerprint(value) for value in restored],
            [
                _object_block_fingerprint(left),
                _object_block_fingerprint(right),
                _object_block_fingerprint(left),
            ],
        )

    def test_projection_includes_one_build(self) -> None:
        result = _projection(
            direct_s=10.0,
            build_and_publish_s=12.0,
            packed_consume_s=1.0,
        )
        self.assertAlmostEqual(
            result["rows"]["4"]["object_preparation_speedup"], 40.0 / 16.0
        )
        self.assertAlmostEqual(
            result["rows"]["33"]["object_preparation_speedup"], 330.0 / 45.0
        )

    def test_logical_paths_are_stable_and_distinct(self) -> None:
        self.assertEqual(_logical_path(0), "epoch-000/block-000000.npy")
        self.assertEqual(_logical_path(17), "epoch-000/block-000017.npy")
        self.assertNotEqual(_logical_path(0), _logical_path(1))


if __name__ == "__main__":
    unittest.main()
