#!/usr/bin/env python3
"""Validate a real Sharpa catalog as a complete contiguous runtime bank."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from dexonomy.data.hand_loader import HandTemplateLoader
from dexonomy.sim import HandCfg, MuJoCo_VisEnv
from dexonomy.util.template_catalog import TemplateCatalogReader


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--catalog", required=True)
    parser.add_argument("--template-name", required=True)
    parser.add_argument("--expected-evolved", required=True, type=int)
    parser.add_argument(
        "--repo", default=str(Path(__file__).resolve().parents[1])
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--verify-records", type=int, default=64)
    parser.add_argument("--sample-rows", type=int, default=10)
    parser.add_argument("--sample-columns", type=int, default=8192)
    args = parser.parse_args()
    if args.expected_evolved < 0 or args.verify_records < 1:
        parser.error("counts must be positive (expected-evolved may be zero)")
    if args.sample_rows < 1 or args.sample_columns < 1:
        parser.error("sample dimensions must be positive")
    return args


def main() -> int:
    args = parse_args()
    repo = Path(args.repo).expanduser().resolve()
    catalog = Path(args.catalog).expanduser().resolve()
    hand_root = repo / "assets" / "hand" / "sharpa"
    init_dir = hand_root / "init_tmpl"
    xml_path = hand_root / "right.xml"
    skeleton_path = hand_root / "skeleton.yaml"
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA validation was requested but CUDA is unavailable")

    started = time.perf_counter()
    loader = HandTemplateLoader(
        xml_path=str(xml_path),
        skt_path=str(skeleton_path),
        tmpl_name=args.template_name,
        init_tmpl_dir=str(init_dir),
        new_tmpl_dir=None,
        max_data_buffer=1024,
        n_worker=1,
        deterministic_snapshot=True,
        deterministic_seed=12,
        template_catalog_path=str(catalog),
    )
    load_seconds = time.perf_counter() - started
    if loader.catalog_candidate_count != args.expected_evolved:
        raise RuntimeError(
            f"catalog count {loader.catalog_candidate_count} != "
            f"expected {args.expected_evolved}"
        )
    if loader.template_loaded_count != args.expected_evolved + 1:
        raise RuntimeError("full bank did not retain exactly one original template")

    bank_bytes = 0
    for key, bank in loader.catalog_bank.items():
        if not bank.is_contiguous():
            raise RuntimeError(f"runtime bank is not contiguous: {key}")
        if bank.is_floating_point() and not torch.isfinite(bank).all():
            raise RuntimeError(f"runtime bank contains NaN/Inf: {key}")
        bank_bytes += bank.numel() * bank.element_size()

    verify_count = min(args.verify_records, args.expected_evolved)
    verified_ids: list[int] = []
    if verify_count:
        verified_ids = sorted(
            set(
                int(value)
                for value in np.linspace(
                    0, args.expected_evolved - 1, num=verify_count, dtype=np.int64
                )
            )
        )
        vis_env = MuJoCo_VisEnv(hand_cfg=HandCfg(xml_path=str(xml_path)))
        with TemplateCatalogReader(catalog) as reader:
            for global_id in verified_ids:
                ref = reader.get_ref(global_id)
                direct = loader._prepare_hand_data(
                    vis_env,
                    reader.load_dict(ref),
                    source_path=f"direct::{ref.logical_path}",
                    deterministic_key=f"snapshot/{ref.logical_path}",
                )
                for key, bank in loader.catalog_bank.items():
                    expected = direct[key]
                    expected_tensor = (
                        torch.from_numpy(expected)
                        if isinstance(expected, np.ndarray)
                        else torch.as_tensor(expected)
                    )
                    if not torch.equal(bank[global_id + 1], expected_tensor):
                        raise RuntimeError(
                            f"runtime preprocessing differs at ID {global_id}, field {key}"
                        )

    sample_key = "full-catalog-real-device-validation-v1"
    sample_shape = torch.Size([args.sample_rows, args.sample_columns])
    seed = int.from_bytes(
        loader._stable_digest("sample", sample_key)[:8], byteorder="big"
    )
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    sampled_ids = torch.randint(
        0,
        loader.template_loaded_count,
        sample_shape,
        generator=generator,
    )
    if loader.template_loaded_count > 1024 and int(sampled_ids.max()) <= 1023:
        raise RuntimeError("validation sample did not exercise IDs beyond the old 1024 cap")

    gather_started = time.perf_counter()
    first = loader.get_batched_data(sample_shape, device, sample_key=sample_key)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    gather_seconds = time.perf_counter() - gather_started
    second = loader.get_batched_data(sample_shape, device, sample_key=sample_key)
    for key, value in first.items():
        if isinstance(value, torch.Tensor) and not torch.equal(value, second[key]):
            raise RuntimeError(f"deterministic full-bank replay differs: {key}")

    result = {
        "catalog": str(catalog),
        "template": args.template_name,
        "evolved_templates": args.expected_evolved,
        "templates_with_original": loader.template_loaded_count,
        "bank_bytes": bank_bytes,
        "bank_mib": bank_bytes / 1024**2,
        "catalog_load_seconds": load_seconds,
        "verified_record_count": len(verified_ids),
        "sample_shape": list(sample_shape),
        "sampled_id_min": int(sampled_ids.min()),
        "sampled_id_max": int(sampled_ids.max()),
        "sampled_unique_ids": int(torch.unique(sampled_ids).numel()),
        "device": str(device),
        "device_gather_seconds": gather_seconds,
    }
    print(json.dumps(result, sort_keys=True))
    loader.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
