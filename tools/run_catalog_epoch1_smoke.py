#!/usr/bin/env python3
"""Run one real n_cfg=1 Epoch 1 through init, ADMM, eval, and catalog publish."""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

try:
    from tools import run_epoch_pipeline as runner
    from tools import run_epoch_pipeline_family_shard as family_shard
except ModuleNotFoundError as exc:
    if exc.name != "tools":
        raise
    import run_epoch_pipeline as runner  # type: ignore[no-redef]
    import run_epoch_pipeline_family_shard as family_shard  # type: ignore[no-redef]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-root", required=True)
    parser.add_argument("--source-family-root", required=True)
    parser.add_argument("--family", required=True, type=int)
    parser.add_argument("--gpus", default="0")
    parser.add_argument("--init-workers", type=int, default=8)
    parser.add_argument("--eval-workers", type=int, default=8)
    parser.add_argument("--processes-per-gpu", type=int, default=8)
    parser.add_argument(
        "--repo", default=str(Path(__file__).resolve().parents[1])
    )
    parser.add_argument(
        "--dexrun",
        default="~/miniconda3/envs/dexonomy-gpu/bin/dexrun",
    )
    return parser.parse_args()


def main() -> int:
    cli = parse_args()
    repo = Path(cli.repo).expanduser().resolve()
    work_root = Path(cli.work_root).expanduser().resolve()
    source_root = Path(cli.source_family_root).expanduser().resolve()
    resume = work_root.exists()
    runner_argv = [
        "--run-root",
        str(work_root),
        "--n-cfg",
        "0",
        "--gpus",
        cli.gpus,
        "--stage-mode",
        "barrier_all_gpus",
        "--repo",
        str(repo),
        "--dexrun",
        cli.dexrun,
        "--init-workers",
        str(cli.init_workers),
        "--eval-workers",
        str(cli.eval_workers),
        "--processes-per-grasp-gpu",
        str(cli.processes_per_gpu),
        "--bootstrap-epoch0-family-root",
        str(source_root),
    ]
    if resume:
        runner_argv.append("--resume")
    args = runner.parse_args(runner_argv)

    started = time.time()
    run_root, records = family_shard.prepare_family_shard(
        args,
        selected_ids=(cli.family,),
        campaign_root_raw=None,
    )
    selected = [record for record in records if bool(record["selected"])]
    if len(selected) != 1:
        raise runner.PipelineError("smoke must select exactly one family")

    # The imported source must retain its full-production n_cfg=0 identity.
    # Only this isolated post-bootstrap stage is reduced to one scene config.
    args.n_cfg = 1
    template_dir = runner._resolve_from(repo, args.template_dir)
    expected_hashes = runner._template_hashes(template_dir)
    template_names = [Path(name).stem for name in sorted(expected_hashes)]
    environment = os.environ.copy()
    environment.update(
        {
            "PYTHONUNBUFFERED": "1",
            "PYTHONNOUSERSITE": "1",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
        }
    )
    catalog0 = runner._catalog_for_init(run_root, 1)
    if catalog0 is None:
        raise runner.PipelineError("bootstrap did not publish catalog Epoch 0")
    runner._run_barrier_epoch(
        args=args,
        dexrun=runner._resolve_executable(args.dexrun),
        repo=repo,
        run_root=run_root,
        epoch_id=1,
        template_names=template_names,
        environment=environment,
        template_dir=template_dir,
        expected_template_hashes=expected_hashes,
        template_catalog_path=catalog0,
    )
    catalog1 = runner._publish_epoch_catalog(run_root, 1)
    runner._atomic_json(
        run_root / "catalog-epoch1-smoke-result.json",
        {
            "status": "completed",
            "family": cli.family,
            "template": selected[0]["name"],
            "n_cfg": 1,
            "admm_steps": 100,
            "catalog0": runner._validate_catalog(catalog0, expected_epoch=0),
            "catalog1": catalog1,
            "elapsed_seconds": time.time() - started,
        },
    )
    print(
        f"Catalog Epoch 1 smoke complete for {selected[0]['name']}: "
        f"delta={catalog1['delta_record_count']} total={catalog1['total_record_count']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
