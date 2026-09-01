# Eval fast-path lab

`eval_fastpath_bench.py` is a sidecar-only exactness benchmark. It never writes
to its production input, and it refuses output paths outside
`output/optimization/crane5_accel_lab`.

It normally selects at most 128 real grasp records using two cohorts. The lab
driver has a hard ceiling of 256 solely for a final, explicitly requested
amortized confirmation after the small matrix has selected its finalists:

- repeated records from a small set of scenes, to measure compiled-model reuse;
- one record from many scenes, to keep the worker sweep representative.

The first fresh-model run is the oracle. Every fresh and scene-cache worker
configuration is checked record-by-record for exact success, state trajectory,
control trajectory, scene identity, and input identity. Publication metadata is
then benchmarked with shell `ln -s`, Python `os.symlink`, and a compact manifest;
all three must describe exactly the same output-path-to-source mapping.

Scene-cache candidates may use `--cache-chunks full,2,3,5`. Each chunk compiles
one pristine scene and clones it for the records in that chunk, trading some
compile reuse for shorter dynamically scheduled tasks. `--cache-schedules
fifo,lpt` also compares ordinary dispatch with an offline fresh-cost LPT order;
the latter is a diagnostic upper bound for a future history-based cost model,
not a claim that production knows future runtimes.

For that final confirmation, `--fresh-workers 16 --candidate-plan
2:fifo:16,5:lpt:8` runs only the selected fresh oracle and two candidates rather
than taking another Cartesian-product sweep.

`--fresh-repeat-end 1` brackets the candidate block with a second fresh run.
This bounds cold-cache/order bias without overwriting the first result; every
execution receives a monotonically numbered result file.

The executable requires both `--expected-slurm-job-id` and `--expected-host`, so
it cannot accidentally be run on the login node. Use a new `--run-id` for every
attempt; existing results are never overwritten. A previous `selection.json`
may be passed with `--selection-manifest` to replay exactly the same inputs.

Example shape (the actual `srun` resource binding is coordinated separately):

```bash
python tools/accel_lab/eval_fastpath_bench.py \
  --expected-slurm-job-id JOB_ID \
  --expected-host crane5 \
  --run-id RUN_ID \
  --input-root output/production/RUN/families/FAMILY/epochs/epoch_00/grasp_data \
  --workers 15,30,45,60,84
```
