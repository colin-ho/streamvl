# Rented and spot GPU runs

Apply these defaults across providers. Use the experiment plan for scientific
criteria and the provider runbook for commands. A checklist item is a goal
until its behavior has been verified on that backend.

## Before allocating a GPU

- Check the account, environment, active jobs and existing checkpoints. Use
  one writer per output shard. Reconnect to a running job after a disconnect.
- Estimate total spend including preparation, retries, idle time, disks and
  egress. Record the authorized budget, hourly rate, concurrency limit and
  deadline. Count credits as spend. Disable unrequested paid fallback and
  auto-refill. Prefer provider-side caps. If unavailable, budget conservatively
  and set server-side timeouts that leave headroom for cleanup.
- Choose spot only if the job can resume and the discount covers likely
  restart costs. Use stable capacity for timing comparisons. Record the
  actual GPU model and sharing mode, including provider substitutions.
- Build pinned dependencies in cached image layers before adding frequently
  edited code. Stage weights and data on CPU. Verify revisions, checksums,
  available RAM, shared memory and disk. Keep caches close to compute.
- Use scoped, short-lived credentials and private storage. Keep secrets out
  of images, Git, logs and checkpoints. Check data permissions before upload.

## Launch and monitor

- Submit the whole workflow remotely in detached mode, including stage
  transitions. Verify remote acceptance and save the job ID, dashboard URL,
  commit, command, configuration, seeds and output location.
- Start with one worker. Smoke-test a representative input and a long input
  when feasible. Check baseline parity, memory headroom, throughput and
  projected cost before scaling. Keep warm-up separate from timed samples.
- Persist progress and diagnostics outside the worker. Alert on exceptions,
  preemption, missed heartbeats, stalled progress, low GPU utilization during
  compute, memory pressure and approaching cost limits. Prefer provider-side
  alerts that survive a sleeping laptop. Record any monitoring gaps.
- Check at startup and stage transitions, then every five minutes by default.
  Investigate two missed progress intervals against expected work duration.
  A quiet log alone is insufficient reason to launch a replacement.

## Recover safely

- Write resumable, independently verifiable units to persistent storage.
  Start with a checkpoint per video or every five minutes for long units.
  Tune cadence to bound lost work. Assume a spot worker can disappear
  without warning. Test interruption and restart on a small sample.
- Publish complete records atomically or mark them complete after validation.
  Preserve partial output separately. Resume only compatible runs. Check
  input IDs, model and code revisions, configuration, seeds and hardware.
- Verify the original worker is gone before reassigning work. Retry transient
  errors with backoff, at most twice by default within the original budget.
  Stop on repeated failures, OOM, invalid data or baseline mismatch. Preserve
  logs and diagnose before changing the experiment.

## Finish and release

- Persist outputs and logs before releasing ephemeral storage. Release the
  GPU immediately once durable writes are verified, including on failure.
  Run aggregation and report generation on CPU when practical.
- Verify expected IDs, counts, policies, duplicates and completeness. Save
  the run manifest and report off the worker. Keep failed runs distinguishable
  from successful results.
- Verify the provider shows no remaining billable compute for the run.
  Stop its monitors. Review persistent storage costs and retain useful caches.
  Report elapsed time, actual or estimated spend, retries and any lost work.
