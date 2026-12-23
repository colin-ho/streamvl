# StreamVL confirmation on Modal

Follow the [rented GPU guidelines](GPU_RUNS.md) for each run.

Use the eventual profile (workspace eventual-inc) and dev-colin. Check the
profile and running apps before launching. Use one writer per volume.
The wrapper requires the Modal CLI on PATH (tested locally with 1.7.1).

```sh
modal profile list
modal app list --profile eventual --env dev-colin
./launch_confirmation.sh --full
```

Omit --full to run baseline validation only. The launcher uses a single
[detached Modal call](https://modal.com/docs/guide/apps). Stay connected until
the remote pipeline prints "Preparing" and record the app ID. After submission
Modal handles CPU preparation and the H100 handoff, even if the CLI disconnects.
A staging error prevents GPU allocation. A baseline mismatch stops the run
before confirmation. Each GPU call uses a fresh container and a six-hour
timeout. This is not a total spending limit across interruptions. The small
CPU coordinator for new runs uses Modal's non-preemptible mode (3× CPU
and memory rates for this coordinator only). The GPU remains preemptible.

Check progress every five minutes while active. Local monitoring requires
an awake, connected client. If progress stops for ten minutes, inspect the
stage and volume before retrying. Never start another copy while one is active.

```sh
modal app logs --profile eventual --env dev-colin APP_ID --tail 20
modal volume ls --profile eventual --env dev-colin streamvl-confirmation-v1 /results
```

The image builds the frozen uv environment before mounting source files.
The persistent volume stores datasets, the Hugging Face cache and results.
CPU preparation verifies annotation hashes and skips complete video sets.
GPU evaluation uses the model cache offline. Rerun the same clean commit
to reuse its per-video checkpoints. Confirm the output JSONL files end
on complete records after an interruption. Preserve the original data
before repairing a partial record. Never combine different source revisions.
Storage persists after compute stops.

## Recovering a staged run

After checking that no previous worker remains and the dataset and weights
are fully staged, use the original results directory's commit ID.

```sh
./launch_confirmation.sh --resume c008e968008029e27af401e3c5d3703772aa5db7 --full
```

This path submits the H100 function directly, bypassing the CPU coordinator.
Wait for the remote H100 log before disconnecting. The launcher checks the
evaluator, model code, lockfile and data index against the original revision.
The original revision remains the result identity. Record the launcher revision
and Modal app ID separately. Keep the original parity checks.

On every attempt the confirmation checkpoint is checked in sorted video order.
Each complete video needs one stream record and the expected answers per policy.
An incomplete final video is backed up and replayed. Duplicate records, invalid
interior rows and mismatched revisions halt recovery. The launcher commits the
volume on video progress. Background persistence can lag an abrupt interruption.
Never run two launchers against the same results directory.
