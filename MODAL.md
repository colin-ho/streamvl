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
before confirmation. The GPU function has a six-hour timeout and a two-second
idle window. These are per-container settings, not an account spending limit.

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
