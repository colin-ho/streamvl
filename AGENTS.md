# StreamVL

Read [ROADMAP.md](ROADMAP.md) and the active experiment's analysis plan before
starting work. Follow the agreed sequence. Continue routine implementation,
testing and profiling within the current step.

If new evidence challenges the plan, record the finding, its source, the
assumption it changes and the smallest proposed adjustment. Bring it to the
user for a decision before changing direction. Keep existing evaluation
splits and predeclared analyses intact. Follow explicit user updates.

For any rented, serverless or spot GPU run, follow [GPU_RUNS.md](GPU_RUNS.md).
Check for an existing run before launching or retrying. Record the remote
job ID, cost limits, monitoring method and recovery point. Verify shutdown
and result integrity before reporting completion.
