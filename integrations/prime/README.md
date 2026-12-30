# ThetaGym Diagnose

Control an image classifier at six training checkpoints. Spend up to two inspections to detect hidden optimizer faults and up to two changes to correct them. The environment replays 32 public training trees locally. No model weights or hosted inference service are required for replay.

![Observe the training run and choose when to inspect weights and optimizer moments.](https://raw.githubusercontent.com/InfronAI/ThetaGym/main/docs/principle.svg)

## Verifiers v1

This package exports `ThetaTaskset` and `ThetaEnv`. Use the package ID `thetagym-diagnose` for the environment and taskset. The default development split contains six clean and disturbed pairs. Set the taskset split to `train` for ten training pairs.

Reply with one integer from 0 to 7 as described by the observation. The reward is final validation accuracy. An invalid or unfinished response scores zero. For each clean run, the zero-weight diagnostic `healthy_intervention` records whether training was changed or stopped. Evaluate this diagnostic over the clean members of the pairs.

To verify the package, run `python check.py` after installation. The test uses a scripted policy with no model calls. See the [environment guide](https://github.com/InfronAI/ThetaGym/blob/main/docs/environment.md) and [formal study](https://github.com/InfronAI/ThetaBench).
