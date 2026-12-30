# ThetaGym 1.1 · Diagnosing optimizer failures from paired training runs

Technical report · Public environment study

## Question

Could two runs show the same predictions and weight changes but need different decisions? Adam stores a running estimate of gradients and squared gradients. Corrupting those estimates can leave the current classifier intact and damage the next update. A useful test should distinguish a controller that spots this fault from one that rolls back every run.

## Design

We recorded training branches of CIFAR-10 MLPs after 2,144 common updates. Each of six stages has a decision point. Two inspections reveal aligned weight and moment changes. Two interventions allow the controller to change training. At most 2,560 updates are executed. For each seed, the clean and disturbed runs start identically.

There are 10 training pairs and 6 development pairs, with 81 decision states and 487 terminal paths per episode. We checked all 15,584 paths against the benchmark. On CPU, we repeated development runs 5 and 7 with real training. Observations and rewards matched replay for those trajectories. Disturbances that follow earlier faults can already differ from the clean twin, so the hidden-moment test compares the first fault only.

## Results

| Policy | Development accuracy | Healthy runs changed or stopped |
| --- | ---: | ---: |
| Always keep | 34.987% | 0 of 6 |
| Threshold rollback with two inspection opportunities | 39.607% | 0 of 6 |
| PPO tutorial, seed 801 | 48.668% | 6 of 6 |

The tutorial optimizes validation accuracy over 4,096 policy training steps. Every healthy run was affected. A policy selected on accuracy alone can therefore miss the intended constraint. Rerun the examples in the [guide](environment.md). Results from a single policy seed are illustrative.

## Limitations

The public data can be memorized and cover only small classifiers. A policy can exploit access to environment internals. The separate [ThetaBench study](https://github.com/InfronAI/ThetaBench/blob/main/docs/study.md) uses hidden schedules and additional architectures. The two releases use different horizons and disturbances. See the [1.0 study](study-1.0.md) for the original task.

This technical report has not undergone external peer review.
