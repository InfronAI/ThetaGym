# ThetaGym · Learning when to intervene during neural network training

Technical report · Version 1.0 · Public research release

## Question

Can we compare training decisions cheaply while preserving the consequences of each action? Ordinary logs only show what the original controller did. A fresh run for every policy is expensive. ThetaGym stores alternative outcomes from shared training checkpoints and provides the same interface for replay and live training.

## Construction

We used the [CIFAR-10 training split](https://huggingface.co/datasets/uoft-cs/cifar10), with 45,833 images for updates and 4,167 reserved for validation. Each MLP receives 4,704 initial updates, six stages of 64 updates and a tail of 32. For each seed we recorded a healthy trajectory and a matched trajectory with one or more disturbances. Eight seed pairs form the training split and six separate pairs form development.

Each tree stores 81 decision states and 487 terminal action paths. Inspecting weights changes visibility without branching the physical model. After two interventions, the model finishes without further decisions. The observation excludes the disturbance labels.

## Checks and results

The replay tests visit all 13,636 terminal paths. We also reran development index 1 on CPU with actions inspect, keep, undo, inspect and halve learning rate. Its observations and terminal accuracy of 49.268% matched replay on the reference machine. One live comparison gives limited evidence of numerical reproducibility across machines.

| Development policy | Validation accuracy | Healthy intervention rate |
| --- | ---: | ---: |
| Always keep | 46.256% | 0% |
| Fixed inspections and rollback | 49.012% | 0% |
| PPO tutorial, one seed | 51.962% | 100% |

The fixed rule inspects stages two and five and rolls back on a loss spike or large parameter movement. PPO trained for 4,096 steps with seed 801 and a terminal accuracy reward. It achieved a higher average but changed all six healthy runs. The comparison illustrates why accuracy and intervention rate should be reported together.

## Limitations

The small public trees can be memorized. These results describe six development pairs, with no claim of generalization to other architectures. Use hidden schedules and additional model families for a confirmatory study. The [evaluation guide](environment.md) describes the replay, PPO and live checks. This technical report has not undergone independent peer review.
