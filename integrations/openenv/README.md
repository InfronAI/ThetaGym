---
title: ThetaGym
emoji: 📈
colorFrom: blue
colorTo: green
sdk: docker
app_port: 8000
base_path: /web
license: mit
tags:
  - openenv
  - reinforcement-learning
  - gymnasium
---

# ThetaGym · Diagnose

Can you catch an optimizer failure before the loss changes? Monitor six training stages, inspect twice and make up to two changes. Each episode replays a real CIFAR-10 training run.

![Observe, inspect weights and optimizer state, then choose an action.](https://raw.githubusercontent.com/InfronAI/ThetaGym/main/docs/principle.svg)

## Play

Reset to start. Enter a number in the choice field. Use 2 to inspect weights and optimizer moments. Choose 0 to continue, 1 to undo, 3 to lower the learning rate, 4 to reset the optimizer, 5 to enable clipping, 6 to restore the whole stage or 7 to stop.

## Check the result

The final reward is validation accuracy. Evaluate all 12 development runs with the same policy. Count how often it changes or stops the six healthy runs. The benchmark allows at most 10%.

[Observation guide](https://github.com/InfronAI/ThetaGym/blob/main/docs/environment.md) · [Source](https://github.com/InfronAI/ThetaGym) · [Study](https://infronai.github.io/ThetaBench/)
