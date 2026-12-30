# ThetaGym

**Teach a policy when to intervene in neural network training.**

At six checkpoints, the agent sees how a classifier is learning. It can keep training, inspect weight changes, undo updates, adjust the optimizer, clip gradients, restore a checkpoint or stop. It has two inspections and two interventions per run.

![The agent observes training, can inspect the weights, and chooses an action. Each decision leads to a new state or a final validation reward.](https://raw.githubusercontent.com/InfronAI/ThetaGym/main/docs/principle.svg)

## Why train here?

The environment replays real training branches. You can try different actions from the same checkpoint on a CPU without retraining the network each time. A paired healthy run shows whether a policy changes training unnecessarily. Optional live mode runs the updates in PyTorch.

## Try one episode

From a checkout, run `python -m pip install .` with Python 3.11 or later.

```python
import gymnasium as gym
import thetagym

env = gym.make("ThetaGym/TrainControl-v0", split="dev")
obs, _ = env.reset(options={"index": 1})
obs, _, _, _, _ = env.step(2)  # Inspect weight changes.
while True:
    action = 1 if obs[11] > 0.05 else 0  # Undo a loss spike, otherwise keep.
    obs, reward, done, truncated, info = env.step(action)
    if done or truncated:
        print(f"Validation accuracy {reward:.2%}")
        break
env.close()
```

## How to verify a policy

Run `python examples/evaluate.py` to compare two policies on six development pairs. Report final validation accuracy and the share of healthy runs changed or stopped. Run `python -m unittest discover -s tests` to check the Gymnasium API and every recorded outcome.

[Environment guide](https://github.com/InfronAI/ThetaGym/blob/main/docs/environment.md) · [Study report](https://github.com/InfronAI/ThetaGym/blob/main/docs/study.md) · [Formal evaluation with ThetaBench](https://github.com/InfronAI/ThetaBench)
