# ThetaGym

**Learn when to intervene in neural network training.** A classifier can look healthy even when its optimizer is about to make a bad update. Can your policy catch the problem without disrupting a healthy run?

![At each stage the agent observes training signals, can inspect weights and optimizer state, and chooses an action. Final validation accuracy is the reward.](https://raw.githubusercontent.com/InfronAI/ThetaGym/main/docs/principle.svg)

[Try it on Hugging Face](https://huggingface.co/spaces/InfronAI/ThetaGym) · [Prime Intellect](https://app.primeintellect.ai/dashboard/environments/infron-ai/thetagym-diagnose)

## The task

At six checkpoints, choose whether to keep training, inspect the model, undo updates, adjust training or stop. You have two inspections and two interventions. An inspection reveals changes in the weights and in the optimizer's memory of past gradients.

**What makes this useful?** You can replay different decisions from the same checkpoint on a CPU. Each disturbed run has a healthy twin. Compare them to see whether your policy helps when needed and leaves healthy training alone.

## Try one run

In a checkout with Python 3.11 or later, run `python -m pip install .`.

```python
import gymnasium as gym
import thetagym

env = gym.make("ThetaGym/Diagnose-v0", split="dev")
obs, _ = env.reset(options={"index": 5})
while True:
    if obs[2] and not obs[4]:  # Inspect while credits remain.
        action = 2
    else:
        action = 4 if obs[28] > 0.025 else 0  # Reset or keep.
    obs, reward, done, truncated, info = env.step(action)
    if done or truncated:
        print(f"Validation accuracy {reward:.2%}")
        break
env.close()
```

## Verify a policy

Run `python examples/evaluate.py` to compare policies on six development pairs. Check validation accuracy and the fraction of healthy runs changed or stopped. Run `python -m unittest discover -s tests` to verify the interface and recorded outcomes.

[Environment guide](https://github.com/InfronAI/ThetaGym/blob/main/docs/environment.md) · [Study](https://github.com/InfronAI/ThetaGym/blob/main/docs/study.md) · [Formal benchmark](https://github.com/InfronAI/ThetaBench)
