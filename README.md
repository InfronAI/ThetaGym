# ThetaGym

**When should an agent step in during training?** In this Gymnasium environment, your agent monitors an image classifier and tries to fix training failures without disrupting healthy runs.

[Try it on Hugging Face](https://huggingface.co/spaces/InfronAI/ThetaGym) · [Use Prime Intellect](https://app.primeintellect.ai/dashboard/environments/infron-ai/thetagym-diagnose)

[![At each checkpoint the agent reads training signals, optionally inspects the model, then continues, intervenes or stops. The final reward is validation accuracy.](https://cdn.jsdelivr.net/gh/InfronAI/ThetaGym@v1.1.0/docs/principle.svg)](docs/principle.svg)

## What the agent does

At six checkpoints, choose whether to continue, undo recent updates, adjust training or stop. You have **two inspections and two interventions**. Inspecting reveals changes in the weights and the optimizer's memory of past gradients. A fault can hide there even when the loss looks normal.

## Why replay matters

What would have happened if you had left training alone? Replay the same checkpoint on a CPU and try a different action. Each disturbed run also has a healthy partner, so you can check whether your policy acts unnecessarily.

## Verify a policy

Run these commands from the repository root with Python 3.11 or later.

```bash
python -m pip install .
python examples/evaluate.py
```

The example compares two policies on six development pairs in `ThetaGym/Diagnose-v0`. The final reward is validation accuracy. Count healthy runs changed or stopped separately.

| Policy | Mean accuracy | Healthy runs changed or stopped |
| --- | ---: | ---: |
| Always continue | 34.99% | 0 of 6 |
| Roll back when a check flags a problem | 39.61% | 0 of 6 |

[Build a policy](docs/environment.md) · [Read the study](docs/study.md) · [See the formal benchmark](https://github.com/InfronAI/ThetaBench)
