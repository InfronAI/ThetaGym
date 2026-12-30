# Diagnose-v0 reference

Import `thetagym` to register `ThetaGym/Diagnose-v0`. The earlier [TrainControl-v0](control.md) keeps its original 36-value interface and 5,120-update horizon. Use Diagnose for new experiments.

## Try a policy

This example inspects the first two checkpoints. It resets the optimizer when the estimated update is large and continues training otherwise. The threshold is illustrative. The [evaluation example](../examples/evaluate.py) uses a different rule that rolls back recent updates.

```python
import gymnasium as gym
import thetagym

env = gym.make("ThetaGym/Diagnose-v0", split="dev")
obs, _ = env.reset(options={"index": 5})
while True:
    if obs[2] and not obs[4]:
        action = 2  # Inspect the model before choosing an action.
    else:
        action = 4 if obs[28] > 0.025 else 0  # Reset the optimizer or continue.
    obs, reward, done, truncated, info = env.step(action)
    if done or truncated:
        print(f"Validation accuracy {reward:.2%}")
        break
env.close()
```

## A training episode

Choose `split="train"` for fitting or `split="dev"` for evaluation. The public tasks cover 10 training pairs and 6 development pairs of CIFAR-10 MLPs trained with Adam or AdamW. Each pair starts with the same initialization. The even index is healthy. The next index has one or more disturbances. Use the index only for evaluation or sampling. A policy should see just the observation.

The model trains for 2,144 initial updates. Each of six stages adds 48 ordinary updates and 16 updates during which a fault can occur. A normal finish adds 32 more updates. Only the terminal reward is nonzero. It is the fraction of 4,167 validation examples classified correctly.

## The 40 float32 observations

| Indices | Values |
| --- | --- |
| 0–4 | Zero-based stage, progress, inspections remaining, changes remaining, inspection active |
| 5–10 | Normalized loss, accuracy, entropy, confidence, largest predicted class share and active feature share on a fixed 256-example probe |
| 11–16 | Change in those six values during the last 16 updates |
| 17–20 | Learning rate, clipping flag, log1p of the median and maximum gradient norms |
| 21–24 | Body and head cosine similarities, followed by body and head relative L2 changes |
| 25–28 | First moment cosine, log1p first moment norm ratio, log1p inverse second moment norm ratio, log1p step pressure |
| 29–32 | MLP, CNN, residual and transformer indicators |
| 33–35 | CIFAR-100 flag, Adam flag and AdamW flag |
| 36–39 | Previous advancing action plus one, last change stage plus one, inspections refused, changes used |

Indices 21–28 are zero until inspected. Channels are aligned before comparison. Step pressure measures the root mean square of the learning rate times the first moment divided by the square root of the second moment plus epsilon. It estimates the size of a possible update.

## Actions

| ID | Action | Consequence |
| --- | --- | --- |
| 0 | keep | Continue training |
| 1 | undo | Restore the model and optimizer from 16 updates ago |
| 2 | inspect | Spend a credit and reveal eight values at the current stage |
| 3 | lower_lr | Divide the learning rate by eight, down to 0.00001 |
| 4 | reset_optimizer | Clear the optimizer state while retaining weights |
| 5 | clip | Enable gradient clipping |
| 6 | restore | Restore the start of the 64-update stage |
| 7 | stop | End training and score immediately |

Two inspections are available by default. A repeated or over-budget request counts as keep. Actions 1 and 3–6 consume one intervention. After two interventions, the remaining training runs automatically. Undo and restore discard updates without repeating the batches. Changing or stopping a healthy run counts against the health constraint. Inspections alone do not count.

## Train and check

Install `python -m pip install '.[rl]'` and run `python examples/train.py` for a short PPO tutorial. The policy optimizes validation accuracy. Report its healthy intervention rate separately.

For live updates install `python -m pip install '.[live]'`. Set `THETAGYM_CIFAR10` to the local path of the [pinned training parquet](https://huggingface.co/datasets/uoft-cs/cifar10/resolve/0b2714987fa478483af9968de7c934580d0bb9a2/plain_text/train-00000-of-00001.parquet). Run `python examples/check_live.py` to compare a complete live episode against replay. The loader validates the file digest. Floating-point results can vary across devices or PyTorch releases.

For OpenEnv and Prime Intellect, see [hosted environments](integrations.md).
