# TrainControl-v0 reference

Register the environment by importing `thetagym` before calling `gym.make("ThetaGym/TrainControl-v0")`. Replay loads 16 training or 12 development trees. Each neighboring pair has the same initialization. The even index is healthy. Use `reset(seed=42)` for repeatable sampling, or `reset(options={"index": 1})` for a particular episode. Train on the training split and reserve development for evaluation.

## Observations

The agent receives a float32 vector with 36 values. Indexing starts at zero. Compute actions from the observation alone. The simulator stores future transitions internally so public replay is unsuitable for blind evaluation.

| Indices | Meaning |
| --- | --- |
| 0–4 | Stage, progress, inspections left, interventions left, inspection active |
| 5–10 | Normalized loss, accuracy, entropy, confidence, largest predicted class share and active feature share on a fixed probe |
| 11–16 | Change in each probe statistic over the last 16 updates |
| 17–18 | Learning rate and clipping flag |
| 19–22 | Body and head cosine similarities, then their relative L2 changes. Zero until inspected |
| 23–27 | MLP, CNN, pooling CNN, residual and transformer indicators |
| 28–32 | CIFAR-100 indicator, Adam, AdamW and SGD indicators, full horizon flag |
| 33–35 | Previous advancing action plus one, last intervention stage plus one, denied inspection count |

The extra architecture and optimizer indicators keep the same layout as the formal study. Public episodes use MLPs on CIFAR-10 with Adam or AdamW.

## Actions

| ID | Action | Effect |
| --- | --- | --- |
| 0 | keep | Accept the updates |
| 1 | undo | Undo 16 updates and restore optimizer state |
| 2 | inspect | Reveal the four weight measurements, then decide again |
| 3 | lower_lr | Halve the learning rate |
| 4 | reset_optimizer | Recreate the optimizer |
| 5 | clip | Enable clipping at a global gradient norm of 1 |
| 6 | restore | Roll back the full 64-update stage |
| 7 | stop | Evaluate immediately |

Inspection is allowed once per stage and twice per run. A denied request becomes keep. Undo, learning-rate changes, optimizer resets, clipping and restore consume an intervention. After two interventions, training finishes automatically. Undo and restore discard updates without replaying data. Stop also counts toward the healthy intervention rate.

Each nonterminal reward is zero. The terminal reward is the fraction of 4,167 validation images classified correctly. Terminal `info` includes the action path, inspections, interventions, executed updates, retained updates, saved updates and the count of correct predictions.

## Learn a policy

```bash
python -m pip install '.[rl]'
python examples/train_control.py
```

This short PPO tutorial optimizes accuracy alone. Inspect the healthy intervention rate separately. The [formal benchmark](https://github.com/InfronAI/ThetaBench) imposes a 10% limit.

## Run live training

Install `python -m pip install '.[live]'`. Download the pinned [CIFAR-10 training parquet](https://huggingface.co/datasets/uoft-cs/cifar10/resolve/0b2714987fa478483af9968de7c934580d0bb9a2/plain_text/train-00000-of-00001.parquet) and set `THETAGYM_CIFAR10` to its local path. The loader checks its SHA-256 digest. Then run `python examples/check_control.py` on CPU. Live results can vary across PyTorch versions and devices.

To create your own environment use `gym.make("ThetaGym/TrainControl-v0", split="dev", backend="live", device="cpu")`. Resetting starts a fresh training run. Public replay requires no image downloads.
