"""Compare a fixed rollback policy with uninterrupted training."""

import gymnasium as gym
import numpy as np
import thetagym


def fixed(x):
    if x[0] in (1, 4) and x[2] > 0 and not x[4]:
        return 2
    return int(
        x[11] > 0.055
        or x[20] > 2.4
        or x[23] > 0.60
        or x[24] > 0.45
        or x[26] > 1.65
        or x[27] > 2.0
        or x[28] > 0.025
    )


def evaluate(policy, split="dev"):
    env = gym.make("ThetaGym/Diagnose-v0", split=split)
    accuracy, healthy, queries = [], [], []
    try:
        for index in range(12 if split == "dev" else 20):
            x, _ = env.reset(options={"index": index})
            while True:
                x, reward, done, truncated, info = env.step(policy(x))
                if done or truncated:
                    accuracy.append(reward)
                    queries.append(len(info["inspected"]))
                    if index % 2 == 0:
                        healthy.append(info["intervened"])
                    break
    finally:
        env.close()
    return np.mean(accuracy), np.mean(healthy), np.mean(queries)


if __name__ == "__main__":
    for name, policy in [("Keep", lambda _: 0), ("Fixed rollback", fixed)]:
        acc, health, queries = evaluate(policy)
        print(
            f"{name:16} accuracy {acc:.3%}   healthy interventions {health:.2%}   inspections {queries:.2f}"
        )
