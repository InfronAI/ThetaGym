"""Repeat one complete episode with actual training and compare the stored replay."""

import numpy as np
import torch
from thetagym import DiagnoseEnv

if __name__ == "__main__":
    torch.set_num_threads(1)
    live = DiagnoseEnv("dev", backend="live")
    replay = DiagnoseEnv("dev")
    try:
        for action in [None, 2, 0, 0, 2, 1, 0, 0, 0]:

            def run(env):
                return env.reset(options={"index": 5}) if action is None else env.step(action)

            x, *result = run(live)
            y, *reference = run(replay)
            np.testing.assert_allclose(x, y, atol=2e-6)
            if result != reference:
                raise ValueError(f"Transition differs at action {action}")
        print(f"Matched live and replay accuracy {result[0]:.3%}")
    finally:
        live.close()
        replay.close()
