import unittest
import gymnasium as gym
import numpy as np
from gymnasium.utils.env_checker import check_env
from thetagym import DiagnoseEnv
from thetagym.diagnose.spec import histories, done, key


class DiagnoseTests(unittest.TestCase):
    def test_gymnasium(self):
        env = gym.make("ThetaGym/Diagnose-v0")
        check_env(env.unwrapped, skip_render_check=True)
        self.assertEqual(env.observation_space.shape, (40,))
        self.assertTrue(np.isfinite(env.observation_space.low).all())
        self.assertTrue(np.isfinite(env.observation_space.high).all())
        x, _ = env.reset(seed=8)
        self.assertFalse(x[21:29].any())
        self.assertTrue(env.step(2)[0][21:29].any())
        x, _, _, _, info = env.step(2)
        self.assertTrue(info["denied"])
        self.assertFalse(x[21:29].any())
        env.close()
        with self.assertRaises(ValueError):
            DiagnoseEnv(split="test")

    def test_hidden_moments(self):
        env = DiagnoseEnv("dev")
        examples = 0
        for i in range(1, 12, 2):
            c = env.tasks[i]
            if "moment" not in c["events"]:
                continue
            stage = c["events"].index("moment")
            # A prior disturbance changes the trajectory before the moment fault.
            if any(event != "ok" for event in c["events"][:stage]):
                continue
            snapshots = []
            for j in (i - 1, i):
                env.reset(options={"index": j})
                for _ in range(stage):
                    env.step(0)
                snapshots.append(env.step(2)[0])
            a, b = snapshots
            np.testing.assert_array_equal(a[:25], b[:25])
            self.assertFalse(np.array_equal(a[25:29], b[25:29]))
            examples += 1
        self.assertGreater(examples, 0)
        env.close()

    def test_all_paths(self):
        paths = [p for p in histories() if done(p)]
        count = 0
        for split, size in [("train", 20), ("dev", 12)]:
            env = DiagnoseEnv(split)
            self.assertEqual(len(env.tasks), size)
            for i, tree in enumerate(env.replay):
                for p in paths:
                    env.reset(options={"index": i})
                    for j, a in enumerate(p):
                        x, r, d, tr, meta = env.step(a)
                        self.assertFalse(tr)
                        self.assertEqual(d, j == len(p) - 1)
                        self.assertTrue(env.observation_space.contains(x))
                        if not d:
                            self.assertEqual(r, 0)
                    leaf = tree["ends"][key(p)]
                    self.assertEqual(meta["retained"], leaf["retained"])
                    self.assertEqual(meta["updates"] + meta["saved"], 2560)
                    self.assertEqual(r, leaf["correct"] / 4167)
                    count += 1
            env.close()
        self.assertEqual(count, 15584)
