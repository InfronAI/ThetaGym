import unittest
import gymnasium as gym
from gymnasium.utils.env_checker import check_env
import numpy as np

from thetagym import TrainControl
from thetagym.spec import done, histories, key


class TrainingControl(unittest.TestCase):
    def test_interface(self):
        e = gym.make("ThetaGym/TrainControl-v0")
        check_env(e.unwrapped, skip_render_check=True)
        with self.assertRaises(ValueError):
            TrainControl(split="test")
        with self.assertRaises(ValueError):
            e.reset(options={"index": -1})
        x, _ = e.reset(seed=21)
        self.assertEqual(x.dtype, np.float32)
        self.assertEqual(x.shape, (36,))
        self.assertTrue(np.array_equal(x, e.reset(seed=21)[0]))
        e.close()

    def test_inspections(self):
        e = TrainControl()
        x, _ = e.reset(options={"index": 0})
        self.assertFalse(x[19:23].any())
        x, r, _, _, info = e.step(2)
        self.assertTrue(x[19:23].any())
        self.assertEqual((r, x[0], x[2], info), (0, 0, 1, {"charged": 1}))
        x, _, _, _, info = e.step(2)
        self.assertTrue(info["denied"])
        self.assertFalse(x[19:23].any())
        e.step(2)
        e.step(0)
        self.assertTrue(e.step(2)[4]["denied"])
        end = e.step(7)[4]
        self.assertEqual(end["inspected"], [0, 1])
        self.assertEqual(end["refused"], 2)
        with self.assertRaises(gym.error.ResetNeeded):
            e.step(0)
        e.close()

    def test_all_terminals(self):
        count = 0
        paths = [p for p in histories() if done(p)]
        for split, size in [("train", 16), ("dev", 12)]:
            e = TrainControl(split)
            self.assertEqual(len(e.replay), size)
            for i, tree in enumerate(e.replay):
                for path in paths:
                    e.reset(options={"index": i})
                    for t, a in enumerate(path):
                        _, r, d, tr, meta = e.step(a)
                        self.assertFalse(tr)
                        self.assertEqual(d, t == len(path) - 1)
                        if not d:
                            self.assertEqual(r, 0)
                    leaf = tree["ends"][key(path)]
                    self.assertEqual(r, leaf["correct"] / 4167)
                    self.assertEqual(meta["retained"], leaf["retained"])
                    self.assertEqual(meta["saved"], 5120 - leaf["updates"])
                    self.assertEqual(meta["path"], list(path))
                    count += 1
            e.close()
        self.assertEqual(count, 13636)
