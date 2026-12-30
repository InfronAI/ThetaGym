"""Short PPO tutorial. Use training examples only for policy fitting."""

import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.utils import set_random_seed
import thetagym
from evaluate_control import evaluate

if __name__ == "__main__":
    set_random_seed(801)
    env = gym.make("ThetaGym/TrainControl-v0", split="train")
    model = PPO("MlpPolicy", env, seed=801, n_steps=128, batch_size=64, device="cpu")
    model.learn(total_timesteps=4096)
    env.close()
    acc, health, _ = evaluate(lambda x: int(model.predict(x, deterministic=True)[0].item()))
    print(f"PPO accuracy {acc:.3%}, healthy interventions {health:.2%}")
