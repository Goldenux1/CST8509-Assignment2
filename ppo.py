import gymnasium as gym
from stable_baselines3 import PPO

env = gym.make("aisd_examples/CreateRedBall-v0")

# PPO agent
ppo_model = PPO("MlpPolicy", env, verbose=1)
ppo_model.learn(total_timesteps=10000)

