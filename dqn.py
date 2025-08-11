import gymnasium as gym
from stable_baselines3 import DQN

env = gym.make("aisd_examples/CreateRedBall-v0")

# DQN agent
dqn_model = DQN("MlpPolicy", env, verbose=1)
dqn_model.learn(total_timesteps=10000)


