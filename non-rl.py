import gymnasium as gym
import matplotlib.pyplot as plt

from gymnasium.envs.registration import register

register(
    id="aisd_examples/CreateRedBall-v0",
    entry_point="aisd_examples.envs.create_red_ball:CreateRedBallEnv",
)

env = gym.make("aisd_examples/CreateRedBall-v0")


num_episodes = 100
returns = []

for episode in range(num_episodes):
    obs, _ = env.reset()
    done = False
    total_reward = 0

    while not done:
        action = env.action_space.sample()  # random action
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        total_reward += reward

    returns.append(total_reward)

plt.plot(returns)
plt.title("Null Agent Performance")
plt.xlabel("Episode")
plt.ylabel("Return")
plt.show()

