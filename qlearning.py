import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt

from gymnasium.envs.registration import register

register(
    id="aisd_examples/CreateRedBall-v0",
    entry_point="aisd_examples.envs.create_red_ball:CreateRedBallEnv",
)

env = gym.make("aisd_examples/CreateRedBall-v0")


num_states = env.observation_space.n  # 10
num_actions = env.action_space.n      # 11

Q = np.zeros((num_states, num_actions))

alpha = 0.1    # learning rate
gamma = 0.99   # discount factor
epsilon = 0.1  # exploration probability

num_episodes = 100
returns = []

for episode in range(num_episodes):
    obs, _ = env.reset()
    done = False
    total_reward = 0
    while not done:
        if np.random.rand() < epsilon:
            action = env.action_space.sample()
        else:
            action = np.argmax(Q[obs])

        next_obs, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated

        Q[obs, action] += alpha * (reward + gamma * np.max(Q[next_obs]) - Q[obs, action])

        obs = next_obs
        total_reward += reward
    print(f"Episode {episode+1}: Total Reward: {total_reward}")
    returns.append(total_reward)



# Plot returns per episode
plt.plot(returns)
plt.title("Original Hyperparameters")
plt.xlabel("Episode")
plt.ylabel("Return")
plt.show()

