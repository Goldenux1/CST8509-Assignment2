import gymnasium as gym
import aisd_examples  # make sure your package is installed or in PYTHONPATH

def null_agent():
    env = gym.make("aisd_examples/CreateRedBall-v0", render_mode="human")
    observation, info = env.reset()

    total_reward = 0
    episode_length = 0
    max_episodes = 50

    for episode in range(max_episodes):
        done = False
        truncated = False
        episode_reward = 0
        episode_length = 0

        while not done and not truncated:
            # Null agent: always takes action 0
            action = 0
            observation, reward, done, truncated, info = env.step(action)
            episode_reward += reward
            episode_length += 1

            if env.render_mode == "human":
                env.render()

        print(f"Episode {episode + 1} finished after {episode_length} steps with total reward {episode_reward}")

        observation, info = env.reset()

    env.close()

if __name__ == "__main__":
    null_agent()

