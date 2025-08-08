import gymnasium as gym
from gymnasium import spaces

class CreateRedBallEnv(gym.Env):
    metadata = {"render_modes": ["human"]}

    def __init__(self, render_mode=None):
        super().__init__()

        # Arbitrary discrete observation and action spaces
        self.observation_space = spaces.Discrete(10)  # e.g., 10 arbitrary states
        self.action_space = spaces.Discrete(3)        # e.g., 3 arbitrary actions

        self.state = 0
        self.render_mode = render_mode

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.state = 0  # reset to arbitrary initial state
        return self.state, {}

    def step(self, action):
        # For now just increment state arbitrarily and assign a dummy reward
        self.state = (self.state + 1) % self.observation_space.n
        reward = 0
        terminated = self.state == self.observation_space.n - 1
        truncated = False
        info = {}
        return self.state, reward, terminated, truncated, info

    def render(self):
        # No rendering for now
        pass

    def close(self):
        pass

from gymnasium.envs.registration import register

register(
    id="aisd_examples/CreateRedBall-v0",
    entry_point="aisd_examples.envs.create_red_ball:CreateRedBallEnv",
)


