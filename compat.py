# ---- Minimal, version-proof frame stack wrapper ----
from collections import deque
import gymnasium as gym

class SimpleFrameStack(gym.ObservationWrapper):
    """
    Stacks the last `num_stack` frames.
    - For image obs (H, W, C): returns (H, W, C * num_stack)
    - For vector obs (F,): returns (F * num_stack,)
    """
    def __init__(self, env, num_stack: int):
        super().__init__(env)
        self.num_stack = num_stack
        self.frames = deque(maxlen=num_stack)
        old = self.observation_space
        shape = old.shape
        if len(shape) == 3:      # (H, W, C)
            H, W, C = shape
            new_shape = (H, W, C * num_stack)
        elif len(shape) == 1:    # (F,)
            new_shape = (shape[0] * num_stack,)
        else:
            new_shape = shape
        from gymnasium.spaces import Box
        self.observation_space = Box(low=0, high=255, shape=new_shape, dtype=old.dtype)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        for _ in range(self.num_stack):
            self.frames.append(obs)
        return self._get_obs(), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.frames.append(obs)
        return self._get_obs(), reward, terminated, truncated, info

    def _get_obs(self):
        import numpy as np
        if len(self.frames[0].shape) == 3:  # image
            return np.concatenate(list(self.frames), axis=-1)
        return np.concatenate(list(self.frames), axis=0)
