"""
AntMaze wrapper for dreamerv3-torch.
Uses gymnasium-robotics AntMaze_Medium-Play-v5 (or other variants).
Produces the same interface as dmc.py: dict obs with 'image', 'proprio',
'is_first', 'is_terminal'.

Task names:  umaze | medium-play | medium-diverse | large-play | large-diverse
Run as:  --task antmaze_medium-play
"""
import numpy as np
import gym


TASK_MAP = {
    # sparse-reward variants (for model-exploitation research)
    "umaze":             "AntMaze_UMaze-v5",
    "medium":            "AntMaze_Medium-v5",          # ← D4RL antmaze-medium-v2
    "medium-play":       "AntMaze_Medium_Diverse_GR-v5",  # diverse goals+resets
    "medium-diverse":    "AntMaze_Medium_Diverse_G-v5",
    "large":             "AntMaze_Large-v5",
    "large-play":        "AntMaze_Large_Diverse_GR-v5",
    "large-diverse":     "AntMaze_Large_Diverse_G-v5",
    # dense-reward variants (easier baseline)
    "medium-dense":      "AntMaze_MediumDense-v5",
    "umaze-dense":       "AntMaze_UMazeDense-v5",
}


class AntMazeEnv:
    """
    Wraps gymnasium-robotics AntMaze for dreamerv3-torch.

    Observations returned:
      'image'   : (H, W, 3) uint8 — top-down render
      'proprio' : (obs_dim + goal_dim,) float32 — ant state + desired_goal
      'is_first' : bool
      'is_terminal': bool
    """
    metadata = {}

    def __init__(self, task, action_repeat=1, size=(64, 64), seed=0):
        import gymnasium
        import gymnasium_robotics  # noqa: registers environments

        gym_id = TASK_MAP.get(task)
        if gym_id is None:
            raise ValueError(f"Unknown AntMaze task '{task}'. Choose from: {list(TASK_MAP)}")

        self._env = gymnasium.make(
            gym_id,
            render_mode="rgb_array",
            max_episode_steps=1000,
        )
        self._env.reset(seed=seed)
        self._action_repeat = action_repeat
        self._size = size
        self.reward_range = [-np.inf, np.inf]
        self._is_first = True

        # Compute obs dim: observation + desired_goal
        obs_dim = self._env.observation_space["observation"].shape[0]
        goal_dim = self._env.observation_space["desired_goal"].shape[0]
        self._proprio_dim = obs_dim + goal_dim

    # ------------------------------------------------------------------
    @property
    def observation_space(self):
        spaces = {
            "image": gym.spaces.Box(0, 255, self._size + (3,), dtype=np.uint8),
            "proprio": gym.spaces.Box(-np.inf, np.inf, (self._proprio_dim,), dtype=np.float32),
        }
        return gym.spaces.Dict(spaces)

    @property
    def action_space(self):
        low = self._env.action_space.low.astype(np.float32)
        high = self._env.action_space.high.astype(np.float32)
        return gym.spaces.Box(low, high, dtype=np.float32)

    # ------------------------------------------------------------------
    def reset(self):
        obs, _info = self._env.reset()
        self._is_first = True
        return self._make_obs(obs, is_terminal=False)

    def step(self, action):
        action = np.clip(action, self.action_space.low, self.action_space.high)
        total_reward = 0.0
        terminated = truncated = False

        for _ in range(self._action_repeat):
            obs, reward, terminated, truncated, info = self._env.step(action)
            total_reward += float(reward)
            if terminated or truncated:
                break

        done = terminated or truncated
        out_obs = self._make_obs(obs, is_terminal=bool(terminated))
        return out_obs, total_reward, done, {"discount": np.float32(1.0 - float(terminated))}

    def render(self, *args, **kwargs):
        frame = self._env.render()
        if frame is None:
            return np.zeros(self._size + (3,), dtype=np.uint8)
        import cv2
        return cv2.resize(frame, self._size[::-1]).astype(np.uint8)

    # ------------------------------------------------------------------
    def _make_obs(self, obs, is_terminal):
        proprio = np.concatenate(
            [obs["observation"].astype(np.float32),
             obs["desired_goal"].astype(np.float32)]
        )
        image = self.render()
        result = {
            "image": image,
            "proprio": proprio,
            "is_terminal": is_terminal,
            "is_first": self._is_first,
        }
        self._is_first = False
        return result
