"""
Quick smoke-test: make sure AntMaze env and the dreamerv3 interface work.
Run:  conda run -n dreamer python test_antmaze.py
"""
import sys
import numpy as np

print("Python:", sys.version)

# --- Gymnasium check ---
import gymnasium
import gymnasium_robotics  # noqa
print("gymnasium:", gymnasium.__version__)

# --- AntMaze wrapper ---
sys.path.insert(0, ".")
from envs.antmaze import AntMazeEnv

env = AntMazeEnv("medium-play", action_repeat=1, size=(64, 64), seed=0)
print("obs_space:", env.observation_space)
print("act_space:", env.action_space)

obs = env.reset()
print("reset keys:", list(obs.keys()))
print("  image:", obs["image"].shape, obs["image"].dtype)
print("  proprio:", obs["proprio"].shape)
print("  is_first:", obs["is_first"])

# 5 random steps
for i in range(5):
    action = env.action_space.sample()
    obs, reward, done, info = env.step(action)
    print(f"  step {i}: reward={reward:.4f}  done={done}  is_first={obs['is_first']}")

print("\nAntMaze smoke-test PASSED")

# --- VRAM check ---
import torch
if torch.cuda.is_available():
    allocated = torch.cuda.memory_allocated(0) / 1e6
    reserved  = torch.cuda.memory_reserved(0)  / 1e6
    total     = torch.cuda.get_device_properties(0).total_memory / 1e6
    print(f"\nGPU: {torch.cuda.get_device_name(0)}")
    print(f"  VRAM total={total:.0f}MB  reserved={reserved:.0f}MB  allocated={allocated:.0f}MB")
