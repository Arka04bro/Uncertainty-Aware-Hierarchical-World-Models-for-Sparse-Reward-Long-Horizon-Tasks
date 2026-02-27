import sys
print("testing render...", flush=True)
import gymnasium
import gymnasium_robotics
print("importing ok", flush=True)
env = gymnasium.make('AntMaze_Medium_Diverse_GR-v5', render_mode='rgb_array')
print("env created", flush=True)
obs, _ = env.reset()
print("reset ok", flush=True)
frame = env.render()
print("render ok, shape:", frame.shape if frame is not None else None, flush=True)
