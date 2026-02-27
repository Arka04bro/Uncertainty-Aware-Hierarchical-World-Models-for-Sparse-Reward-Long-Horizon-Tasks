import gymnasium, gymnasium_robotics
env = gymnasium.make('AntMaze_Medium_Diverse_GR-v5')
obs, _ = env.reset()
print('Keys:', list(obs.keys()))
for k,v in obs.items():
    import numpy as np
    arr = np.array(v)
    print(f'  {k}: shape={arr.shape}')
print('obs_space:', env.observation_space)
