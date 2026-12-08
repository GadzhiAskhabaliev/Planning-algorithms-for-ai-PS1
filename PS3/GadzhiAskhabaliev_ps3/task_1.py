import numpy as np
import gymnasium as gym

from policy import expert_policy
from visualize import record_expert_episode

env_name = 'CartPole-v1'
env = gym.make(env_name)

print('observation_space:', env.observation_space)
print('observation low: ', env.observation_space.low)
print('observation high:', env.observation_space.high)
print('action_space:', env.action_space)
print('x_threshold:', env.unwrapped.x_threshold)
print('theta_threshold_radians:', env.unwrapped.theta_threshold_radians)
print('force_mag:', env.unwrapped.force_mag)
print('max_episode_steps:', env.spec.max_episode_steps)

lengths = []
for ep in range(30):
    obs, _ = env.reset(seed=ep)
    for t in range(env.spec.max_episode_steps):
        obs, _, terminated, truncated, _ = env.step(expert_policy(obs))
        if terminated or truncated:
            break
    lengths.append(t + 1)
print('expert episode lengths:', lengths)
print('expert average length: {:.1f}'.format(float(np.mean(lengths))))
env.close()

record_expert_episode()
