import argparse
import os

import gymnasium as gym
import numpy as np
import torch
from gymnasium.wrappers import RecordVideo

from policy import Net_IL, expert_policy


def record_policy_episode(policy, env_name='CartPole-v1', video_folder='videos',
                          episodes=1, max_steps=500, fps=30):
    os.makedirs(video_folder, exist_ok=True)
    env = gym.make(env_name, render_mode='rgb_array')
    env = RecordVideo(env, video_folder=video_folder,
                      episode_trigger=lambda episode_id: True,
                      disable_logger=True)
    lengths = []
    policy.eval()
    for _ in range(episodes):
        obs, _ = env.reset()
        for t in range(max_steps):
            x = torch.from_numpy(obs).float().unsqueeze(0)
            with torch.no_grad():
                logits = policy(x)
                a = 0
                if logits.item()>0:
                    a = 1
            obs, _, terminated, truncated, _ = env.step(a)
            if terminated or truncated:
                break
        lengths.append(t + 1)
        print(f'Episode finished after {t + 1} timesteps')
    env.close()  # need this or the mp4 never flushes
    print(f'Videos saved to {os.path.abspath(video_folder)}')
    return lengths

def record_expert_episode(env_name='CartPole-v1', video_folder='videos',
                          max_steps=500, fps=30):
    os.makedirs(video_folder, exist_ok=True)
    env = gym.make(env_name, render_mode='rgb_array')
    env = RecordVideo(env, video_folder=video_folder,
                      episode_trigger=lambda episode_id: True,
                      disable_logger=True)
    lengths = []
    obs, _ = env.reset()
    for t in range(max_steps):
        a = expert_policy(obs)
        obs, _, terminated, truncated, _ = env.step(a)
        if terminated or truncated:
            break
    lengths.append(t + 1)
    print(f'Episode finished after {t + 1} timesteps')
    env.close()  # need this or the mp4 never flushes
    print(f'Videos saved to {os.path.abspath(video_folder)}')
    return lengths
