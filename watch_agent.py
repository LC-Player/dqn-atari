"""加载训练好的模型，弹窗实时观看智能体游玩 MsPacman。

用法:
    python watch_agent.py [模型路径]

模型路径默认为 runs/ 下最近训练生成的 .pth 文件。
"""
import glob
import os
import sys
import time

import ale_py
import gymnasium as gym
import torch
from stable_baselines3.common.atari_wrappers import (
    ClipRewardEnv,
    EpisodicLifeEnv,
    FireResetEnv,
    MaxAndSkipEnv,
    NoopResetEnv,
)

from dqn_atari import QNetwork


def make_human_env():
    env = gym.make("ALE/MsPacman-v5", render_mode="human")
    env = NoopResetEnv(env, noop_max=30)
    env = MaxAndSkipEnv(env, skip=4)
    env = EpisodicLifeEnv(env)
    env = gym.wrappers.RecordEpisodeStatistics(env)
    if "FIRE" in env.unwrapped.get_action_meanings():
        env = FireResetEnv(env)
    env = ClipRewardEnv(env)
    env = gym.wrappers.ResizeObservation(env, (84, 84))
    env = gym.wrappers.GrayscaleObservation(env)
    env = gym.wrappers.FrameStackObservation(env, stack_size=4)
    return env


def watch(model_path: str):
    env = make_human_env()
    dummy_envs = gym.vector.SyncVectorEnv([lambda: gym.make("ALE/MsPacman-v5")])
    model = QNetwork(dummy_envs)
    checkpoint = torch.load(model_path, map_location="cpu")
    if isinstance(checkpoint, dict) and "q_network" in checkpoint:
        model.load_state_dict(checkpoint["q_network"])
    else:
        model.load_state_dict(checkpoint)
    model.eval()
    dummy_envs.close()

    obs, _ = env.reset()
    total_reward = 0
    episode = 1

    print("弹窗已打开，观看智能体游玩。关闭窗口或按 Ctrl+C 退出。")

    try:
        while True:
            with torch.no_grad():
                q_values = model(torch.Tensor(obs).unsqueeze(0))
                action = torch.argmax(q_values, dim=1).item()

            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward

            time.sleep(0.02)

            if terminated or truncated:
                print(f"Episode {episode} 结束, 得分: {total_reward}")
                episode += 1
                total_reward = 0
                obs, _ = env.reset()
    except KeyboardInterrupt:
        print("\n退出。")
    finally:
        env.close()


if __name__ == "__main__":
    if len(sys.argv) > 1:
        path = sys.argv[1]
    else:
        candidates = glob.glob("runs/**/*.pth", recursive=True)
        if not candidates:
            print("未找到模型文件。请指定模型路径: python watch_agent.py <model.pth>")
            sys.exit(1)
        # 取最近训练的
        path = max(candidates, key=os.path.getmtime)
        print(f"自动选择模型: {path}")

    watch(path)
