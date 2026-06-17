import random
from typing import Callable

import gymnasium as gym
import numpy as np
import torch


def evaluate(
    model_path: str,
    make_env: Callable,
    env_id: str,
    eval_episode: int,
    run_name: str,
    Model: torch.nn.Module,
    device: torch.device = torch.device("cpu"),
    epsilon: float = 0.05,
    capture_video: bool = True
):
    envs = gym.vector.SyncVectorEnv([make_env(env_id, 0, 0, capture_video, run_name)],
        autoreset_mode=gym.vector.AutoresetMode.SAME_STEP)
    model = Model(envs).to(device)
    checkpoint = torch.load(model_path, map_location=device)
    if isinstance(checkpoint, dict) and "q_network" in checkpoint:
        model.load_state_dict(checkpoint["q_network"])
    else:
        model.load_state_dict(checkpoint)
    model.eval()

    obs, _ = envs.reset()
    episodic_returns = []
    while len(episodic_returns) < eval_episode:
        if random.random() < epsilon:
            actions = np.array([envs.single_action_space.sample() for _ in range(envs.num_envs)])
        else:
            q_values = model(torch.Tensor(obs).to(device))
            actions = torch.argmax(q_values, dim=1).cpu().numpy()
        next_obs, _, _, _, infos = envs.step(actions)
        if "final_info" in infos:
            final_info = infos["final_info"]
            if "episode" in final_info:
                for r in final_info["episode"]["r"]:
                    print(f"eval_episode={len(episodic_returns)}, episodic_return={r}")
                    episodic_returns.append(r)
        obs = next_obs

    return episodic_returns


if __name__ == "__main__":
    from dqn_atari import QNetwork, make_env

    model_path = "runs/ALE/MsPacman-v5__MsPacman-v5__1__1781625814/MsPacman-v5.pth"
    evaluate(
        model_path,
        make_env,
        "ALE/MsPacman-v5",
        eval_episode=10,
        run_name="eval",
        Model=QNetwork,
        device="cpu",
        capture_video=False,
    )