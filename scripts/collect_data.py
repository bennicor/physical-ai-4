"""Collect RL expert demonstrations in NPZ or LeRobot format."""
import argparse
import os
import time
from pathlib import Path

import numpy as np
import torch
from env import PandaPickCubeEnv
from model import RLPolicy

REPO_ID = 'local/practice4'
FPS = 20


class LeRobotWriter:
    def __init__(self, save_dir: str):
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
        root = Path(save_dir)
        if root.exists():
            raise FileExistsError(f'Путь датасета уже существует: {root}')
        features = {
            'observation.state': {'dtype': 'float32', 'shape': (8,),
                                  'names': [f'joint_{i}' for i in range(1, 8)] + ['gripper']},
            'observation.proprio': {'dtype': 'float32', 'shape': (16,),
                                    'names': [f'joint_{i}_pos' for i in range(1, 8)] +
                                    ['left_finger_pos', 'right_finger_pos'] +
                                    [f'joint_{i}_vel' for i in range(1, 8)]},
            'action': {'dtype': 'float32', 'shape': (8,),
                       'names': [f'action_{i}' for i in range(1, 8)] + ['gripper_action']},
            'observation.images.front': {'dtype': 'video', 'shape': (84, 84, 3),
                                         'names': ['height', 'width', 'channels']},
        }
        self.dataset = LeRobotDataset.create(
            repo_id=REPO_ID, fps=FPS, root=root, robot_type='panda',
            features=features, use_videos=True, image_writer_threads=4, vcodec='h264',
        )

    def add_episode(self, obs_arr, state_arr, proprio_arr, act_arr):
        lengths = tuple(map(len, (obs_arr, state_arr, proprio_arr, act_arr)))
        if len(set(lengths)) != 1:
            raise ValueError(f'Длины observation, state, proprio и action должны совпадать: {lengths}')
        for obs, state, proprio, action in zip(obs_arr, state_arr, proprio_arr, act_arr, strict=True):
            self.dataset.add_frame({
                'observation.state': np.asarray(state, dtype=np.float32),
                'observation.proprio': np.asarray(proprio, dtype=np.float32),
                'action': np.asarray(action, dtype=np.float32),
                'observation.images.front': np.asarray(obs, dtype=np.uint8),
                'task': 'Pick up the cube and place it in the target',
            })
        self.dataset.save_episode()

    def finalize(self):
        self.dataset.finalize()


def parse_args():
    parser = argparse.ArgumentParser(description='Автоматический сбор данных')
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--num_episodes', type=int, required=True)
    parser.add_argument('--save_dir', required=True)
    parser.add_argument('--only_success', action='store_true')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--format', choices=['npz', 'lerobot'], default='npz')
    return parser.parse_args()


def load_rl_policy(checkpoint_path: str, device: str) -> RLPolicy:
    ck = torch.load(checkpoint_path, map_location=device, weights_only=True)
    policy = RLPolicy(state_dim=ck.get('state_dim', 29), action_dim=ck.get('action_dim', 8),
                      hidden_dims=ck.get('hidden_dims', (512, 256, 128)))
    policy.load_state_dict(ck['model_state_dict'])
    return policy.to(device).eval()


def collect_episode(env, policy, device, rng_seed):
    obs = env.reset(seed=rng_seed)
    state = env.get_privileged_state()
    obs_list, state_list, action_list = [obs], [state[:8].copy()], []
    proprio_list = [env.get_proprio()]
    for _ in range(env.episode_length):
        state_tensor = torch.from_numpy(state).unsqueeze(0).to(device)
        with torch.no_grad():
            action = policy(state_tensor).squeeze(0).cpu().numpy()
        obs, success, done = env.step(action)
        state = env.get_privileged_state()
        action_list.append(action)
        obs_list.append(obs)
        state_list.append(state[:8].copy())
        proprio_list.append(env.get_proprio())
        if done:
            break
    length = len(action_list)
    obs_arr = np.stack(obs_list[:length]).astype(np.uint8)
    state_arr = np.stack(state_list[:length]).astype(np.float32)
    proprio_arr = np.stack(proprio_list[:length]).astype(np.float32)
    act_arr = np.stack(action_list).astype(np.float32)
    dones = np.zeros(length, dtype=np.float32)
    dones[-1] = 1.0
    return obs_arr, state_arr, proprio_arr, act_arr, dones, int(success)


def save_npz_episode(save_dir, episode_index, obs_arr, act_arr, dones, success):
    filename = os.path.join(save_dir, f'episode_{episode_index:04d}.npz')
    np.savez(filename, obs=obs_arr, actions=act_arr, dones=dones, success=int(success))
    return filename


def main():
    args = parse_args()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'[collect_data] Checkpoint: {args.checkpoint} | format: {args.format} | seed: {args.seed} | device: {device}')
    policy = load_rl_policy(args.checkpoint, device)
    env = PandaPickCubeEnv()
    writer = None
    saved, attempts = 0, 0
    total_lengths = []
    started_at = time.time()
    rng = np.random.RandomState(args.seed)
    try:
        if args.format == 'lerobot':
            writer = LeRobotWriter(args.save_dir)
        else:
            os.makedirs(args.save_dir, exist_ok=True)
        while saved < args.num_episodes:
            attempts += 1
            obs_arr, state_arr, proprio_arr, act_arr, dones, success = collect_episode(
                env, policy, device, rng.randint(0, 2**31))
            if args.only_success and not success:
                continue
            if writer is not None:
                writer.add_episode(obs_arr, state_arr, proprio_arr, act_arr)
            else:
                save_npz_episode(args.save_dir, saved, obs_arr, act_arr, dones, success)
            saved += 1
            total_lengths.append(obs_arr.shape[0])
            if saved % 100 == 0 or saved == args.num_episodes:
                rate = saved / attempts * 100
                print(f'[collect_data] Episode {saved}/{args.num_episodes} saved | attempts: {attempts} | SR: {rate:.1f}% | avg_len: {np.mean(total_lengths):.0f}')
    finally:
        try:
            if writer is not None:
                writer.finalize()
        finally:
            env.close()
    print(f'[collect_data] Done. Saved {saved} episodes ({args.format}) to {args.save_dir}/ за {time.time()-started_at:.0f}s')


if __name__ == '__main__':
    main()
