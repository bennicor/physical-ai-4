"""Manual Panda teleoperation with NPZ or multimodal LeRobot recording."""
import argparse
import os
import signal
import sys
import time

import mujoco
import mujoco.viewer
import numpy as np
from env import PandaPickCubeEnv, NUM_ARM_JOINTS

signal.signal(signal.SIGINT, lambda *_: sys.exit(0))


def parse_args():
    parser = argparse.ArgumentParser(description='Телеуправление PandaPickCube')
    parser.add_argument('--save_dir', default='dataset/manual')
    parser.add_argument('--format', choices=['npz', 'lerobot'], default='npz')
    parser.add_argument('--demo', action='store_true')
    return parser.parse_args()


class TeleopController:
    def __init__(self):
        self.action = np.zeros(8, dtype=np.float32)
        self.gripper_open = True
        self.save_requested = False
        self.cancel_requested = False
        self.quit_requested = False
        self._step = 0.3

    def key_callback(self, key):
        self.action[:] = 0.0
        moves = {265: (0, 1), 264: (0, -1), 263: (1, 1),
                 262: (1, -1), 266: (2, 1), 267: (2, -1)}
        if key in moves:
            idx, sign = moves[key]
            self.action[idx] = sign * self._step
        elif key == 32:
            self.gripper_open = not self.gripper_open
        elif key == 257:
            self.save_requested = True
        elif key == 256:
            self.cancel_requested = True
        self.action[NUM_ARM_JOINTS] = 1.0 if self.gripper_open else -1.0


def save_npz_episode(save_dir, obs_list, action_list, success):
    os.makedirs(save_dir, exist_ok=True)
    index = len([name for name in os.listdir(save_dir) if name.endswith('.npz')])
    filename = os.path.join(save_dir, f'episode_{index:04d}.npz')
    obs_arr = np.stack(obs_list).astype(np.uint8)
    act_arr = np.stack(action_list).astype(np.float32)
    dones = np.zeros(len(act_arr), dtype=np.float32)
    dones[-1] = 1.0
    np.savez(filename, obs=obs_arr, actions=act_arr, dones=dones, success=int(success))
    print(f'Эпизод сохранён: {filename} ({len(act_arr)} шагов)')


def save_lerobot_episode(writer, obs_list, state_list, proprio_list, action_list):
    obs_arr = np.stack(obs_list).astype(np.uint8)
    state_arr = np.stack(state_list).astype(np.float32)
    proprio_arr = np.stack(proprio_list).astype(np.float32)
    act_arr = np.stack(action_list).astype(np.float32)
    writer.add_episode(obs_arr, state_arr, proprio_arr, act_arr)
    print(f'Эпизод сохранён в LeRobotDataset ({len(action_list)} шагов)')


def sync_view(env, mj_data, viewer):
    mj_data.qpos[:] = env.data.qpos[:]
    mj_data.qvel[:] = env.data.qvel[:]
    mujoco.mj_forward(env.model, mj_data)
    viewer.sync()


def run_demo(env):
    print('Демо-режим: робот выполняет случайные движения. Закройте окно для выхода.')
    mj_data = mujoco.MjData(env.model)
    mj_data.qpos[:] = env.data.qpos[:]
    mj_data.qvel[:] = env.data.qvel[:]
    mujoco.mj_forward(env.model, mj_data)
    with mujoco.viewer.launch_passive(env.model, mj_data) as viewer:
        env.reset(seed=42)
        sync_view(env, mj_data, viewer)
        while viewer.is_running():
            action = np.random.uniform(-0.3, 0.3, size=8).astype(np.float32)
            action[7] = 1.0
            _, _, done = env.step(action)
            sync_view(env, mj_data, viewer)
            time.sleep(0.05)
            if done:
                env.reset()
                sync_view(env, mj_data, viewer)


def run_teleop(env, save_dir, output_format):
    controller = TeleopController()
    writer = None
    if output_format == 'lerobot':
        from collect_data import LeRobotWriter
        writer = LeRobotWriter(save_dir)
    print('Телеуправление Franka Panda')
    print('Стрелки — перемещение; PageUp/PageDown — вверх/вниз')
    print('Пробел — гриппер; Enter — сохранить; Esc — отменить')
    print(f'Формат записи: {output_format}')
    mj_data = mujoco.MjData(env.model)
    try:
        with mujoco.viewer.launch_passive(env.model, mj_data, key_callback=controller.key_callback) as viewer:
            while viewer.is_running():
                obs = env.reset()
                sync_view(env, mj_data, viewer)
                obs_list = [obs]
                state_list = [env.get_privileged_state()[:8].copy()]
                proprio_list = [env.get_proprio()]
                action_list = []
                controller.save_requested = False
                controller.cancel_requested = False
                print('Новый эпизод. Управляйте роботом...')
                while viewer.is_running():
                    action = controller.action.copy()
                    action_list.append(action)
                    obs, success, done = env.step(action)
                    obs_list.append(obs)
                    state_list.append(env.get_privileged_state()[:8].copy())
                    proprio_list.append(env.get_proprio())
                    sync_view(env, mj_data, viewer)
                    time.sleep(0.05)
                    if controller.save_requested or (not controller.cancel_requested and done and success):
                        if writer is None:
                            save_npz_episode(save_dir, obs_list[:-1], action_list, success=True)
                        else:
                            save_lerobot_episode(writer, obs_list[:-1], state_list[:-1], proprio_list[:-1], action_list)
                        break
                    if controller.cancel_requested:
                        print('Попытка отменена.')
                        break
                    if done:
                        print('Таймаут. Попробуйте снова.')
                        break
    finally:
        if writer is not None:
            writer.finalize()


def main():
    args = parse_args()
    env = PandaPickCubeEnv()
    try:
        env.reset(seed=0)
        if args.demo:
            run_demo(env)
        else:
            run_teleop(env, args.save_dir, args.format)
    finally:
        env.close()


if __name__ == '__main__':
    main()
