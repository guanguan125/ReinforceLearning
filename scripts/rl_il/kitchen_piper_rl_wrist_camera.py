# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Single-environment wrist-camera PPO for Piper orange-to-plate.

Run from the IsaacLab repository root:

    ./isaaclab.sh -p my_projects/scripts/rl_il/kitchen_piper_rl_wrist_camera.py --headless --max_updates 200

The policy observation is the wrist RGB image only. The action is a 7-D vector:
six arm joint-position deltas and one gripper command. Rewards are shaped from
TCP-to-orange reach, grasp/lift progress, orange-to-plate distance, success, and
small action penalties.
"""

from __future__ import annotations

import argparse
import math
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from isaaclab.app import AppLauncher


def _find_isaaclab_root() -> Path:
    for parent in Path(__file__).resolve().parents:
        if (parent / "isaaclab.sh").is_file():
            return parent
    raise RuntimeError("Could not locate IsaacLab root containing isaaclab.sh.")


ISAACLAB_ROOT = _find_isaaclab_root()
PROJECT_ROOT = ISAACLAB_ROOT / "my_projects"
SCRIPTS_ROOT = PROJECT_ROOT / "scripts"
if str(SCRIPTS_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_ROOT))

DEFAULT_SCENE_USD = PROJECT_ROOT / "assets" / "scenes" / "kitchen_with_orange" / "scene.usd"
DEFAULT_RL_DIR = PROJECT_ROOT / "data" / "rl"
USD_FILE_SUFFIXES = {".usd", ".usda", ".usdc"}

PIPER_PRIM_PATH = "/World/Piper"
TARGET_PRIM_PATH = "/World/Kitchen/Orange001/Orange001"
WRIST_CAMERA_PRIM_NAME = "RLHandCamera"

ORANGE_CENTER = (2.1255872, -0.30366558, 0.9203453)
PLATE_CENTER = (2.4155, -0.3385, 0.992)

HAND_CAMERA_POS = (-0.05, 0.0, 0.05)
HAND_CAMERA_QUAT = (0.18301, 0.68301, -0.68301, -0.18301)


def _resolve_usd_file(path: Path, description: str) -> Path:
    path = path.expanduser()
    path = (ISAACLAB_ROOT / path if not path.is_absolute() else path).resolve()
    if path.is_dir():
        raise FileNotFoundError(
            f"{description} must be a USD file, got directory: {path}. "
            f"Omit --scene_usd or set it to {DEFAULT_SCENE_USD}."
        )
    if not path.is_file():
        raise FileNotFoundError(f"{description} not found: {path}")
    if path.suffix.lower() not in USD_FILE_SUFFIXES:
        raise ValueError(f"{description} must end with .usd, .usda, or .usdc: {path}")
    return path


def _resolve_dir(path: Path, default: Path) -> Path:
    if str(path) == ".":
        return default
    path = path.expanduser()
    return (ISAACLAB_ROOT / path if not path.is_absolute() else path).resolve()


def _rpy_xyz_to_quat_wxyz(rpy: tuple[float, float, float]) -> tuple[float, float, float, float]:
    roll, pitch, yaw = rpy
    cr = math.cos(roll * 0.5)
    sr = math.sin(roll * 0.5)
    cp = math.cos(pitch * 0.5)
    sp = math.sin(pitch * 0.5)
    cy = math.cos(yaw * 0.5)
    sy = math.sin(yaw * 0.5)
    return (
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    )


parser = argparse.ArgumentParser(description="Piper wrist-camera PPO in the kitchen orange-to-plate scene.")
parser.add_argument("--scene_usd", type=Path, default=DEFAULT_SCENE_USD)
parser.add_argument("--log_dir", type=Path, default=DEFAULT_RL_DIR)
parser.add_argument("--seed", type=int, default=11)
parser.add_argument("--max_updates", type=int, default=500)
parser.add_argument("--steps_per_update", type=int, default=128)
parser.add_argument("--episode_steps", type=int, default=600)
parser.add_argument("--save_interval", type=int, default=25)
parser.add_argument("--camera_width", type=int, default=96)
parser.add_argument("--camera_height", type=int, default=96)
parser.add_argument("--camera_update_period", type=float, default=1.0 / 30.0)
parser.add_argument("--camera_parent_body", type=str, default="link6")
parser.add_argument("--camera_convention", choices=("world", "ros", "opengl"), default="opengl")
parser.add_argument("--target_jitter_xy", type=float, default=0.018)
parser.add_argument("--plate_jitter_xy", type=float, default=0.035)
parser.add_argument("--robot_pos", type=float, nargs=3, default=None)
parser.add_argument("--robot_yaw", type=float, default=None)
parser.add_argument("--workbench_offset_y", type=float, default=0.48)
parser.add_argument("--workbench_size", type=float, nargs=2, default=(0.56, 0.24))
parser.add_argument("--workbench_height", type=float, default=0.92)
parser.add_argument("--hide_workbench", action="store_true")
parser.add_argument("--enable_robot_gravity", action="store_true")
parser.add_argument("--arm_stiffness", type=float, default=300.0)
parser.add_argument("--arm_damping", type=float, default=24.0)
parser.add_argument("--arm_effort_limit", type=float, default=220.0)
parser.add_argument("--ee_body_name", type=str, default="auto")
parser.add_argument("--tcp_offset", type=float, nargs=3, default=(0.0, 0.0, 0.12))
parser.add_argument("--open_gripper", type=float, default=0.035)
parser.add_argument("--closed_gripper", type=float, default=0.0)
parser.add_argument("--action_joint_scale", type=float, default=0.018)
parser.add_argument("--grasp_lift", type=float, default=0.04)
parser.add_argument("--attach_grasp_radius", type=float, default=0.055)
parser.add_argument("--release_plate_radius", type=float, default=0.075)
parser.add_argument("--disable_task_attachment", action="store_true")
parser.add_argument("--learning_rate", type=float, default=2.5e-4)
parser.add_argument("--gamma", type=float, default=0.99)
parser.add_argument("--gae_lambda", type=float, default=0.95)
parser.add_argument("--ppo_epochs", type=int, default=4)
parser.add_argument("--minibatch_size", type=int, default=64)
parser.add_argument("--clip_coef", type=float, default=0.2)
parser.add_argument("--entropy_coef", type=float, default=0.01)
parser.add_argument("--value_coef", type=float, default=0.5)
parser.add_argument("--max_grad_norm", type=float, default=0.5)
parser.add_argument("--checkpoint", type=Path, default=None)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True
args_cli.scene_usd = _resolve_usd_file(args_cli.scene_usd, "Kitchen scene USD")
args_cli.log_dir = _resolve_dir(args_cli.log_dir, DEFAULT_RL_DIR)

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.assets import Articulation, RigidObject, RigidObjectCfg  # noqa: E402
from isaaclab.sensors import Camera, CameraCfg  # noqa: E402
from isaaclab.utils.math import quat_apply  # noqa: E402

from piper_common import (  # noqa: E402
    ARM_JOINT_PATTERN,
    GRIPPER_JOINT_PATTERN,
    make_piper_cfg,
    reset_piper,
    resolve_ee_body,
    set_gripper_targets,
    yaw_quat,
)


def _log(message: str) -> None:
    print(message, flush=True)


def _resolve_layout() -> None:
    target_x, target_y, _ = ORANGE_CENTER
    args_cli.workbench_pos = (target_x, target_y - float(args_cli.workbench_offset_y))
    workbench_front_y = args_cli.workbench_pos[1] + 0.5 * float(args_cli.workbench_size[1])
    if args_cli.robot_pos is None:
        args_cli.robot_pos = (target_x, workbench_front_y - 0.02, float(args_cli.workbench_height))
    else:
        args_cli.robot_pos = tuple(float(v) for v in args_cli.robot_pos)
    if args_cli.robot_yaw is None:
        args_cli.robot_yaw = math.atan2(target_y - args_cli.robot_pos[1], target_x - args_cli.robot_pos[0])


@dataclass
class SceneEntities:
    robot: Articulation
    target: RigidObject
    wrist_camera: Camera


class VisionActorCritic(torch.nn.Module):
    """CNN actor-critic that consumes only wrist RGB images."""

    def __init__(self, action_dim: int):
        super().__init__()
        self.encoder = torch.nn.Sequential(
            torch.nn.Conv2d(3, 32, kernel_size=5, stride=2, padding=2),
            torch.nn.ReLU(inplace=True),
            torch.nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            torch.nn.ReLU(inplace=True),
            torch.nn.Conv2d(64, 96, kernel_size=3, stride=2, padding=1),
            torch.nn.ReLU(inplace=True),
            torch.nn.AdaptiveAvgPool2d((4, 4)),
            torch.nn.Flatten(),
            torch.nn.Linear(96 * 4 * 4, 256),
            torch.nn.ReLU(inplace=True),
        )
        self.actor = torch.nn.Linear(256, action_dim)
        self.critic = torch.nn.Linear(256, 1)
        self.log_std = torch.nn.Parameter(torch.full((action_dim,), -0.7))

    def forward(self, obs_nchw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        features = self.encoder(obs_nchw)
        mean = self.actor(features)
        value = self.critic(features).squeeze(-1)
        return mean, self.log_std.expand_as(mean), value

    def get_action_and_value(
        self, obs_nchw: torch.Tensor, action: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mean, log_std, value = self(obs_nchw)
        dist = torch.distributions.Normal(mean, log_std.exp())
        if action is None:
            action = dist.sample()
        log_prob = dist.log_prob(action).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        return action.clamp(-1.0, 1.0), log_prob, entropy, value


class KitchenPiperVisionEnv:
    """A compact IsaacLab environment wrapper for single-env PPO."""

    def __init__(self, sim: sim_utils.SimulationContext, entities: SceneEntities):
        self.sim = sim
        self.robot = entities.robot
        self.target = entities.target
        self.camera = entities.wrist_camera
        self.sim_dt = sim.get_physics_dt()
        self.device = sim.device
        self.episode_step = 0
        self.attached = False
        self.lifted_once = False
        self.episode_return = 0.0
        self.last_success = False

        self.arm_ids, self.arm_names = self.robot.find_joints(ARM_JOINT_PATTERN, preserve_order=True)
        self.gripper_ids, self.gripper_names = self.robot.find_joints(GRIPPER_JOINT_PATTERN, preserve_order=True)
        self.ee_body_id, self.ee_body_name = resolve_ee_body(self.robot, args_cli.ee_body_name)
        if len(self.arm_ids) != 6 or len(self.gripper_ids) != 2:
            raise RuntimeError(f"Unexpected Piper joints: arm={self.arm_names}, gripper={self.gripper_names}")

        self.tcp_offset = torch.tensor([args_cli.tcp_offset], dtype=torch.float32, device=self.device)
        self.plate_goal = torch.tensor([PLATE_CENTER], dtype=torch.float32, device=self.device)
        self.orange_start = torch.tensor([ORANGE_CENTER], dtype=torch.float32, device=self.device)

    def _sample_goal(self) -> None:
        self.orange_start = torch.tensor([ORANGE_CENTER], dtype=torch.float32, device=self.device)
        self.plate_goal = torch.tensor([PLATE_CENTER], dtype=torch.float32, device=self.device)
        self.orange_start[:, 0] += random.uniform(-args_cli.target_jitter_xy, args_cli.target_jitter_xy)
        self.orange_start[:, 1] += random.uniform(-args_cli.target_jitter_xy, args_cli.target_jitter_xy)
        self.plate_goal[:, 0] += random.uniform(-args_cli.plate_jitter_xy, args_cli.plate_jitter_xy)
        self.plate_goal[:, 1] += random.uniform(-args_cli.plate_jitter_xy, args_cli.plate_jitter_xy)

    def _write_target_pose(self, pos_w: torch.Tensor) -> None:
        pose = self.target.data.root_state_w[:, :7].clone()
        vel = self.target.data.root_state_w[:, 7:].clone()
        pose[:, :3] = pos_w.to(device=self.target.device, dtype=torch.float32)
        pose[:, 3:7] = torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float32, device=self.target.device)
        vel[:] = 0.0
        self.target.write_root_pose_to_sim(pose)
        self.target.write_root_velocity_to_sim(vel)

    def _tcp_pos(self) -> torch.Tensor:
        return self.robot.data.body_pos_w[:, self.ee_body_id] + quat_apply(
            self.robot.data.body_quat_w[:, self.ee_body_id], self.tcp_offset
        )

    def _obs(self) -> torch.Tensor:
        self.camera.update(0.0, force_recompute=True)
        rgb_tensor = self.camera.data.output.get("rgb")
        if rgb_tensor is None or rgb_tensor.numel() == 0:
            return torch.zeros((1, 3, args_cli.camera_height, args_cli.camera_width), device=self.device)
        rgb = rgb_tensor[..., :3].float()
        if torch.max(rgb) > 2.0:
            rgb = rgb / 255.0
        return rgb.permute(0, 3, 1, 2).contiguous()

    def reset(self) -> torch.Tensor:
        self._sample_goal()
        self.episode_step = 0
        self.attached = False
        self.lifted_once = False
        self.episode_return = 0.0
        self.last_success = False

        reset_piper(self.robot, args_cli.open_gripper)
        self._write_target_pose(self.orange_start)
        self.robot.write_data_to_sim()
        self.target.write_data_to_sim()
        for _ in range(6):
            self.sim.step()
            self.robot.update(self.sim_dt)
            self.target.update(self.sim_dt)
            self.camera.update(self.sim_dt, force_recompute=True)
        return self._obs()

    def step(self, action: torch.Tensor) -> tuple[torch.Tensor, float, bool, dict[str, float]]:
        action = action.detach().clamp(-1.0, 1.0)
        joint_target = self.robot.data.joint_pos.clone()
        current_arm = self.robot.data.joint_pos[:, self.arm_ids]
        joint_target[:, self.arm_ids] = current_arm + args_cli.action_joint_scale * action[:, :6]

        close_alpha = 0.5 * (action[:, 6:7] + 1.0)
        gripper_target = args_cli.open_gripper * (1.0 - close_alpha) + args_cli.closed_gripper * close_alpha
        set_gripper_targets(self.robot, joint_target, float(gripper_target[0, 0].item()))
        joint_target = joint_target.clamp(
            self.robot.data.soft_joint_pos_limits[..., 0],
            self.robot.data.soft_joint_pos_limits[..., 1],
        )

        self.robot.set_joint_position_target(joint_target)
        self.robot.write_data_to_sim()

        tcp_before = self._tcp_pos()
        orange_before = self.target.data.root_pos_w.clone()
        dist_tcp_orange_before = torch.linalg.norm(tcp_before - orange_before, dim=1)
        closing = float(close_alpha.item()) > 0.65
        opening = float(close_alpha.item()) < 0.30

        if (
            not args_cli.disable_task_attachment
            and not self.attached
            and closing
            and float(dist_tcp_orange_before.item()) < args_cli.attach_grasp_radius
        ):
            self.attached = True

        if self.attached:
            held_pos = self._tcp_pos().clone()
            held_pos[:, 2] -= float(args_cli.grasp_lift)
            self._write_target_pose(held_pos)
            plate_xy_dist = torch.linalg.norm(held_pos[:, :2] - self.plate_goal[:, :2], dim=1)
            if opening and float(plate_xy_dist.item()) < args_cli.release_plate_radius:
                self.attached = False
                self._write_target_pose(self.plate_goal)

        self.target.write_data_to_sim()
        self.sim.step()
        self.robot.update(self.sim_dt)
        self.target.update(self.sim_dt)
        self.camera.update(self.sim_dt)

        self.episode_step += 1
        obs = self._obs()
        reward, info = self._reward(action)
        self.episode_return += reward
        done = bool(info["success"] > 0.5 or self.episode_step >= args_cli.episode_steps)
        self.last_success = bool(info["success"] > 0.5)
        return obs, reward, done, info

    def _reward(self, action: torch.Tensor) -> tuple[float, dict[str, float]]:
        tcp = self._tcp_pos()
        orange = self.target.data.root_pos_w.clone()
        tcp_to_orange = torch.linalg.norm(tcp - orange, dim=1)
        orange_to_plate_xy = torch.linalg.norm(orange[:, :2] - self.plate_goal[:, :2], dim=1)
        orange_height = orange[:, 2] - float(ORANGE_CENTER[2])

        close_to_orange = torch.exp(-18.0 * tcp_to_orange)
        lift_reward = torch.clamp(orange_height / 0.12, min=0.0, max=1.5)
        if float(orange_height.item()) > 0.07:
            self.lifted_once = True
        place_reward = torch.exp(-18.0 * orange_to_plate_xy) if self.lifted_once or self.attached else torch.zeros_like(close_to_orange)
        success = (orange_to_plate_xy < 0.065) & (torch.abs(orange[:, 2] - self.plate_goal[:, 2]) < 0.08)

        reward = (
            1.5 * close_to_orange
            + 2.0 * float(self.attached)
            + 2.0 * lift_reward
            + 4.0 * place_reward
            + 20.0 * success.float()
            - 0.02 * torch.sum(action * action, dim=1)
        )
        info = {
            "tcp_to_orange": float(tcp_to_orange.item()),
            "orange_to_plate_xy": float(orange_to_plate_xy.item()),
            "orange_height": float(orange_height.item()),
            "attached": float(self.attached),
            "success": float(success.float().item()),
        }
        return float(reward.item()), info


def _spawn_scene() -> SceneEntities:
    scene_usd = _resolve_usd_file(args_cli.scene_usd, "Kitchen scene USD")

    light_cfg = sim_utils.DomeLightCfg(intensity=2600.0, color=(0.82, 0.84, 0.86))
    light_cfg.func("/World/Light", light_cfg)

    scene_cfg = sim_utils.UsdFileCfg(usd_path=str(scene_usd))
    scene_cfg.func("/World/Kitchen", scene_cfg)

    if not args_cli.hide_workbench:
        workbench_cfg = sim_utils.CuboidCfg(
            size=(float(args_cli.workbench_size[0]), float(args_cli.workbench_size[1]), float(args_cli.workbench_height)),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.16, 0.18, 0.20), roughness=0.75),
        )
        workbench_cfg.func(
            "/World/PiperWorkbench",
            workbench_cfg,
            translation=(
                args_cli.workbench_pos[0],
                args_cli.workbench_pos[1],
                0.5 * float(args_cli.workbench_height),
            ),
        )

    robot_cfg = make_piper_cfg(
        PIPER_PRIM_PATH,
        pos=tuple(args_cli.robot_pos),
        rot=yaw_quat(args_cli.robot_yaw),
        disable_gravity=not args_cli.enable_robot_gravity,
        arm_stiffness=args_cli.arm_stiffness,
        arm_damping=args_cli.arm_damping,
        arm_effort_limit=args_cli.arm_effort_limit,
    )
    robot = Articulation(robot_cfg)
    target = RigidObject(RigidObjectCfg(prim_path=TARGET_PRIM_PATH))

    parent_path = f"{PIPER_PRIM_PATH}/{args_cli.camera_parent_body}"
    if not sim_utils.find_matching_prims(parent_path):
        raise RuntimeError(f"Could not find wrist-camera parent prim {parent_path!r}.")
    camera_cfg = CameraCfg(
        prim_path=f"{parent_path}/{WRIST_CAMERA_PRIM_NAME}",
        update_period=args_cli.camera_update_period,
        height=args_cli.camera_height,
        width=args_cli.camera_width,
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=18.0,
            focus_distance=0.35,
            horizontal_aperture=20.955,
            clipping_range=(0.02, 3.0),
        ),
        offset=CameraCfg.OffsetCfg(
            pos=HAND_CAMERA_POS,
            rot=HAND_CAMERA_QUAT,
            convention=args_cli.camera_convention,
        ),
    )
    return SceneEntities(robot=robot, target=target, wrist_camera=Camera(camera_cfg))


def _compute_gae(
    rewards: torch.Tensor,
    dones: torch.Tensor,
    values: torch.Tensor,
    next_value: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    advantages = torch.zeros_like(rewards)
    last_gae = 0.0
    for t in reversed(range(rewards.shape[0])):
        if t == rewards.shape[0] - 1:
            next_non_terminal = 1.0 - dones[t]
            next_values = next_value
        else:
            next_non_terminal = 1.0 - dones[t]
            next_values = values[t + 1]
        delta = rewards[t] + args_cli.gamma * next_values * next_non_terminal - values[t]
        last_gae = delta + args_cli.gamma * args_cli.gae_lambda * next_non_terminal * last_gae
        advantages[t] = last_gae
    returns = advantages + values
    return advantages, returns


def train() -> None:
    random.seed(args_cli.seed)
    np.random.seed(args_cli.seed)
    torch.manual_seed(args_cli.seed)
    _resolve_layout()

    args_cli.log_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = args_cli.checkpoint or (args_cli.log_dir / "piper_wrist_ppo.pt")

    sim_cfg = sim_utils.SimulationCfg(dt=1.0 / 120.0, device=args_cli.device)
    sim = sim_utils.SimulationContext(sim_cfg)
    sim.set_camera_view(eye=[2.35, -2.25, 1.65], target=[2.05, -0.45, 1.0])
    entities = _spawn_scene()
    sim.reset()
    env = KitchenPiperVisionEnv(sim, entities)
    obs = env.reset()

    policy = VisionActorCritic(action_dim=7).to(sim.device)
    optimizer = torch.optim.Adam(policy.parameters(), lr=args_cli.learning_rate, eps=1.0e-5)

    _log(f"[INFO]: RL scene ready. Arm joints={env.arm_names}; gripper joints={env.gripper_names}; IK body={env.ee_body_name}")
    _log(f"[INFO]: Policy input is wrist RGB only: {args_cli.camera_width}x{args_cli.camera_height}.")

    global_step = 0
    episode_count = 0
    recent_returns: list[float] = []
    recent_success: list[float] = []
    try:
        for update in range(1, args_cli.max_updates + 1):
            obs_buf = torch.zeros(
                (args_cli.steps_per_update, 1, 3, args_cli.camera_height, args_cli.camera_width),
                device=sim.device,
            )
            action_buf = torch.zeros((args_cli.steps_per_update, 1, 7), device=sim.device)
            logprob_buf = torch.zeros((args_cli.steps_per_update, 1), device=sim.device)
            reward_buf = torch.zeros((args_cli.steps_per_update, 1), device=sim.device)
            done_buf = torch.zeros((args_cli.steps_per_update, 1), device=sim.device)
            value_buf = torch.zeros((args_cli.steps_per_update, 1), device=sim.device)

            last_info: dict[str, float] = {}
            for step in range(args_cli.steps_per_update):
                global_step += 1
                obs_buf[step] = obs
                with torch.no_grad():
                    action, logprob, _, value = policy.get_action_and_value(obs)
                action_buf[step] = action
                logprob_buf[step] = logprob
                value_buf[step] = value

                obs, reward, done, info = env.step(action)
                reward_buf[step] = reward
                done_buf[step] = float(done)
                last_info = info

                if done:
                    recent_returns.append(env.episode_return)
                    recent_success.append(1.0 if env.last_success else 0.0)
                    episode_count += 1
                    obs = env.reset()

            with torch.no_grad():
                _, _, _, next_value = policy.get_action_and_value(obs)
                advantages, returns = _compute_gae(
                    reward_buf.squeeze(-1),
                    done_buf.squeeze(-1),
                    value_buf.squeeze(-1),
                    next_value,
                )

            b_obs = obs_buf.reshape((-1, 3, args_cli.camera_height, args_cli.camera_width))
            b_actions = action_buf.reshape((-1, 7))
            b_logprobs = logprob_buf.reshape(-1)
            b_advantages = advantages.reshape(-1)
            b_returns = returns.reshape(-1)
            b_values = value_buf.reshape(-1)
            b_advantages = (b_advantages - b_advantages.mean()) / (b_advantages.std() + 1.0e-8)

            batch_size = b_obs.shape[0]
            indices = torch.arange(batch_size, device=sim.device)
            for _ in range(args_cli.ppo_epochs):
                perm = indices[torch.randperm(batch_size, device=sim.device)]
                for start in range(0, batch_size, args_cli.minibatch_size):
                    mb_idx = perm[start : start + args_cli.minibatch_size]
                    _, new_logprob, entropy, new_value = policy.get_action_and_value(b_obs[mb_idx], b_actions[mb_idx])
                    logratio = new_logprob - b_logprobs[mb_idx]
                    ratio = logratio.exp()
                    pg_loss_1 = -b_advantages[mb_idx] * ratio
                    pg_loss_2 = -b_advantages[mb_idx] * torch.clamp(
                        ratio,
                        1.0 - args_cli.clip_coef,
                        1.0 + args_cli.clip_coef,
                    )
                    pg_loss = torch.max(pg_loss_1, pg_loss_2).mean()
                    value_loss = 0.5 * ((new_value - b_returns[mb_idx]) ** 2).mean()
                    entropy_loss = entropy.mean()
                    loss = pg_loss - args_cli.entropy_coef * entropy_loss + args_cli.value_coef * value_loss

                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(policy.parameters(), args_cli.max_grad_norm)
                    optimizer.step()

            if update % 1 == 0:
                window_returns = recent_returns[-20:]
                window_success = recent_success[-20:]
                mean_return = float(np.mean(window_returns)) if window_returns else 0.0
                mean_success = float(np.mean(window_success)) if window_success else 0.0
                _log(
                    f"[INFO]: update={update:04d} global_step={global_step} episodes={episode_count} "
                    f"mean_return_20={mean_return:.3f} success_20={mean_success:.2f} "
                    f"last_tcp_to_orange={last_info.get('tcp_to_orange', 0.0):.3f} "
                    f"last_orange_to_plate={last_info.get('orange_to_plate_xy', 0.0):.3f} "
                    f"attached={last_info.get('attached', 0.0):.0f}"
                )

            if update % args_cli.save_interval == 0 or update == args_cli.max_updates:
                torch.save(
                    {
                        "model_state_dict": policy.state_dict(),
                        "update": update,
                        "global_step": global_step,
                        "camera_size": (args_cli.camera_width, args_cli.camera_height),
                        "camera_pos": HAND_CAMERA_POS,
                        "camera_quat_wxyz": HAND_CAMERA_QUAT,
                        "camera_convention": args_cli.camera_convention,
                        "action_dim": 7,
                        "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                    },
                    checkpoint,
                )
                _log(f"[INFO]: saved checkpoint to {checkpoint}")
    finally:
        simulation_app.close()


if __name__ == "__main__":
    train()
