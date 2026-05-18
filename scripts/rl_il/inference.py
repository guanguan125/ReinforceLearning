# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Run a trained Piper wrist-camera policy checkpoint in the kitchen scene.

Examples:

    ./isaaclab.sh -p my_projects/scripts/rl_il/inference.py
    ./isaaclab.sh -p my_projects/scripts/rl_il/inference.py --checkpoint my_projects/data/imitation/bc_policy.pt
    ./isaaclab.sh -p my_projects/scripts/rl_il/inference.py --checkpoint my_projects/data/rl/piper_wrist_ppo.pt --policy ppo
"""

from __future__ import annotations

import argparse
import math
import sys
import time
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
DEFAULT_BC_CHECKPOINT = PROJECT_ROOT / "data" / "imitation" / "bc_policy.pt"
DEFAULT_PPO_CHECKPOINT = PROJECT_ROOT / "data" / "rl" / "piper_wrist_ppo.pt"
USD_FILE_SUFFIXES = {".usd", ".usda", ".usdc"}

PIPER_PRIM_PATH = "/World/Piper"
TARGET_PRIM_PATH = "/World/Kitchen/Orange001/Orange001"
WRIST_CAMERA_PRIM_NAME = "InferenceHandCamera"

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


parser = argparse.ArgumentParser(description="Run a Piper orange-to-plate .pt policy checkpoint.")
parser.add_argument("--checkpoint", type=Path, default=None, help="Path to bc_policy.pt or piper_wrist_ppo.pt.")
parser.add_argument("--policy", choices=("auto", "bc", "ppo"), default="auto", help="Checkpoint/policy type.")
parser.add_argument("--scene_usd", type=Path, default=DEFAULT_SCENE_USD)
parser.add_argument("--max_steps", type=int, default=1600)
parser.add_argument("--seed", type=int, default=13)
parser.add_argument(
    "--camera_width",
    type=int,
    default=None,
    help="Wrist camera width. Defaults to checkpoint camera_size when available, otherwise 96.",
)
parser.add_argument(
    "--camera_height",
    type=int,
    default=None,
    help="Wrist camera height. Defaults to checkpoint camera_size when available, otherwise 96.",
)
parser.add_argument("--camera_update_period", type=float, default=1.0 / 30.0)
parser.add_argument("--camera_parent_body", type=str, default="link6")
parser.add_argument("--camera_convention", choices=("world", "ros", "opengl"), default="opengl")
parser.add_argument("--ee_body_name", type=str, default="auto")
parser.add_argument("--tcp_offset", type=float, nargs=3, default=(0.0, 0.0, 0.12))
parser.add_argument("--open_gripper", type=float, default=0.035)
parser.add_argument("--closed_gripper", type=float, default=0.0)
parser.add_argument("--action_joint_scale", type=float, default=0.018, help="PPO joint delta scale.")
parser.add_argument("--bc_blend", type=float, default=1.0, help="Blend from current joints to BC predicted target.")
parser.add_argument("--grasp_lift", type=float, default=0.04)
parser.add_argument("--attach_grasp_radius", type=float, default=0.06)
parser.add_argument("--release_plate_radius", type=float, default=0.08)
parser.add_argument("--disable_task_attachment", action="store_true")
parser.add_argument("--target_jitter_xy", type=float, default=0.0)
parser.add_argument("--plate_jitter_xy", type=float, default=0.0)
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
parser.add_argument("--record_video", action="store_true")
parser.add_argument("--video_path", type=Path, default=PROJECT_ROOT / "data" / "inference.mp4")
parser.add_argument("--video_interval", type=int, default=4)
parser.add_argument("--print_interval", type=int, default=120)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True
args_cli.scene_usd = _resolve_usd_file(args_cli.scene_usd, "Kitchen scene USD")


def _prelaunch_checkpoint_path() -> Path:
    if args_cli.checkpoint is not None:
        return args_cli.checkpoint.expanduser().resolve()
    if DEFAULT_BC_CHECKPOINT.exists():
        return DEFAULT_BC_CHECKPOINT
    return DEFAULT_PPO_CHECKPOINT


def _apply_camera_size_defaults() -> None:
    width, height = 96, 96
    checkpoint_path = _prelaunch_checkpoint_path()
    if checkpoint_path.exists():
        try:
            checkpoint = torch.load(checkpoint_path, map_location="cpu")
            camera_size = checkpoint.get("camera_size") if isinstance(checkpoint, dict) else None
            if camera_size is not None and len(camera_size) == 2:
                width, height = int(camera_size[0]), int(camera_size[1])
        except Exception:
            pass
    if args_cli.camera_width is None:
        args_cli.camera_width = width
    if args_cli.camera_height is None:
        args_cli.camera_height = height


_apply_camera_size_defaults()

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


class BCPolicy(torch.nn.Module):
    """Same architecture used by kitchen_piper_imitation_learning.py."""

    def __init__(self, joint_dim: int, out_dim: int):
        super().__init__()
        self.encoder = torch.nn.Sequential(
            torch.nn.Conv2d(3, 24, kernel_size=5, stride=2, padding=2),
            torch.nn.ReLU(inplace=True),
            torch.nn.Conv2d(24, 48, kernel_size=3, stride=2, padding=1),
            torch.nn.ReLU(inplace=True),
            torch.nn.Conv2d(48, 64, kernel_size=3, stride=2, padding=1),
            torch.nn.ReLU(inplace=True),
            torch.nn.AdaptiveAvgPool2d((4, 4)),
            torch.nn.Flatten(),
        )
        self.head = torch.nn.Sequential(
            torch.nn.Linear(64 * 4 * 4 + joint_dim, 256),
            torch.nn.ReLU(inplace=True),
            torch.nn.Linear(256, 256),
            torch.nn.ReLU(inplace=True),
            torch.nn.Linear(256, out_dim),
        )

    def forward(self, image: torch.Tensor, joint_pos: torch.Tensor) -> torch.Tensor:
        features = self.encoder(image)
        return self.head(torch.cat((features, joint_pos), dim=-1))


class VisionActorCritic(torch.nn.Module):
    """Same actor used by kitchen_piper_rl_wrist_camera.py."""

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


def _log(message: str) -> None:
    print(message, flush=True)


def _resolve_default_checkpoint() -> Path:
    return _prelaunch_checkpoint_path()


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


def _sample_xy(center: tuple[float, float, float], jitter: float, device: str) -> torch.Tensor:
    pos = torch.tensor([center], dtype=torch.float32, device=device)
    if jitter > 0.0:
        pos[:, 0] += float(np.random.uniform(-jitter, jitter))
        pos[:, 1] += float(np.random.uniform(-jitter, jitter))
    return pos


def _spawn_scene() -> tuple[Articulation, RigidObject, Camera]:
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
    return robot, target, Camera(camera_cfg)


def _write_target_pose(target: RigidObject, pos_w: torch.Tensor) -> None:
    pose = target.data.root_state_w[:, :7].clone()
    vel = target.data.root_state_w[:, 7:].clone()
    pose[:, :3] = pos_w.to(device=target.device, dtype=torch.float32)
    pose[:, 3:7] = torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float32, device=target.device)
    vel[:] = 0.0
    target.write_root_pose_to_sim(pose)
    target.write_root_velocity_to_sim(vel)


def _camera_obs(camera: Camera, device: str) -> torch.Tensor:
    camera.update(0.0, force_recompute=True)
    rgb_tensor = camera.data.output.get("rgb")
    if rgb_tensor is None or rgb_tensor.numel() == 0:
        return torch.zeros((1, 3, args_cli.camera_height, args_cli.camera_width), dtype=torch.float32, device=device)
    rgb = rgb_tensor[..., :3].float()
    if torch.max(rgb) > 2.0:
        rgb = rgb / 255.0
    return rgb.permute(0, 3, 1, 2).contiguous()


def _camera_frame_uint8(camera: Camera) -> np.ndarray:
    rgb_tensor = camera.data.output.get("rgb")
    if rgb_tensor is None or rgb_tensor.numel() == 0:
        return np.zeros((args_cli.camera_height, args_cli.camera_width, 3), dtype=np.uint8)
    rgb = rgb_tensor[0, ..., :3].detach().cpu().numpy()
    if rgb.dtype != np.uint8:
        scale = 255.0 if float(np.nanmax(rgb)) <= 1.0 else 1.0
        rgb = np.clip(rgb * scale, 0.0, 255.0).astype(np.uint8)
    return rgb


def _save_video(frames: list[np.ndarray]) -> None:
    if not frames:
        return
    args_cli.video_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import imageio.v2 as imageio

        imageio.mimsave(args_cli.video_path, frames, fps=max(1, int(120 / max(1, args_cli.video_interval))))
        _log(f"[INFO]: Saved inference video to {args_cli.video_path}")
    except Exception as exc:
        _log(f"[WARN]: Could not save inference video: {exc}")


def _load_policy(checkpoint_path: Path, device: str) -> tuple[str, torch.nn.Module, dict[str, Any]]:
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    state_dict = checkpoint.get("model_state_dict", checkpoint)

    policy_type = args_cli.policy
    if policy_type == "auto":
        if isinstance(checkpoint, dict) and "joint_dim" in checkpoint:
            policy_type = "bc"
        elif isinstance(checkpoint, dict) and "action_dim" in checkpoint:
            policy_type = "ppo"
        else:
            raise RuntimeError("Could not auto-detect checkpoint type. Use --policy bc or --policy ppo.")

    if policy_type == "bc":
        joint_dim = int(checkpoint.get("joint_dim", 8))
        out_dim = int(checkpoint.get("out_dim", 8))
        model = BCPolicy(joint_dim=joint_dim, out_dim=out_dim).to(device)
    else:
        action_dim = int(checkpoint.get("action_dim", 7))
        model = VisionActorCritic(action_dim=action_dim).to(device)

    model.load_state_dict(state_dict)
    model.eval()
    return policy_type, model, checkpoint if isinstance(checkpoint, dict) else {}


def main() -> None:
    np.random.seed(args_cli.seed)
    torch.manual_seed(args_cli.seed)
    _resolve_layout()

    checkpoint_path = _resolve_default_checkpoint()
    sim_cfg = sim_utils.SimulationCfg(dt=1.0 / 120.0, device=args_cli.device)
    sim = sim_utils.SimulationContext(sim_cfg)
    sim.set_camera_view(eye=[2.35, -2.25, 1.65], target=[2.05, -0.45, 1.0])

    robot, target, camera = _spawn_scene()
    sim.reset()

    device = sim.device
    policy_type, policy, checkpoint = _load_policy(checkpoint_path, device)
    sim_dt = sim.get_physics_dt()

    reset_piper(robot, args_cli.open_gripper)
    orange_start = _sample_xy(ORANGE_CENTER, args_cli.target_jitter_xy, device)
    plate_goal = _sample_xy(PLATE_CENTER, args_cli.plate_jitter_xy, device)
    _write_target_pose(target, orange_start)

    robot.write_data_to_sim()
    target.write_data_to_sim()
    for _ in range(8):
        sim.step()
        robot.update(sim_dt)
        target.update(sim_dt)
        camera.update(sim_dt, force_recompute=True)

    arm_ids, arm_names = robot.find_joints(ARM_JOINT_PATTERN, preserve_order=True)
    gripper_ids, gripper_names = robot.find_joints(GRIPPER_JOINT_PATTERN, preserve_order=True)
    ee_body_id, ee_body_name = resolve_ee_body(robot, args_cli.ee_body_name)
    if len(arm_ids) != 6 or len(gripper_ids) != 2:
        raise RuntimeError(f"Unexpected Piper joints: arm={arm_names}, gripper={gripper_names}")

    tcp_offset = torch.tensor([args_cli.tcp_offset], dtype=torch.float32, device=device)
    attached = False
    frames: list[np.ndarray] = []
    start_time = time.time()

    _log(f"[INFO]: Loaded {policy_type.upper()} checkpoint: {checkpoint_path}")
    if "camera_size" in checkpoint:
        _log(f"[INFO]: Checkpoint camera_size={checkpoint['camera_size']}; runtime={args_cli.camera_width}x{args_cli.camera_height}")
    _log(f"[INFO]: Arm joints={arm_names}; gripper joints={gripper_names}; EE body={ee_body_name}")
    _log(f"[INFO]: Orange start={orange_start[0].detach().cpu().numpy()} plate_goal={plate_goal[0].detach().cpu().numpy()}")

    try:
        for step in range(args_cli.max_steps):
            obs = _camera_obs(camera, device)
            joint_target = robot.data.joint_pos.clone()

            with torch.no_grad():
                if policy_type == "bc":
                    pred_target = policy(obs, robot.data.joint_pos)
                    blend = float(np.clip(args_cli.bc_blend, 0.0, 1.0))
                    joint_target = (1.0 - blend) * robot.data.joint_pos + blend * pred_target
                else:
                    mean, _, _ = policy(obs)
                    action = mean.clamp(-1.0, 1.0)
                    current_arm = robot.data.joint_pos[:, arm_ids]
                    joint_target[:, arm_ids] = current_arm + args_cli.action_joint_scale * action[:, :6]
                    close_alpha = 0.5 * (action[:, 6:7] + 1.0)
                    gripper_target = args_cli.open_gripper * (1.0 - close_alpha) + args_cli.closed_gripper * close_alpha
                    set_gripper_targets(robot, joint_target, float(gripper_target[0, 0].item()))

            joint_target = joint_target.clamp(
                robot.data.soft_joint_pos_limits[..., 0],
                robot.data.soft_joint_pos_limits[..., 1],
            )
            robot.set_joint_position_target(joint_target)
            robot.write_data_to_sim()

            tcp_pos = robot.data.body_pos_w[:, ee_body_id] + quat_apply(robot.data.body_quat_w[:, ee_body_id], tcp_offset)
            orange_pos = target.data.root_pos_w.clone()
            tcp_to_orange = torch.linalg.norm(tcp_pos - orange_pos, dim=1)
            gripper_mean = torch.mean(joint_target[:, gripper_ids], dim=1)
            closing = float(gripper_mean.item()) < 0.5 * (args_cli.open_gripper + args_cli.closed_gripper)
            opening = not closing

            if (
                not args_cli.disable_task_attachment
                and not attached
                and closing
                and float(tcp_to_orange.item()) < args_cli.attach_grasp_radius
            ):
                attached = True

            if attached:
                held_pos = tcp_pos.clone()
                held_pos[:, 2] -= float(args_cli.grasp_lift)
                _write_target_pose(target, held_pos)
                plate_xy_dist_now = torch.linalg.norm(held_pos[:, :2] - plate_goal[:, :2], dim=1)
                if opening and float(plate_xy_dist_now.item()) < args_cli.release_plate_radius:
                    attached = False
                    _write_target_pose(target, plate_goal)

            target.write_data_to_sim()
            sim.step()
            robot.update(sim_dt)
            target.update(sim_dt)
            camera.update(sim_dt)

            if args_cli.record_video and step % max(1, args_cli.video_interval) == 0:
                camera.update(0.0, force_recompute=True)
                frames.append(_camera_frame_uint8(camera))

            orange_pos = target.data.root_pos_w.clone()
            plate_xy_dist = torch.linalg.norm(orange_pos[:, :2] - plate_goal[:, :2], dim=1)
            plate_z_dist = torch.abs(orange_pos[:, 2] - plate_goal[:, 2])
            success = bool((plate_xy_dist < 0.075).item() and (plate_z_dist < 0.08).item())

            if step % max(1, args_cli.print_interval) == 0 or success:
                _log(
                    f"[INFO]: step={step} attached={int(attached)} success={success} "
                    f"tcp_to_orange={float(tcp_to_orange.item()):.3f} "
                    f"orange_to_plate_xy={float(plate_xy_dist.item()):.3f} "
                    f"orange={orange_pos[0].detach().cpu().numpy()}"
                )
            if success:
                _log(f"[INFO]: Success reached at step={step}.")
                break

        elapsed = time.time() - start_time
        _log(f"[INFO]: Inference finished in {elapsed:.1f}s.")
        _save_video(frames)
    finally:
        simulation_app.close()


if __name__ == "__main__":
    main()
