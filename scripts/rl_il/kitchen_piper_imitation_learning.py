# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Collect and train imitation data for Piper orange-to-plate.

Run from the IsaacLab repository root:

    ./isaaclab.sh -p my_projects/scripts/rl_il/kitchen_piper_imitation_learning.py --mode collect --episodes 3
    ./isaaclab.sh -p my_projects/scripts/rl_il/kitchen_piper_imitation_learning.py --mode collect --headless --episodes 3
    ./isaaclab.sh -p my_projects/scripts/rl_il/kitchen_piper_imitation_learning.py --mode train --epochs 25

The collector scripts a mildly randomized pick-and-place trajectory in the
existing kitchen scene, records wrist-camera and third-person RGB frames plus
joint state/action arrays, and stores episodes under ``my_projects/data/imitation``.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from typing import Any

import numpy as np
import torch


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
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "imitation"
USD_FILE_SUFFIXES = {".usd", ".usda", ".usdc"}

PIPER_PRIM_PATH = "/World/Piper"
TARGET_PRIM_PATH = "/World/Kitchen/Orange001/Orange001"
WRIST_CAMERA_PRIM_NAME = "HandCamera"
THIRD_PERSON_CAMERA_PRIM_PATH = "/World/ThirdPersonCamera"
WRIST_CAMERA_WINDOW_NAME = "Piper Wrist Camera"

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
    """Convert URDF fixed-joint roll/pitch/yaw to Isaac/USD quaternion order."""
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


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Piper kitchen imitation-data collection and BC training.")
    parser.add_argument("--mode", choices=("collect", "train"), default="collect")
    parser.add_argument("--data_dir", type=Path, default=DEFAULT_DATA_DIR)

    # collection
    parser.add_argument("--scene_usd", type=Path, default=DEFAULT_SCENE_USD)
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--max_episode_steps", type=int, default=2400)
    parser.add_argument("--record_interval", type=int, default=4)
    parser.add_argument("--video_fps", type=int, default=30)
    parser.add_argument("--camera_width", type=int, default=128)
    parser.add_argument("--camera_height", type=int, default=128)
    parser.add_argument("--camera_update_period", type=float, default=1.0 / 30.0)
    parser.add_argument("--camera_parent_body", type=str, default="link6")
    parser.add_argument("--camera_convention", choices=("world", "ros", "opengl"), default="opengl")
    parser.add_argument("--third_person_camera_width", type=int, default=640)
    parser.add_argument("--third_person_camera_height", type=int, default=360)
    parser.add_argument("--third_person_camera_update_period", type=float, default=1.0 / 30.0)
    parser.add_argument("--third_person_eye", type=float, nargs=3, default=(2.35, -2.25, 1.65))
    parser.add_argument("--third_person_target", type=float, nargs=3, default=(2.05, -0.45, 1.0))
    parser.add_argument("--third_person_focal_length", type=float, default=22.0)
    parser.add_argument("--disable_wrist_viewport", action="store_true")
    parser.add_argument("--wrist_viewport_width", type=int, default=320)
    parser.add_argument("--wrist_viewport_height", type=int, default=240)
    parser.add_argument("--wrist_viewport_x", type=int, default=24)
    parser.add_argument("--wrist_viewport_y", type=int, default=64)
    parser.add_argument("--ee_body_name", type=str, default="auto")
    parser.add_argument("--open_gripper", type=float, default=0.035)
    parser.add_argument("--closed_gripper", type=float, default=0.012)
    parser.add_argument("--pregrasp_lift", type=float, default=0.17)
    parser.add_argument("--grasp_lift", type=float, default=0.052)
    parser.add_argument("--lift_height", type=float, default=0.12)
    parser.add_argument("--plate_above_lift", type=float, default=0.08)
    parser.add_argument("--retreat_lift", type=float, default=0.14)
    parser.add_argument("--tcp_offset", type=float, nargs=3, default=(0.0, 0.0, 0.12))
    parser.add_argument("--reach_tolerance", type=float, default=0.025)
    parser.add_argument("--stable_steps", type=int, default=12)
    parser.add_argument("--close_steps", type=int, default=90)
    parser.add_argument("--open_steps", type=int, default=60)
    parser.add_argument("--stage_timeout_steps", type=int, default=360)
    parser.add_argument("--max_joint_step", type=float, default=0.018)
    parser.add_argument("--grasp_max_joint_step", type=float, default=0.006)
    parser.add_argument("--target_jitter_xy", type=float, default=0.018)
    parser.add_argument("--plate_jitter_xy", type=float, default=0.035)
    parser.add_argument("--hide_workbench", action="store_true")
    parser.add_argument("--robot_pos", type=float, nargs=3, default=None)
    parser.add_argument("--robot_yaw", type=float, default=None)
    parser.add_argument("--workbench_offset_y", type=float, default=0.48)
    parser.add_argument("--workbench_size", type=float, nargs=2, default=(0.56, 0.24))
    parser.add_argument("--workbench_height", type=float, default=0.92)
    parser.add_argument("--enable_robot_gravity", action="store_true")
    parser.add_argument("--arm_stiffness", type=float, default=300.0)
    parser.add_argument("--arm_damping", type=float, default=24.0)
    parser.add_argument("--arm_effort_limit", type=float, default=220.0)
    parser.add_argument("--debug", action="store_true")

    # training
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--learning_rate", type=float, default=3.0e-4)
    parser.add_argument("--val_fraction", type=float, default=0.1)
    parser.add_argument("--checkpoint", type=Path, default=None)
    return parser


def _log(message: str) -> None:
    print(message, flush=True)


def _resolve_layout(args: argparse.Namespace) -> None:
    target_x, target_y, _ = ORANGE_CENTER
    workbench_pos = (target_x, target_y - float(args.workbench_offset_y))
    workbench_front_y = workbench_pos[1] + 0.5 * float(args.workbench_size[1])

    if args.robot_pos is None:
        args.robot_pos = (target_x, workbench_front_y - 0.02, float(args.workbench_height))
    else:
        args.robot_pos = tuple(float(v) for v in args.robot_pos)

    if args.robot_yaw is None:
        args.robot_yaw = math.atan2(target_y - args.robot_pos[1], target_x - args.robot_pos[0])

    args.workbench_pos = workbench_pos


class PickPlaceStage(IntEnum):
    MOVE_ABOVE_ORANGE = 0
    DESCEND_ORANGE = 1
    CLOSE_GRIPPER = 2
    LIFT_ORANGE = 3
    MOVE_ABOVE_PLATE = 4
    DESCEND_PLATE = 5
    OPEN_GRIPPER = 6
    RETREAT = 7
    DONE = 8


@dataclass
class EpisodeGoal:
    orange_start: torch.Tensor
    plate_goal: torch.Tensor
    pregrasp_lift: float
    lift_height: float
    plate_above_lift: float


@dataclass
class SceneEntities:
    robot: Any
    target: Any
    wrist_camera: Any
    third_person_camera: Any
    wrist_camera_viewport_window: Any | None = None


class ImageJointDataset(torch.utils.data.Dataset):
    """Simple behavior-cloning dataset from saved collector ``.npz`` files."""

    def __init__(self, episode_paths: list[Path]):
        images: list[np.ndarray] = []
        joints: list[np.ndarray] = []
        labels: list[np.ndarray] = []
        for path in episode_paths:
            with np.load(path, allow_pickle=False) as data:
                image_key = "wrist_images" if "wrist_images" in data else "images"
                if image_key not in data or data[image_key].shape[0] < 2:
                    continue
                images.append(data[image_key][:-1])
                joints.append(data["joint_pos"][:-1].astype(np.float32))
                labels.append(data["joint_targets"][:-1].astype(np.float32))

        if not images:
            raise RuntimeError(f"No usable episodes found in: {[str(p) for p in episode_paths]}")

        self.images = np.concatenate(images, axis=0)
        self.joints = np.concatenate(joints, axis=0)
        self.labels = np.concatenate(labels, axis=0)

    def __len__(self) -> int:
        return int(self.images.shape[0])

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        image = torch.from_numpy(self.images[index]).float().permute(2, 0, 1) / 255.0
        joint = torch.from_numpy(self.joints[index]).float()
        label = torch.from_numpy(self.labels[index]).float()
        return image, joint, label


class BCPolicy(torch.nn.Module):
    """Small CNN policy that predicts the next Piper joint target."""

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


def train_bc(args: argparse.Namespace) -> None:
    data_dir = args.data_dir.expanduser().resolve()
    episode_paths = sorted(data_dir.glob("episode_*.npz"))
    if not episode_paths:
        raise RuntimeError(f"No episode_*.npz files found under {data_dir}")

    random.Random(args.seed).shuffle(episode_paths)
    val_count = max(1, int(len(episode_paths) * args.val_fraction)) if len(episode_paths) > 1 else 0
    val_paths = episode_paths[:val_count]
    train_paths = episode_paths[val_count:] or episode_paths

    train_set = ImageJointDataset(train_paths)
    val_set = ImageJointDataset(val_paths) if val_paths else None
    train_loader = torch.utils.data.DataLoader(train_set, batch_size=args.batch_size, shuffle=True, drop_last=False)
    val_loader = (
        torch.utils.data.DataLoader(val_set, batch_size=args.batch_size, shuffle=False, drop_last=False)
        if val_set is not None
        else None
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    joint_dim = train_set.joints.shape[1]
    out_dim = train_set.labels.shape[1]
    model = BCPolicy(joint_dim, out_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1.0e-4)
    loss_fn = torch.nn.SmoothL1Loss()

    best_val = float("inf")
    checkpoint = args.checkpoint or (data_dir / "bc_policy.pt")
    checkpoint.parent.mkdir(parents=True, exist_ok=True)

    _log(f"[INFO]: Training BC policy on {len(train_set)} samples from {len(train_paths)} episodes.")
    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        train_items = 0
        for image, joint_pos, label in train_loader:
            image = image.to(device)
            joint_pos = joint_pos.to(device)
            label = label.to(device)
            pred = model(image, joint_pos)
            loss = loss_fn(pred, label)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss += float(loss.item()) * image.shape[0]
            train_items += image.shape[0]

        val_loss = train_loss / max(train_items, 1)
        if val_loader is not None:
            model.eval()
            val_sum = 0.0
            val_items = 0
            with torch.no_grad():
                for image, joint_pos, label in val_loader:
                    image = image.to(device)
                    joint_pos = joint_pos.to(device)
                    label = label.to(device)
                    pred = model(image, joint_pos)
                    loss = loss_fn(pred, label)
                    val_sum += float(loss.item()) * image.shape[0]
                    val_items += image.shape[0]
            val_loss = val_sum / max(val_items, 1)

        _log(f"[INFO]: epoch={epoch:03d} train_loss={train_loss / max(train_items, 1):.6f} val_loss={val_loss:.6f}")
        if val_loss <= best_val:
            best_val = val_loss
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "joint_dim": joint_dim,
                    "out_dim": out_dim,
                    "camera_size": (int(train_set.images.shape[2]), int(train_set.images.shape[1])),
                    "train_episodes": [str(p) for p in train_paths],
                    "val_episodes": [str(p) for p in val_paths],
                },
                checkpoint,
            )
            _log(f"[INFO]: saved best checkpoint to {checkpoint}")


def _write_video(frames: np.ndarray, path: Path, fps: int) -> None:
    if frames.size == 0:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import imageio.v2 as imageio

        imageio.mimsave(path, list(frames), fps=fps)
        return
    except Exception as exc:
        _log(f"[WARN]: imageio video writer failed for {path}: {exc}")

    try:
        import cv2

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(path), fourcc, float(fps), (frames.shape[2], frames.shape[1]))
        for frame in frames:
            writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        writer.release()
    except Exception as exc:
        _log(f"[WARN]: cv2 video writer failed for {path}: {exc}")


def _collect_main(args: argparse.Namespace) -> None:
    from isaaclab.app import AppLauncher

    args.enable_cameras = True
    _resolve_layout(args)
    app_launcher = AppLauncher(args)
    simulation_app = app_launcher.app

    import isaaclab.sim as sim_utils
    from isaaclab.assets import Articulation, RigidObject, RigidObjectCfg
    from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg
    from isaaclab.sensors import Camera, CameraCfg
    from isaaclab.utils.math import quat_apply, subtract_frame_transforms

    from piper_common import (
        ARM_JOINT_PATTERN,
        GRIPPER_JOINT_PATTERN,
        make_piper_cfg,
        reset_piper,
        resolve_ee_body,
        set_gripper_targets,
        yaw_quat,
    )

    def spawn_kitchen() -> None:
        scene_usd = _resolve_usd_file(args.scene_usd, "Kitchen scene USD")
        scene_cfg = sim_utils.UsdFileCfg(usd_path=str(scene_usd))
        scene_cfg.func("/World/Kitchen", scene_cfg)

    def spawn_workbench() -> None:
        if args.hide_workbench:
            return
        workbench_cfg = sim_utils.CuboidCfg(
            size=(float(args.workbench_size[0]), float(args.workbench_size[1]), float(args.workbench_height)),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.16, 0.18, 0.20), roughness=0.75),
        )
        workbench_cfg.func(
            "/World/PiperWorkbench",
            workbench_cfg,
            translation=(args.workbench_pos[0], args.workbench_pos[1], 0.5 * float(args.workbench_height)),
        )

    def make_wrist_camera() -> Camera:
        parent_path = f"{PIPER_PRIM_PATH}/{args.camera_parent_body}"
        if not sim_utils.find_matching_prims(parent_path):
            raise RuntimeError(f"Could not find wrist-camera parent prim {parent_path!r}.")
        camera_cfg = CameraCfg(
            prim_path=f"{parent_path}/{WRIST_CAMERA_PRIM_NAME}",
            update_period=args.camera_update_period,
            height=args.camera_height,
            width=args.camera_width,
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
                convention=args.camera_convention,
            ),
        )
        return Camera(camera_cfg)

    def make_third_person_camera() -> Camera:
        camera_cfg = CameraCfg(
            prim_path=THIRD_PERSON_CAMERA_PRIM_PATH,
            update_period=args.third_person_camera_update_period,
            height=args.third_person_camera_height,
            width=args.third_person_camera_width,
            data_types=["rgb"],
            spawn=sim_utils.PinholeCameraCfg(
                focal_length=args.third_person_focal_length,
                focus_distance=1.8,
                horizontal_aperture=20.955,
                clipping_range=(0.05, 8.0),
            ),
            offset=CameraCfg.OffsetCfg(
                pos=(0.0, 0.0, 0.0),
                rot=(1.0, 0.0, 0.0, 0.0),
                convention="world",
            ),
        )
        return Camera(camera_cfg)

    def configure_viewports(entities: SceneEntities) -> None:
        sim.set_camera_view(args.third_person_eye, args.third_person_target, entities.third_person_camera.cfg.prim_path)
        if getattr(args, "headless", False):
            _log("[INFO]: Headless mode enabled: viewport windows are not shown.")
            return

        try:
            from omni.kit.viewport.utility import get_active_viewport, get_viewport_from_window_name

            main_viewport = get_viewport_from_window_name("Viewport") or get_active_viewport()
            if main_viewport is not None:
                main_viewport.set_active_camera(entities.third_person_camera.cfg.prim_path)
                if hasattr(main_viewport, "updates_enabled"):
                    main_viewport.updates_enabled = True
                _log(f"[INFO]: Main viewport is showing third-person camera: {entities.third_person_camera.cfg.prim_path}")
            else:
                _log("[WARN]: Could not find the main Isaac Sim viewport for third-person camera display.")
        except Exception as exc:
            _log(f"[WARN]: Could not set main viewport to third-person camera: {exc}")

        if args.disable_wrist_viewport:
            return
        try:
            from isaacsim.core.utils.viewports import create_viewport_for_camera

            viewport_window = create_viewport_for_camera(
                viewport_name=WRIST_CAMERA_WINDOW_NAME,
                camera_prim_path=entities.wrist_camera.cfg.prim_path,
                width=args.wrist_viewport_width,
                height=args.wrist_viewport_height,
                position_x=args.wrist_viewport_x,
                position_y=args.wrist_viewport_y,
            )
            viewport_window.visible = True
            viewport_window.viewport_api.updates_enabled = True
            entities.wrist_camera_viewport_window = viewport_window
            _log(f"[INFO]: Small viewport is showing wrist camera: {entities.wrist_camera.cfg.prim_path}")
        except Exception as exc:
            _log(f"[WARN]: Could not create wrist-camera viewport window: {exc}")

    def close_viewport_window(viewport_window: Any | None) -> None:
        if viewport_window is None:
            return
        try:
            viewport_window.destroy()
        except Exception:
            try:
                viewport_window.visible = False
            except Exception:
                pass

    def design_scene() -> SceneEntities:
        light_cfg = sim_utils.DomeLightCfg(intensity=2600.0, color=(0.82, 0.84, 0.86))
        light_cfg.func("/World/Light", light_cfg)
        spawn_kitchen()
        spawn_workbench()
        robot_cfg = make_piper_cfg(
            PIPER_PRIM_PATH,
            pos=tuple(args.robot_pos),
            rot=yaw_quat(args.robot_yaw),
            disable_gravity=not args.enable_robot_gravity,
            arm_stiffness=args.arm_stiffness,
            arm_damping=args.arm_damping,
            arm_effort_limit=args.arm_effort_limit,
        )
        return SceneEntities(
            robot=Articulation(robot_cfg),
            target=RigidObject(RigidObjectCfg(prim_path=TARGET_PRIM_PATH)),
            wrist_camera=make_wrist_camera(),
            third_person_camera=make_third_person_camera(),
        )

    def random_goal(device: str) -> EpisodeGoal:
        orange = torch.tensor([ORANGE_CENTER], dtype=torch.float32, device=device)
        plate = torch.tensor([PLATE_CENTER], dtype=torch.float32, device=device)
        orange[:, 0] += random.uniform(-args.target_jitter_xy, args.target_jitter_xy)
        orange[:, 1] += random.uniform(-args.target_jitter_xy, args.target_jitter_xy)
        plate[:, 0] += random.uniform(-args.plate_jitter_xy, args.plate_jitter_xy)
        plate[:, 1] += random.uniform(-args.plate_jitter_xy, args.plate_jitter_xy)
        return EpisodeGoal(
            orange_start=orange,
            plate_goal=plate,
            pregrasp_lift=args.pregrasp_lift + random.uniform(-0.025, 0.025),
            lift_height=args.lift_height + random.uniform(-0.015, 0.025),
            plate_above_lift=max(0.04, args.plate_above_lift + random.uniform(-0.01, 0.02)),
        )

    def write_target_pose(target: RigidObject, pos_w: torch.Tensor) -> None:
        pose = target.data.root_state_w[:, :7].clone()
        vel = target.data.root_state_w[:, 7:].clone()
        pose[:, :3] = pos_w.to(device=target.device, dtype=torch.float32)
        pose[:, 3:7] = torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float32, device=target.device)
        vel[:] = 0.0
        target.write_root_pose_to_sim(pose)
        target.write_root_velocity_to_sim(vel)

    def target_tcp(stage: PickPlaceStage, goal: EpisodeGoal) -> torch.Tensor:
        if stage == PickPlaceStage.MOVE_ABOVE_ORANGE:
            target = goal.orange_start.clone()
            target[:, 2] += goal.pregrasp_lift
        elif stage in (PickPlaceStage.DESCEND_ORANGE, PickPlaceStage.CLOSE_GRIPPER):
            target = goal.orange_start.clone()
            target[:, 2] += args.grasp_lift
        elif stage == PickPlaceStage.LIFT_ORANGE:
            target = goal.orange_start.clone()
            target[:, 2] += args.grasp_lift + goal.lift_height
        elif stage == PickPlaceStage.MOVE_ABOVE_PLATE:
            target = goal.plate_goal.clone()
            target[:, 2] += args.grasp_lift + goal.plate_above_lift
        elif stage in (PickPlaceStage.DESCEND_PLATE, PickPlaceStage.OPEN_GRIPPER):
            target = goal.plate_goal.clone()
            target[:, 2] += args.grasp_lift
        elif stage in (PickPlaceStage.RETREAT, PickPlaceStage.DONE):
            target = goal.plate_goal.clone()
            target[:, 2] += args.grasp_lift + args.retreat_lift
        else:
            raise RuntimeError(f"Unsupported stage {stage}")
        return target

    def current_tcp(robot: Articulation, ee_body_id: int, device: str) -> torch.Tensor:
        tcp_offset = torch.tensor([args.tcp_offset], dtype=torch.float32, device=device)
        return robot.data.body_pos_w[:, ee_body_id] + quat_apply(robot.data.body_quat_w[:, ee_body_id], tcp_offset)

    def latest_rgb(camera: Camera, height: int, width: int) -> np.ndarray:
        rgb_tensor = camera.data.output.get("rgb")
        if rgb_tensor is None or rgb_tensor.numel() == 0:
            return np.zeros((height, width, 3), dtype=np.uint8)
        rgb = rgb_tensor[0].detach().cpu().numpy()
        if rgb.shape[-1] > 3:
            rgb = rgb[..., :3]
        if rgb.dtype != np.uint8:
            scale = 255.0 if float(np.nanmax(rgb)) <= 1.0 else 1.0
            rgb = np.clip(rgb * scale, 0.0, 255.0).astype(np.uint8)
        return rgb

    def save_episode(
        episode_index: int,
        success: bool,
        goal: EpisodeGoal,
        records: dict[str, list[np.ndarray]],
    ) -> Path:
        episode_dir = args.data_dir.expanduser().resolve()
        episode_dir.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        path = episode_dir / f"episode_{stamp}_{episode_index:04d}.npz"
        arrays = {key: np.asarray(value) for key, value in records.items()}
        arrays["success"] = np.asarray(success, dtype=np.bool_)
        arrays["orange_start"] = goal.orange_start.detach().cpu().numpy()
        arrays["plate_goal"] = goal.plate_goal.detach().cpu().numpy()
        np.savez_compressed(path, **arrays)
        if "wrist_images" in arrays:
            _write_video(arrays["wrist_images"], path.with_name(f"{path.stem}_wrist.mp4"), fps=args.video_fps)
        if "third_person_images" in arrays:
            _write_video(
                arrays["third_person_images"],
                path.with_name(f"{path.stem}_third_person.mp4"),
                fps=args.video_fps,
            )
        meta = {
            "success": bool(success),
            "episode_steps": int(arrays.get("stage", np.zeros(0)).shape[0]),
            "wrist_camera_parent_body": args.camera_parent_body,
            "wrist_camera_pos": HAND_CAMERA_POS,
            "wrist_camera_quat_wxyz": HAND_CAMERA_QUAT,
            "wrist_camera_convention": args.camera_convention,
            "wrist_camera_size": (args.camera_width, args.camera_height),
            "third_person_camera_prim_path": THIRD_PERSON_CAMERA_PRIM_PATH,
            "third_person_camera_eye": tuple(float(v) for v in args.third_person_eye),
            "third_person_camera_target": tuple(float(v) for v in args.third_person_target),
            "third_person_camera_size": (args.third_person_camera_width, args.third_person_camera_height),
            "grasp_magnet_enabled": False,
            "grasp_lift": float(args.grasp_lift),
            "grasp_max_joint_step": float(args.grasp_max_joint_step),
            "closed_gripper": float(args.closed_gripper),
            "data_keys": sorted(arrays.keys()),
        }
        path.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return path

    def check_success(goal: EpisodeGoal) -> bool:
        orange_pos = target.data.root_pos_w
        orange_to_plate_xy = torch.linalg.norm(orange_pos[:, :2] - goal.plate_goal[:, :2], dim=1)
        orange_to_plate_z = torch.abs(orange_pos[:, 2] - goal.plate_goal[:, 2])
        return bool((orange_to_plate_xy < 0.075).item() and (orange_to_plate_z < 0.08).item())

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    args.data_dir.mkdir(parents=True, exist_ok=True)

    sim_cfg = sim_utils.SimulationCfg(dt=1.0 / 120.0, device=args.device)
    sim = sim_utils.SimulationContext(sim_cfg)
    sim.set_camera_view(eye=args.third_person_eye, target=args.third_person_target)
    entities = design_scene()
    sim.reset()
    configure_viewports(entities)
    _log("[INFO]: Kitchen + Piper imitation collector is ready.")

    robot = entities.robot
    target = entities.target
    wrist_camera = entities.wrist_camera
    third_person_camera = entities.third_person_camera
    sim_dt = sim.get_physics_dt()

    reset_piper(robot, args.open_gripper)
    robot.write_data_to_sim()
    target.write_data_to_sim()
    sim.step()
    robot.update(sim_dt)
    target.update(sim_dt)
    wrist_camera.update(sim_dt, force_recompute=True)
    third_person_camera.update(sim_dt, force_recompute=True)

    arm_ids, arm_names = robot.find_joints(ARM_JOINT_PATTERN, preserve_order=True)
    gripper_ids, gripper_names = robot.find_joints(GRIPPER_JOINT_PATTERN, preserve_order=True)
    ee_body_id, ee_body_name = resolve_ee_body(robot, args.ee_body_name)
    if len(arm_ids) != 6 or len(gripper_ids) != 2:
        raise RuntimeError(f"Unexpected Piper joints: arm={arm_names}, gripper={gripper_names}")
    ee_jacobi_idx = ee_body_id - 1 if robot.is_fixed_base else ee_body_id

    ik_controller = DifferentialIKController(
        DifferentialIKControllerCfg(
            command_type="position",
            use_relative_mode=False,
            ik_method="dls",
            ik_params={"lambda_val": 0.05},
        ),
        num_envs=1,
        device=sim.device,
    )

    _log(f"[INFO]: Arm joints: {arm_names}")
    _log(f"[INFO]: Gripper joints: {gripper_names}")
    _log(f"[INFO]: IK body: {ee_body_name}; camera fixed to {PIPER_PRIM_PATH}/{args.camera_parent_body}")
    _log(
        "[INFO]: Physical grasp mode: orange is only reset at episode start; "
        "no per-step grasp magnet is applied."
    )
    _log(
        "[INFO]: Recording cameras: "
        f"wrist={args.camera_width}x{args.camera_height}, "
        f"third_person={args.third_person_camera_width}x{args.third_person_camera_height}"
    )

    stage_order = (
        PickPlaceStage.MOVE_ABOVE_ORANGE,
        PickPlaceStage.DESCEND_ORANGE,
        PickPlaceStage.CLOSE_GRIPPER,
        PickPlaceStage.LIFT_ORANGE,
        PickPlaceStage.MOVE_ABOVE_PLATE,
        PickPlaceStage.DESCEND_PLATE,
        PickPlaceStage.OPEN_GRIPPER,
        PickPlaceStage.RETREAT,
        PickPlaceStage.DONE,
    )

    try:
        for episode_idx in range(args.episodes):
            goal = random_goal(sim.device)
            reset_piper(robot, args.open_gripper)
            write_target_pose(target, goal.orange_start)
            robot.write_data_to_sim()
            target.write_data_to_sim()
            for _ in range(4):
                sim.step()
                robot.update(sim_dt)
                target.update(sim_dt)
                wrist_camera.update(sim_dt, force_recompute=True)
                third_person_camera.update(sim_dt, force_recompute=True)

            stage = PickPlaceStage.MOVE_ABOVE_ORANGE
            stage_counter = 0
            stable_counter = 0
            close_counter = 0
            open_counter = 0
            success = False
            records: dict[str, list[np.ndarray]] = {
                "wrist_images": [],
                "third_person_images": [],
                "joint_pos": [],
                "joint_vel": [],
                "joint_targets": [],
                "tcp_pos": [],
                "orange_pos": [],
                "stage": [],
            }

            _log(
                "[INFO]: episode "
                f"{episode_idx + 1}/{args.episodes} orange={goal.orange_start[0].detach().cpu().numpy()} "
                f"plate={goal.plate_goal[0].detach().cpu().numpy()}"
            )

            for step in range(args.max_episode_steps):
                target_tcp_w = target_tcp(stage, goal)
                ee_pos_w = robot.data.body_pos_w[:, ee_body_id]
                ee_quat_w = robot.data.body_quat_w[:, ee_body_id]
                tcp_offset = torch.tensor([args.tcp_offset], dtype=torch.float32, device=sim.device)
                target_ik_body_pos_w = target_tcp_w - quat_apply(ee_quat_w, tcp_offset)

                ee_pos_b, ee_quat_b = subtract_frame_transforms(
                    robot.data.root_pose_w[:, :3],
                    robot.data.root_pose_w[:, 3:7],
                    ee_pos_w,
                    ee_quat_w,
                )
                target_pos_b, _ = subtract_frame_transforms(
                    robot.data.root_pose_w[:, :3],
                    robot.data.root_pose_w[:, 3:7],
                    target_ik_body_pos_w,
                    ee_quat_w,
                )

                jacobian = robot.root_physx_view.get_jacobians()[:, ee_jacobi_idx, :, arm_ids]
                current_arm_pos = robot.data.joint_pos[:, arm_ids]
                ik_controller.set_command(target_pos_b, ee_quat=ee_quat_b)
                arm_pos_des = ik_controller.compute(ee_pos_b, ee_quat_b, jacobian, current_arm_pos)
                arm_step_limit = (
                    args.grasp_max_joint_step
                    if stage in (PickPlaceStage.DESCEND_ORANGE, PickPlaceStage.CLOSE_GRIPPER)
                    else args.max_joint_step
                )
                arm_delta = (arm_pos_des - current_arm_pos).clamp(-arm_step_limit, arm_step_limit)

                joint_target = robot.data.joint_pos.clone()
                joint_target[:, arm_ids] = current_arm_pos + arm_delta
                if stage in (
                    PickPlaceStage.MOVE_ABOVE_ORANGE,
                    PickPlaceStage.DESCEND_ORANGE,
                    PickPlaceStage.RETREAT,
                    PickPlaceStage.DONE,
                ):
                    gripper_target = args.open_gripper
                elif stage == PickPlaceStage.CLOSE_GRIPPER:
                    close_alpha = min(1.0, close_counter / max(1, args.close_steps))
                    gripper_target = args.open_gripper * (1.0 - close_alpha) + args.closed_gripper * close_alpha
                elif stage == PickPlaceStage.OPEN_GRIPPER:
                    open_alpha = min(1.0, open_counter / max(1, args.open_steps))
                    gripper_target = args.closed_gripper * (1.0 - open_alpha) + args.open_gripper * open_alpha
                else:
                    gripper_target = args.closed_gripper
                set_gripper_targets(robot, joint_target, gripper_target)
                joint_target = joint_target.clamp(
                    robot.data.soft_joint_pos_limits[..., 0],
                    robot.data.soft_joint_pos_limits[..., 1],
                )

                robot.set_joint_position_target(joint_target)
                robot.write_data_to_sim()
                target.write_data_to_sim()

                sim.step()
                robot.update(sim_dt)
                target.update(sim_dt)
                wrist_camera.update(sim_dt)
                third_person_camera.update(sim_dt)

                tcp_pos = current_tcp(robot, ee_body_id, sim.device)
                tcp_error = float(torch.linalg.norm(target_tcp_w - tcp_pos, dim=1).item())
                stage_counter += 1

                if step % args.record_interval == 0:
                    wrist_camera.update(0.0, force_recompute=True)
                    third_person_camera.update(0.0, force_recompute=True)
                    records["wrist_images"].append(latest_rgb(wrist_camera, args.camera_height, args.camera_width))
                    records["third_person_images"].append(
                        latest_rgb(
                            third_person_camera,
                            args.third_person_camera_height,
                            args.third_person_camera_width,
                        )
                    )
                    records["joint_pos"].append(robot.data.joint_pos[0].detach().cpu().numpy().astype(np.float32))
                    records["joint_vel"].append(robot.data.joint_vel[0].detach().cpu().numpy().astype(np.float32))
                    records["joint_targets"].append(joint_target[0].detach().cpu().numpy().astype(np.float32))
                    records["tcp_pos"].append(tcp_pos[0].detach().cpu().numpy().astype(np.float32))
                    records["orange_pos"].append(target.data.root_pos_w[0].detach().cpu().numpy().astype(np.float32))
                    records["stage"].append(np.asarray(int(stage), dtype=np.int32))

                stage_timed_out = args.stage_timeout_steps > 0 and stage_counter >= args.stage_timeout_steps
                reached = tcp_error <= args.reach_tolerance
                if reached:
                    stable_counter += 1
                else:
                    stable_counter = 0

                if stage == PickPlaceStage.CLOSE_GRIPPER:
                    close_counter += 1
                    if close_counter >= args.close_steps:
                        stable_counter = args.stable_steps
                elif stage == PickPlaceStage.OPEN_GRIPPER:
                    open_counter += 1
                    if open_counter >= args.open_steps:
                        stable_counter = args.stable_steps

                if stable_counter >= args.stable_steps or stage_timed_out:
                    next_stage_index = min(stage_order.index(stage) + 1, len(stage_order) - 1)
                    old_stage = stage
                    stage = stage_order[next_stage_index]
                    stage_counter = 0
                    stable_counter = 0
                    if args.debug or stage_timed_out:
                        _log(
                            f"[INFO]: episode={episode_idx + 1} step={step} "
                            f"{old_stage.name}->{stage.name} tcp_error={tcp_error:.4f} timeout={stage_timed_out}"
                        )

                if stage == PickPlaceStage.DONE:
                    success = check_success(goal)
                    break

                if step % 240 == 0:
                    _log(
                        f"[INFO]: episode={episode_idx + 1} step={step} stage={stage.name} "
                        f"tcp_error={tcp_error:.4f} orange={target.data.root_pos_w[0].detach().cpu().numpy()}"
                    )

            success = success or check_success(goal)
            saved_path = save_episode(episode_idx, success, goal, records)
            _log(f"[INFO]: saved episode success={success} path={saved_path}")
    finally:
        close_viewport_window(entities.wrist_camera_viewport_window)
        simulation_app.close()


def main() -> None:
    parser = _build_parser()
    from isaaclab.app import AppLauncher

    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    args.data_dir = _resolve_dir(args.data_dir, DEFAULT_DATA_DIR)
    if args.mode == "train":
        train_bc(args)
        return

    args.scene_usd = _resolve_usd_file(args.scene_usd, "Kitchen scene USD")
    _collect_main(args)


if __name__ == "__main__":
    main()
