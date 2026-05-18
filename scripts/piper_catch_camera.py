# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Piper arm picks up a small dynamic cube with IK in Isaac Lab.

Run from IsaacLab repository root:

    ./isaaclab.sh -p my_projects/piper_fcatch.py

Scene:
    - Piper arm
    - Ground
    - Dynamic cube

No debug target spheres are used.

State machine:
    1. MOVE_ABOVE
    2. DESCEND along a Cartesian TCP path
    3. CLOSE_GRIPPER
    4. LIFT
    5. HOLD

IK logic:
    IK controls gripper_base.

    DesiredTCP = DesiredGripperBase + R_target * tcp_offset

    Therefore:

    DesiredGripperBase = DesiredTCP - R_target * tcp_offset
"""

from __future__ import annotations

import argparse
import math
import os
from dataclasses import dataclass
from enum import IntEnum
from typing import Any

from isaaclab.app import AppLauncher


HAND_CAMERA_POS = (-0.05, 0.0, 0.05)
HAND_CAMERA_ORIENT_DEG = (180.0, -30.0, 90.0)
HAND_CAMERA_RPY = tuple(math.radians(value) for value in HAND_CAMERA_ORIENT_DEG)
HAND_CAMERA_QUAT = (0.18301, 0.68301, -0.68301, -0.18301)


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


parser = argparse.ArgumentParser(description="Piper arm IK cube pick demo without target spheres.")

# =========================================================
# Robot parameters
# =========================================================

parser.add_argument(
    "--robot_pos",
    type=float,
    nargs=3,
    default=(0.0, 0.0, 0.02),
    metavar=("X", "Y", "Z"),
    help="Robot base position in world frame.",
)
parser.add_argument(
    "--robot_yaw",
    type=float,
    default=0.0,
    help="Robot base yaw in radians.",
)

# =========================================================
# Cube parameters
# =========================================================

parser.add_argument(
    "--cube_pos",
    type=float,
    nargs=3,
    default=(0.26, 0.0, 0.018),
    metavar=("X", "Y", "Z"),
    help="Initial cube center position in world frame.",
)
parser.add_argument(
    "--cube_size",
    type=float,
    default=0.035,
    help="Cube side length in meters.",
)
parser.add_argument(
    "--cube_mass",
    type=float,
    default=0.025,
    help="Cube mass in kg.",
)
parser.add_argument(
    "--cube_static_friction",
    type=float,
    default=4.0,
    help="Static friction used by the cube physics material.",
)
parser.add_argument(
    "--cube_dynamic_friction",
    type=float,
    default=3.0,
    help="Dynamic friction used by the cube physics material.",
)
parser.add_argument(
    "--cube_contact_offset",
    type=float,
    default=0.002,
    help="Cube contact offset in meters.",
)

# =========================================================
# Grasp motion parameters
# =========================================================

parser.add_argument(
    "--pre_grasp_height",
    type=float,
    default=0.12,
    help="Height above cube center before descending.",
)
parser.add_argument(
    "--grasp_height_offset",
    type=float,
    default=0.0,
    help="TCP z offset from cube center at grasp pose.",
)
parser.add_argument(
    "--lift_height",
    type=float,
    default=0.16,
    help="Lift height above cube center after grasp.",
)
parser.add_argument(
    "--reach_threshold",
    type=float,
    default=0.012,
    help="TCP position error threshold for switching stages.",
)
parser.add_argument(
    "--reach_rot_threshold",
    type=float,
    default=0.25,
    help="IK body orientation error threshold in radians for switching motion stages.",
)
parser.add_argument(
    "--stable_steps",
    type=int,
    default=15,
    help="Number of stable steps required before switching stages.",
)
parser.add_argument(
    "--close_steps",
    type=int,
    default=180,
    help="Number of simulation steps used to close gripper.",
)
parser.add_argument(
    "--grasp_settle_steps",
    type=int,
    default=60,
    help="Extra closed-gripper simulation steps before lifting.",
)
parser.add_argument(
    "--cartesian_step_size",
    type=float,
    default=0.015,
    help="Maximum TCP distance between Cartesian descent waypoints.",
)
parser.add_argument(
    "--cartesian_min_waypoints",
    type=int,
    default=4,
    help="Minimum number of Cartesian waypoints for the above-to-grasp descent.",
)
parser.add_argument(
    "--cartesian_waypoint_stable_steps",
    type=int,
    default=4,
    help="Stable steps required before advancing to the next Cartesian descent waypoint.",
)
parser.add_argument(
    "--stage_timeout_steps",
    type=int,
    default=0,
    help="Force stage transition after this many steps. 0 disables forced transitions.",
)

# =========================================================
# IK / TCP parameters
# =========================================================

parser.add_argument(
    "--ee_body_name",
    type=str,
    default="auto",
    help="End-effector body name/regex, or 'auto'. For Piper, auto usually resolves to gripper_base.",
)
parser.add_argument(
    "--tcp_offset",
    type=float,
    nargs=3,
    default=(0.0, 0.0, 0.12),
    metavar=("X", "Y", "Z"),
    help=(
        "TCP offset from IK body frame to actual grasp point. "
        "For this Piper URDF, the gripper reach is usually local +Z, e.g.: 0 0 0.12."
    ),
)
parser.add_argument(
    "--keep_tcp_offset_literal",
    action="store_true",
    help="Use --tcp_offset exactly as provided; disables Piper legacy Y-offset compatibility remap.",
)
parser.add_argument(
    "--tool_forward_axis",
    choices=("x", "y", "z", "-x", "-y", "-z"),
    default="z",
    help="Local tool axis that should point downward in world frame.",
)
parser.add_argument(
    "--tool_up_axis",
    choices=("x", "y", "z", "-x", "-y", "-z"),
    default="y",
    help="Local tool axis used to determine yaw.",
)
parser.add_argument(
    "--open_gripper",
    type=float,
    default=0.035,
    help="Open gripper joint value.",
)
parser.add_argument(
    "--close_gripper",
    type=float,
    default=0.0,
    help="Closed gripper joint value.",
)
parser.add_argument(
    "--max_joint_step",
    type=float,
    default=0.035,
    help="Per-step IK joint target delta clamp.",
)
parser.add_argument(
    "--ik_damping",
    type=float,
    default=0.05,
    help="Damped least-squares IK lambda.",
)

# =========================================================
# Actuator parameters
# =========================================================

parser.add_argument(
    "--arm_stiffness",
    type=float,
    default=260.0,
    help="Arm actuator stiffness.",
)
parser.add_argument(
    "--arm_damping",
    type=float,
    default=18.0,
    help="Arm actuator damping.",
)
parser.add_argument(
    "--arm_effort_limit",
    type=float,
    default=180.0,
    help="Arm actuator effort limit.",
)
parser.add_argument(
    "--gripper_stiffness",
    type=float,
    default=1200.0,
    help="Gripper actuator stiffness.",
)
parser.add_argument(
    "--gripper_damping",
    type=float,
    default=80.0,
    help="Gripper actuator damping.",
)
parser.add_argument(
    "--gripper_effort_limit",
    type=float,
    default=120.0,
    help="Gripper actuator effort limit.",
)
parser.add_argument(
    "--robot_static_friction",
    type=float,
    default=4.0,
    help="Default static friction for robot links that do not define their own physics material.",
)
parser.add_argument(
    "--robot_dynamic_friction",
    type=float,
    default=3.0,
    help="Default dynamic friction for robot links that do not define their own physics material.",
)
parser.add_argument(
    "--enable_robot_gravity",
    action="store_true",
    help="Enable gravity on the Piper links.",
)

# =========================================================
# Debug parameters
# =========================================================

parser.add_argument(
    "--list_joints",
    action="store_true",
    help="Print joint names after reset.",
)
parser.add_argument(
    "--list_bodies",
    action="store_true",
    help="Print body names after reset.",
)
parser.add_argument(
    "--max_steps",
    type=int,
    default=0,
    help="Stop after this many simulation steps. 0 means forever.",
)
parser.add_argument(
    "--initial_hold_seconds",
    type=float,
    default=5.0,
    help="Hold the USD-loaded Piper joint pose for this many seconds after camera setup before scripted reset/motion.",
)

# =========================================================
# Wrist camera parameters
# =========================================================

parser.add_argument(
    "--disable_wrist_camera",
    action="store_true",
    help="Disable the RGB camera fixed to the Piper joint6/link6 body.",
)
parser.add_argument(
    "--disable_wrist_camera_window",
    action="store_true",
    help="Disable the preview window for the wrist camera.",
)
parser.add_argument(
    "--wrist_camera_window_backend",
    choices=("viewport", "opencv", "both"),
    default="viewport",
    help="Preview backend. 'viewport' creates an Isaac Sim viewport window; 'opencv' uses cv2.imshow.",
)
parser.add_argument(
    "--wrist_camera_parent_body",
    type=str,
    default="link6",
    help="Robot body prim under /World/Piper that owns the fixed wrist camera. joint6 moves link6.",
)
parser.add_argument(
    "--wrist_camera_pos",
    type=float,
    nargs=3,
    default=HAND_CAMERA_POS,
    metavar=("X", "Y", "Z"),
    help="Camera position relative to wrist_camera_parent_body.",
)
parser.add_argument(
    "--wrist_camera_rot",
    type=float,
    nargs=4,
    default=HAND_CAMERA_QUAT,
    metavar=("W", "X", "Y", "Z"),
    help="Camera quaternion relative to wrist_camera_parent_body, converted from HAND_CAMERA_RPY.",
)
parser.add_argument(
    "--wrist_camera_convention",
    choices=("ros", "opengl", "world"),
    default="opengl",
    help="Frame convention for wrist_camera_pos/rot.",
)
parser.add_argument(
    "--wrist_camera_width",
    type=int,
    default=320,
    help="Wrist camera RGB image width.",
)
parser.add_argument(
    "--wrist_camera_height",
    type=int,
    default=240,
    help="Wrist camera RGB image height.",
)
parser.add_argument(
    "--wrist_camera_update_period",
    type=float,
    default=1.0 / 30.0,
    help="Wrist camera update period in seconds.",
)
parser.add_argument(
    "--wrist_camera_display_interval",
    type=int,
    default=4,
    help="Display one wrist-camera frame every N simulation steps.",
)
parser.add_argument(
    "--wrist_camera_window_x",
    type=int,
    default=40,
    help="X position of the Isaac Sim wrist-camera viewport window.",
)
parser.add_argument(
    "--wrist_camera_window_y",
    type=int,
    default=40,
    help="Y position of the Isaac Sim wrist-camera viewport window.",
)
parser.add_argument(
    "--disable_link6_frame_debug",
    action="store_true",
    help="Disable live visualization of the link6 coordinate frame and wrist camera point.",
)
parser.add_argument(
    "--link6_frame_body_name",
    type=str,
    default="link6",
    help="Body name/regex used for live coordinate-frame visualization.",
)
parser.add_argument(
    "--link6_frame_length",
    type=float,
    default=0.08,
    help="Length of each live link6 coordinate-frame axis in meters.",
)
parser.add_argument(
    "--link6_frame_width",
    type=float,
    default=0.006,
    help="Curve width of each live link6 coordinate-frame axis.",
)
parser.add_argument(
    "--camera_position_dot_radius",
    type=float,
    default=0.012,
    help="Radius of the red sphere marking the wrist camera position.",
)
parser.add_argument(
    "--link6_frame_update_interval",
    type=int,
    default=1,
    help="Update the link6 frame visualization every N simulation steps.",
)

AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

if not args_cli.disable_wrist_camera:
    args_cli.enable_cameras = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app


import numpy as np  # noqa: E402
import torch  # noqa: E402
from pxr import Gf, UsdGeom  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.assets import Articulation, RigidObject, RigidObjectCfg  # noqa: E402
from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg  # noqa: E402
from isaaclab.sensors import Camera, CameraCfg  # noqa: E402
from isaaclab.utils.math import quat_apply, quat_error_magnitude, subtract_frame_transforms  # noqa: E402

from piper_common import (  # noqa: E402
    ARM_JOINT_PATTERN,
    GRIPPER_JOINT_PATTERN,
    make_piper_cfg,
    reset_piper,
    resolve_ee_body,
    set_gripper_targets,
    yaw_quat,
)


CUBE_PRIM_PATH = "/World/Cube"
PIPER_PRIM_PATH = "/World/Piper"
WRIST_CAMERA_PRIM_NAME = "WristCamera"
WRIST_CAMERA_WINDOW_NAME = "Piper wrist camera"
LINK6_FRAME_DEBUG_ROOT = "/World/Debug/Link6Frame"
CAMERA_POSITION_DOT_PATH = "/World/Debug/WristCameraPosition"

cv2 = None
_wrist_camera_window_ready = False
_wrist_camera_window_disabled = False

_opencv_window_requested = (
    not args_cli.disable_wrist_camera
    and not args_cli.disable_wrist_camera_window
    and args_cli.wrist_camera_window_backend in ("opencv", "both")
)

if _opencv_window_requested:
    if getattr(args_cli, "headless", False):
        _wrist_camera_window_disabled = True
        print("[WARN]: OpenCV wrist camera preview is disabled in headless mode.")
    elif os.name != "nt" and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        _wrist_camera_window_disabled = True
        print("[WARN]: OpenCV wrist camera preview is disabled because DISPLAY/WAYLAND_DISPLAY is not set.")
    else:
        try:
            import cv2 as cv2_module  # noqa: E402

            cv2 = cv2_module
        except ImportError:
            _wrist_camera_window_disabled = True
            print("[WARN]: OpenCV is not available; wrist camera preview window is disabled.")


@dataclass
class SceneEntities:
    robot: Articulation
    cube: RigidObject
    wrist_camera: Camera | None = None
    wrist_camera_viewport_window: Any | None = None


@dataclass
class Link6FrameDebugViz:
    body_id: int
    body_name: str
    axis_point_attrs: dict[str, Any]
    camera_dot_translate_op: Any


class PickStage(IntEnum):
    MOVE_ABOVE = 0
    DESCEND = 1
    CLOSE_GRIPPER = 2
    LIFT = 3
    HOLD = 4


def _resolve_effective_tcp_offset() -> tuple[float, float, float]:
    """Return the TCP offset used by IK, with a narrow Piper compatibility fix."""
    offset = tuple(float(v) for v in args_cli.tcp_offset)
    mostly_y = abs(offset[1]) > 0.05 and abs(offset[0]) < 1.0e-6 and abs(offset[2]) < 1.0e-6
    default_axes = args_cli.tool_forward_axis == "z" and args_cli.tool_up_axis == "y"

    if not args_cli.keep_tcp_offset_literal and mostly_y and default_axes:
        remapped = (0.0, 0.0, abs(offset[1]))
        print(
            "[WARN]: Piper gripper reach is local +Z in this URDF. "
            f"Remapping legacy --tcp_offset {offset} to {remapped}. "
            "Use --keep_tcp_offset_literal to disable this."
        )
        return remapped

    return offset


EFFECTIVE_TCP_OFFSET = _resolve_effective_tcp_offset()


# =========================================================
# Math helpers
# =========================================================

def _make_tcp_offset_tensor(device: str) -> torch.Tensor:
    return torch.tensor(
        [EFFECTIVE_TCP_OFFSET],
        dtype=torch.float32,
        device=device,
    )


def _axis_to_vec(axis: str, device: str) -> torch.Tensor:
    sign = -1.0 if axis.startswith("-") else 1.0
    name = axis[-1]

    if name == "x":
        vec = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float32, device=device)
    elif name == "y":
        vec = torch.tensor([0.0, 1.0, 0.0], dtype=torch.float32, device=device)
    elif name == "z":
        vec = torch.tensor([0.0, 0.0, 1.0], dtype=torch.float32, device=device)
    else:
        raise ValueError(f"Unsupported axis: {axis}")

    return sign * vec


def _normalize(v: torch.Tensor, eps: float = 1.0e-8) -> torch.Tensor:
    return v / torch.clamp(torch.linalg.norm(v, dim=-1, keepdim=True), min=eps)


def _matrix_to_quat_wxyz(rot: torch.Tensor) -> torch.Tensor:
    """Convert rotation matrix to quaternion in wxyz convention."""
    batch = rot.shape[0]
    quat = torch.zeros((batch, 4), dtype=rot.dtype, device=rot.device)

    m00 = rot[:, 0, 0]
    m01 = rot[:, 0, 1]
    m02 = rot[:, 0, 2]
    m10 = rot[:, 1, 0]
    m11 = rot[:, 1, 1]
    m12 = rot[:, 1, 2]
    m20 = rot[:, 2, 0]
    m21 = rot[:, 2, 1]
    m22 = rot[:, 2, 2]

    trace = m00 + m11 + m22

    mask_trace = trace > 0.0

    if mask_trace.any():
        s = torch.sqrt(trace[mask_trace] + 1.0) * 2.0
        quat[mask_trace, 0] = 0.25 * s
        quat[mask_trace, 1] = (m21[mask_trace] - m12[mask_trace]) / s
        quat[mask_trace, 2] = (m02[mask_trace] - m20[mask_trace]) / s
        quat[mask_trace, 3] = (m10[mask_trace] - m01[mask_trace]) / s

    mask_x = (~mask_trace) & (m00 > m11) & (m00 > m22)
    if mask_x.any():
        s = torch.sqrt(1.0 + m00[mask_x] - m11[mask_x] - m22[mask_x]) * 2.0
        quat[mask_x, 0] = (m21[mask_x] - m12[mask_x]) / s
        quat[mask_x, 1] = 0.25 * s
        quat[mask_x, 2] = (m01[mask_x] + m10[mask_x]) / s
        quat[mask_x, 3] = (m02[mask_x] + m20[mask_x]) / s

    mask_y = (~mask_trace) & (~mask_x) & (m11 > m22)
    if mask_y.any():
        s = torch.sqrt(1.0 + m11[mask_y] - m00[mask_y] - m22[mask_y]) * 2.0
        quat[mask_y, 0] = (m02[mask_y] - m20[mask_y]) / s
        quat[mask_y, 1] = (m01[mask_y] + m10[mask_y]) / s
        quat[mask_y, 2] = 0.25 * s
        quat[mask_y, 3] = (m12[mask_y] + m21[mask_y]) / s

    mask_z = (~mask_trace) & (~mask_x) & (~mask_y)
    if mask_z.any():
        s = torch.sqrt(1.0 + m22[mask_z] - m00[mask_z] - m11[mask_z]) * 2.0
        quat[mask_z, 0] = (m10[mask_z] - m01[mask_z]) / s
        quat[mask_z, 1] = (m02[mask_z] + m20[mask_z]) / s
        quat[mask_z, 2] = (m12[mask_z] + m21[mask_z]) / s
        quat[mask_z, 3] = 0.25 * s

    quat = _normalize(quat)
    return quat


def _build_top_down_quat_from_base_target_dir(
    device: str,
    yaw_dir_w: torch.Tensor,
) -> torch.Tensor:
    """Build a top-down quaternion from base-target horizontal direction.

    World constraints:
        tool_forward_axis -> world -Z
        tool_up_axis      -> horizontal base-to-target direction
    """
    num_envs = yaw_dir_w.shape[0]

    forward_w = torch.tensor(
        [[0.0, 0.0, -1.0]],
        dtype=torch.float32,
        device=device,
    ).repeat(num_envs, 1)

    up_w = yaw_dir_w.clone()
    up_w[:, 2] = 0.0
    up_w = _normalize(up_w)

    up_w = up_w - torch.sum(up_w * forward_w, dim=1, keepdim=True) * forward_w
    up_w = _normalize(up_w)

    forward_l = _axis_to_vec(args_cli.tool_forward_axis, device).unsqueeze(0).repeat(num_envs, 1)
    up_l = _axis_to_vec(args_cli.tool_up_axis, device).unsqueeze(0).repeat(num_envs, 1)

    up_l = up_l - torch.sum(up_l * forward_l, dim=1, keepdim=True) * forward_l
    up_l = _normalize(up_l)

    side_w = torch.cross(forward_w, up_w, dim=1)
    side_w = _normalize(side_w)

    side_l = torch.cross(forward_l, up_l, dim=1)
    side_l = _normalize(side_l)

    local_basis = torch.stack((forward_l, up_l, side_l), dim=-1)
    world_basis = torch.stack((forward_w, up_w, side_w), dim=-1)

    rot_w_l = world_basis @ local_basis.transpose(1, 2)

    return _matrix_to_quat_wxyz(rot_w_l)


# =========================================================
# Scene helpers
# =========================================================

def _spawn_cube() -> RigidObject:
    """Spawn a dynamic solid cube and expose it as a RigidObject."""
    cube_spawn_cfg = sim_utils.CuboidCfg(
        size=(args_cli.cube_size, args_cli.cube_size, args_cli.cube_size),
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            max_depenetration_velocity=2.0,
            solver_position_iteration_count=16,
            solver_velocity_iteration_count=4,
            sleep_threshold=0.0,
            stabilization_threshold=0.0,
        ),
        mass_props=sim_utils.MassPropertiesCfg(mass=args_cli.cube_mass),
        collision_props=sim_utils.CollisionPropertiesCfg(
            contact_offset=args_cli.cube_contact_offset,
            rest_offset=0.0,
        ),
        physics_material=sim_utils.RigidBodyMaterialCfg(
            static_friction=args_cli.cube_static_friction,
            dynamic_friction=args_cli.cube_dynamic_friction,
            restitution=0.0,
            friction_combine_mode="max",
            restitution_combine_mode="min",
        ),
        visual_material=sim_utils.PreviewSurfaceCfg(
            diffuse_color=(0.9, 0.45, 0.08),
            roughness=0.7,
        ),
    )
    cube_cfg = RigidObjectCfg(
        prim_path=CUBE_PRIM_PATH,
        spawn=cube_spawn_cfg,
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=tuple(args_cli.cube_pos),
            rot=(1.0, 0.0, 0.0, 0.0),
        ),
    )

    return RigidObject(cube_cfg)


def _read_cube_position(cube: RigidObject) -> torch.Tensor:
    """Read current cube world position from Isaac Lab's live physics buffers."""
    return cube.data.root_pos_w.clone()


def _create_wrist_camera() -> Camera | None:
    """Create an RGB camera fixed to the robot body moved by joint6."""
    if args_cli.disable_wrist_camera:
        return None

    parent_path = f"{PIPER_PRIM_PATH}/{args_cli.wrist_camera_parent_body}"
    matching_parent_prims = sim_utils.find_matching_prims(parent_path)
    if not matching_parent_prims:
        raise RuntimeError(
            f"Could not find wrist camera parent prim {parent_path!r}. "
            "Use --list_bodies to inspect Piper body names, then set --wrist_camera_parent_body."
        )

    camera_prim_path = f"{parent_path}/{WRIST_CAMERA_PRIM_NAME}"
    camera_cfg = CameraCfg(
        prim_path=camera_prim_path,
        update_period=args_cli.wrist_camera_update_period,
        height=args_cli.wrist_camera_height,
        width=args_cli.wrist_camera_width,
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=18.0,
            focus_distance=0.35,
            horizontal_aperture=20.955,
            clipping_range=(0.02, 3.0),
        ),
        offset=CameraCfg.OffsetCfg(
            pos=tuple(args_cli.wrist_camera_pos),
            rot=tuple(args_cli.wrist_camera_rot),
            convention=args_cli.wrist_camera_convention,
        ),
    )
    print(
        "[INFO]: Wrist camera fixed to "
        f"{parent_path} at {camera_prim_path}; "
        f"resolution={args_cli.wrist_camera_width}x{args_cli.wrist_camera_height}."
    )
    return Camera(camera_cfg)


def _create_wrist_camera_viewport(camera: Camera | None) -> Any | None:
    """Create an Isaac Sim viewport window that renders from the wrist camera."""
    if (
        camera is None
        or args_cli.disable_wrist_camera_window
        or args_cli.wrist_camera_window_backend not in ("viewport", "both")
    ):
        return None

    if getattr(args_cli, "headless", False):
        print("[WARN]: Isaac Sim wrist camera viewport is disabled in headless mode.")
        return None

    try:
        from isaacsim.core.utils.viewports import create_viewport_for_camera

        viewport_window = create_viewport_for_camera(
            viewport_name=WRIST_CAMERA_WINDOW_NAME,
            camera_prim_path=camera.cfg.prim_path,
            width=args_cli.wrist_camera_width,
            height=args_cli.wrist_camera_height,
            position_x=args_cli.wrist_camera_window_x,
            position_y=args_cli.wrist_camera_window_y,
        )
        viewport_window.visible = True
        viewport_window.viewport_api.updates_enabled = True
        print(f"[INFO]: Created Isaac Sim viewport window '{WRIST_CAMERA_WINDOW_NAME}' for {camera.cfg.prim_path}.")
        return viewport_window
    except Exception as exc:
        print(f"[WARN]: Could not create Isaac Sim wrist camera viewport window: {exc}")
        return None


def _make_vec3f(values: torch.Tensor | np.ndarray | list[float] | tuple[float, float, float]) -> Gf.Vec3f:
    """Convert a 3-vector into a USD Vec3f."""
    if isinstance(values, torch.Tensor):
        values = values.detach().cpu().tolist()
    return Gf.Vec3f(float(values[0]), float(values[1]), float(values[2]))


def _define_debug_axis_curve(stage: Any, prim_path: str, color: tuple[float, float, float]) -> Any:
    """Create a USD basis curve and return its points attribute for fast updates."""
    curve = UsdGeom.BasisCurves.Define(stage, prim_path)
    curve.CreateTypeAttr(UsdGeom.Tokens.linear)
    curve.CreateCurveVertexCountsAttr([2])
    curve.CreateWidthsAttr([float(args_cli.link6_frame_width)])
    if hasattr(curve, "SetWidthsInterpolation"):
        curve.SetWidthsInterpolation(UsdGeom.Tokens.constant)
    curve.CreatePointsAttr([Gf.Vec3f(0.0, 0.0, 0.0), Gf.Vec3f(0.0, 0.0, 0.0)])
    UsdGeom.Gprim(curve.GetPrim()).CreateDisplayColorAttr([Gf.Vec3f(*color)])
    return curve.GetPointsAttr()


def _create_link6_frame_debug_viz(robot: Articulation) -> Link6FrameDebugViz | None:
    """Create USD debug geometry for the live link6 coordinate frame and wrist camera point."""
    if args_cli.disable_link6_frame_debug:
        return None

    body_ids, body_names = robot.find_bodies(args_cli.link6_frame_body_name, preserve_order=True)
    if not body_ids:
        raise RuntimeError(
            f"Could not find body {args_cli.link6_frame_body_name!r} for link6 frame visualization. "
            f"Available bodies: {robot.body_names}"
        )

    stage = sim_utils.get_current_stage()
    UsdGeom.Xform.Define(stage, "/World/Debug")
    UsdGeom.Xform.Define(stage, LINK6_FRAME_DEBUG_ROOT)

    axis_point_attrs = {
        "x": _define_debug_axis_curve(stage, f"{LINK6_FRAME_DEBUG_ROOT}/XAxis", (1.0, 0.0, 0.0)),
        "y": _define_debug_axis_curve(stage, f"{LINK6_FRAME_DEBUG_ROOT}/YAxis", (0.0, 1.0, 0.0)),
        "z": _define_debug_axis_curve(stage, f"{LINK6_FRAME_DEBUG_ROOT}/ZAxis", (0.0, 0.25, 1.0)),
    }

    sphere = UsdGeom.Sphere.Define(stage, CAMERA_POSITION_DOT_PATH)
    sphere.CreateRadiusAttr(float(args_cli.camera_position_dot_radius))
    UsdGeom.Gprim(sphere.GetPrim()).CreateDisplayColorAttr([Gf.Vec3f(1.0, 0.0, 0.0)])
    camera_dot_translate_op = UsdGeom.Xformable(sphere.GetPrim()).AddTranslateOp()

    print(
        "[INFO]: Live link6 frame visualization is active: "
        f"body={body_names[0]} id={body_ids[0]}, "
        f"axes={LINK6_FRAME_DEBUG_ROOT}, camera_dot={CAMERA_POSITION_DOT_PATH}."
    )
    return Link6FrameDebugViz(
        body_id=body_ids[0],
        body_name=body_names[0],
        axis_point_attrs=axis_point_attrs,
        camera_dot_translate_op=camera_dot_translate_op,
    )


def _update_link6_frame_debug_viz(robot: Articulation, viz: Link6FrameDebugViz | None) -> None:
    """Update the live link6 coordinate-frame curves and camera-position dot."""
    if viz is None:
        return

    link6_pos_w = robot.data.body_pos_w[:, viz.body_id]
    link6_quat_w = robot.data.body_quat_w[:, viz.body_id]
    origin_w = link6_pos_w[0]

    local_axes = torch.eye(3, dtype=torch.float32, device=origin_w.device) * args_cli.link6_frame_length
    axis_dirs_w = quat_apply(link6_quat_w.repeat(3, 1), local_axes)

    for axis_name, axis_index in (("x", 0), ("y", 1), ("z", 2)):
        end_w = origin_w + axis_dirs_w[axis_index]
        viz.axis_point_attrs[axis_name].Set([_make_vec3f(origin_w), _make_vec3f(end_w)])

    camera_offset_l = torch.tensor(
        [args_cli.wrist_camera_pos],
        dtype=torch.float32,
        device=origin_w.device,
    )
    camera_pos_w = link6_pos_w + quat_apply(link6_quat_w, camera_offset_l)
    viz.camera_dot_translate_op.Set(_make_vec3f(camera_pos_w[0]))


def design_scene() -> SceneEntities:
    """Create light, ground, cube, and Piper robot."""
    light_cfg = sim_utils.DomeLightCfg(
        intensity=2800.0,
        color=(0.8, 0.84, 0.9),
    )
    light_cfg.func("/World/Light", light_cfg)

    ground_cfg = sim_utils.CuboidCfg(
        size=(2.0, 2.0, 0.04),
        collision_props=sim_utils.CollisionPropertiesCfg(),
        physics_material=sim_utils.RigidBodyMaterialCfg(
            static_friction=1.2,
            dynamic_friction=1.0,
            restitution=0.0,
        ),
        visual_material=sim_utils.PreviewSurfaceCfg(
            diffuse_color=(0.18, 0.19, 0.20),
            roughness=0.8,
        ),
    )
    ground_cfg.func(
        "/World/Ground",
        ground_cfg,
        translation=(0.0, 0.0, -0.02),
    )

    cube = _spawn_cube()

    robot_cfg = make_piper_cfg(
        PIPER_PRIM_PATH,
        pos=tuple(args_cli.robot_pos),
        rot=yaw_quat(args_cli.robot_yaw),
        disable_gravity=not args_cli.enable_robot_gravity,
        arm_stiffness=args_cli.arm_stiffness,
        arm_damping=args_cli.arm_damping,
        arm_effort_limit=args_cli.arm_effort_limit,
        gripper_stiffness=args_cli.gripper_stiffness,
        gripper_damping=args_cli.gripper_damping,
        gripper_effort_limit=args_cli.gripper_effort_limit,
    )

    robot = Articulation(robot_cfg)
    wrist_camera = _create_wrist_camera()
    wrist_camera_viewport_window = _create_wrist_camera_viewport(wrist_camera)

    return SceneEntities(
        robot=robot,
        cube=cube,
        wrist_camera=wrist_camera,
        wrist_camera_viewport_window=wrist_camera_viewport_window,
    )


# =========================================================
# Target pose helpers
# =========================================================

def _target_orientation(
    device: str,
    robot_root_pos_w: torch.Tensor,
    target_tcp_pos_w: torch.Tensor,
) -> torch.Tensor:
    """Generate target quaternion from robot-base-to-target relative position."""
    yaw_dir_w = target_tcp_pos_w - robot_root_pos_w[:, 0:3]
    yaw_dir_w[:, 2] = 0.0

    yaw_norm = torch.linalg.norm(yaw_dir_w, dim=1, keepdim=True)
    default_yaw_dir = torch.tensor(
        [[1.0, 0.0, 0.0]],
        dtype=torch.float32,
        device=device,
    ).repeat(yaw_dir_w.shape[0], 1)

    yaw_dir_w = torch.where(
        yaw_norm > 1.0e-5,
        yaw_dir_w / torch.clamp(yaw_norm, min=1.0e-8),
        default_yaw_dir,
    )

    return _build_top_down_quat_from_base_target_dir(device, yaw_dir_w)


def _compute_ik_body_target_from_tcp_target(
    target_tcp_pos_w: torch.Tensor,
    target_ik_quat_w: torch.Tensor,
    device: str,
) -> torch.Tensor:
    """Compute desired IK body position from desired TCP target."""
    tcp_offset_ik_body = _make_tcp_offset_tensor(device)
    tcp_offset_w = quat_apply(target_ik_quat_w, tcp_offset_ik_body)
    target_ik_body_pos_w = target_tcp_pos_w - tcp_offset_w

    return target_ik_body_pos_w


def _compute_current_tcp_from_current_ik_body(
    current_ik_body_pos_w: torch.Tensor,
    current_ik_body_quat_w: torch.Tensor,
    device: str,
) -> torch.Tensor:
    """Compute current TCP from current IK body pose."""
    tcp_offset_ik_body = _make_tcp_offset_tensor(device)
    tcp_offset_w = quat_apply(current_ik_body_quat_w, tcp_offset_ik_body)
    current_tcp_pos_w = current_ik_body_pos_w + tcp_offset_w

    return current_tcp_pos_w


def _make_target_tcp_for_stage(
    stage: PickStage,
    cube_ref_pos_w: torch.Tensor,
) -> torch.Tensor:
    """Return desired TCP target position for current pick stage."""
    target = cube_ref_pos_w.clone()

    if stage == PickStage.MOVE_ABOVE:
        target[:, 2] = cube_ref_pos_w[:, 2] + args_cli.pre_grasp_height

    elif stage == PickStage.DESCEND:
        target[:, 2] = cube_ref_pos_w[:, 2] + args_cli.grasp_height_offset

    elif stage == PickStage.CLOSE_GRIPPER:
        target[:, 2] = cube_ref_pos_w[:, 2] + args_cli.grasp_height_offset

    elif stage == PickStage.LIFT:
        target[:, 2] = cube_ref_pos_w[:, 2] + args_cli.lift_height

    elif stage == PickStage.HOLD:
        target[:, 2] = cube_ref_pos_w[:, 2] + args_cli.lift_height

    else:
        raise RuntimeError(f"Unsupported pick stage: {stage}")

    return target


def _plan_cartesian_descent_path(
    start_tcp_pos_w: torch.Tensor,
    goal_tcp_pos_w: torch.Tensor,
) -> torch.Tensor:
    """Plan a straight Cartesian TCP path from the above-cube pose to the grasp pose."""
    distance = torch.linalg.norm(goal_tcp_pos_w - start_tcp_pos_w, dim=1).max().item()
    step_size = max(args_cli.cartesian_step_size, 1.0e-4)
    num_waypoints = max(args_cli.cartesian_min_waypoints, int(math.ceil(distance / step_size)))
    num_waypoints = max(num_waypoints, 1)

    alphas = torch.linspace(
        1.0 / num_waypoints,
        1.0,
        num_waypoints,
        dtype=torch.float32,
        device=start_tcp_pos_w.device,
    ).view(num_waypoints, 1, 1)

    return start_tcp_pos_w.unsqueeze(0) + alphas * (goal_tcp_pos_w - start_tcp_pos_w).unsqueeze(0)


def _waypoint_reached(tcp_error: float, rot_error: float) -> bool:
    """Return whether the active TCP pose waypoint has been reached."""
    return tcp_error < args_cli.reach_threshold and rot_error < args_cli.reach_rot_threshold


def _advance_stage_if_ready(
    stage: PickStage,
    tcp_error: float,
    rot_error: float,
    stable_counter: int,
    close_counter: int,
    stage_counter: int,
) -> tuple[PickStage, int, int, int]:
    """State machine transition; by default, motion stages must actually reach the waypoint."""
    stage_counter += 1
    waypoint_reached = _waypoint_reached(tcp_error, rot_error)
    stage_timed_out = args_cli.stage_timeout_steps > 0 and stage_counter >= args_cli.stage_timeout_steps

    if stage == PickStage.MOVE_ABOVE:
        if waypoint_reached:
            stable_counter += 1
        else:
            stable_counter = 0

        if stable_counter >= args_cli.stable_steps or stage_timed_out:
            reason = "reached" if stable_counter >= args_cli.stable_steps else "timeout"
            print(f"[INFO]: Stage MOVE_ABOVE -> DESCEND ({reason})")
            return PickStage.DESCEND, 0, close_counter, 0

    elif stage == PickStage.DESCEND:
        # Cartesian descent waypoints are advanced in run_simulator because they
        # require a path index in addition to the coarse pick stage.
        pass

    elif stage == PickStage.CLOSE_GRIPPER:
        close_counter += 1

        if close_counter == args_cli.close_steps:
            print("[INFO]: Gripper close command complete; settling contacts before lift.")

        if close_counter >= args_cli.close_steps + args_cli.grasp_settle_steps:
            print("[INFO]: Stage CLOSE_GRIPPER -> LIFT")
            return PickStage.LIFT, 0, close_counter, 0

    elif stage == PickStage.LIFT:
        if waypoint_reached:
            stable_counter += 1
        else:
            stable_counter = 0

        if stable_counter >= args_cli.stable_steps or stage_timed_out:
            reason = "reached" if stable_counter >= args_cli.stable_steps else "timeout"
            print(f"[INFO]: Stage LIFT -> HOLD ({reason})")
            return PickStage.HOLD, 0, close_counter, 0

    elif stage == PickStage.HOLD:
        pass

    return stage, stable_counter, close_counter, stage_counter


# =========================================================
# Main simulation loop
# =========================================================

def _reset_cube(cube: RigidObject) -> None:
    """Reset cube pose and velocity to its configured initial state."""
    root_state = cube.data.default_root_state.clone()
    cube.write_root_pose_to_sim(root_state[:, :7])
    cube.write_root_velocity_to_sim(root_state[:, 7:])
    cube.reset()


def _show_wrist_camera_frame(camera: Camera | None) -> None:
    """Show the latest wrist-camera RGB frame in a small OpenCV window."""
    global _wrist_camera_window_ready, _wrist_camera_window_disabled

    if camera is None or cv2 is None or _wrist_camera_window_disabled:
        return

    try:
        rgb_tensor = camera.data.output.get("rgb")
        if rgb_tensor is None or rgb_tensor.numel() == 0:
            return

        rgb = rgb_tensor[0].detach().cpu().numpy()
        if rgb.shape[-1] > 3:
            rgb = rgb[..., :3]

        if rgb.dtype != np.uint8:
            rgb_max = float(np.nanmax(rgb)) if rgb.size else 0.0
            if rgb_max <= 1.0:
                rgb = rgb * 255.0
            rgb = np.clip(rgb, 0.0, 255.0).astype(np.uint8)

        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

        if not _wrist_camera_window_ready:
            cv2.namedWindow(WRIST_CAMERA_WINDOW_NAME, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(WRIST_CAMERA_WINDOW_NAME, args_cli.wrist_camera_width, args_cli.wrist_camera_height)
            _wrist_camera_window_ready = True

        cv2.imshow(WRIST_CAMERA_WINDOW_NAME, bgr)
        cv2.waitKey(1)
    except Exception as exc:
        _wrist_camera_window_disabled = True
        print(f"[WARN]: Wrist camera preview window disabled after display error: {exc}")


def _close_wrist_camera_window(viewport_window: Any | None = None) -> None:
    """Close wrist-camera preview windows if they were opened."""
    global _wrist_camera_window_ready

    if viewport_window is not None:
        try:
            viewport_window.destroy()
        except Exception:
            try:
                viewport_window.visible = False
            except Exception:
                pass

    if cv2 is not None and _wrist_camera_window_ready:
        cv2.destroyWindow(WRIST_CAMERA_WINDOW_NAME)
        _wrist_camera_window_ready = False


def hold_loaded_usd_pose(sim: sim_utils.SimulationContext, entities: SceneEntities) -> None:
    """Hold the USD-loaded robot joint pose before the scripted reset/motion starts."""
    hold_steps = max(0, int(round(float(args_cli.initial_hold_seconds) / sim.get_physics_dt())))
    if hold_steps <= 0:
        return

    robot = entities.robot
    cube = entities.cube
    wrist_camera = entities.wrist_camera
    sim_dt = sim.get_physics_dt()

    robot.update(sim_dt)
    cube.update(sim_dt)
    if wrist_camera is not None:
        wrist_camera.update(sim_dt, force_recompute=True)

    loaded_joint_target = robot.data.joint_pos.clone()
    link6_frame_debug_viz = _create_link6_frame_debug_viz(robot)
    _update_link6_frame_debug_viz(robot, link6_frame_debug_viz)

    print(
        "[INFO]: Holding USD-loaded Piper joint pose for "
        f"{float(args_cli.initial_hold_seconds):.2f}s ({hold_steps} simulation steps) "
        "so the wrist camera can be adjusted before scripted reset/motion."
    )

    for hold_step in range(hold_steps):
        if not simulation_app.is_running():
            return

        robot.set_joint_position_target(loaded_joint_target)
        robot.write_data_to_sim()
        cube.write_data_to_sim()

        sim.step()
        robot.update(sim_dt)
        cube.update(sim_dt)

        if wrist_camera is not None:
            wrist_camera.update(sim_dt)

        if (
            link6_frame_debug_viz is not None
            and args_cli.link6_frame_update_interval > 0
            and hold_step % args_cli.link6_frame_update_interval == 0
        ):
            _update_link6_frame_debug_viz(robot, link6_frame_debug_viz)

        if (
            wrist_camera is not None
            and not args_cli.disable_wrist_camera_window
            and args_cli.wrist_camera_window_backend in ("opencv", "both")
            and args_cli.wrist_camera_display_interval > 0
            and hold_step % args_cli.wrist_camera_display_interval == 0
        ):
            wrist_camera.update(0.0, force_recompute=True)
            _show_wrist_camera_frame(wrist_camera)

    print("[INFO]: USD-loaded pose hold complete; scripted Piper reset/motion will start now.")


def run_simulator(sim: sim_utils.SimulationContext, entities: SceneEntities) -> None:
    """Run the cube pick state machine with IK."""
    robot = entities.robot
    cube = entities.cube
    wrist_camera = entities.wrist_camera
    wrist_camera_viewport_window = entities.wrist_camera_viewport_window
    sim_dt = sim.get_physics_dt()
    count = 0

    reset_piper(robot, args_cli.open_gripper)
    _reset_cube(cube)
    robot.write_data_to_sim()
    cube.write_data_to_sim()
    sim.step()
    robot.update(sim_dt)
    cube.update(sim_dt)
    if wrist_camera is not None:
        wrist_camera.update(sim_dt, force_recompute=True)

    arm_ids, arm_names = robot.find_joints(
        ARM_JOINT_PATTERN,
        preserve_order=True,
    )
    gripper_ids, gripper_names = robot.find_joints(
        GRIPPER_JOINT_PATTERN,
        preserve_order=True,
    )
    ee_body_id, ee_body_name = resolve_ee_body(robot, args_cli.ee_body_name)

    if len(arm_ids) != 6:
        raise RuntimeError(f"Expected 6 Piper arm joints, got {arm_names}.")

    if len(gripper_ids) != 2:
        raise RuntimeError(f"Expected 2 Piper gripper joints, got {gripper_names}.")

    if args_cli.list_joints:
        print("[INFO]: Piper joint names:")
        for joint_name in robot.joint_names:
            print(f"  - {joint_name}")

    if args_cli.list_bodies:
        print("[INFO]: Piper body names:")
        for body_name in robot.body_names:
            print(f"  - {body_name}")

    link6_frame_debug_viz = _create_link6_frame_debug_viz(robot)
    _update_link6_frame_debug_viz(robot, link6_frame_debug_viz)

    print(f"[INFO]: Piper arm joints: {arm_names}")
    print(f"[INFO]: Piper gripper joints: {gripper_names}")
    print(f"[INFO]: IK end-effector body: {ee_body_name} (id={ee_body_id})")
    print(f"[INFO]: Cube prim: {CUBE_PRIM_PATH}")
    print(f"[INFO]: Initial cube position: {args_cli.cube_pos}, size={args_cli.cube_size}, mass={args_cli.cube_mass}")
    print(f"[INFO]: Requested TCP offset from {ee_body_name} to TCP/grasp point: {args_cli.tcp_offset}")
    print(f"[INFO]: Effective TCP offset used by IK: {EFFECTIVE_TCP_OFFSET}")
    print("[INFO]: No pink/blue target spheres are spawned.")
    print("[INFO]: Robot reads the live RigidObject cube pose and computes IK targets automatically.")
    if wrist_camera is not None:
        print("[INFO]: Wrist camera RGB stream is active.")
    if wrist_camera_viewport_window is not None:
        print(f"[INFO]: Wrist camera is also shown in Isaac Sim viewport window '{WRIST_CAMERA_WINDOW_NAME}'.")

    ee_jacobi_idx = ee_body_id - 1 if robot.is_fixed_base else ee_body_id

    if ee_jacobi_idx < 0:
        raise RuntimeError(f"Invalid Jacobian index for end-effector body {ee_body_name!r}.")

    diff_ik_cfg = DifferentialIKControllerCfg(
        command_type="pose",
        use_relative_mode=False,
        ik_method="dls",
        ik_params={"lambda_val": args_cli.ik_damping},
    )
    diff_ik_controller = DifferentialIKController(
        diff_ik_cfg,
        num_envs=1,
        device=sim.device,
    )

    stage = PickStage.MOVE_ABOVE
    stable_counter = 0
    close_counter = 0
    stage_counter = 0
    descent_path_w: torch.Tensor | None = None
    descent_waypoint_idx = 0
    descent_waypoint_stable_counter = 0

    # This reference is updated while approaching the cube.
    # After grasp starts, it is frozen to avoid lift target drifting with the cube.
    cube_ref_pos_w = _read_cube_position(cube)

    while simulation_app.is_running():
        if args_cli.max_steps > 0 and count >= args_cli.max_steps:
            break

        # ---------------------------------------------------------
        # 1. Read cube position automatically
        # ---------------------------------------------------------
        cube_current_pos_w = _read_cube_position(cube)

        if stage == PickStage.MOVE_ABOVE:
            cube_ref_pos_w = cube_current_pos_w.clone()

        # ---------------------------------------------------------
        # 2. Generate target TCP according to current state
        # ---------------------------------------------------------
        if stage == PickStage.DESCEND and descent_path_w is None:
            descent_start_tcp_w = _make_target_tcp_for_stage(PickStage.MOVE_ABOVE, cube_ref_pos_w)
            descent_goal_tcp_w = _make_target_tcp_for_stage(PickStage.DESCEND, cube_ref_pos_w)
            descent_path_w = _plan_cartesian_descent_path(descent_start_tcp_w, descent_goal_tcp_w)
            descent_waypoint_idx = 0
            descent_waypoint_stable_counter = 0
            print(
                "[INFO]: Planned Cartesian descent path "
                f"with {descent_path_w.shape[0]} waypoints, "
                f"start={descent_start_tcp_w[0].detach().cpu().numpy()}, "
                f"goal={descent_goal_tcp_w[0].detach().cpu().numpy()}."
            )

        if stage == PickStage.DESCEND:
            if descent_path_w is None:
                raise RuntimeError("Cartesian descent path was not initialized.")
            target_tcp_pos_w = descent_path_w[descent_waypoint_idx]
        else:
            target_tcp_pos_w = _make_target_tcp_for_stage(stage, cube_ref_pos_w)
        root_pose_w = robot.data.root_pose_w

        # ---------------------------------------------------------
        # 3. Generate target quaternion from base-to-target direction
        # ---------------------------------------------------------
        target_ik_quat_w = _target_orientation(
            sim.device,
            root_pose_w,
            target_tcp_pos_w,
        )

        # ---------------------------------------------------------
        # 4. Convert target TCP into target IK body position
        # ---------------------------------------------------------
        target_ik_body_pos_w = _compute_ik_body_target_from_tcp_target(
            target_tcp_pos_w,
            target_ik_quat_w,
            sim.device,
        )

        # ---------------------------------------------------------
        # 5. Read current IK body pose
        # ---------------------------------------------------------
        ee_pos_w = robot.data.body_pos_w[:, ee_body_id]
        ee_quat_w = robot.data.body_quat_w[:, ee_body_id]

        current_tcp_pos_w = _compute_current_tcp_from_current_ik_body(
            ee_pos_w,
            ee_quat_w,
            sim.device,
        )

        tcp_error_tensor = torch.linalg.norm(
            target_tcp_pos_w - current_tcp_pos_w,
            dim=1,
        )
        tcp_error = float(tcp_error_tensor.item())
        rot_error_tensor = quat_error_magnitude(target_ik_quat_w, ee_quat_w)
        rot_error = float(rot_error_tensor.item())

        # ---------------------------------------------------------
        # 6. Convert poses to robot base frame for IK
        # ---------------------------------------------------------
        ee_pos_b, ee_quat_b = subtract_frame_transforms(
            root_pose_w[:, 0:3],
            root_pose_w[:, 3:7],
            ee_pos_w,
            ee_quat_w,
        )

        target_pos_b, target_quat_b = subtract_frame_transforms(
            root_pose_w[:, 0:3],
            root_pose_w[:, 3:7],
            target_ik_body_pos_w,
            target_ik_quat_w,
        )

        # ---------------------------------------------------------
        # 7. Differential IK solve for arm joints
        # ---------------------------------------------------------
        jacobian = robot.root_physx_view.get_jacobians()[:, ee_jacobi_idx, :, arm_ids]
        current_arm_pos = robot.data.joint_pos[:, arm_ids]

        diff_ik_controller.set_command(
            torch.cat((target_pos_b, target_quat_b), dim=1)
        )

        arm_pos_des = diff_ik_controller.compute(
            ee_pos_b,
            ee_quat_b,
            jacobian,
            current_arm_pos,
        )

        arm_delta = (arm_pos_des - current_arm_pos).clamp(
            -args_cli.max_joint_step,
            args_cli.max_joint_step,
        )

        # ---------------------------------------------------------
        # 8. Build full joint target
        # ---------------------------------------------------------
        joint_pos_target = robot.data.joint_pos.clone()
        joint_pos_target[:, arm_ids] = current_arm_pos + arm_delta

        if stage in (PickStage.MOVE_ABOVE, PickStage.DESCEND):
            gripper_target = args_cli.open_gripper
        else:
            gripper_target = args_cli.close_gripper

        set_gripper_targets(
            robot,
            joint_pos_target,
            gripper_target,
        )

        joint_pos_target = joint_pos_target.clamp(
            robot.data.soft_joint_pos_limits[..., 0],
            robot.data.soft_joint_pos_limits[..., 1],
        )

        # ---------------------------------------------------------
        # 9. Step simulation
        # ---------------------------------------------------------
        robot.set_joint_position_target(joint_pos_target)
        robot.write_data_to_sim()
        cube.write_data_to_sim()

        sim.step()
        robot.update(sim_dt)
        cube.update(sim_dt)
        if wrist_camera is not None:
            wrist_camera.update(sim_dt)

        count += 1

        if (
            link6_frame_debug_viz is not None
            and args_cli.link6_frame_update_interval > 0
            and count % args_cli.link6_frame_update_interval == 0
        ):
            _update_link6_frame_debug_viz(robot, link6_frame_debug_viz)

        if (
            wrist_camera is not None
            and not args_cli.disable_wrist_camera_window
            and args_cli.wrist_camera_window_backend in ("opencv", "both")
            and args_cli.wrist_camera_display_interval > 0
            and count % args_cli.wrist_camera_display_interval == 0
        ):
            wrist_camera.update(0.0, force_recompute=True)
            _show_wrist_camera_frame(wrist_camera)

        # ---------------------------------------------------------
        # 10. Advance state machine
        # ---------------------------------------------------------
        if stage == PickStage.DESCEND:
            stage_counter += 1
            stage_timed_out = args_cli.stage_timeout_steps > 0 and stage_counter >= args_cli.stage_timeout_steps
            if _waypoint_reached(tcp_error, rot_error):
                descent_waypoint_stable_counter += 1
            else:
                descent_waypoint_stable_counter = 0

            waypoint_done = (
                descent_waypoint_stable_counter >= args_cli.cartesian_waypoint_stable_steps or stage_timed_out
            )
            if waypoint_done:
                if descent_path_w is None:
                    raise RuntimeError("Cartesian descent path was not initialized.")
                reason = "reached" if descent_waypoint_stable_counter >= args_cli.cartesian_waypoint_stable_steps else "timeout"
                if descent_waypoint_idx + 1 < descent_path_w.shape[0]:
                    descent_waypoint_idx += 1
                    descent_waypoint_stable_counter = 0
                    stage_counter = 0
                    print(
                        "[INFO]: Cartesian descent advanced to waypoint "
                        f"{descent_waypoint_idx + 1}/{descent_path_w.shape[0]} ({reason})"
                    )
                else:
                    print(f"[INFO]: Stage DESCEND -> CLOSE_GRIPPER (Cartesian path {reason})")
                    stage = PickStage.CLOSE_GRIPPER
                    stable_counter = 0
                    close_counter = 0
                    stage_counter = 0
        else:
            previous_stage = stage
            stage, stable_counter, close_counter, stage_counter = _advance_stage_if_ready(
                stage,
                tcp_error,
                rot_error,
                stable_counter,
                close_counter,
                stage_counter,
            )
            if previous_stage == PickStage.MOVE_ABOVE and stage == PickStage.DESCEND:
                descent_path_w = None
                descent_waypoint_idx = 0
                descent_waypoint_stable_counter = 0

        if count % 120 == 0:
            ee_pos_w_log = robot.data.body_pos_w[:, ee_body_id]
            ee_quat_w_log = robot.data.body_quat_w[:, ee_body_id]

            current_tcp_pos_w_log = _compute_current_tcp_from_current_ik_body(
                ee_pos_w_log,
                ee_quat_w_log,
                sim.device,
            )

            ik_body_error = torch.linalg.norm(
                target_ik_body_pos_w - ee_pos_w_log,
                dim=1,
            )

            tcp_error_log = torch.linalg.norm(
                target_tcp_pos_w - current_tcp_pos_w_log,
                dim=1,
            )
            rot_error_log = quat_error_magnitude(target_ik_quat_w, ee_quat_w_log)

            cube_pos_log = _read_cube_position(cube)
            path_status = ""
            if stage == PickStage.DESCEND and descent_path_w is not None:
                path_status = f"path={descent_waypoint_idx + 1}/{descent_path_w.shape[0]} "

            print(
                "[INFO]: "
                f"step={count} "
                f"stage={stage.name} "
                f"stage_counter={stage_counter} "
                f"{path_status}"
                f"cube={cube_pos_log[0].detach().cpu().numpy()} "
                f"target_tcp={target_tcp_pos_w[0].detach().cpu().numpy()} "
                f"current_tcp={current_tcp_pos_w_log[0].detach().cpu().numpy()} "
                f"gripper={gripper_target:0.4f} "
                f"ik_body_error={ik_body_error.item():0.4f} "
                f"tcp_error={tcp_error_log.item():0.4f} "
                f"rot_error={rot_error_log.item():0.4f}"
            )


def main() -> None:
    """Entry point."""
    sim_cfg = sim_utils.SimulationCfg(
        dt=1.0 / 120.0,
        device=args_cli.device,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            static_friction=args_cli.robot_static_friction,
            dynamic_friction=args_cli.robot_dynamic_friction,
            restitution=0.0,
            friction_combine_mode="max",
            restitution_combine_mode="min",
        ),
    )
    sim = sim_utils.SimulationContext(sim_cfg)

    sim.set_camera_view(
        eye=[0.85, -0.95, 0.65],
        target=[0.25, 0.0, 0.18],
    )

    entities = design_scene()

    sim.reset()

    print("[INFO]: Piper IK cube pick demo without target spheres is ready.")

    try:
        hold_loaded_usd_pose(sim, entities)
        run_simulator(sim, entities)
    finally:
        _close_wrist_camera_window(entities.wrist_camera_viewport_window)


if __name__ == "__main__":
    main()
    simulation_app.close()
