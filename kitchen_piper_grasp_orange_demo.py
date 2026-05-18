# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Load the kitchen scene with the local Piper arm and grasp an orange.

Run from the IsaacLab repository root:

    ./isaaclab.sh -p my_projects/kitchen_piper_grasp_orange_demo.py

The grasp is waypoint-gated: the arm must reach each TCP planning point before
the script advances to the next one. After reaching the orange pre-grasp point,
the descent is planned as a straight Cartesian TCP path.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path

from isaaclab.app import AppLauncher


ISAACLAB_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SCENE_USD = ISAACLAB_ROOT / "my_projects" / "assets" / "scenes" / "kitchen_with_orange" / "scene.usd"

parser = argparse.ArgumentParser(description="Kitchen scene with local Piper TCP orange grasp.")
parser.add_argument("--scene_usd", type=Path, default=DEFAULT_SCENE_USD, help="Path to the kitchen USD file.")
parser.add_argument("--scene_pos", type=float, nargs=3, default=(0.0, 0.0, 0.0), metavar=("X", "Y", "Z"))
parser.add_argument(
    "--robot_pos",
    type=float,
    nargs=3,
    default=None,
    metavar=("X", "Y", "Z"),
    help="World position for the Piper base. If omitted, the base is placed on the generated workbench.",
)
parser.add_argument(
    "--robot_yaw",
    type=float,
    default=None,
    help="Robot base yaw in radians. If omitted, the base points from the workbench toward Orange001.",
)
parser.add_argument(
    "--target_pos",
    type=float,
    nargs=3,
    default=(2.126, -0.304, 0.948),
    metavar=("X", "Y", "Z"),
    help="World-space center of Orange001.",
)
parser.add_argument("--ee_body_name", type=str, default="auto", help="End-effector body name/regex, or 'auto'.")
parser.add_argument(
    "--tcp_offset",
    type=float,
    nargs=3,
    default=(0.0, 0.0, 0.12),
    metavar=("X", "Y", "Z"),
    help=(
        "TCP offset from IK body frame to the actual grasp point. "
        "For this Piper USD the gripper reach is usually local +Z, e.g. 0 0 0.12."
    ),
)
parser.add_argument(
    "--keep_tcp_offset_literal",
    action="store_true",
    help="Use --tcp_offset exactly as provided; disables the legacy Y-offset compatibility remap.",
)
parser.add_argument("--target_above_lift", type=float, default=0.42, help="Legacy parameter; not used by the Piper-style pick state machine.")
parser.add_argument("--pregrasp_lift", type=float, default=0.16, help="TCP height above orange center for MOVE_ABOVE.")
parser.add_argument(
    "--grasp_lift",
    type=float,
    default=0.04,
    help=(
        "TCP z offset above the orange root at the final grasp pose. "
        "The kitchen orange root is near the counter surface, so a small positive value targets the graspable body."
    ),
)
parser.add_argument("--lift_height", type=float, default=0.08, help="Lift distance after closing the gripper.")
parser.add_argument("--open_gripper", type=float, default=0.035, help="Open Piper gripper joint value.")
parser.add_argument("--closed_gripper", type=float, default=0.0, help="Closed Piper gripper joint value.")
parser.add_argument("--settle_time", type=float, default=0.5, help="Seconds to hold the reset pose before moving.")
parser.add_argument("--close_time", type=float, default=1.0, help="Seconds to close the gripper.")
parser.add_argument("--grasp_settle_time", type=float, default=0.35, help="Seconds to keep the gripper closed before lifting.")
parser.add_argument("--cartesian_step_size", type=float, default=0.015, help="Legacy parameter; fixed line path uses --line_path_points.")
parser.add_argument("--cartesian_min_waypoints", type=int, default=5, help="Legacy parameter; fixed line path uses --line_path_points.")
parser.add_argument("--cartesian_waypoint_hold_time", type=float, default=0.05, help="Hold time at each descent waypoint.")
parser.add_argument("--line_path_points", type=int, default=5, help="Number of evenly spaced TCP points from current offset point to target.")
parser.add_argument(
    "--line_path_original_quat_points",
    type=int,
    default=2,
    help="Number of initial line-path points that keep the original quaternion before switching to direction quaternions.",
)
parser.add_argument("--max_joint_step", type=float, default=0.01, help="Per-step IK joint target delta clamp.")
parser.add_argument("--waypoint_pos_tolerance", type=float, default=0.025, help="TCP position tolerance before advancing.")
parser.add_argument("--waypoint_rot_tolerance", type=float, default=0.30, help="Orientation tolerance in radians.")
parser.add_argument("--waypoint_hold_time", type=float, default=0.15, help="Time inside tolerance before advancing.")
parser.add_argument(
    "--stage_timeout_steps",
    type=int,
    default=0,
    help="Force stage transitions after this many steps. 0 disables forced transitions.",
)
parser.add_argument("--collision_clearance", type=float, default=0.35, help="Transit height above known obstacle tops.")
parser.add_argument("--collision_margin", type=float, default=0.08, help="XY obstacle inflation margin.")
parser.add_argument("--safe_fly_height", type=float, default=0.0, help="Optional absolute minimum transit Z.")
parser.add_argument("--disable_collision_avoidance", action="store_true", help="Disable conservative waypoint lifting.")
parser.add_argument(
    "--ik_mode",
    choices=("position", "pose"),
    default="position",
    help=(
        "IK command type. position is the default because it directly drives TCP overlap; "
        "the selected quaternion still affects the TCP offset target. pose also constrains orientation."
    ),
)
parser.add_argument(
    "--orientation_mode",
    choices=("top_down", "current"),
    default="top_down",
    help=(
        "Legacy ordering hint for quaternion search. top_down tries vertical grasp candidates first; "
        "current tries the reset EE quaternion first."
    ),
)
parser.add_argument("--tool_forward_axis", choices=("x", "y", "z", "-x", "-y", "-z"), default="z")
parser.add_argument("--tool_up_axis", choices=("x", "y", "z", "-x", "-y", "-z"), default="y")
parser.add_argument(
    "--orientation_candidate_steps",
    type=int,
    default=360,
    help="Maximum steps to try one quaternion candidate before switching to the next one.",
)
parser.add_argument(
    "--orientation_stuck_steps",
    type=int,
    default=180,
    help="Switch quaternion candidate after this many steps without TCP error improvement.",
)
parser.add_argument(
    "--orientation_min_improvement",
    type=float,
    default=0.003,
    help="Minimum TCP-error improvement that resets the stuck counter for a quaternion candidate.",
)
parser.add_argument(
    "--ik_method",
    choices=("trans", "dls", "pinv", "svd"),
    default="dls",
    help=(
        "Jacobian IK solver. dls is the default in position mode because it settled the Piper TCP best in this scene; "
        "trans avoids CUDA/cuSolver matrix inverse calls and is available as a fallback."
    ),
)
parser.add_argument("--ik_gain", type=float, default=1.0, help="IK gain for trans/pinv/svd methods.")
parser.add_argument(
    "--ik_min_singular_value",
    type=float,
    default=1.0e-5,
    help="Minimum singular value used by svd IK.",
)
parser.add_argument("--ik_damping", type=float, default=0.05, help="Damped least-squares IK lambda.")
parser.add_argument("--arm_stiffness", type=float, default=280.0, help="Arm actuator stiffness.")
parser.add_argument("--arm_damping", type=float, default=20.0, help="Arm actuator damping.")
parser.add_argument("--arm_effort_limit", type=float, default=200.0, help="Arm actuator effort limit.")
parser.add_argument("--enable_robot_gravity", action="store_true", help="Enable gravity on Piper links.")
parser.add_argument(
    "--show_target_markers",
    action=argparse.BooleanOptionalAction,
    default=True,
    help="Show colored target/debug spheres.",
)
parser.add_argument("--marker_radius", type=float, default=0.03, help="Radius of visual target markers.")
parser.add_argument("--hide_workbench", dest="hide_workbench", action="store_true", help="Do not create the robot workbench.")
parser.add_argument("--hide_pedestal", dest="hide_workbench", action="store_true", help="Legacy alias for --hide_workbench.")
parser.add_argument(
    "--workbench_pos",
    type=float,
    nargs=2,
    default=None,
    metavar=("X", "Y"),
    help="World XY center of the robot workbench. If omitted, it is placed on Orange001's -Y side.",
)
parser.add_argument(
    "--workbench_offset_y",
    type=float,
    default=0.48,
    help="Distance from the orange center to the workbench center along world -Y. Larger values move the table away from the wall/counter.",
)
parser.add_argument(
    "--workbench_size",
    type=float,
    nargs=2,
    default=(0.56, 0.24),
    metavar=("SIZE_X", "SIZE_Y"),
    help="XY size of the generated workbench.",
)
parser.add_argument(
    "--workbench_height",
    type=float,
    default=0.92,
    help="Workbench top height. The default matches the kitchen countertop height.",
)
parser.add_argument(
    "--robot_base_z_offset",
    type=float,
    default=0.0,
    help="Additional Z offset for the Piper base above the workbench top.",
)
parser.add_argument(
    "--robot_workbench_front_margin",
    type=float,
    default=0.02,
    help="Distance from the workbench +Y front edge back to the default Piper base position.",
)
parser.add_argument("--pedestal_pos", type=float, nargs=2, default=None, help="Legacy alias for --workbench_pos.")
parser.add_argument("--pedestal_size", type=float, default=None, help="Legacy square-size alias for --workbench_size.")
parser.add_argument(
    "--attach_target_after_grasp",
    action=argparse.BooleanOptionalAction,
    default=True,
    help="Move the orange prim with the TCP during close/lift. Disable with --no-attach_target_after_grasp.",
)
parser.add_argument("--target_prim_path", type=str, default="/World/Kitchen/Orange001/Orange001")
parser.add_argument("--list_joints", action="store_true", help="Print joint names after reset.")
parser.add_argument("--list_bodies", action="store_true", help="Print body names after reset.")
parser.add_argument("--debug_loop", action="store_true", help="Print verbose per-step startup diagnostics.")
parser.add_argument("--max_steps", type=int, default=0, help="Stop after this many simulation steps. 0 means forever.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()


def _log(message: str) -> None:
    """Print immediately; useful because Isaac Sim can buffer Python stdout."""
    print(message, flush=True)


def _debug(message: str) -> None:
    """Print verbose diagnostics only when requested."""
    if args_cli.debug_loop:
        _log(message)


def _resolve_scene_layout_args() -> None:
    """Resolve workbench-relative defaults for the Piper base."""
    target_x, target_y, _ = (float(v) for v in args_cli.target_pos)

    if args_cli.pedestal_pos is not None and args_cli.workbench_pos is None:
        args_cli.workbench_pos = tuple(float(v) for v in args_cli.pedestal_pos)
    elif args_cli.workbench_pos is None:
        args_cli.workbench_pos = (target_x, target_y - float(args_cli.workbench_offset_y))
    else:
        args_cli.workbench_pos = tuple(float(v) for v in args_cli.workbench_pos)

    if args_cli.pedestal_size is not None:
        square_size = max(float(args_cli.pedestal_size), 0.05)
        args_cli.workbench_size = (square_size, square_size)
    else:
        args_cli.workbench_size = tuple(float(v) for v in args_cli.workbench_size)

    workbench_x, workbench_y = args_cli.workbench_pos
    workbench_top_z = float(args_cli.workbench_height)
    workbench_front_y = workbench_y + 0.5 * float(args_cli.workbench_size[1])

    if args_cli.robot_pos is None:
        args_cli.robot_pos = (
            workbench_x,
            workbench_front_y - float(args_cli.robot_workbench_front_margin),
            workbench_top_z + float(args_cli.robot_base_z_offset),
        )
    else:
        args_cli.robot_pos = tuple(float(v) for v in args_cli.robot_pos)

    if args_cli.robot_yaw is None:
        robot_x, robot_y, _ = args_cli.robot_pos
        args_cli.robot_yaw = math.atan2(target_y - robot_y, target_x - robot_x)


_resolve_scene_layout_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import torch  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.assets import Articulation, RigidObject, RigidObjectCfg  # noqa: E402
from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg  # noqa: E402
from isaaclab.utils.math import quat_apply, quat_error_magnitude, subtract_frame_transforms  # noqa: E402

from piper_common import (  # noqa: E402
    ARM_JOINT_PATTERN,
    GRIPPER_JOINT_PATTERN,
    make_piper_cfg,
    make_tool_orientation,
    reset_piper,
    resolve_ee_body,
    set_gripper_targets,
    top_down_orientation,
    yaw_quat,
)


@dataclass(frozen=True)
class SceneEntities:
    """Handles for objects controlled by this demo."""

    robot: Articulation
    target: RigidObject


@dataclass(frozen=True)
class CollisionBox:
    """Axis-aligned obstacle box used by the conservative waypoint planner."""

    name: str
    minimum: tuple[float, float, float]
    maximum: tuple[float, float, float]


@dataclass(frozen=True)
class MarkerPaths:
    """Prim paths for visual target markers."""

    object_center: str
    lift: str


class PickStage(IntEnum):
    """Piper-style pick state machine matching piper_catch_camera.py."""

    MOVE_ABOVE = 0
    DESCEND = 1
    CLOSE_GRIPPER = 2
    LIFT = 3
    HOLD = 4


KITCHEN_OBSTACLE_BOXES = (
    CollisionBox("main_counter", (0.25, -0.65, 0.89), (2.75, 0.00, 0.92)),
    CollisionBox("right_counter", (3.549, -0.65, 0.89), (4.249, 0.00, 0.92)),
    CollisionBox("stove", (2.72, -0.65, 0.89), (3.55, 0.00, 1.08)),
    CollisionBox("plate", (2.314, -0.440, 0.937), (2.517, -0.237, 0.975)),
)


def _resolve_effective_tcp_offset() -> tuple[float, float, float]:
    """Return the TCP offset used by IK, with a narrow Piper compatibility fix."""
    offset = tuple(float(v) for v in args_cli.tcp_offset)
    mostly_y = abs(offset[1]) > 0.05 and abs(offset[0]) < 1.0e-6 and abs(offset[2]) < 1.0e-6
    default_axes = args_cli.tool_forward_axis == "z" and args_cli.tool_up_axis == "y"

    if not args_cli.keep_tcp_offset_literal and mostly_y and default_axes:
        remapped = (0.0, 0.0, abs(offset[1]))
        _log(
            "[WARN]: Piper gripper reach is local +Z in this USD. "
            f"Remapping legacy --tcp_offset {offset} to {remapped}. "
            "Use --keep_tcp_offset_literal to disable this."
        )
        return remapped

    return offset


EFFECTIVE_TCP_OFFSET = _resolve_effective_tcp_offset()


def _spawn_kitchen_scene() -> None:
    """Reference the local kitchen USD under /World/Kitchen."""
    scene_usd = args_cli.scene_usd.expanduser().resolve()
    if not scene_usd.exists():
        raise FileNotFoundError(f"Kitchen scene USD not found: {scene_usd}")
    scene_cfg = sim_utils.UsdFileCfg(usd_path=str(scene_usd))
    scene_cfg.func("/World/Kitchen", scene_cfg, translation=tuple(args_cli.scene_pos))


def _spawn_robot_workbench() -> None:
    """Create a workbench on the orange's -Y side for the Piper base."""
    if args_cli.hide_workbench:
        return
    workbench_x, workbench_y = args_cli.workbench_pos
    workbench_size_x, workbench_size_y = args_cli.workbench_size
    height = max(float(args_cli.workbench_height), 0.05)
    workbench_cfg = sim_utils.CuboidCfg(
        size=(max(workbench_size_x, 0.05), max(workbench_size_y, 0.05), height),
        collision_props=sim_utils.CollisionPropertiesCfg(),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.16, 0.18, 0.20), roughness=0.75),
    )
    workbench_cfg.func("/World/PiperWorkbench", workbench_cfg, translation=(workbench_x, workbench_y, 0.5 * height))


def _spawn_marker_prims() -> None:
    """Create visual-only spheres for the orange and lifted orange positions."""
    if not args_cli.show_target_markers:
        return
    sim_utils.create_prim("/World/PiperIKTargets", "Xform")
    marker_specs = {
        "Orange": (1.0, 0.45, 0.05),
        "Lift": (0.0, 0.85, 0.95),
    }
    for name, color in marker_specs.items():
        marker_cfg = sim_utils.SphereCfg(
            radius=args_cli.marker_radius,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=color, emissive_color=color, roughness=0.35),
        )
        marker_cfg.func(f"/World/PiperIKTargets/{name}", marker_cfg, translation=(0.0, 0.0, -10.0))


def design_scene() -> SceneEntities:
    """Create the kitchen, robot workbench, Piper arm, and optional target object handle."""
    light_cfg = sim_utils.DomeLightCfg(intensity=2600.0, color=(0.82, 0.84, 0.86))
    light_cfg.func("/World/Light", light_cfg)

    _spawn_kitchen_scene()
    _spawn_robot_workbench()
    _spawn_marker_prims()

    robot_cfg = make_piper_cfg(
        "/World/Piper",
        pos=tuple(args_cli.robot_pos),
        rot=yaw_quat(args_cli.robot_yaw),
        disable_gravity=not args_cli.enable_robot_gravity,
        arm_stiffness=args_cli.arm_stiffness,
        arm_damping=args_cli.arm_damping,
        arm_effort_limit=args_cli.arm_effort_limit,
    )
    robot = Articulation(robot_cfg)

    target = RigidObject(RigidObjectCfg(prim_path=args_cli.target_prim_path))

    return SceneEntities(robot=robot, target=target)


def _world_collision_boxes() -> tuple[CollisionBox, ...]:
    """Return obstacle boxes shifted by scene placement."""
    scene_x, scene_y, scene_z = args_cli.scene_pos
    return tuple(
        CollisionBox(
            box.name,
            (box.minimum[0] + scene_x, box.minimum[1] + scene_y, box.minimum[2] + scene_z),
            (box.maximum[0] + scene_x, box.maximum[1] + scene_y, box.maximum[2] + scene_z),
        )
        for box in KITCHEN_OBSTACLE_BOXES
    )


def _segment_intersects_box_xy(
    start_xy: tuple[float, float], end_xy: tuple[float, float], box: CollisionBox, margin: float
) -> bool:
    """Check whether a 2-D segment crosses an expanded obstacle footprint."""
    min_x = box.minimum[0] - margin
    min_y = box.minimum[1] - margin
    max_x = box.maximum[0] + margin
    max_y = box.maximum[1] + margin
    dx = end_xy[0] - start_xy[0]
    dy = end_xy[1] - start_xy[1]
    t_min = 0.0
    t_max = 1.0
    for start_value, delta, box_min, box_max in ((start_xy[0], dx, min_x, max_x), (start_xy[1], dy, min_y, max_y)):
        if abs(delta) < 1.0e-8:
            if start_value < box_min or start_value > box_max:
                return False
            continue
        inv_delta = 1.0 / delta
        t1 = (box_min - start_value) * inv_delta
        t2 = (box_max - start_value) * inv_delta
        t_min = max(t_min, min(t1, t2))
        t_max = min(t_max, max(t1, t2))
        if t_min > t_max:
            return False
    return True


def _safe_transit_z(waypoints_w: tuple[torch.Tensor, ...]) -> float:
    """Compute a conservative transit height for segments crossing obstacle footprints."""
    safe_z = max(float(args_cli.safe_fly_height), max(float(point[0, 2].item()) for point in waypoints_w))
    if args_cli.disable_collision_avoidance:
        return safe_z
    points_xyz = [tuple(float(v) for v in point[0].detach().cpu().tolist()) for point in waypoints_w]
    for start_xyz, end_xyz in zip(points_xyz[:-1], points_xyz[1:]):
        start_xy = (start_xyz[0], start_xyz[1])
        end_xy = (end_xyz[0], end_xyz[1])
        for box in _world_collision_boxes():
            if _segment_intersects_box_xy(start_xy, end_xy, box, args_cli.collision_margin):
                safe_z = max(safe_z, box.maximum[2] + args_cli.collision_clearance)
    return safe_z


def _normalize(v: torch.Tensor, eps: float = 1.0e-8) -> torch.Tensor:
    """Normalize vectors or quaternions along the last dimension."""
    return v / torch.clamp(torch.linalg.norm(v, dim=-1, keepdim=True), min=eps)


def _make_tcp_offset_tensor(device: str) -> torch.Tensor:
    """Create TCP offset tensor with shape [1, 3]."""
    return torch.tensor([EFFECTIVE_TCP_OFFSET], dtype=torch.float32, device=device)


def _compute_ik_body_target_from_tcp_target(
    target_tcp_pos_w: torch.Tensor,
    target_ik_quat_w: torch.Tensor,
    device: str,
) -> torch.Tensor:
    """Compute IK-body target position from a desired TCP target."""
    tcp_offset_w = quat_apply(target_ik_quat_w, _make_tcp_offset_tensor(device))
    return target_tcp_pos_w - tcp_offset_w


def _compute_current_tcp_from_current_ik_body(
    current_ik_body_pos_w: torch.Tensor,
    current_ik_body_quat_w: torch.Tensor,
    device: str,
) -> torch.Tensor:
    """Compute current TCP position from the live IK body pose."""
    tcp_offset_w = quat_apply(current_ik_body_quat_w, _make_tcp_offset_tensor(device))
    return current_ik_body_pos_w + tcp_offset_w


def _plan_cartesian_descent_path(start_tcp_pos_w: torch.Tensor, goal_tcp_pos_w: torch.Tensor) -> torch.Tensor:
    """Sample fixed, evenly spaced TCP points from the live offset point to the target."""
    num_waypoints = max(1, int(args_cli.line_path_points))

    alphas = torch.linspace(
        1.0 / num_waypoints,
        1.0,
        num_waypoints,
        dtype=torch.float32,
        device=start_tcp_pos_w.device,
    ).view(num_waypoints, 1, 1)
    return start_tcp_pos_w.unsqueeze(0) + alphas * (goal_tcp_pos_w - start_tcp_pos_w).unsqueeze(0)


def _make_target_tcp_for_stage(stage: PickStage, orange_ref_pos_w: torch.Tensor) -> torch.Tensor:
    """Return the desired TCP target for the Piper-style pick stage."""
    target = orange_ref_pos_w.clone()

    if stage == PickStage.MOVE_ABOVE:
        target[:, 2] = orange_ref_pos_w[:, 2] + args_cli.pregrasp_lift
    elif stage == PickStage.DESCEND:
        target[:, 2] = orange_ref_pos_w[:, 2] + args_cli.grasp_lift
    elif stage == PickStage.CLOSE_GRIPPER:
        target[:, 2] = orange_ref_pos_w[:, 2] + args_cli.grasp_lift
    elif stage == PickStage.LIFT:
        target[:, 2] = orange_ref_pos_w[:, 2] + args_cli.grasp_lift + args_cli.lift_height
    elif stage == PickStage.HOLD:
        target[:, 2] = orange_ref_pos_w[:, 2] + args_cli.grasp_lift + args_cli.lift_height
    else:
        raise RuntimeError(f"Unsupported pick stage: {stage}")

    return target


def _read_target_position(target: RigidObject) -> torch.Tensor:
    """Read the live orange position from Isaac Lab's rigid-object buffers."""
    return target.data.root_pos_w.clone()


def _horizontal_direction_or_default(direction_w: torch.Tensor, device: str) -> torch.Tensor:
    """Return a normalized horizontal direction with a stable fallback."""
    direction = direction_w.clone()
    direction[:, 2] = 0.0
    norm = torch.linalg.norm(direction, dim=1, keepdim=True)
    default = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32, device=device).repeat(direction.shape[0], 1)
    return torch.where(norm > 1.0e-5, direction / torch.clamp(norm, min=1.0e-8), default)


def _make_orientation_candidates(
    device: str,
    robot_root_pose_w: torch.Tensor,
    target_tcp_pos_w: torch.Tensor,
    held_ee_quat_w: torch.Tensor,
) -> list[tuple[str, torch.Tensor]]:
    """Build quaternion candidates for the TCP-offset solve.

    In top_down mode the vertical grasp candidates are tried first. In current
    mode the reset end-effector orientation is tried first as a reachability
    fallback. If one candidate cannot make the TCP overlap the orange, the
    simulator switches to the next candidate and tries again.
    """
    base_to_target = target_tcp_pos_w - robot_root_pose_w[:, 0:3]
    base_to_target = _horizontal_direction_or_default(base_to_target, device)

    world_dirs = (
        ("top_down_base_to_target", base_to_target),
        ("top_down_target_to_base", -base_to_target),
        ("top_down_world_pos_x", torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32, device=device)),
        ("top_down_world_neg_x", torch.tensor([[-1.0, 0.0, 0.0]], dtype=torch.float32, device=device)),
        ("top_down_world_pos_y", torch.tensor([[0.0, 1.0, 0.0]], dtype=torch.float32, device=device)),
        ("top_down_world_neg_y", torch.tensor([[0.0, -1.0, 0.0]], dtype=torch.float32, device=device)),
    )

    top_down_candidates: list[tuple[str, torch.Tensor]] = []
    for name, direction in world_dirs:
        top_down_candidates.append(
            (
                name,
                top_down_orientation(
                    device,
                    _horizontal_direction_or_default(direction, device),
                    args_cli.tool_forward_axis,
                    args_cli.tool_up_axis,
                ),
            )
        )

    reset_candidate = [("reset_ee_quat", _normalize(held_ee_quat_w))]
    if args_cli.orientation_mode == "current":
        return reset_candidate + top_down_candidates
    return top_down_candidates + reset_candidate


def _make_offset_to_target_direction_quat(
    device: str,
    offset_tcp_pos_w: torch.Tensor,
    target_tcp_pos_w: torch.Tensor,
    robot_root_pose_w: torch.Tensor,
) -> torch.Tensor:
    """Build a quaternion whose tool-forward axis points from the live TCP toward the target."""
    forward_w = target_tcp_pos_w - offset_tcp_pos_w
    forward_norm = torch.linalg.norm(forward_w, dim=1, keepdim=True)
    fallback_forward = torch.tensor([[0.0, 0.0, -1.0]], dtype=torch.float32, device=device).repeat(forward_w.shape[0], 1)
    forward_w = torch.where(forward_norm > 1.0e-5, forward_w / torch.clamp(forward_norm, min=1.0e-8), fallback_forward)

    up_reference_w = target_tcp_pos_w - robot_root_pose_w[:, 0:3]
    up_reference_w = _horizontal_direction_or_default(up_reference_w, device)

    dot = torch.abs(torch.sum(up_reference_w * forward_w, dim=1, keepdim=True))
    world_x = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32, device=device).repeat(forward_w.shape[0], 1)
    world_y = torch.tensor([[0.0, 1.0, 0.0]], dtype=torch.float32, device=device).repeat(forward_w.shape[0], 1)
    x_dot = torch.abs(torch.sum(world_x * forward_w, dim=1, keepdim=True))
    alternate_up = torch.where(x_dot < 0.85, world_x, world_y)
    up_reference_w = torch.where(dot < 0.85, up_reference_w, alternate_up)

    return make_tool_orientation(
        device,
        forward_w,
        up_reference_w,
        args_cli.tool_forward_axis,
        args_cli.tool_up_axis,
    )


def _select_line_path_quat(
    device: str,
    waypoint_idx: int,
    fixed_quat_w: torch.Tensor,
    current_tcp_pos_w: torch.Tensor,
    target_tcp_pos_w: torch.Tensor,
    robot_root_pose_w: torch.Tensor,
) -> tuple[str, torch.Tensor]:
    """Select original or live direction quaternion for one line-path waypoint."""
    fixed_count = max(0, int(args_cli.line_path_original_quat_points))
    if waypoint_idx < fixed_count:
        return "original_quat", _normalize(fixed_quat_w)
    return (
        "offset_to_target_direction",
        _make_offset_to_target_direction_quat(device, current_tcp_pos_w, target_tcp_pos_w, robot_root_pose_w),
    )


def _marker_paths() -> MarkerPaths | None:
    """Return marker prim paths if visualization is enabled."""
    if not args_cli.show_target_markers:
        return None
    return MarkerPaths(
        object_center="/World/PiperIKTargets/Orange",
        lift="/World/PiperIKTargets/Lift",
    )


def _set_marker_position(marker_path: str, position_w: torch.Tensor) -> None:
    """Move a marker by writing its USD translate op directly."""
    stage = sim_utils.get_current_stage()
    prim = stage.GetPrimAtPath(marker_path)
    if not prim.IsValid():
        raise RuntimeError(f"Marker prim does not exist: {marker_path}")
    xyz = position_w[0].detach().cpu().tolist()
    prim.GetAttribute("xformOp:translate").Set((float(xyz[0]), float(xyz[1]), float(xyz[2])))


def _place_markers(markers: MarkerPaths | None, orange_pos_w: torch.Tensor, lift_pos_w: torch.Tensor) -> None:
    """Place static orange/lift markers."""
    if markers is None:
        return
    _set_marker_position(markers.object_center, orange_pos_w)
    _set_marker_position(markers.lift, lift_pos_w)


def _write_attached_target_pose(target: RigidObject, target_pos_w: torch.Tensor) -> None:
    """Optionally move the orange with the scripted TCP after the gripper closes."""
    target_pos = target_pos_w.to(device=target.device, dtype=torch.float32)
    target_quat = torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float32, device=target.device)
    pose = target.data.root_state_w[:, :7].clone()
    velocity = target.data.root_state_w[:, 7:].clone()
    pose[:, :3] = target_pos
    pose[:, 3:7] = target_quat
    velocity[:] = 0.0
    target.write_root_pose_to_sim(pose)
    target.write_root_velocity_to_sim(velocity)


def _waypoint_reached(tcp_error: float, rot_error: float) -> bool:
    """Return whether the active TCP pose waypoint has been reached."""
    del rot_error
    return tcp_error <= args_cli.waypoint_pos_tolerance


def run_simulator(sim: sim_utils.SimulationContext, entities: SceneEntities) -> None:
    """Run an orange grasp with live target reading and quaternion retry search."""
    _debug("[DEBUG]: Entered run_simulator().")
    robot = entities.robot
    target = entities.target
    sim_dt = sim.get_physics_dt()
    count = 0

    _debug("[DEBUG]: Resetting Piper and target data.")
    reset_piper(robot, args_cli.open_gripper)
    robot.write_data_to_sim()
    target.write_data_to_sim()
    _debug("[DEBUG]: First sim.step() before run loop.")
    sim.step()
    robot.update(sim_dt)
    target.update(sim_dt)
    _debug("[DEBUG]: First sim.step() completed.")

    _debug("[DEBUG]: Resolving joints and end-effector body.")
    arm_ids, arm_names = robot.find_joints(ARM_JOINT_PATTERN, preserve_order=True)
    _debug("[DEBUG]: Arm joints resolved.")
    gripper_ids, gripper_names = robot.find_joints(GRIPPER_JOINT_PATTERN, preserve_order=True)
    _debug("[DEBUG]: Gripper joints resolved.")
    ee_body_id, ee_body_name = resolve_ee_body(robot, args_cli.ee_body_name)
    _debug(f"[DEBUG]: EE body resolved: {ee_body_name} id={ee_body_id}.")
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

    _debug("[DEBUG]: Reading orange position.")
    orange_ref_pos_w = _read_target_position(target)
    _debug("[DEBUG]: Orange position read.")
    robot_to_target_xy = math.hypot(
        float(orange_ref_pos_w[0, 0].item()) - args_cli.robot_pos[0],
        float(orange_ref_pos_w[0, 1].item()) - args_cli.robot_pos[1],
    )
    _log(f"[INFO]: Loaded kitchen scene: {args_cli.scene_usd}")
    _log(f"[INFO]: Piper arm joints: {arm_names}")
    _log(f"[INFO]: Piper gripper joints: {gripper_names}")
    _log(f"[INFO]: IK end-effector body: {ee_body_name} (id={ee_body_id})")
    _log(f"[INFO]: Orange target prim: {args_cli.target_prim_path}")
    _log(f"[INFO]: Live orange target center: {orange_ref_pos_w[0].detach().cpu().numpy()}")
    _log(f"[INFO]: Piper base XY distance to live orange: {robot_to_target_xy:0.3f} m")
    _log(
        "[INFO]: Workbench for Piper: "
        f"center_xy={args_cli.workbench_pos}, "
        f"size_xy={args_cli.workbench_size}, "
        f"top_z={args_cli.workbench_height:0.3f}, "
        f"front_y={args_cli.workbench_pos[1] + 0.5 * args_cli.workbench_size[1]:0.3f}"
    )
    _log(f"[INFO]: Piper base pose: pos={args_cli.robot_pos}, yaw={args_cli.robot_yaw:0.3f} rad")
    _log(f"[INFO]: Tool forward/up axes: {args_cli.tool_forward_axis}/{args_cli.tool_up_axis}")
    _log(f"[INFO]: Effective TCP offset from {ee_body_name} to grasp point: {EFFECTIVE_TCP_OFFSET}")
    _log(f"[INFO]: IK mode: {args_cli.ik_mode}")
    _log(f"[INFO]: IK method: {args_cli.ik_method}")
    _log(f"[INFO]: Script attach after grasp: {args_cli.attach_target_after_grasp}")

    ee_jacobi_idx = ee_body_id - 1 if robot.is_fixed_base else ee_body_id
    if ee_jacobi_idx < 0:
        raise RuntimeError(f"Invalid Jacobian index for end-effector body {ee_body_name!r}.")

    _debug("[DEBUG]: Preparing markers and target tensors.")
    initial_ee_quat_w = robot.data.body_quat_w[:, ee_body_id].clone()
    markers = _marker_paths()
    _place_markers(markers, orange_ref_pos_w, _make_target_tcp_for_stage(PickStage.LIFT, orange_ref_pos_w))
    _log(
        "[INFO]: TCP targets from live orange "
        f"move_above={_make_target_tcp_for_stage(PickStage.MOVE_ABOVE, orange_ref_pos_w)[0].detach().cpu().numpy()} "
        f"grasp={_make_target_tcp_for_stage(PickStage.DESCEND, orange_ref_pos_w)[0].detach().cpu().numpy()} "
        f"lift={_make_target_tcp_for_stage(PickStage.LIFT, orange_ref_pos_w)[0].detach().cpu().numpy()}"
    )

    _debug("[DEBUG]: Creating IK controller.")
    stable_steps = max(1, int(round(max(args_cli.waypoint_hold_time, sim_dt) / sim_dt)))
    close_steps = max(1, int(round(max(args_cli.close_time, sim_dt) / sim_dt)))
    grasp_settle_steps = max(0, int(round(max(args_cli.grasp_settle_time, 0.0) / sim_dt)))
    cartesian_waypoint_stable_steps = max(1, int(round(max(args_cli.cartesian_waypoint_hold_time, sim_dt) / sim_dt)))
    _log(
        "[INFO]: Reach thresholds "
        f"tcp_tolerance={args_cli.waypoint_pos_tolerance:0.4f} "
        f"stable_steps={stable_steps} close_steps={close_steps} "
        f"grasp_settle_steps={grasp_settle_steps} "
        f"cartesian_waypoint_stable_steps={cartesian_waypoint_stable_steps}"
    )

    if args_cli.ik_method == "dls":
        ik_params = {"lambda_val": args_cli.ik_damping}
    elif args_cli.ik_method == "svd":
        ik_params = {"k_val": args_cli.ik_gain, "min_singular_value": args_cli.ik_min_singular_value}
    else:
        ik_params = {"k_val": args_cli.ik_gain}

    diff_ik_cfg = DifferentialIKControllerCfg(
        command_type=args_cli.ik_mode,
        use_relative_mode=False,
        ik_method=args_cli.ik_method,
        ik_params=ik_params,
    )
    diff_ik_controller = DifferentialIKController(diff_ik_cfg, num_envs=1, device=sim.device)
    _debug("[DEBUG]: IK controller created.")

    stage = PickStage.MOVE_ABOVE
    stable_counter = 0
    close_counter = 0
    stage_counter = 0
    descent_path_w: torch.Tensor | None = None
    descent_waypoint_idx = 0
    descent_waypoint_stable_counter = 0
    descent_original_quat_w: torch.Tensor | None = None

    candidate_idx = 0
    candidate_round = 0
    candidates = _make_orientation_candidates(
        sim.device,
        robot.data.root_pose_w,
        _make_target_tcp_for_stage(PickStage.DESCEND, orange_ref_pos_w),
        initial_ee_quat_w,
    )
    candidate_name, candidate_quat_w = candidates[candidate_idx]
    candidate_step = 0
    candidate_stuck_counter = 0
    best_candidate_tcp_error = float("inf")

    def reset_candidate_progress() -> None:
        nonlocal candidate_step, candidate_stuck_counter, best_candidate_tcp_error
        candidate_step = 0
        candidate_stuck_counter = 0
        best_candidate_tcp_error = float("inf")

    def switch_orientation_candidate(reason: str) -> None:
        nonlocal candidates
        nonlocal candidate_idx, candidate_round, candidate_name, candidate_quat_w
        nonlocal stage, stable_counter, stage_counter
        nonlocal descent_path_w, descent_waypoint_idx, descent_waypoint_stable_counter, descent_original_quat_w

        next_idx = (candidate_idx + 1) % len(candidates)
        if next_idx == 0:
            candidate_round += 1
        candidates = _make_orientation_candidates(
            sim.device,
            robot.data.root_pose_w,
            _make_target_tcp_for_stage(PickStage.DESCEND, orange_ref_pos_w),
            initial_ee_quat_w,
        )
        candidate_idx = next_idx
        candidate_name, candidate_quat_w = candidates[candidate_idx]
        reset_candidate_progress()
        stable_counter = 0
        stage_counter = 0
        if stage == PickStage.DESCEND:
            stage = PickStage.MOVE_ABOVE
            descent_path_w = None
            descent_original_quat_w = None
            descent_waypoint_idx = 0
            descent_waypoint_stable_counter = 0
        _log(
            "[WARN]: Switching IK quaternion candidate "
            f"reason={reason}; round={candidate_round}; "
            f"candidate={candidate_idx + 1}/{len(candidates)} {candidate_name} "
            f"quat={candidate_quat_w[0].detach().cpu().numpy()}"
        )

    _log(
        "[INFO]: Starting IK quaternion candidate "
        f"candidate=1/{len(candidates)} {candidate_name} "
        f"quat={candidate_quat_w[0].detach().cpu().numpy()}"
    )
    _debug("[DEBUG]: Entering simulation loop.")

    while simulation_app.is_running():
        debug_loop = args_cli.debug_loop and args_cli.max_steps > 0 and count < min(args_cli.max_steps, 25)
        if debug_loop:
            _log(f"[DEBUG]: Loop step {count} begin.")
        if count == 0:
            _debug("[DEBUG]: Loop step 0 entered.")
        if args_cli.max_steps > 0 and count >= args_cli.max_steps:
            _log(f"[INFO]: max_steps reached at count={count}; leaving simulation loop.")
            break

        if stage == PickStage.MOVE_ABOVE:
            if count == 0:
                _debug("[DEBUG]: Reading orange in MOVE_ABOVE.")
            orange_ref_pos_w = _read_target_position(target)
            if count == 0:
                _debug("[DEBUG]: Orange read in MOVE_ABOVE.")
            if count % 30 == 0:
                _place_markers(markers, orange_ref_pos_w, _make_target_tcp_for_stage(PickStage.LIFT, orange_ref_pos_w))
            if count == 0:
                _debug("[DEBUG]: Marker update skipped/done.")

        if stage == PickStage.DESCEND and descent_path_w is None:
            descent_start_tcp_w = _compute_current_tcp_from_current_ik_body(
                robot.data.body_pos_w[:, ee_body_id],
                robot.data.body_quat_w[:, ee_body_id],
                sim.device,
            )
            descent_goal_tcp_w = _make_target_tcp_for_stage(PickStage.DESCEND, orange_ref_pos_w)
            descent_path_w = _plan_cartesian_descent_path(descent_start_tcp_w, descent_goal_tcp_w)
            descent_original_quat_w = robot.data.body_quat_w[:, ee_body_id].clone()
            descent_waypoint_idx = 0
            descent_waypoint_stable_counter = 0
            reset_candidate_progress()
            _log(
                "[INFO]: Planned line path from live offset/TCP to target "
                f"with {descent_path_w.shape[0]} waypoints, "
                f"start={descent_start_tcp_w[0].detach().cpu().numpy()}, "
                f"goal={descent_goal_tcp_w[0].detach().cpu().numpy()}, "
                f"original_quat_points={args_cli.line_path_original_quat_points}."
            )

        if stage == PickStage.DESCEND:
            if descent_path_w is None:
                raise RuntimeError("Cartesian descent path was not initialized.")
            target_tcp_pos_w = descent_path_w[descent_waypoint_idx]
        else:
            target_tcp_pos_w = _make_target_tcp_for_stage(stage, orange_ref_pos_w)
        if count == 0:
            _debug("[DEBUG]: Target TCP selected.")

        root_pose_w = robot.data.root_pose_w
        ee_pos_w = robot.data.body_pos_w[:, ee_body_id]
        ee_quat_w = robot.data.body_quat_w[:, ee_body_id]
        if count == 0:
            _debug("[DEBUG]: Current EE tensors read.")
        current_tcp_pos_w = _compute_current_tcp_from_current_ik_body(ee_pos_w, ee_quat_w, sim.device)
        if count == 0:
            _debug("[DEBUG]: Current TCP computed.")
        if stage == PickStage.MOVE_ABOVE:
            # The approach stage must first make the actual offset/TCP point overlap
            # the point above the orange. Reusing the live quaternion keeps the
            # orientation error near zero, matching piper_follow.py's stable logic.
            quat_source = "live_ee_quat_for_tcp_offset"
            target_ik_quat_w = _normalize(ee_quat_w)
        elif stage == PickStage.DESCEND and descent_path_w is not None:
            line_goal_tcp_w = _make_target_tcp_for_stage(PickStage.DESCEND, orange_ref_pos_w)
            fixed_quat_w = descent_original_quat_w if descent_original_quat_w is not None else candidate_quat_w
            quat_source, target_ik_quat_w = _select_line_path_quat(
                sim.device,
                descent_waypoint_idx,
                fixed_quat_w,
                current_tcp_pos_w,
                line_goal_tcp_w,
                root_pose_w,
            )
        else:
            quat_source = "live_ee_quat_for_tcp_offset"
            target_ik_quat_w = _normalize(ee_quat_w)
        if args_cli.ik_mode == "position":
            # Position IK cannot command a desired orientation. To make the
            # *actual* offset/TCP point overlap the target, compute the IK-body
            # position from the live end-effector quaternion. The selected
            # waypoint quaternion is still logged and is used by pose mode.
            offset_solve_quat_w = _normalize(ee_quat_w)
            offset_solve_quat_source = "live_ee_quat"
        else:
            offset_solve_quat_w = target_ik_quat_w
            offset_solve_quat_source = quat_source

        target_ik_body_pos_w = _compute_ik_body_target_from_tcp_target(
            target_tcp_pos_w,
            offset_solve_quat_w,
            sim.device,
        )
        if count == 0:
            _debug("[DEBUG]: Target IK body pose computed.")

        ee_pos_b, ee_quat_b = subtract_frame_transforms(
            root_pose_w[:, 0:3],
            root_pose_w[:, 3:7],
            ee_pos_w,
            ee_quat_w,
        )
        if count == 0:
            _debug("[DEBUG]: Current EE transformed to base frame.")
        target_pos_b, target_quat_b = subtract_frame_transforms(
            root_pose_w[:, 0:3],
            root_pose_w[:, 3:7],
            target_ik_body_pos_w,
            target_ik_quat_w,
        )
        if count == 0:
            _debug("[DEBUG]: Target transformed to base frame.")

        if count == 0:
            _debug("[DEBUG]: Reading Jacobian.")
        jacobian = robot.root_physx_view.get_jacobians()[:, ee_jacobi_idx, :, arm_ids]
        current_arm_pos = robot.data.joint_pos[:, arm_ids]
        if count == 0:
            _debug("[DEBUG]: Jacobian and current arm joints read.")
        if args_cli.ik_mode == "pose":
            diff_ik_controller.set_command(torch.cat((target_pos_b, target_quat_b), dim=1))
        else:
            diff_ik_controller.set_command(target_pos_b, ee_quat=ee_quat_b)
        if debug_loop:
            _log(f"[DEBUG]: Loop step {count} IK command set.")
        if count == 0:
            _debug("[DEBUG]: IK command set; computing IK.")
        arm_pos_des = diff_ik_controller.compute(ee_pos_b, ee_quat_b, jacobian, current_arm_pos)
        if debug_loop:
            _log(f"[DEBUG]: Loop step {count} IK computed.")
        if count == 0:
            _debug("[DEBUG]: IK computed.")
        arm_delta = (arm_pos_des - current_arm_pos).clamp(-args_cli.max_joint_step, args_cli.max_joint_step)

        joint_pos_target = robot.data.joint_pos.clone()
        joint_pos_target[:, arm_ids] = current_arm_pos + arm_delta
        if stage in (PickStage.MOVE_ABOVE, PickStage.DESCEND):
            gripper_target = args_cli.open_gripper
        else:
            gripper_target = args_cli.closed_gripper
        set_gripper_targets(robot, joint_pos_target, gripper_target)
        joint_pos_target = joint_pos_target.clamp(
            robot.data.soft_joint_pos_limits[..., 0],
            robot.data.soft_joint_pos_limits[..., 1],
        )

        robot.set_joint_position_target(joint_pos_target)
        robot.write_data_to_sim()
        if args_cli.attach_target_after_grasp and stage in (PickStage.CLOSE_GRIPPER, PickStage.LIFT, PickStage.HOLD):
            attached_root_pos_w = target_tcp_pos_w.clone()
            attached_root_pos_w[:, 2] -= float(args_cli.grasp_lift)
            _write_attached_target_pose(target, attached_root_pos_w)
        target.write_data_to_sim()
        if count == 0:
            _debug("[DEBUG]: Joint targets written; stepping sim.")
        if debug_loop:
            _log(f"[DEBUG]: Loop step {count} sim.step starting.")

        sim.step()
        robot.update(sim_dt)
        target.update(sim_dt)
        count += 1
        if debug_loop:
            _log(f"[DEBUG]: Loop step {count - 1} sim.step completed; count={count}.")
        if count == 1:
            _debug("[DEBUG]: Loop step 0 completed.")

        ee_pos_w_log = robot.data.body_pos_w[:, ee_body_id]
        ee_quat_w_log = robot.data.body_quat_w[:, ee_body_id]
        current_tcp_pos_w_log = _compute_current_tcp_from_current_ik_body(ee_pos_w_log, ee_quat_w_log, sim.device)
        ik_body_error = torch.linalg.norm(target_ik_body_pos_w - ee_pos_w_log, dim=1)
        tcp_error_log = torch.linalg.norm(target_tcp_pos_w - current_tcp_pos_w_log, dim=1)
        rot_error_log = quat_error_magnitude(target_ik_quat_w, ee_quat_w_log)
        tcp_error = float(tcp_error_log.item())
        rot_error = float(rot_error_log.item())

        allow_candidate_retry = args_cli.ik_mode == "pose"
        if stage in (PickStage.MOVE_ABOVE, PickStage.DESCEND):
            candidate_step += 1
            if tcp_error < best_candidate_tcp_error - args_cli.orientation_min_improvement:
                best_candidate_tcp_error = tcp_error
                candidate_stuck_counter = 0
            else:
                candidate_stuck_counter += 1

        stage_counter += 1

        if stage == PickStage.DESCEND:
            if _waypoint_reached(tcp_error, rot_error):
                descent_waypoint_stable_counter += 1
            else:
                descent_waypoint_stable_counter = 0

            if descent_waypoint_stable_counter >= cartesian_waypoint_stable_steps:
                if descent_path_w is None:
                    raise RuntimeError("Cartesian descent path was not initialized.")
                if descent_waypoint_idx + 1 < descent_path_w.shape[0]:
                    descent_waypoint_idx += 1
                    descent_waypoint_stable_counter = 0
                    stage_counter = 0
                    reset_candidate_progress()
                    _log(
                        "[INFO]: Cartesian descent reached waypoint "
                        f"{descent_waypoint_idx}/{descent_path_w.shape[0]}; "
                        f"next={descent_waypoint_idx + 1}/{descent_path_w.shape[0]}"
                    )
                else:
                    _log("[INFO]: Stage DESCEND -> CLOSE_GRIPPER (TCP reached orange)")
                    stage = PickStage.CLOSE_GRIPPER
                    descent_original_quat_w = None
                    stable_counter = 0
                    close_counter = 0
                    stage_counter = 0
                    reset_candidate_progress()
            elif allow_candidate_retry and candidate_step >= args_cli.orientation_candidate_steps:
                switch_orientation_candidate("candidate_step_limit")
            elif allow_candidate_retry and candidate_stuck_counter >= args_cli.orientation_stuck_steps:
                switch_orientation_candidate("tcp_error_not_improving")

        elif stage == PickStage.MOVE_ABOVE:
            if _waypoint_reached(tcp_error, rot_error):
                stable_counter += 1
            else:
                stable_counter = 0

            if stable_counter >= stable_steps:
                _log("[INFO]: Stage MOVE_ABOVE -> DESCEND (TCP reached point above orange)")
                stage = PickStage.DESCEND
                stable_counter = 0
                stage_counter = 0
                descent_path_w = None
                descent_original_quat_w = None
                descent_waypoint_idx = 0
                descent_waypoint_stable_counter = 0
                reset_candidate_progress()
            elif allow_candidate_retry and candidate_step >= args_cli.orientation_candidate_steps:
                switch_orientation_candidate("candidate_step_limit")
            elif allow_candidate_retry and candidate_stuck_counter >= args_cli.orientation_stuck_steps:
                switch_orientation_candidate("tcp_error_not_improving")

        elif stage == PickStage.CLOSE_GRIPPER:
            close_counter += 1
            if close_counter == close_steps:
                _log("[INFO]: Gripper close command complete; settling contacts before lift.")
            if close_counter >= close_steps + grasp_settle_steps:
                _log("[INFO]: Stage CLOSE_GRIPPER -> LIFT")
                stage = PickStage.LIFT
                stable_counter = 0
                stage_counter = 0

        elif stage == PickStage.LIFT:
            if _waypoint_reached(tcp_error, rot_error):
                stable_counter += 1
            else:
                stable_counter = 0
            if stable_counter >= stable_steps:
                _log("[INFO]: Stage LIFT -> HOLD (lift TCP reached)")
                stage = PickStage.HOLD
                stable_counter = 0
                stage_counter = 0

        if count % 120 == 0:
            orange_log = _read_target_position(target)
            path_status = ""
            if stage == PickStage.DESCEND and descent_path_w is not None:
                path_status = f"path={descent_waypoint_idx + 1}/{descent_path_w.shape[0]} "
            _log(
                "[INFO]: "
                f"step={count} "
                f"stage={stage.name} "
                f"stage_counter={stage_counter} "
                f"{path_status}"
                f"candidate={candidate_idx + 1}/{len(candidates)}:{candidate_name} "
                f"quat_source={quat_source} "
                f"offset_solve_quat={offset_solve_quat_source} "
                f"orange={orange_log[0].detach().cpu().numpy()} "
                f"target_tcp={target_tcp_pos_w[0].detach().cpu().numpy()} "
                f"current_tcp={current_tcp_pos_w_log[0].detach().cpu().numpy()} "
                f"gripper={gripper_target:0.4f} "
                f"ik_body_error={ik_body_error.item():0.4f} "
                f"tcp_error={tcp_error_log.item():0.4f} "
                f"best_candidate_tcp_error={best_candidate_tcp_error:0.4f} "
                f"rot_error={rot_error_log.item():0.4f}"
            )

    _debug(f"[DEBUG]: Exiting run_simulator() at count={count}.")


def main() -> None:
    """Entry point."""
    _debug("[DEBUG]: Creating SimulationContext.")
    sim_cfg = sim_utils.SimulationCfg(dt=1.0 / 120.0, device=args_cli.device)
    sim = sim_utils.SimulationContext(sim_cfg)
    sim.set_camera_view(eye=[2.35, -2.25, 1.65], target=[2.05, -0.45, 1.0])

    _debug("[DEBUG]: Designing scene.")
    entities = design_scene()
    _debug("[DEBUG]: Calling sim.reset().")
    sim.reset()
    _debug("[DEBUG]: sim.reset() returned.")
    _log("[INFO]: Kitchen + Piper TCP orange grasp demo is ready.")
    run_simulator(sim, entities)
    _debug("[DEBUG]: main() finished run_simulator().")


if __name__ == "__main__":
    main()
    _debug("[DEBUG]: Closing simulation app.")
    simulation_app.close()
