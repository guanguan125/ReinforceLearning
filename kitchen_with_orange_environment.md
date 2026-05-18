# Kitchen With Orange Environment

This note documents the local scene and the robot selected for the demo.

## Scene

- USD file: `my_projects/assets/scenes/kitchen_with_orange/scene.usd`
- USD default prim: `/Root`
- Up axis: `Z`
- Meters per unit: `1.0`
- Approximate prim count: `921`
- Scene bounds: min `(-0.24, -3.04, -0.24)`, max `(5.74, 0.24, 3.00)`

The scene is a kitchen counter layout with walls, floor, cabinets, sink, stove,
dishwasher/fridge/microwave/toaster assets, a plate, and three oranges.

Important countertop/object bounds from the USD:

- Main counter: min `(0.25, -0.65, 0.89)`, max `(2.75, 0.00, 0.92)`
- Right counter: min `(3.549, -0.65, 0.89)`, max `(4.249, 0.00, 0.92)`
- Orange001: min `(2.098, -0.330, 0.924)`, max `(2.153, -0.277, 0.969)`
- Orange002: min `(2.222, -0.358, 0.924)`, max `(2.276, -0.307, 0.967)`
- Orange003: min `(2.125, -0.433, 0.923)`, max `(2.183, -0.378, 0.965)`
- Plate: min `(2.314, -0.440, 0.937)`, max `(2.517, -0.237, 0.975)`

## Robot Choice

The selected robot is `KINOVA_JACO2_N7S300_CFG` from
`source/isaaclab_assets/isaaclab_assets/robots/kinova.py`.

Why this one:

- It is already available as an Isaac Lab robot config.
- It is a 7-DoF arm with a simple three-finger gripper.
- Its finger joints are straightforward to script:
  `j2n7s300_joint_finger_[1-3]` and `j2n7s300_joint_finger_tip_[1-3]`.

The demo places the base at `(1.72, -1.02, 0.92)` with yaw `0.78` rad so the arm
faces the oranges near the main countertop. These values are exposed as CLI args.

For this demo, robot-link gravity is disabled by default and the Kinova arm
actuator gains are raised from the stock asset values. The stock JACO2 config is
soft enough that the arm can sag under gravity while the IK target is still
being solved. Use `--enable_robot_gravity` if you want to test with gravity on
the robot itself.

## IK Grasp Flow

The demo now drives the Kinova arm with Isaac Lab's
`DifferentialIKControllerCfg(command_type="pose", ik_method="dls")` by default.

The default target is the approximate center of `Orange001`:

```text
target_pos = (2.126, -0.304, 0.948)
```

The script creates collision-aware world-space debug targets. In the default
top-down grasp mode, `target_above`, `pregrasp`, and `grasp` share the target
object's XY coordinates, so the final approach is a vertical descent:

- `lift_clearance`: lift from the start pose to a safe height if the path crosses an obstacle footprint
- `target_above`: move horizontally to the target's exact overhead point
- `pregrasp`: stay above the target XY, lowered to the pre-grasp height
- `grasp`: stay above the target XY, lowered to the grasp height
- `lift`: grasp target plus `lift_height`

The runtime sequence is:

```text
settle -> clearance_lift -> target_above -> pregrasp_descend -> grasp_descend -> close -> lift -> hold
```

The controller is waypoint-gated: it does not advance to the next planning point
until the end-effector remains within `--waypoint_pos_tolerance` and
`--waypoint_rot_tolerance` for `--waypoint_hold_time` seconds. This prevents the
script from starting the downward grasp before the overhead waypoint has really
been reached.

Collision avoidance is conservative and waypoint-based. The known main counter,
right counter, stove, and plate bounds are treated as expanded XY obstacle boxes.
If a planned end-effector segment crosses one of those boxes, the overhead
waypoint is raised to `obstacle_top + --collision_clearance`. The low descent is
delayed until the gripper is already near the pre-grasp point, which avoids the
long low sweep that can make the arm hit the tabletop.

Visual markers are enabled by default:

- orange sphere: object center from `--target_pos`
- violet spheres: clearance/target-above waypoints
- blue sphere: pre-grasp target
- green sphere: grasp target
- cyan sphere: lift target
- magenta sphere: current IK target, updated every simulation step

Control them with `--show_target_markers` / `--no-show_target_markers`
or the older `--hide_target_markers` alias. Resize them with `--marker_radius`.
The markers are world-frame visualization only.

The IK command itself is converted into the robot root frame before calling
`DifferentialIKController.compute()`, matching the frame of
`robot.root_physx_view.get_jacobians()`. This matters because the robot base is
spawned with a yaw rotation; feeding world-frame targets directly to the IK
would rotate the planned motion away from the visible target markers.

In `--ik_mode pose`, the target orientation is top-down by default. The
configured local tool approach axis points along world `-Z`, so the three-finger
hand descends vertically onto the orange. The horizontal approach direction is
used only as a roll reference, so the hand has a stable yaw while grasping.

The defaults are:

```text
--grasp_orientation top_down
--tool_forward_axis z
--tool_up_axis y
```

If the hand points upward or backward for a particular Kinova end-effector body,
try `--tool_forward_axis -z` or another axis after inspecting with
`--list_bodies`. The older side-grasp orientation is still available with
`--grasp_orientation side`.

The three fingers close separately by writing joint targets to
`j2n7s300_joint_finger_[1-3]` and `j2n7s300_joint_finger_tip_[1-3]`.

If the object does not physically stick during the lift, run with
`--attach_target_after_grasp` to move the target prim with the lift phase. This
is a visualization fallback; the normal mode relies on USD collision/contact.

## Run

```bash
./isaaclab.sh -p my_projects/kitchen_jaco2_three_finger_demo.py
```

Useful variants:

```bash
./isaaclab.sh -p my_projects/kitchen_jaco2_three_finger_demo.py --list_joints
./isaaclab.sh -p my_projects/kitchen_jaco2_three_finger_demo.py --list_bodies
./isaaclab.sh -p my_projects/kitchen_jaco2_three_finger_demo.py --max_steps 600
./isaaclab.sh -p my_projects/kitchen_jaco2_three_finger_demo.py --robot_pos 1.8 -1.1 0.92 --robot_yaw 0.65
./isaaclab.sh -p my_projects/kitchen_jaco2_three_finger_demo.py --target_pos 2.126 -0.304 0.948
./isaaclab.sh -p my_projects/kitchen_jaco2_three_finger_demo.py --ik_mode pose --tool_forward_axis -z
./isaaclab.sh -p my_projects/kitchen_jaco2_three_finger_demo.py --target_above_lift 0.45
./isaaclab.sh -p my_projects/kitchen_jaco2_three_finger_demo.py --waypoint_pos_tolerance 0.015 --waypoint_hold_time 0.25
./isaaclab.sh -p my_projects/kitchen_jaco2_three_finger_demo.py --grasp_orientation side
./isaaclab.sh -p my_projects/kitchen_jaco2_three_finger_demo.py --ik_mode position
./isaaclab.sh -p my_projects/kitchen_jaco2_three_finger_demo.py --collision_clearance 0.40 --collision_margin 0.12
./isaaclab.sh -p my_projects/kitchen_jaco2_three_finger_demo.py --safe_fly_height 1.35
./isaaclab.sh -p my_projects/kitchen_jaco2_three_finger_demo.py --disable_collision_avoidance
./isaaclab.sh -p my_projects/kitchen_jaco2_three_finger_demo.py --arm_stiffness 320 --arm_damping 24
./isaaclab.sh -p my_projects/kitchen_jaco2_three_finger_demo.py --enable_robot_gravity
./isaaclab.sh -p my_projects/kitchen_jaco2_three_finger_demo.py --attach_target_after_grasp
./isaaclab.sh -p my_projects/kitchen_jaco2_three_finger_demo.py --marker_radius 0.05
./isaaclab.sh -p my_projects/kitchen_jaco2_three_finger_demo.py --no-show_target_markers
./isaaclab.sh -p my_projects/kitchen_jaco2_three_finger_demo.py --hide_target_markers
```
