# Piper 厨房橘子任务使用说明

这个目录包含 3 个脚本，用于在 IsaacLab/Isaac Sim 中完成 Piper 机械臂把橘子放进盘子的任务。

- `kitchen_piper_imitation_learning.py`: 采集模仿学习数据，并训练 BC 行为克隆模型。
- `kitchen_piper_rl_wrist_camera.py`: 使用手腕相机图像作为输入训练 PPO 强化学习模型。
- `inference.py`: 载入训练好的 `.pt` 模型，在厨房场景中运行推理。

## 运行前准备

从 IsaacLab 根目录运行：

```bash
cd /home/fhr/IsaacLab
export SCENE_USD=/home/fhr/IsaacLab/my_projects/assets/scenes/kitchen_with_orange/scene.usd
export IL_DATA=/home/fhr/IsaacLab/my_projects/data/imitation
export RL_DATA=/home/fhr/IsaacLab/my_projects/data/rl
```

脚本会自动定位 IsaacLab 根目录，并自动加入 `my_projects/scripts` 以导入 `piper_common.py`。上面的环境变量只是为了让命令更短；也可以完全不用环境变量，直接传绝对路径，或者省略 `--scene_usd` 使用默认厨房场景。

不需要 conda，直接使用：

```bash
./isaaclab.sh -p <脚本路径> <参数>
```

需要图形界面时不要加 `--headless`；服务器采集或训练时加 `--headless`。

## 1. 采集模仿学习数据

GUI 采集 5 条轨迹：

```bash
./isaaclab.sh -p my_projects/scripts/rl_il/kitchen_piper_imitation_learning.py \
  --mode collect \
  --scene_usd "$SCENE_USD" \
  --data_dir "$IL_DATA" \
  --episodes 5
```

无界面采集 20 条轨迹：

```bash
./isaaclab.sh -p my_projects/scripts/rl_il/kitchen_piper_imitation_learning.py \
  --mode collect \
  --headless \
  --scene_usd "$SCENE_USD" \
  --data_dir "$IL_DATA" \
  --episodes 20
```

采集脚本会自动生成略带随机性的拿起橘子、移动到盘子、释放橘子的路径。按上述命令，数据保存到：

```text
/home/fhr/IsaacLab/my_projects/data/imitation
```

每条 episode 会保存：

- `episode_*.npz`: 训练数据。
- `episode_*_wrist.mp4`: 手腕相机视频。
- `episode_*_third_person.mp4`: 第三视角视频。
- `metadata.json`: 相机、场景、机械臂和采集参数。

`npz` 里主要字段：

- `wrist_images`: 手腕相机 RGB 图像。
- `third_person_images`: 第三视角 RGB 图像。
- `joint_pos`: 当前关节角。
- `joint_vel`: 当前关节速度。
- `joint_targets`: 控制器给出的目标关节角，也是 BC 训练标签。
- `tcp_pos`: 末端 TCP 位置。
- `orange_pos`: 橘子位置。
- `stage`: 当前阶段编号。

GUI 模式下，大窗口显示第三视角，小窗口显示手腕相机；`--disable_wrist_viewport` 可以关闭手腕相机小窗口。

常用采集参数：

```bash
--episodes 50                       # 采集 episode 数量
--record_interval 4                  # 每隔多少步记录一帧
--camera_width 128 --camera_height 128
--third_person_camera_width 640 --third_person_camera_height 360
--target_jitter_xy 0.018             # 橘子初始位置随机扰动
--plate_jitter_xy 0.035              # 盘子目标随机扰动
--debug                              # 打印更多调试信息
```

## 2. 训练模仿学习 BC 模型

采集完成后运行：

```bash
./isaaclab.sh -p my_projects/scripts/rl_il/kitchen_piper_imitation_learning.py \
  --mode train \
  --data_dir "$IL_DATA" \
  --epochs 25
```

按上述命令，模型输出到：

```text
/home/fhr/IsaacLab/my_projects/data/imitation/bc_policy.pt
```

常用训练参数：

```bash
--epochs 50
--batch_size 64
--learning_rate 3e-4
--val_fraction 0.1
--checkpoint /home/fhr/IsaacLab/my_projects/data/imitation/bc_policy.pt
```

BC 模型输入为手腕相机图像和当前关节角，输出下一步目标关节角。

## 3. 训练 PPO 强化学习模型

快速测试一次流程：

```bash
./isaaclab.sh -p my_projects/scripts/rl_il/kitchen_piper_rl_wrist_camera.py \
  --headless \
  --scene_usd "$SCENE_USD" \
  --log_dir "$RL_DATA" \
  --max_updates 1 \
  --steps_per_update 8 \
  --episode_steps 32
```

正式训练示例：

```bash
./isaaclab.sh -p my_projects/scripts/rl_il/kitchen_piper_rl_wrist_camera.py \
  --headless \
  --scene_usd "$SCENE_USD" \
  --log_dir "$RL_DATA" \
  --max_updates 500 \
  --steps_per_update 128 \
  --episode_steps 600
```

按上述命令，模型输出到：

```text
/home/fhr/IsaacLab/my_projects/data/rl/piper_wrist_ppo.pt
```

PPO 模型输入只有手腕 RGB 图像。动作是 7 维：6 个机械臂关节增量和 1 个夹爪命令。奖励由 TCP 靠近橘子、抓取和抬升进度、橘子到盘子距离、成功奖励和小的动作惩罚组成。

常用 RL 参数：

```bash
--camera_width 96 --camera_height 96
--learning_rate 2.5e-4
--gamma 0.99
--gae_lambda 0.95
--ppo_epochs 4
--minibatch_size 64
--save_interval 25
--checkpoint /home/fhr/IsaacLab/my_projects/data/rl/piper_wrist_ppo.pt
```

## 4. 运行模型推理

运行 BC 模型：

```bash
./isaaclab.sh -p my_projects/scripts/rl_il/inference.py \
  --scene_usd "$SCENE_USD" \
  --checkpoint "$IL_DATA/bc_policy.pt" \
  --policy bc
```

运行 PPO 模型：

```bash
./isaaclab.sh -p my_projects/scripts/rl_il/inference.py \
  --scene_usd "$SCENE_USD" \
  --checkpoint "$RL_DATA/piper_wrist_ppo.pt" \
  --policy ppo
```

无界面推理：

```bash
./isaaclab.sh -p my_projects/scripts/rl_il/inference.py \
  --headless \
  --scene_usd "$SCENE_USD" \
  --checkpoint "$IL_DATA/bc_policy.pt" \
  --policy bc
```

录制推理视频：

```bash
./isaaclab.sh -p my_projects/scripts/rl_il/inference.py \
  --scene_usd "$SCENE_USD" \
  --checkpoint "$IL_DATA/bc_policy.pt" \
  --policy bc \
  --record_video \
  --video_path /home/fhr/IsaacLab/my_projects/data/inference.mp4
```

`--policy auto` 会根据 checkpoint 里的字段自动判断 BC 或 PPO；如果自动判断失败，就显式指定 `--policy bc` 或 `--policy ppo`。

## 手腕相机参数

三个脚本当前统一使用：

```text
HAND_CAMERA_POS = (-0.05, 0.0, 0.05)
HAND_CAMERA_QUAT = (0.18301, 0.68301, -0.68301, -0.18301)  # wxyz
--camera_parent_body link6
--camera_convention opengl
```

训练和推理必须使用一致的手腕相机外参，否则模型看到的图像分布会变，效果会明显下降。当前三个脚本已经统一为上面的 `HAND_CAMERA_POS`、`HAND_CAMERA_QUAT` 和 `opengl` convention。

## 常见问题

- `--scene_usd "$SCENE_USD"` 报成目录: 说明 `SCENE_USD` 没有设置或设置错了。可以重新执行上面的 `export SCENE_USD=...scene.usd`，也可以直接省略 `--scene_usd` 使用默认场景。
- 找不到 `piper_common`: 正常情况下脚本会自动加入 `my_projects/scripts`。如果你从别的目录复制脚本单独运行，需要回到 `/home/fhr/IsaacLab` 下执行。
- 找不到厨房场景或数据目录: 使用本说明中的 `--scene_usd`、`--data_dir`、`--log_dir`、`--checkpoint` 显式指定路径。
- 只想看窗口调试: 去掉 `--headless`。
- 只想在服务器跑: 加上 `--headless`。
- Isaac Sim 启动时出现一些 RTX、mesh collision、static joint 警告通常不代表脚本已经失败，优先看后面是否有 Python exception。
