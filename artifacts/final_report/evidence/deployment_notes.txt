# K1 守门员部署（booster_deploy）

- `goalkeeper/`：booster_deploy 任务。整个目录拷到 `booster_deploy/tasks/goalkeeper/`。
- `goalkeeper/models/k1_goalkeeper.pt`：TorchScript actor（750 → 22），来自
  `k1_goalkeeper_source/2026-11-17_11-28-20_source_k1_upstream_like_cont/model_12000.pt`。
  同目录的 `.onnx` 也能用（把 `checkpoint_path` 改成 `.onnx` 即可，需要 onnxruntime）。
- 重新导出：`uv run --no-sync python -m booster_mjlab.tasks.goalkeeper.source.export_policy --checkpoint <ckpt> --out deploy/goalkeeper/models`

## 任务

| 任务 | 行为 |
|---|---|
| `k1_goalkeeper_stand` | 一直运行，直到手动停止。不接球时用于验证站立 |
| `k1_goalkeeper` | 运行一个训练 episode（3 s，150 步），然后退出 |

所有任务都用 `prepare_mode="walking"`（K1 官方默认）：按 X 后由官方 K1 走路 policy（速度指令为 0）让机器人站稳；按 A 后切到守门员 policy，它会自己蹲到训练站姿。
2026-12-03 用 `"standing"`（用 prepare 增益插值到深蹲姿态）时，真机按 X 后就向前摔了，而 MuJoCo 里这个过程是稳的。
躯干倾斜超过 60° 会自动停止（`enable_safety_fallback`）。

## 球输入

policy 读取 `controller.ball_local`，单位是米，在躯干坐标系下（x 朝前，z 朝上）。没有球时设为 `None`，观测里会填 0，和训练时球不可见的情况完全一致。
接相机或动捕时，在另一个线程里更新这个值即可。只有满足训练时的"飞行中"条件（0.05 < x < 6.3，|y| < 2，z < 1.8，并且在靠近）才会输入给 policy。

## 相机接球（`k1_goalkeeper_camera`）

链路：头部相机 RGB(-D) → YOLO → 3D 定位 → 卡尔曼跟踪 → 躯干坐标系 → UDP 127.0.0.1:15500 → policy。
`ball_camera_node.py` 是一个独立进程，同时订阅 `/low_state`，用 IMU 姿态和头部两个关节角算出相机位姿。
`vision/` 是训练仓库里 `source/vision` 的拷贝，改动时要两边同步。

```bash
# 终端 1（机器人上，ROS 2 已 source；需要 ultralytics）
ros2 topic list | grep -iE "image|camera"       # 先找到 RGB / depth / camera_info 的 topic
python -m tasks.goalkeeper.ball_camera_node --weights best.pt \
    --rgb <rgb topic> --depth <对齐到 RGB 的 depth topic，没有就填 ''> --info <camera_info topic> \
    --save-frames frames/                        # 同时存真机图片，之后用来训练 YOLO
# 每秒会打印 frames/detections/ball_local。先拿着球在机器人前面走动，确认读数合理

# 终端 2
python scripts/deploy.py --task k1_goalkeeper_camera --exit-mode damping
```

假设与限制：
- 机器人原地不动，躯干高度固定为 0.51 m。
- 相机安装位姿用的是占位值（`vision/camera.py` 中的 MOUNT_POS），还没标定。
- 有 camera_info 时会用它覆盖内参。
- YOLO 只在仿真图片上训练过。
- 球的数据超过 100 ms 没更新，就当作没看到球。

离线验证（2026-12-03）：
- YOLO 在仿真验证集上：recall 1.00（289/289），没有误检；CPU 上每帧 23 ms。
- `sim2sim_camera.py geom`：用 MuJoCo 自己的相机位姿投影出检测框，跑完整链路。球位置误差中位数 2.8 cm。
- 真机相机还没测过。

## 真机步骤

```bash
# 机器人上
source .venv/bin/activate
source /opt/booster/BoosterRos2Interface/install/setup.bash
python scripts/deploy.py --task k1_goalkeeper_stand --exit-mode damping
```

第一次一定要吊着跑。

## sim2sim（本机）

```bash
export BOOSTER_DEPLOY_DIR=<booster_deploy 路径> BOOSTER_ASSETS_DIR_SRC=<booster_assets>/src
uv run --no-sync python deploy/sim2sim_stand.py k1_goalkeeper_stand 500
uv run --no-sync python deploy/sim2sim_ball.py 50          # 真值球、官方 K1_22dof.xml
```

2026-12-03 sim2sim 结果（每个区域 50 脚球，碰球率；括号里是训练环境的评估结果）：
mid-L .80 (.85)、mid-R .98 (.96)、high-L .64 (.45)、high-R .30 (.24)、**low-L .24 (.88)**、low-R .98 (.95)。
换成训练时的扭矩上限，结果基本不变。low-L 掉得很多，原因还没查。
不接球站立 10 s：最大倾斜 8.7°，没有摔倒。
