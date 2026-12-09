# 实验 H：全回合连续躯干倾斜代价

日期：2026-11-11。状态：实现及接入测试通过，训练效果待验证。

## 原因与本轮变量

此前实验 G 的 pre_recovery_body_tilt 在恢复阶段关闭。对
`2026-11-11_11-28-22_amp_v5/model_1000.pt` 的六类回放记录显示，多个样本在
球接触或越过机器人后才明显倾斜，连续倾斜代价已经关闭。分析数据位于
`artifacts/goalkeeper_v5_hip_probe/`，时间精度为控制周期，不能据此断言奖励的因果效果。

本轮仅将倾斜代价扩展到整个回合，不按球位置、成功代理或射门阶段关闭。
20° 死区、60° 饱和阈值、权重 −5 保持不变。函数与日志名称同步改名。
保留原 postorientation、其余恢复奖励、一次倒地 −5、5 cm 身体引导截止、
30 cm 横向死区及 AMP、平滑、控制器配置。不新增高度或髋关节姿态约束。

## 实现

- `mdp/rewards.py`：`pre_recovery_body_tilt_from_env` 替换为 `body_tilt_from_env`；
  删除球参数、outcome 更新与 recovery mask，直接读取躯干单位重力方向。
- `config/k1/env_cfgs.py`：旧项替换为 `body_tilt`，不是额外叠加一项。
- 原始公式仍是 `clamp((acos(-g_z)-20°)/40°, 0, 1)^2`，由 RewardManager 积分 dt。
- 新日志为 `Episode_Reward/body_tilt`；历史日志中的旧名称保留历史含义。

40° 下 raw=.25，每秒任务贡献 −1.25，当前混合回报贡献 −.75。
恢复阶段同时保留 postorientation：40° 时两项每步混合贡献约 −.00458，
0° 时 +.036（dt=.02）。仅为这两项的合计，不是总奖励。
倾斜导致终止时，连续代价与原一次性倒地代价均可发生。

## 验证

四个脚本均通过：

```bash
.venv/bin/python tests/test_goalkeeper_body_tilt_reward.py
.venv/bin/python tests/test_goalkeeper_body_tilt_env.py
.venv/bin/python tests/test_goalkeeper_post_rewards.py
.venv/bin/python tests/test_goalkeeper_fall_and_movement_env.py
```

真实 CPU K1 三环境在相同 40° 倾斜下，接近/过身/已决的原始代价均为 .25；
设置 success_flag 也不会关闭该代价。原恢复奖励仍只在其原有阶段生效。
验证 dt=.01/.02/.04、重复读取、部分 reset 后 `[0,.25,.25]`、实际 env.step、
正常 timeout 的日志输出。确认旧奖励不再注册，不存在重复扣分。
原角度边界、对称和饱和测试、恢复奖励以及倒地/超时/恢复结束回归通过。
更新测试的 Ruff 检查与 `git diff --check` 通过。

## 后续评估与限制

未启动长训或改动 checkpoint；已有 policy 不会因奖励修改立即改变动作。
对照应从同一个 checkpoint、相同 seed 和更新预算开始，比较倒地率、safe_save、
球接触/过身后倾斜程度及是否出现不敢移动。不要直接比较奖励定义不同的总回报。
此项只能处理躯干倾斜，不能保证抑制躯干仍竖直的深蹲，也不保证解决 yaw 转身。

本记录沿用 docs 忽略规则，仅保存在本地。
