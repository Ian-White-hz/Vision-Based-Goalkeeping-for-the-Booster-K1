# 实验 G：扑救阶段连续躯干倾斜代价

日期：2026-11-11。状态：代码及接入测试通过，尚未进行训练效果对照。

## 问题与假设

基线为 `logs/rsl_rl/k1_goalkeeper_amp/2026-11-11_00-29-42_amp_v4_resume_10k/model_4500.pt`。
该 checkpoint 验证集倒地率 88.3%，留出集倒地率 80.8%；额外镜像回放在
`artifacts/goalkeeper_policy_4500_audit/`。策略仍经常转身接近球后失稳。

已有 ang_vel_xy 约束角速度，脚底姿态不代表躯干平衡，postorientation 主要在恢复阶段开启。
假设：在恢复前提供连续倾斜代价，能在达到 60° 倒地阈值之前提供反馈。
本轮不直接解决转身或左右步态，不把假设当作已经验证的训练结论。

## 唯一训练配置变更

增加 `pre_recovery_body_tilt`，权重 −5；允许 20°，60° 达到最大原始代价 1。

```text
theta = acos(clamp(-projected_gravity_b.z, -1, 1))
cost = clamp((theta - radians(20)) / radians(40), 0, 1)^2
reward = -5 * cost * dt                 # 仅恢复阶段之前
```

单位重力向量输入。直立/20°/30°/40°/50°/60° 原始代价分别为
0/0/0.0625/0.25/0.5625/1。前后左右倾斜一致，纯 yaw 不影响代价。
这是连续代价，不除以 dt。40° 持续 1 秒，任务贡献 −1.25，当前混合比例下 −0.75。

适配函数先更新当前 outcome，再复用 `get_recovery_mask`。球过 x=0、已有成功代理或
shot_resolved 等现有恢复条件成立后，该代价归零，由 postorientation 等原有恢复项接管。
该边界沿用现有判定，不新增锁存状态，也不按 region 分支。

保持：fall_penalty=5、移动停止距离 .05m、根部横向 .30m 死区、其他奖励权重、
AMP、控制器、观测与终止规则。保留用户工作区中此前的 fall=5 修改。

## 文件

- `src/booster_mjlab/tasks/goalkeeper/mdp/rewards.py`：新增纯函数 `body_tilt_cost`
  和环境适配 `pre_recovery_body_tilt_from_env`。
- `src/booster_mjlab/tasks/goalkeeper/config/k1/env_cfgs.py`：导入并注册该 RewardTermCfg。
- `tests/test_goalkeeper_body_tilt_reward.py`：边界、对称、饱和、空 batch、参数合法性。
- `tests/test_goalkeeper_body_tilt_env.py`：真实 CPU K1 三环境接入测试。

## 验证

以下四个脚本均通过，使用项目 `.venv/bin/python`：

```bash
.venv/bin/python tests/test_goalkeeper_body_tilt_reward.py
.venv/bin/python tests/test_goalkeeper_body_tilt_env.py
.venv/bin/python tests/test_goalkeeper_post_rewards.py
.venv/bin/python tests/test_goalkeeper_fall_and_movement_env.py
```

真实环境在 40° 下得到 `[.25, 0, 0]`：来球接近、球已过身、射门已决。
验证 dt=.01/.02/.04 的积分尺度、恢复项交接、同一步重复读取、部分 reset、
实际 env.step 以及 episode 日志 `Episode_Reward/pre_recovery_body_tilt`。
actor/critic/AMP 仍为 92/95/22 维。原倒地/正常超时/恢复结束的代价语义通过回归。

测试开发时曾在无回合结束的普通 step 断言 episode 日志，出现失败；已修正为触发
真实 timeout/reset 后检查日志。这是测试对日志时机的错误假设，不是 reward 实现故障。

新测试 Ruff 检查及 `git diff --check` 通过。未运行长训或修改 checkpoint。

## 后续对照

从同一 checkpoint 分别运行旧/新配置，尽量保持 seed、环境数和更新次数一致。
固定评估关注倒地率、来球到达前倾斜、safe_save、左右移动；防止变稳但不敢移动。
不要直接比较不同奖励定义下总回报大小。此项不能保证地滚球转身行为消失。

docs 和 artifacts 沿用仓库忽略规则，本记录目前仅保存在本地。
