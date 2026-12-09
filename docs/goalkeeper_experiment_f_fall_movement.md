# 实验 F：倒地终止惩罚与 5 cm 移动引导停止距离

日期：2026-11-10。

本轮按用户要求同时修改两项；后续训练效果不能单独归因于其中一项。未启动长期训练，未修改已有 checkpoint。

## 1. 倒地反馈

`FullGoalSettings` 新增 `fall_penalty=20.0`，允许有限非负值，0 可用于关闭该项。正式任务新增 `rewards["fall"]`，weight 为 `-settings.fall_penalty`。

`mdp/rewards.py::fall_termination_cost()` 读取 `excessive_body_tilt` 的配置，并调用其原有纯判定函数。当前仍为躯干倾斜超过 60°，没有新增身体碰地传感器或改变终止定义。

- 仅倒地判据成立时产生代价，不使用总 done / terminated 标志代替该判据。
- 单独的正常超时、恢复结束不会触发惩罚。如果同一步既超时又确实倒地，倒地惩罚仍然成立。
- 环境在终止计算后、自动 reset 前计算 reward；倒地那一步结算一次，然后进入新回合。手动 reset 模式要求先 reset 才能继续 step。
- 不使用额外缓存或一次性消费标志；同一终止姿态重复读取返回相同数值。
- mjlab 的缓存终止标志在 reset 后可能仍保留旧值，因此这里重用配置中的判定函数读取当前姿态，而不是读取缓存 mask。真实自动重置测试确认不会对新回合重复扣分。

保持事件总成本不随控制周期改变：

```text
scale_rewards_by_dt=True:
    raw = fallen / step_dt
    task = raw * (-20) * step_dt = -20 * fallen

scale_rewards_by_dt=False:
    raw = fallen
    task = raw * (-20) = -20 * fallen

当前混合: 0.6 * task + 0.2 * AMP_score
一次倒地的新增 mixed 贡献 = -12
```

若同一步同时失球且倒地，现有失球代价与倒地代价各自生效。该项表示终止失败成本，不提供持续平衡反馈，也不保证策略能因此学会站稳。20 为初始实验尺度，尚未经过长期训练效果验证。

## 2. 移动引导停止距离

正式 `body_intercept` 的 `reach_threshold` 从 0.20m 改为 0.05m；`body_intercept_from_env` 和 `body_lateral_progress` 的默认值同步更新。

```text
blocker_gate = clip((最近允许阻挡点到拦截目标的三维距离 - 0.05) / 0.30, 0, 1)
```

| 阻挡点距离 | 旧引导系数 | 新引导系数 |
| --- | ---: | ---: |
| 5 cm | 0 | 0 |
| 10 cm | 0 | 1/6 |
| 20 cm | 0 | 1/2 |
| 35 cm | 1/2 | 1 |
| 50 cm | 1 | 1 |

这里只调整身体横移项的停止距离。下列配置保持原值：

- base 横向死区 `lateral_reach=0.30m`；引导渐变距离 0.30m。
- `eereach` 的 `reach_threshold=0.20m`、`success` 的 `strict_threshold=0.15m`。
- 允许阻挡部位仍为双手、躯干和双脚；未指定使用哪只手或脚。
- 近球轨迹修正、时间权重、稳定覆盖折扣、AMP、物理、来球、观测和动作配置均保持原样。

因此，目标仍在 base 左右 30 cm 的死区内时，身体引导仍为零。5 cm 是近似候选点到目标的距离，不等同于实际接触球表面的间隙。

## 3. 修改与测试

生产文件：

- `src/booster_mjlab/tasks/goalkeeper/scene/settings.py`：倒地代价及范围检查。
- `src/booster_mjlab/tasks/goalkeeper/config/k1/env_cfgs.py`：接入 fall 项，修改 body_intercept 阈值。
- `src/booster_mjlab/tasks/goalkeeper/mdp/rewards.py`：倒地事件代价及身体引导默认值。
- `src/booster_mjlab/tasks/goalkeeper/mdp/interception.py`：身体引导数学函数默认值。

新增两个测试，均通过：

1. `tests/test_goalkeeper_fall_and_movement_rewards.py`：复用实际倾斜函数；左右倾斜、独立于总终止/超时标志、同一步重复读取、自定义倾斜阈值、dt=0.01/0.02/0.04 与缩放开关、task=-20 / mixed=-12、非法参数、5 cm 边界及左右运动对称。
2. `tests/test_goalkeeper_fall_and_movement_env.py`：三个真实 K1 CPU 环境分别触发倒地、超时、恢复结束，fall 项 task 贡献为 `[-20,0,0]`，mixed 贡献为 `[-12,0,0]`；episode 日志正确，自动 reset 后无陈旧惩罚，下一步不重复扣分。网络输入仍为 92/95/22，action 22 维，接近/到位/横向死区阈值未被误改。

更新 `test_goalkeeper_timed_interception.py` 中距离 10 cm 时的手算预期：旧值 0，新值 1/24（其余系数取该测试中的固定值）。

另有 10/10 回归通过：timed_interception、movement_env、movement_training、blocker_alignment_env、success_adapter、goal_penalty_env、turning_rewards、amp_registration、amp_reward_mixing、rolling_success。合计 **12/12 脚本通过**，Ruff 与 diff 空白检查通过。其中 movement_training 执行真实 K1 环境的 8 条 transition 和一次 PPO/AMP 联合更新，使用真实 expert 接口，损失及参数有限。

回归记录：`artifacts/goalkeeper_fall_movement_20261110/regression.json`（10 项）及逐脚本日志。新增的两个测试先独立执行通过；真实三环境测试日志另保存在该目录。测试用 `.venv/bin/python`，没有同步依赖。

复现新测试：

```bash
uv run --no-sync python tests/test_goalkeeper_fall_and_movement_rewards.py
uv run --no-sync python tests/test_goalkeeper_fall_and_movement_env.py
```

## 4. 后续评估

应使用新的运行目录训练，观察 safe_save、fall、goal、unresolved、到达前身体/脚位移及各项实际奖励贡献，不能只看总回报。新增 `Episode_Reward/fall` 按 mjlab 规则以整回合累计值除最大回合秒数记录，不应把这个日志值当成一次倒地的事件代价。

这次修改没有修正默认姿态的被动站立稳定性，也没有添加全阶段平衡奖励。若策略减少移动、摔倒仍多或接近奖励提高但扑救无改善，需继续检查控制基线和收益权衡。旧 checkpoint 网络结构仍兼容；奖励和评估环境配置已改变，固定评估应建立本版本新基线。

docs 和 artifacts 仍沿用 Git 忽略规则，仅保存本地记录，未自动暂存或提交。

## 5. 后续参数调整：倒地代价降至 5（2026-11-10）

用户授权将倒地任务代价从 −20 调整为 −5。当前默认 `FullGoalSettings.fall_penalty=5.0`，正式 reward weight 为 −5；dt 补偿不变，因此一次倒地 task 贡献 −5、当前 AMP 混合后贡献 −3。

上文的 −20/−12 与 12 项测试结果保留为首次实现时的历史记录。本轮仅修改倒地代价默认值及对应测试预期，5 cm 身体引导停止距离、正常结束不受罚、判定阈值、失球惩罚和其他配置保持原样。

重新执行 `test_goalkeeper_fall_and_movement_rewards.py` 和 `test_goalkeeper_fall_and_movement_env.py`，确认新的事件尺度、dt 开关、多步长、倒地/超时/恢复区分、日志与自动重置；Ruff 与 diff 检查通过。没有启动训练，不将权重降低导致的回报数值上升当作行为改善。
