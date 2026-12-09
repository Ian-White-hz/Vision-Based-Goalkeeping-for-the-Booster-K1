# 实验 B：限制过度转身，保留正常扑救与横移

日期：2026-11-09。

## 1. 目标和实验边界

此前镜像回放复现了固定右侧起步，以及低球时绕主要支撑脚大幅转身。实验 A 已加入一次性失球惩罚并澄清最终 save 指标；用户随后完成了 model_5500，并反馈右脚迈步更大、左脚仍主要支撑。

本轮只增加转身相关代价，不叠加实验 C 的运动引导修改。没有锁定左右脚、指定步序或要求交替抬脚，也没有改变关节控制、物理参数、来球或 AMP。

用于冻结对照的最新 checkpoint：

```text
logs/rsl_rl/k1_goalkeeper_amp/
  2026-11-09_12-03-07_amp_experiment_a_goal_penalty/model_5500.pt
```

## 2. 设计与数学公式

### 2.1 朝向偏差代价

从 root 的 wxyz 单位四元数提取绕世界竖直轴的 heading：

```text
psi = atan2(2*(w*z + x*y), 1 - 2*(y*y + z*z))
```

参考方向来自 `robot.data.default_root_state[:, 3:7]`，即配置的默认守门方向；当前场景为朝 +X。它不是上一回合终止时的方向，也不依赖 reset 时尚未刷新的 FK 数据。未来若增加随机初始 yaw，这个定义仍然表示场地的守门参考方向，不会自动跟随随机方向改变。

使用最短角差：

```text
e = abs(atan2(sin(psi - psi_ref), cos(psi - psi_ref)))
c_heading = clip((e - radians(20)) / radians(90 - 20), 0, 1)^2
```

- 20° 内为零，允许正常小幅转体。
- 55° 时为 0.25，90° 及以上为 1。
- +179° 与 −179° 相差约 2°，不会被误认为转了 358°。
- 向左、向右的相同偏转获得相同代价；q 和 −q 的结果也一致。

### 2.2 转速代价

使用 `root_link_ang_vel_w[:, 2]`，即世界竖直轴上的角速度分量：

```text
c_rate = clip((abs(omega_z_world) - 0.5) / (3.0 - 0.5), 0, 1)^2
```

- 0.5rad/s 内为零。
- 1.75rad/s 时为 0.25，3rad/s 及以上为 1。
- 使用世界竖直轴分量，避免把倾斜状态下的身体 z 轴直接当作世界竖直轴；它不是任意大倾斜姿态下 Euler yaw 的精确时间导数。

两项都有限幅，避免极端转身使惩罚无限增长。它们是奖励软约束，不施加外力、不修改 actuator 目标、不立即终止回合。

### 2.3 参数和实际贡献

`FullGoalSettings` 新增：

| 参数 | 默认值 |
| --- | ---: |
| `heading_penalty` | 5.0 |
| `yaw_rate_penalty` | 1.0 |
| `heading_deadband_deg` | 20.0 |
| `heading_full_penalty_deg` | 90.0 |
| `yaw_rate_deadband` | 0.5rad/s |
| `yaw_rate_full_penalty` | 3.0rad/s |

reward 字典对应 `heading_deviation` 与 `yaw_rate`，weight 分别为 −5、−1。权重允许设为 0，以便独立消融；阈值要求有限且 full penalty 大于 deadband。

这是每步运行代价，按普通任务 reward 乘 dt 一次，不采用实验 A 的事件 dt 补偿：

```text
r_turn_task = (-5*c_heading - 1*c_rate) * dt
r_turn_mixed = 0.6 * r_turn_task
```

默认 dt=0.02s 时，两项都达到上限，每步 task 贡献为 −0.12、混合贡献为 −0.072。

55° 且转速 1.75rad/s 时，两项 cost 都是 0.25，每步 task 贡献分别为 −0.025、−0.005；混合后共 −0.018。若保持该状态一秒，累计 task 为 −1.5、混合后 −0.9，dt=0.01/0.02/0.04 的测试结果一致。

两项在整个回合生效，包括恢复阶段，防止球经过后继续长时间背向场地。它们没有按 region 设置不同方向，也不会因为已经触球或射门结束就自动屏蔽。

## 3. 输入、兼容性和学习限制

Actor/Critic/AMP 输入维数仍为 92/95/22，action 仍为 22。旧 checkpoint 可以完整恢复，判别器和归一化统计不需要重新初始化。原运动引导、实验 A 失球项和 AMP 混合规则保持本轮修改前的实现。

当前 Actor 已有身体角速度，但没有新增全局 heading 真值。朝向误差作为仿真 reward 的状态量使用，输入中并未完整显式表示相对守门 heading。这是一项保留已有输入与 checkpoint 兼容性的奖励消融，不能宣称已经建立完整的 heading 反馈控制。如果后续学习不稳定或难以保持方向，再单独评估通过部署端 IMU/初始标定构造相对 heading 观测，而不是混入本次实验。

该修改不保证左脚一定抬起。过强转身代价也可能让策略更加保守，续训需要同时观察有效位移、实际 save/goal、unresolved 和跌倒，不能只看转角下降。

## 4. 文件变更

- `mdp/rewards.py`：纯函数 `heading_deviation_cost`、`excessive_yaw_rate_cost` 及两个 env 适配函数。
- `scene/settings.py`：六个可配置参数及校验。
- `config/k1/env_cfgs.py`：注册两项 reward；普通 goalkeeper PPO 和 AMP 使用同一任务配置。
- `scripts/diagnose_goalkeeper_policy.py`：汇总两项混合贡献，增加 `--heading-penalty` / `--yaw-rate-penalty`，支持以 0 权重复现对照。
- 三个测试：`test_goalkeeper_turning_rewards.py`、`test_goalkeeper_turning_env.py`、`test_goalkeeper_turning_training.py`。

## 5. 验证结果

### 5.1 公式、环境及联合更新

- 朝向死区、55° 手算值、90° 限幅、±180° 最短角差、q/−q 等价、左右对称、非零参考方向、速度限幅和非法配置检查通过。
- 真实双环境检查：±55° 与 ±1.75rad/s 的代价一致；非零环境原点无影响；局部 reset 只恢复对应环境；保持朝向的横向平移不会产生新代价。
- Actor/Critic/AMP 维数和旧模型加载保持兼容。
- 真实 CPU 环境执行 8 条 transition、1 次 PPO/AMP 联合更新；朝向代价确实非零，使用真实 expert sampler，loss 和所有网络参数保持有限。此 smoke 使用临时随机模型，无输出训练 checkpoint。
- AMP 原有脚本 24 项、任务针对性脚本 18 项，共 **42/42 通过**；Ruff 检查通过。

### 5.2 冻结 model_5500 的修改前后对照

seed42，左右手及左右滚球各一次，共 4 次回放，每次到终止或 4 秒。逐步检查记录中的根/脚状态、原有 reward 分项、接触、AMP 分数和终止结果一致；总奖励差值只来自新增两项。

下表均为整个观察窗口的数值，朝向最大值不局限于球到达前：

| 来球 | 最大朝向偏差 | 新朝向混合贡献 | 新转速混合贡献 | 两项合计 |
| --- | ---: | ---: | ---: | ---: |
| 左手 0 | 38.2° | −0.397 | −0.100 | −0.497 |
| 右手 1 | 8.6° | 0.000 | −0.028 | −0.028 |
| 左滚球 4 | 84.3° | −7.229 | −0.156 | −7.385 |
| 右滚球 5 | 83.3° | −4.386 | −0.155 | −4.541 |

因此，新代价确实更明显地降低持续大角度转身的收益，正常小角度样本受到的影响较小。此结论只验证奖励的接入和尺度：固定模型的动作并未改变，不能据此认定已经消除转圈或学会左右换脚。

诊断目录：

```text
artifacts/goalkeeper_experiment_b_baseline_20261109/
artifacts/goalkeeper_experiment_b_20261109/
artifacts/goalkeeper_experiment_b_tests_20261109/
```

其中 `comparison.json` 是前后对照断言结果，`turning_costs_seed42.png` 显示低球的 heading、逐步代价与累计代价。右滚球在本观察窗口仍为 unresolved，不自动计为 save。

## 6. 后续训练与复测

本轮没有对 model_5500 进行训练更新，也没有启动长期训练。下一轮建议从实验 A 的 model_5500 完整恢复，使用独立日志目录，新增 500 次更新到累计 6000，保持运动引导不变：

```bash
uv run --no-sync train Mjlab-Goalkeeper-AMP-Flat-Booster-K1 \
  --env.scene.num-envs 256 \
  --agent.resume True \
  --agent.warm-start False \
  --agent.load-run 2026-11-09_12-03-07_amp_experiment_a_goal_penalty \
  --agent.load-checkpoint model_5500.pt \
  --agent.max-iterations 500 \
  --agent.run-name amp_experiment_b_turning
```

复测继续使用同一组镜像来球并加入独立来球。判断需要同时满足：过度旋转减少、没有只变成站着不动、实际挡球结果不恶化。若仍有固定右侧起步，再独立实施实验 C 的剩余目标误差引导。

诊断对照可以使用同一版脚本：基线设置 `--heading-penalty 0 --yaw-rate-penalty 0`，实验组使用默认值；两组使用不同输出目录和同一 checkpoint。

`docs/` 当前被 `.gitignore` 忽略，报告已保存在本地；本轮未执行 git 暂存、提交或推送。
