# 实验 A：对齐最终守门结果与失球奖励

日期：2026-11-09。

## 1. 问题与证据

基线 checkpoint：

```text
logs/rsl_rl/k1_goalkeeper_amp/
  2026-11-09_00-30-19_amp_intercept_v4_5000/model_5000.pt
```

上一轮固定 policy 评估使用 seed 42、123、2026，测试左右手、左右高球、左右滚球的 9 对镜像来球，共 18 次回放、3131 个控制 transition。每次最多 4 秒，模型与归一化统计冻结。

观察到：

- 18 次都先向右移动；低球在有效拦截阶段转身约 43°～135°。
- 有失败低球在未触球、最终进门的情况下，仍累计获得约 5.5～6.5 的 ee_reach 混合收益。
- seed42 的右手 region1 回合先满足停球速度变化条件，获得一次混合贡献 +1.2，随后球仍进入球门。
- 原 `Goalkeeper/<类别>/save` 直接读取该速度变化标志；它既可能把后续失球算成 save，也可能漏记未达到速度阈值但实际解围的情况。
- 原环境已经检测实际球门过线，但没有对应的失球奖励项。

上一轮完整记录：`artifacts/goalkeeper_policy_mirror_20261109/report.md`。本轮只修正任务结果反馈与统计，不同时修改转身约束和运动引导。

## 2. 本轮修改

### 2.1 分开统计触球、速度代理和守门结果

每类新增或明确以下 episode 指标，均使用 `reduce="last"`：

| 指标后缀 | 定义 |
| --- | --- |
| `coverage` | 本回合是否属于该类别 |
| `contact` | 本次射门是否出现实际机器人—球接触；包含控制周期较早的物理子步 |
| `velocity_change` | 旧 `save` 的速度变化代理，保留原判定，不代表最终守门成功 |
| `save` | 已触球后解围出界，或当前已满足持续安全停球条件；且未失球 |
| `goal` | 球完整越过球门线且过线位置位于球门开口内 |
| `miss` | 射门已以出界结束，但没有形成有效扑救，例如未经机器人触碰就出界 |
| `unresolved` | 尚未进门/出界，也未满足当前安全停球判据；不是自动成功 |
| `fall` | 保留原身体倾斜指标 |

日志完整路径例如 `Episode_Metrics/Goalkeeper/leftstep/save`。六类共 48 项。现有 logger 仍按结束环境聚合；分类指标是“类别与事件同时成立”的值，计算类内比例时需结合 coverage，不能直接把所有图上的值当作类内成功率。

**新旧 `save` 的含义不同。** 比较旧训练日志时应将旧 `save` 与新 `velocity_change` 对应；不要把新旧 save 曲线直接连起来判断性能退化。

### 2.2 最终状态的边界

`GoalkeeperOutcomeState` 新增真实触球历史、解围状态、安全停球计数及 save 状态：

- 解围：球首次出界时已经有本次射门的真实触球证据，且没有先失球。出界后才发生的偶然触球不能把原来的射偏改记为扑救。
- 安全停球：曾有真实触球，球心仍在拦截平面前方（默认 x≥0.1m），三维速度≤0.12m/s，连续保持≥0.4s。50Hz 下为 20 个控制步。
- 同一控制步多次读取不增加停球计数。每环境时间戳支持部分 reset，adapter 还缓存同一步结果，避免六类日志重复处理接触数据。
- 安全停球状态不会提前终止回合。若球再次移动，它会失效；若后来进门，save 必须为 False。
- 保持原有进门/出界的终局锁存、恢复窗口和终止条件，不把“碰到球”“机器人没摔”“回合超时”直接当作扑救成功。
- `save` 表示截至回合末最后观测到的有效结果。有限时长诊断应另外报告 unresolved，不能保证未观察到的未来永远不会进门。

### 2.3 新增一次性失球惩罚

配置：`FullGoalSettings.goal_penalty = 20.0`，必须为正数。通过 `cfg.rewards["goal_conceded"]` 接入。

首次失球的控制步，设事件 E=1；其他控制步 E=0。奖励函数根据环境是否缩放 dt 返回：

```text
scale = step_dt  （scale_rewards_by_dt=True）
scale = 1        （scale_rewards_by_dt=False）

goal_conceded_cost = E / scale
RewardTerm weight = -goal_penalty
```

因此 reward manager 实际贡献为：

```text
r_goal_task = -20 × E
r_goal_mixed = (1 - 0.4) × (-20 × E) = -12 × E
```

环境默认 dt=0.02s 时，事件函数返回 50，manager 乘 weight=-20 和 dt=0.02 后得到 -20，AMP 混合后为 -12。没有改变 AMP 的 `0.4 × 0.5 × score` 比例。

同一控制步重复读取返回同一个事件脉冲，不消耗事件；后续控制步返回 0。该项直接读取终局状态，不受 stop_flag、已处理速度变化或 reach 的 active mask 屏蔽。

尺度选择依据：已观察到的失败低球可累计约 5.5～6.5 的接近收益，一次停球代理贡献为 1.2；−12 是明确且可复核的初始结果反馈，不是已证明最优的权重。站立、恢复和 AMP 仍会产生其他收益，因此不能要求所有失败回合总回报必然小于 0。续训后仍需根据实际失球率、稳定性及优化日志调整。

### 2.4 本轮保留的学习目标

原有 `eereach`、手部到位 `success`、速度事件 `stopball`、稳定性与恢复奖励的计算和权重保持本轮修改前的值。`success` 这个历史 reward 名称仍表示手部接近目标的 shaping，不是新的最终 save 指标。

Actor/Critic 输入、22 维 action、网络、AMP 特征、归一化器、判别器 loss、混合权重、来球分布和物理设置均未在本轮调整。

## 3. 文件变更

| 文件 | 本轮内容 |
| --- | --- |
| `tasks/goalkeeper/mdp/shot_state.py` | 提取控制步实际触球检测 helper，保留速度代理算法 |
| `tasks/goalkeeper/mdp/outcomes.py` | 触球历史、解围/安全停球、每环境幂等更新与 adapter 缓存 |
| `tasks/goalkeeper/mdp/metrics.py` | 新 save 定义；contact、velocity_change、miss、unresolved 指标 |
| `tasks/goalkeeper/mdp/rewards.py` | dt 无关的一次性失球代价；保留旧纯函数的兼容导出 |
| `tasks/goalkeeper/scene/settings.py` | 可配置 `goal_penalty=20.0` 及正数校验 |
| `tasks/goalkeeper/config/k1/env_cfgs.py` | 注册失球 reward 和新增指标，普通 PPO 与 AMP 共用 |
| `scripts/diagnose_goalkeeper_policy.py` | 区分 save_proxy 与 save，记录新失球奖励和未决结果 |
| `tests/test_goalkeeper_final_outcomes.py` | 新的纯状态、指标及尺度测试 |
| `tests/test_goalkeeper_goal_penalty_env.py` | 新的真实双环境日志与自动 reset 测试 |
| `tests/test_goalkeeper_rolling_success.py` | 旧速度代理测试改用明确的 metric 名称 |
| `tests/test_goalkeeper_six_region_launch.py` | 更新六类 48 个指标的契约检查 |

仓库原有的其他未提交改动不属于本轮新增。

## 4. 验证结果

### 4.1 自动化测试

- 针对性测试：**15/15 通过**。覆盖进门几何、解围/射偏、无触球摩擦停球不算 save、持续停球、重新运动/后续失球、多次读取、局部 reset、旧奖励回归、实际传感器和六类注册。
- AMP 回归：**24/24 通过**。包括源公式对齐、Collector、PPO 更新、归一化、保存/恢复、真实数据与配置入口。
- dt=0.01/0.02/0.04，分别启用/关闭任务奖励 dt 缩放，实际失球 task 贡献始终为 −20，当前混合贡献始终为 −12。
- 真实双环境测试覆盖“已有速度变化成功标志，再失球”：记录 `velocity_change=1, save=0, goal=1`；只惩罚一个环境一次，自动 reset 后清理该环境，保留另一环境状态。
- 本轮修改文件 Ruff 检查通过。

测试列表与结果：`artifacts/goalkeeper_experiment_a_20261109/targeted_tests.json`。

### 4.2 固定旧 policy 的前后对照

复放 seed42 的左右手、左右滚球，共 4 个已知失球样本。没有重新训练模型。

逐步对比修改前的记录：共同记录的根/脚轨迹、接触、拦截 shaping、其余原有 reward 分项、AMP 分数和终止时间保持一致。每次只新增一次 −12 的混合贡献。

| 区域 | 旧累计混合奖励 | 新累计混合奖励 | 新失球贡献 | velocity_change | 新 save | goal |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 左手 0 | 30.228 | 18.228 | −12 | 0 | 0 | 1 |
| 右手 1 | 33.898 | 21.898 | −12 | 1 | 0 | 1 |
| 左滚球 4 | 43.270 | 31.270 | −12 | 0 | 0 | 1 |
| 右滚球 5 | 35.181 | 23.181 | −12 | 0 | 0 | 1 |

这些结果证明奖励与指标接入符合设计，**不证明机器人已经减少转身或学会向左迈步**。旧权重的推理行为不会因为 reward 改变而自动改善。

完整逐步记录：`artifacts/goalkeeper_experiment_a_20261109/results.json`；对照断言结果：`frozen_policy_comparison.json`。

## 5. 下一步训练与评估

从当前 model_5000 保留完整学习状态，使用独立实验名续训；先不叠加 yaw 约束或运动引导修改。例如：

```bash
uv run --no-sync train Mjlab-Goalkeeper-AMP-Flat-Booster-K1 \
  --gpu-ids 0 \
  --env.scene.num-envs 256 \
  --agent.resume True \
  --agent.warm-start False \
  --agent.load-run 2026-11-09_00-30-19_amp_intercept_v4_5000 \
  --agent.load-checkpoint model_5000.pt \
  --agent.max-iterations 500 \
  --agent.run-name amp_experiment_a_goal_penalty
```

此 Runner 的 500 表示新增 500 次更新，完成后为累计 5500 次；保留 Actor/Critic、判别器、归一化器和优化器。改变任务反馈后 Critic 仍需要适应，观察 KL、value loss、回合长度和倒地情况。

复测应同时使用原来的 9 对镜像来球和独立来球。重点比较实际 goal、save、unresolved、接触后仍失球的次数，以及相同时间窗口的动作与奖励。只有续训结果才能检验 −12 的尺度和本轮设计是否改善学习。

**本轮未启动上述训练。**

## 6. 文档版本管理

当前 `.gitignore` 忽略整个 `docs/`。文档已保存到本地；如需随代码提交，需要显式加入本报告和实验日志，例如 `git add -f docs/goalkeeper_experiment_a_outcomes.md docs/goalkeeper_amp_experiment_log.md`。本轮没有执行暂存或提交。
