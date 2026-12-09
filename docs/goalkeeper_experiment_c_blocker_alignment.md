# 实验 C：统一接近与到位奖励的阻挡部位

日期：2026-11-09。

## 目标与范围

本轮只处理 `eereach` 与 `success` 对允许阻挡部位的定义不一致。

- 修改前：`eereach` 取双手、躯干、双脚中最近点的距离；`success` 按 region 选择一只手，只有该手到位才能得分。
- 修改后：两项共用双手、躯干、双脚的最近距离。任一允许部位到位均可获得 `success` 到位奖励，不再由 region 决定哪只手有效。
- 保持现有 eereach 远近阶段、区域方向速度加成、直立因子、阶段门控、所有 reward 权重、来球参数、转身代价、AMP、观测和动作不变。
- 不新增按高度切换手脚、骨盆对齐或指定迈步顺序的规则。

这里的 `success` 名称沿用现有日志，但它是**到位奖励**；它不证明物理触球，也不标记最终扑救成功。`stopball` 速度代理以及 `outcomes.py` 中真实接触后的 save / goal / miss 判定均未修改。

## 计算与调用关系

候选部位在 `config/k1/env_cfgs.py` 中定义一次：

```text
site: left_hand, right_hand
body: Trunk, left_foot_link, right_foot_link
```

两个奖励各持有该配置的一份独立深拷贝，避免 Manager 解析实体名称、索引时互相修改配置。`Trunk` 仍为第一个 body，保留 eereach 对躯干位置、速度的读取约定。

```text
config/k1/env_cfgs.py :: booster_k1_goalkeeper_env_cfg()
    ├─ rewards["eereach"], blocker_cfg
    │    └─ mdp/rewards.py :: ee_reach_from_env()
    │         ├─ mdp/shot_state.py :: get_blocker_target_distance()
    │         └─ mdp/rewards.py :: movement_guided_intercept_reward()
    └─ rewards["success"], blocker_cfg
         └─ mdp/rewards.py :: target_success_from_env()
              ├─ mdp/shot_state.py :: get_blocker_target_distance()
              └─ mdp/rewards.py :: target_success_reward()

get_blocker_target_distance()
    → 读取配置选中的 site_pos_w / body_link_pos_w
    → 减去 env_origins，转换到各环境的场地坐标
    → nearest_intercept_distance()
    → 返回每个环境的最小距离 (B,)
```

记允许点集合为 P，拦截目标为 t：

```text
d = min(p in P) ||p - t||₂
```

eereach 的距离输入与此前相同，远近阶段公式不变；特别是远球阶段仍使用原有躯干对齐项，并非整段都只使用距离。

success 保留原公式，只替换距离来源：

```text
r_success = (1 + success_before_step) * 1[d < 0.15]
shot_resolved=True 时为 0
```

`success_before_step` 仍来自既有速度变化代理状态，与本次到位本身无关。它为 False 时到位原始奖励为 1，为 True 时为 2。没有新增一次性奖励锁存，也没有修改原来的持续给分方式。eereach 仍在停球代理成功等原有条件下关闭；success 仍按原有 shot_resolved 门控关闭，未额外改变其阶段规则。

默认 success weight=5、dt=0.02，任务混合系数=0.6：

```text
到位、此前无速度代理成功：task 每步 +0.10，mixed 每步 +0.06
到位、此前已有速度代理成功：task 每步 +0.20，mixed 每步 +0.12
```

以上是该项的贡献，不是策略总奖励，也不是一次性扑救奖励。

## 修改文件

| 文件 | 修改 |
| --- | --- |
| `src/booster_mjlab/tasks/goalkeeper/mdp/shot_state.py` | 新增 `get_blocker_target_distance`，统一坐标转换、选点与最近距离。旧 `get_hand_target_distance` 保留供手部诊断和旧判据对照使用。 |
| `src/booster_mjlab/tasks/goalkeeper/mdp/rewards.py` | 两项共用该函数；`target_success_from_env` 参数改为 `blocker_cfg`；澄清到位不等于物理接触。 |
| `src/booster_mjlab/tasks/goalkeeper/config/k1/env_cfgs.py` | 一处定义候选部位，分别传给两项。全部权重、阈值保持原值。 |
| `tests/test_goalkeeper_success_adapter.py` | 适配新参数，保留跨步、成功状态倍数、调用顺序回归。 |
| `tests/test_goalkeeper_blocker_alignment.py` | 新增 30 组人工几何验证。 |
| `tests/test_goalkeeper_blocker_alignment_env.py` | 新增真实 K1 同状态、旧新判据对照。 |

自定义调用 `target_success_from_env(..., hand_cfg=...)` 需要更新为 `blocker_cfg` 并配置相同候选部位。默认任务已完成适配；网络维数、模型参数结构和 checkpoint 格式没有改变。

## 测试结果

共 **14/14 个脚本通过**，另有 Ruff 和 `git diff --check` 检查。

### 新增人工几何测试

六类 region × 五个阻挡点，共 30 组。每组只让一个允许点接近目标，其他允许点远离；另设不在配置中的点恰好位于目标上，确保它们不会混入距离计算。覆盖：

- 任一允许点距目标 0.10m 时，近球静止躯干 eereach≈0.622459、success=1，与 region 标签无关。
- 同一最近点移到 0.16m 时，success=0，距离引导仍为正。
- 非零多环境原点、乱序实体索引、左右镜像不改变相同几何的得分。
- shot_resolved 后两项均为零。
- 单纯到位不写入速度代理成功状态。

### 真实 K1 同状态对照

CPU，两个真实环境，region 分别固定为 4 / 5；机器人保持同一 FK 状态，依次将目标放到五个允许点上。球放在机器人前方且不接触机器人。目标是受控奖励探针，**不是从发球器采样的有效射门或真实扑救轨迹**。

旧公式仅在测试内复现，没有增加生产配置开关：

| 目标放置部位 | 旧 success 原始值（4 / 5） | 新原始值（4 / 5） | 每步 mixed 差值（4 / 5） |
| --- | --- | --- | --- |
| 左手 | 1 / 0 | 1 / 1 | 0 / +0.06 |
| 右手 | 0 / 1 | 1 / 1 | +0.06 / 0 |
| 躯干 | 0 / 0 | 1 / 1 | +0.06 / +0.06 |
| 左脚 | 0 / 0 | 1 / 1 | +0.06 / +0.06 |
| 右脚 | 0 / 0 | 1 / 1 | +0.06 / +0.06 |

逐项比较确认：除 success 外，奖励管理器其余 24 项数值相同，包括 eereach、stopball、失球代价、朝向与转速代价。混合验证使用相同人工 AMP 分数 0.75；本测试没有调用冻结策略判别器，不能据此声称测量了真实 AMP 得分变化。另验证了局部 reset、阶段关闭以及 Actor/Critic/AMP 输入 92/95/22 和 action 22 维。

### 既有回归与 PPO/AMP 接入

12/12：success_adapter、intercept_distance、intercept_reward、intercept_adapter、task_reward_cores、rolling_success、stopball_state、shot_state、six_region_launch、goal_penalty_env、turning_training、amp_registration。

其中 `test_goalkeeper_turning_training.py` 使用真实 K1 CPU 环境和真实 expert 采样接口，执行 2 环境 × 4 步、1 次 PPO/AMP 联合更新；损失与模型参数有限。该测试使用临时初始化网络，没有修改已有 checkpoint。

回归机器记录与逐测试日志在：

```text
artifacts/goalkeeper_blocker_alignment_20261109/regression.json
artifacts/goalkeeper_blocker_alignment_20261109/test_*.log
```

新增两个测试单独执行通过，回归 JSON 记录后续 12 个脚本。

复现新增测试：

```bash
uv run --no-sync python tests/test_goalkeeper_blocker_alignment.py
uv run --no-sync python tests/test_goalkeeper_blocker_alignment_env.py
```

本次实际执行使用 `.venv/bin/python`，避免重新同步依赖；没有启动长期训练。当前工具环境无可用 CUDA，测试均在 CPU 上通过。

## 结论与后续训练对照

已证实的修复是：原本已经被 eereach 允许的脚、躯干或另一只手到位，现在不会再被 success 的手部选择规则排除；其他奖励的同状态数值保持不变。

尚未证实：策略能否因此移动另一只脚、改善侧步、提高最终扑救率或减少摔倒。这些需要在新日志目录训练并评估。

建议用同一个起始 checkpoint，保持环境数、学习率、训练步数与来球分布一致，分别比较旧定义与新定义。最新已有实验 B 的 `model_6000.pt` 可作为共同起点；只跑新奖励的续训属于前后观察，不能单独归因于本次修改。评估仍使用相同镜像来球，重点比较各类别 save/goal/fall/unresolved、足部位移和转身；到位奖励上升不能代替最终扑救率。

脚和躯干目前使用 body 原点作为粗略距离点，并非精确碰撞表面；本次为了保持唯一变量而保留该近似。当前 Git 忽略 `docs/` 与 `artifacts/`，记录已保存在本地，未自动暂存或提交。
