# Goalkeeper AMP 实验与改进记录

日期使用 America/Chicago。每一节对应一次诊断或训练实验；训练内部的每个 iteration 保存在 TensorBoard，不能把 iteration 与物理 step 混为一谈。

## 记录原则

- 记录 checkpoint、配置、代码改动、验证结果，再写结论；将观察事实与推测分开。
- 一次对照只改变明确列出的变量，保留原模型和日志。
- `save` 当前仍沿用基于速度变化的成功代理，不将其直接称为真实扑救成功率。
- 后续实验按本文模板追加，不覆盖之前的结论。

## 01：Part B 接口验收与 manifest 修复

- 检查提交：`3236683`，`Implement goalkeeper AMP Part B interfaces`。
- 发现：新 sampler 强制检查 `joint_names` 和 `motion_id_map`，现有本地 manifest 缺少这两个字段；最初 AMP 测试为 21/22 通过。
- 改进：按 `K1_JOINT_ORDER` 和六类固定映射补齐 `artifacts/goalkeeper_k1/manifest.json`，保留原始质量报告，不重新 retarget。
- 验证：补齐后当时的 AMP 测试 22/22 通过。临时元数据验证阶段，真实环境与 clips 已完成两轮联合更新。
- 未解决：滚地球与空中球共用固定速度变化阈值的成功判定。后续球速发生变化，因此不能把当时 0.35～0.50 m/s 的数值套用到所有新实验。
- 交付注意：manifest 是训练数据说明，仍需与 clips 一同提供给其他机器；只更新生成脚本不会更新旧 JSON。

## 02：v3 warm start 后仍缺少有效跨步的诊断（2026-11-08）

### 实验来源

- 日志：`logs/rsl_rl/k1_goalkeeper_amp/2026-11-08_20-52-42_amp_intercept_v3_direct_warmstart/`。
- 初始化：`logs/rsl_rl/k1_goalkeeper_amp/2026-11-08_10-18-39_amp_baseline_a_resume2000/model_2000.pt`。
- warm start 加载 Actor/Critic（含其观测归一化和动作分布参数），AMP 与优化器重新初始化。
- 32 个环境，24 步 rollout，5 epochs，4 minibatches，500 次更新；AMP direct reward，style weight=0.4。
- 初始 LR=1e-3，adaptive，desired KL=0.01。

### 观察

- 用户观察确定性 play 时双脚基本不移动。
- 500 次 iteration 中，393 次结束时 LR=1e-5；第一次 iteration 已触底。最后 50 轮平均 LR 约 1.7e-5。
- Actor 各权重矩阵相对旧 checkpoint 已变化约 11%～27%，不存在参数完全冻结的证据。
- 最终动作标准差约 0.88～1.09；随机探索仍存在，但不等于产生有效跨步。
- 最后 50 轮，日志 `Episode_Reward/smoothness` 均值约 -4.19，`eereach` 约 +0.44。它们是日志中的加权汇总值，不是单步原始奖励；只能提示运动代价与收益需检查，不能单独证明因果。
- `AMP/step_reward/task_component` 均值约 -0.0795，`style_component` 约 +0.1190；总奖励上升不等于扑救能力提升。

### 待验证假设

1. 初始更新过大导致 KL 调度迅速降 LR；只调高初始 LR 无法解决。
2. Critic 梯度在 Actor/Critic 联合裁剪中占主导，间接压低 Actor 更新。
3. 奖励、探索和来球难度没有诱导出有效跨步，需要行为评估而非仅看总 reward。

## 03：增加 PPO 诊断与学习率短对照（2026-11-08）

### 代码改动

- `categorical_ppo.py`：无论 fixed/adaptive 都计算每个 minibatch 的精确分布 KL；记录 ratio 超出 PPO clip 区间的比例，以及联合裁剪前 Actor/Critic 梯度 L2 范数。
- `categorical_on_policy_runner.py`：每轮写入 `PPO/*` TensorBoard 指标，不改变 loss 返回字段和原有优化步骤。
- `scripts/diagnose_goalkeeper_learning.py`：同一 checkpoint、seed 和任务配置的可重复短实验入口；输出配置、TensorBoard、最终 checkpoint 与结果摘要。
- `test_goalkeeper_amp_ppo_diagnostics.py`：独立读取真实梯度验证日志数值，覆盖 fixed LR、第一 minibatch KL、TensorBoard 写入。

### 指标定义

| TensorBoard tag | 含义 |
| --- | --- |
| `PPO/kl` | 本轮所有 minibatch 的平均 old→current 分布 KL，计算于该 minibatch 更新前 |
| `PPO/kl_first` | 本轮第一个 minibatch 的 KL，正常应接近 0 |
| `PPO/kl_max` | 本轮最大的 minibatch 平均 KL，不是单样本最大值 |
| `PPO/clip_fraction` | ratio 超出 [1-clip_param, 1+clip_param] 的样本比例，按 minibatch 平均；不等同于有利/不利方向判定后的目标项实际截断比例 |
| `PPO/clip_fraction_max` | 本轮最大 minibatch clip fraction |
| `PPO/actor_grad_norm_pre_clip` | Actor 参数裁剪前梯度范数的 minibatch 均值 |
| `PPO/critic_grad_norm_pre_clip` | Critic 参数裁剪前梯度范数的 minibatch 均值 |
| `PPO/combined_grad_norm_pre_clip` | 实际联合裁剪返回的原始总范数均值 |
| `PPO/grad_clip_scale` | min(1, max_grad_norm/(combined_norm+1e-6)) 的均值；越小压缩越强 |
| `PPO/learning_rate` | 本轮真正用于更新的 minibatch LR 均值；原 `Loss/learning_rate` 是轮末 LR |

### 对照设计

- 两组都从上述 `model_2000.pt` warm start；seed=42、32 环境、24 steps、5 epochs、4 minibatches、原网络规模、direct AMP、style weight=0.4。
- A：adaptive，初始 LR=1e-3，desired KL=0.01。
- B：fixed，LR=1e-4。
- 每组 50 iterations，即 38,400 条环境转移，1,000 次联合优化步骤。
- CPU，PyTorch 2.11.0+cu130；当前工具环境 CUDA 不可用。两组直接比较，不声称与旧 GPU 运行逐位复现；未同步或替换本地依赖。
- 任务使用启动时工作区的配置快照（滚地球 speed_range=1.0～1.5）；两组配置保存在各自 `config.json`。
- 输出：`logs/rsl_rl/k1_goalkeeper_amp/lr_diagnostic_2026-11-08/{adaptive_1e-3,fixed_1e-4}/`。

执行方式（输出目录必须尚不存在）：

```bash
uv run --no-sync python -m booster_mjlab.scripts.diagnose_goalkeeper_learning \
  --checkpoint logs/rsl_rl/k1_goalkeeper_amp/2026-11-08_10-18-39_amp_baseline_a_resume2000/model_2000.pt \
  --output-dir logs/rsl_rl/k1_goalkeeper_amp/lr_diagnostic_2026-11-08/fixed_1e-4 \
  --schedule fixed --iterations 50 --device cpu
```

adaptive 对照将输出目录改为 `adaptive_1e-3`、`--schedule adaptive`。

### 验证与结果

- 加入日志后，AMP 测试 24/24 通过。
- 两组各完成 50 轮，无报错；adaptive 耗时约 158 秒，fixed 约 160 秒。
- 各组 `iterations.csv` 保存每一轮的 TensorBoard 指标，`result.json` 保存最后一轮摘要，`model_50.pt` 保存策略；父目录 `comparison.json` 保存首轮和末 10 轮均值。

| 指标 | adaptive 初始 1e-3 | fixed 1e-4 |
| --- | ---: | ---: |
| 首轮平均 KL | 1.90155 | 0.01794 |
| 首轮最大 minibatch KL | 2.92931 | 0.02345 |
| 首轮 clip fraction | 89.82% | 34.45% |
| 首轮 Actor / Critic 裁剪前梯度范数 | 2.57 / 38.21 | 3.36 / 12.54 |
| 首轮结束 LR | 1e-5 | 1e-4 |
| 末 10 轮平均 KL | 0.01573 | 0.01356 |
| 末 10 轮平均梯度裁剪系数 | 0.17073 | 0.19931 |
| 末 10 轮 mean_reward | -1.56930 | -0.53112 |
| 末 10 轮 mean_episode_length | 137.79 | 151.69 |
| 末 10 轮 excessive_body_tilt 日志均值 | 0.90167 | 0.63333 |
| 末 10 轮 eereach 奖励 | 0.41658 | 0.32977 |
| 末 10 轮 stopball 奖励 | 0.06396 | 0.02321 |
| 末 10 轮 smoothness 奖励 | -4.50849 | -4.65677 |

注意：终止项是现有 logger 的聚合值，不能直接当作跌倒概率；stopball / success 沿用当前检测逻辑，也不能替代真实接触扑救评估。mean_reward 是训练中的 episode 统计，不能和每步 AMP reward 混比。

### 本轮结论与下一步

1. **已观察到初始更新过大。** 两组首个 minibatch KL 都为 0，但 adaptive 首轮后续 minibatch KL 急增，轮末 LR 触底。问题并非单纯“旧策略无法改变”或“初始 LR 太低”。固定 1e-4 避免了本次实验中的初期大幅策略变化。
2. **Critic 确实参与压缩 Actor 梯度。** adaptive 首轮 Critic 范数显著大于 Actor；联合裁剪会同时缩小二者。但这些数值还不能证明它是双脚不动的主要原因，也不直接等于 Adam 参数更新大小。
3. **固定 LR 尚未证明拦截行为更好。** 总回报、episode 长度和倾斜终止日志有所改善，但 eereach、stopball 奖励更低，smoothness 惩罚未改善。本次仅一个 seed、50 轮，不能据此宣布解决了不迈步问题。
4. **下一步建议：** 用同一组来球对旧策略及两组 model_50 做确定性行为评估，记录脚部位移、离地次数、拦截距离、实际触球与跌倒，再决定是否调整奖励或分离 Actor/Critic 裁剪。当前未做可视化行为评估，也未将 fixed LR 改成默认训练配置。
5. **实验解释范围：** 当前判别器与 PPO 共享优化器学习率，因此这比较的是联合训练的学习率方案，不能把所有差异归因于 Actor 学习率。

## 04：与原项目奖励核对（2026-11-08）

### 问题与核对范围

用户反馈 fixed LR 后仍无明显脚步调整。本轮对照当前工作区与本机 `../Humanoid-Goalkeeper` 的 G1 配置及实际奖励调用链；不是 GitHub 最新版本核对。只检查并记录，未修改训练行为。

### 已确认结果

- 用 AST 提取原 `g1_29_config.py` 的 scales，与实际构造的 `booster_k1_goalkeeper_amp_env_cfg()` 对比：22 个共有奖励权重全部一致。原配置另有 postwaistdofpos=1、deviation_waist_pitch_joint=-0.001，K1 当前没有这两个腰部项。
- 主要权重：eereach=10、success=5、stopball=100、smoothness=-0.1、feet_slippage=3、feetorientaion=3、successland=4、stayonline=-2、noretreat=-2；均相同。
- 两边控制周期均为 0.005×4=0.02 秒，任务奖励均乘 dt；不是多乘或漏乘 dt。
- **AMP 缩放不一致：** 原 `him_on_policy_runner.py:177` 先将 predict_reward 乘 0.5，再以 amp_coef=0.4 混合，即 `0.6*task + 0.2*score`。当前 collector 不乘 0.5，mix_amp_rewards 使用 `0.6*task + 0.4*score`。相同 score 下风格贡献为两倍；但原项目使用 20 组 sigma=0.3 噪声候选取优，当前为 direct，因此实际分数本身也不同，不能说实测风格奖励一定恰为两倍。当前无效历史行另被置零。
- **eereach 已改公式：** 原项目远球 x>1.5 时奖励躯干横向/高度对齐；近球按 region 乘向左/右运动或向上速度加成，最后乘直立因子。当前仅在有效来球期间使用 `sigmoid(5*(0.2-distance))`，距离为双手、躯干、双脚中最近部位到目标的距离，不再有身体对齐阶段、方向速度加成或直立乘子。旧公式还以注释形式留在 rewards.py。
- 例如近球、直立、距离 0.2m 时，原左侧来球的身体向左速度从 0 到 0.5m/s，会把 eereach 原始奖励从 0.5 提高到 1.25；当前距离不变则始终为 0.5。任务权重虽同为 10，运动收益明显不同。当前任意最近部位可满足距离目标，也可能只靠手臂动作降低距离；这是假设，尚未用运动轨迹验证。
- 当前 eereach 使用全身最近部位，而 success 仍按 region 选对应手、阈值 0.15。这使两个任务项对“到位”的定义不一致；低球尤其值得单独检查。
- stopball 权重相同，但当前滚地球采用实际机器人接触 + 相对速度变化判据；原项目全部使用 vx 改变量>2m/s。恢复掩码和 shot_resolved 门控也有差异，不应盲目回退滚地球修复。
- successland 权重和落地奖励代数形式相同，但原起跳标志是 root_z>1.0；当前要求曾双脚支撑、双脚离地且相对默认高度上升至少 0.08m，属于 K1 适配。
- smoothness 都是原始动作二阶差分平方和，权重相同；feet_slippage 都是接触脚速度指数奖励。离地脚不会进入接触滑动代价，所以该项并非直接禁止抬脚。
- dof_vel_limits 当前将每关节超速量截断到 1，原代码仅截断下界（尽管其注释声称截断到 1）；实际公式不完全相同。
- 相同惩罚权重不代表相同物理代价：G1 与 K1 关节数、力矩/速度极限、增益及动作缩放不同。原 action_scale=0.25，当前按 K1 电机 effort_limit/stiffness 配置。

### 判断与下一步建议

最先应处理的是 AMP 的额外比例差异，以及 eereach 丢失的身体运动引导。不能从这些静态差异直接断言不迈步的唯一原因。建议分开做消融：先补齐 AMP 0.5 缩放、保持 style_weight=0.4 与 direct 模式；再单独加入身体对齐/朝目标横向运动的奖励，并统一 eereach 与 success 的目标部位定义。避免只将 style_weight 改为 0.2，因为那会同时把 task 系数从 0.6 改为 0.8。本轮未实施这些训练改动，也未启动新训练。

## 05：修正 AMP 缩放并恢复身体运动引导（2026-11-08）

### 问题与改动

根据第 04 轮核对结果，用户授权同时修改两处差异。本轮是组合修改，后续效果不能用于区分两项各自的贡献。

1. `amp/runners/reward_mixing.py`：在最终混合处将 AMP 原始分数乘 0.5；style_weight 保持 0.4，任务系数保持 0.6。总奖励从 `0.6*task + 0.4*score` 改为 `0.6*task + 0.2*score`。不增加 dt 缩放；`AMP/step_reward/amp_raw` 仍记录未缩放分数，`style_component` 记录实际贡献。direct 模式保持不变。
2. `tasks/goalkeeper/mdp/rewards.py`：增加 `movement_guided_intercept_reward` 并接入 `ee_reach_from_env`，替换此前仅距离奖励的返回路径。删除已被替代的旧公式注释块。
   - 来球 x>1.5m：`1-(vertical+abs(lateral))/2`；躯干横向偏差小于 0.3m 时忽略，竖直目标限于 0.3～1.2m，与原项目对应。
   - 近球：距离 sigmoid 奖励乘方向速度加成。左侧 region 0/4 为 `1+3*clip(vy,0,3)`；右侧 1/5 为 `1-3*clip(vy,-3,0)`；跳跃 2/3 为 `1+3*clip(vz,0,3)`。速度使用 Trunk 的世界坐标线速度。
   - 再乘 `1-clip(gx²+gy²,0,1)`，鼓励保持直立。
   - eereach weight 保持 10。例如近球距离 0.2m、直立、左侧来球时，向左速度从 0 增加到 0.5m/s，原始奖励从 0.5 增为 1.25。

### K1 适配与边界

保留双手、躯干、双脚的最近拦截距离，以及有效来球门控；球越过拦截面、出射、停住、成功或已结束时 eereach 关闭。没有恢复原项目成功后继续给 eereach 的逻辑，也没有回退滚地球实际接触与相对速度变化判定。当前没有原项目跳跃课程，因此使用课程初始速度系数 3，不引入虚构的 curriculum 状态。success 的手部判据本轮未改，仍是后续可独立处理的问题。

### 验证

- AMP 脚本回归：24/24 通过。混合奖励测试覆盖 0/1 边界权重、输入不变和无额外 dt；PPO step 测试确认 score=0.75、task=0.2 时总奖励为 0.27。
- 拦截与任务奖励脚本：4/4 通过。新增手算例子覆盖左右运动、跳跃、反方向不加成、远球对齐、倾斜及 inactive 门控。
- 真实 CPU 环境测试覆盖多环境坐标转换、远近阶段切换、越过拦截平面、出射/停球及成功后的奖励关闭。
- 本轮未启动新训练，也未生成新策略。既有 model_50/model_500 不会因修改 reward 而自动改变推理动作；需使用新奖励继续训练并保存新 checkpoint 后才能评估行为变化。

### 下一步

固定 checkpoint、seed、来球配置和学习率，使用新日志目录做短训练；比较 KL、脚部位移/离地、接近目标与实际触球。当前通过的是公式与环境接入验证，不是已证明机器人学会迈步。

## 06：镜像诊断与实验 A——最终结果反馈（2026-11-09）

### 问题证据

- 冻结 `2026-11-09_00-30-19_amp_intercept_v4_5000/model_5000.pt`，对 seed42/123/2026 的手部、高球、滚地球做 9 对镜像评估（18 次、3131 个控制 transition）。18 次都先向右移动，低球有效阶段 yaw 最大约 43°～135°。
- 左右数据与判别器前一轮已核对，未发现简单反接。实际 policy 中仍有失败低球获得约 5.5～6.5 的接近混合收益。
- seed42 右手回合先获得速度变化奖励 +1.2，随后仍进门。原 save 日志是速度代理，不是最终守门成功；任务缺少实际失球代价。

### 本轮实施

- 保留运动引导、AMP、稳定性和旧接触/到位奖励；仅新增 `goal_conceded` 结果惩罚与澄清后的统计。
- `goal_penalty=20.0`，采用事件的 dt 补偿，实际 task 贡献每次失球 −20，当前 AMP 混合后 −12；同一射门仅一次，不能被已有 stop_flag 屏蔽。
- 旧 save 语义移至 `velocity_change`；新增 contact、miss、unresolved，save 表示有实际接触后的解围或持续安全停球。安全停球需球在 x≥0.1、速度≤0.12m/s 持续≥0.4s；重新运动后失效，后续失球不能仍算 save。
- 安全停球只改变统计，不提前结束回合。终止、恢复窗口、来球和物理设置保持本轮修改前的行为。

### 验证和范围

- 针对性脚本 15/15、AMP 回归 24/24 通过；dt 缩放开关和多个 dt 下的事件贡献一致。
- 真实双环境验证先速度变化后失球时 `velocity_change=1, save=0, goal=1`，并覆盖同一步重复读取、自动局部 reset 和 episode 日志。
- 复放旧 policy 的 seed42 左右手/左右滚球 4 次：共同记录的运动轨迹、原有 shaping、AMP 和终止时间一致，每次失球新增且只新增 −12。
- 没有训练新策略，不能把测试通过解读为左右步态或转身已经改善。−12 是待训练验证的初始尺度。

详细设计、文件列表、测试结果、前后奖励表与续训命令见 [实验 A 报告](goalkeeper_experiment_a_outcomes.md)。原始镜像诊断在 `artifacts/goalkeeper_policy_mirror_20261109/`，本轮结果在 `artifacts/goalkeeper_experiment_a_20261109/`。

## 07：实验 B——过度转身软约束（2026-11-09）

### 目标与实现

在实验 A 的 model_5500 基础上，仅加入朝向与转速代价，保留现有运动引导和 AMP。参考为配置的默认守门 heading：20° 内无朝向代价，20°～90° 的超差归一化平方并限幅到 1；世界竖直轴转速 0.5～3rad/s 同样处理。weight 分别 −5、−1，按普通运行代价乘 dt，默认最大每步混合贡献合计 −0.072。

不限制左右脚或步序。Actor/Critic/AMP 输入维数仍为 92/95/22，未新增 heading 真值输入；旧模型和学习状态兼容。参考方向从 default_root_state 读取，避免局部 reset 捕获上个回合终止方向或陈旧 FK。

### 验证

- 公式、真实双环境、部分 reset、平移不受罚、时间积分、配置范围检查通过。
- 真实环境执行 8 条 transition、1 次 PPO/AMP 联合更新，代价非零，真实 expert 接口和所有参数有限。
- 原有 AMP 24 项加任务相关 18 项，共 42/42 脚本测试通过，Ruff 通过。
- 冻结最新 model_5500，seed42 的左右手/左右滚球 4 次前后对照：记录的运动、原有 shaping、AMP 和终止一致。左右滚球分别新增约 −7.385、−4.541 的累计混合代价；小角度右手回放仅约 −0.028。
- 未训练更新 model_5500。结果证明新增代价生效，不证明旋转或固定起步偏好已经改善。

完整参数、公式、文件列表、结果表及续训命令见 [实验 B 报告](goalkeeper_experiment_b_turning.md)。原始数据在 `artifacts/goalkeeper_experiment_b_20261109/`。续训后同时评估转身、移动、goal/save/unresolved，防止仅学会减少动作。

## 08：实验 C——统一允许阻挡部位（2026-11-09）

### 问题与唯一变量

此前 eereach 允许双手、躯干、双脚中的最近点降低距离，success 却仍按 region 只认对应手。本轮将两项的阻挡部位定义统一，暂不加入按球高切换手脚、骨盆目标或迈步顺序规则。

### 修改

- 在 `shot_state.py` 新增 `get_blocker_target_distance`；两项共同使用配置选点、世界到环境坐标转换和最近距离计算。
- 在 `config/k1/env_cfgs.py` 一处定义双手 site + Trunk/双脚 body，分别深拷贝给 eereach 与 success。success 参数由 hand_cfg 改为 blocker_cfg。
- 所有权重、阈值、eereach 远近阶段与速度/直立引导、门控、转身约束、来球、AMP、观测和 action 保持原样。
- success 仍为到位奖励，不将几何到位写成真实接触或最终 save；原有速度代理、最终结果判定保持不变。

### 验证

- 新增 2 个测试通过：30 组人工几何（6 region × 5 部位）及真实双环境旧新公式同状态对照。
- 真实环境中，脚或躯干恰好到目标时旧 success=0，新 success=1；默认每步 task 增加 0.10、mixed 增加 0.06，其余 24 个 reward 项数值相同。左右手不再被 region 排除。
- 非零环境原点、配置索引、镜像、严格阈值、阶段关闭、局部 reset 均覆盖；网络输入仍为 92/95/22，action 为 22。
- 既有相关回归 12/12 通过，其中包含真实 expert 接口下的 8 条 transition、1 次 PPO/AMP 联合更新；合计 14/14 脚本，Ruff 和 diff 空白检查通过。
- 同状态混合对照固定人工 AMP 分数；未测量冻结判别器输出，也未启动长期训练。测试通过不代表已经改善侧步或最终扑救率。

详细文件列表、公式、旧新对照表及后续训练控制变量见 [实验 C 报告](goalkeeper_experiment_c_blocker_alignment.md)。回归日志在 `artifacts/goalkeeper_blocker_alignment_20261109/`。docs 和 artifacts 当前被 Git 忽略，本轮仅本地保存。

## 09：实验 D——按剩余拦截误差引导移动（2026-11-09）

### 问题与修改

用户反馈跨步更大、更稳，但左右来球仍固定向右。本轮替换 eereach 的固定 region 躯干速度加成和远近分支，改用双手、躯干、双脚中最近点的实际三维误差和该点速度：c=dot(target-point, velocity)/distance，正为接近，负为远离。任意允许部位均可完成拦截，不指定脚或步序。

移动项为 3×clip((d−0.2)/0.3,0,1)×clip(c,−1,1)，与原 sigmoid 接近项相加，再保留原直立与有效射门门控。d≤0.2m 时移动项为零，d≥0.5m 时完整生效；越过目标后反馈随当前误差自动反向。无跨步历史缓存。手部使用包含旋转分量的 site 线速度，等距点按最小距离的负右导数处理。

success、最终结果、失球和转身代价、AMP、来球、物理和输入/动作维数保持本轮开始时的实现。新奖励允许负 eereach，旧曲线不能直接与新曲线对比。

### 验证与结论

- 最终 45/45 脚本通过：24 个 AMP 与 21 个任务/环境测试；Ruff 和 diff 空白检查通过。机器记录保留初轮 44/45 及短更新测试最终单独通过的记录。
- 覆盖手算正负反馈、到位衰减、速度限幅、越过目标、切向、镜像、重排/等距、真实 site 转速、非零环境原点、局部 reset、其余 24 个奖励不变及 dt/混合缩放。
- 同状态真实 K1，+y 速度面对两侧目标：旧远球 raw 均为 +0.5913，新 raw 分别 +1.5541/−1.3382。该探针是受控几何验证，不是成功率评估。
- 真实 CPU 8 条 transition、1 次 PPO/AMP 联合更新接收正负 eereach，真实 expert 接入，Actor/Critic/AMP 更新且参数和 loss 有限。测试使用受控初态和小探索噪声，不修改生产训练配置。
- 冻结已知 model_6000，seed42 三对镜像球共 6 次、830 transition，所有模型统计不变。仍六次先向右；左滚球新 eereach 累计混合贡献 −2.4557，85 个 active 帧中 59 帧移动项为负。两侧滚球均倾斜终止且 unresolved，不自动算 save。
- 没有启动长期训练或更新已有 checkpoint；尚不能宣称修复固定右起步或学会连续侧步。最近点原点距离仍是粗略几何代理，后续需以目标误差、过冲、实际 save/goal/fall/unresolved 评估。

完整公式、参数、测试、冻结回放表与续训命令见 [实验 D 报告](goalkeeper_experiment_d_remaining_error.md)。证据在 artifacts/goalkeeper_experiment_d_remaining_error_20261109/，docs 和 artifacts 按现有规则仅本地保存。

## 10：手部拦截时机诊断（2026-11-09）

按用户要求新增只读双手位置/速度与接触探针，检查球到达前后的动作，不改训练奖励。model_1000 三个 seed 的左右中球/高球 12 次，加 model_500 和从零训练的 512/model_50 各 4 次，共 20 次确定性冻结回放。

三个左侧中球均出现提前进入目标半径、球来时已离开且没有手部接触；seed42 左侧高球到达时高度误差仅约 3mm，但 x/y 分别错约 19/13cm；右侧高球有提前高于目标 25cm 后快速落下的动作，且实际碰过球。因此，失误不能统一解释为手抬高或学习次数不足。model_500 也存在提前离位信号，当前对照不足以把原因单独归给新移动项。

50Hz 时间序列保留名义到达、实际过面和手/机器人接触事件；接触证据使用最近 4 个物理子步。15cm 只是到位代理，不充当物理接触判据。新增探针前后 6264 个已有轨迹/奖励数值匹配到 1e-7，模型与归一化统计不变。人工时序、真实编译接触归属、原镜像弹道检查及 Ruff 通过。

详情见 [手部时机诊断报告](goalkeeper_hand_timing_diagnosis.md)，数据和图在 artifacts/goalkeeper_hand_timing_20261109/ 的 *_verified 目录及 comparison.json。没有修改策略或启动新训练。

## 11：实验 E——时机对齐与身体/手部分离（2026-11-09）

用户授权修改两项：到达时覆盖与近球轨迹修正；移除挥手可获得的正向速度收益，单独引导身体横移。

- 新增 mdp/interception.py：按实际球状态估计到固定平面的剩余时间，最后 0.2s 混入有界弹道修正；不修改原目标/原平面，滚地球保持地面高度。
- eereach/success 共用修正目标、有效阶段与时间权重：远球保留 0.2 倍准备收益，临近到达升至 1；到位时高速扫动得到有界折扣，未给手部加统一高度限制。
- 新增 body_intercept，只按 root 世界 y 速度和剩余横向误差给有符号收益，近场走廊或任一部位到位后关闭；系数初设 0.5。生产路径不再添加最近手/脚速度的正向奖励。
- 输入仍为 92/95/22、action=22，AMP/物理/来球/最终结果判定保持原实现。旧 checkpoint 完整恢复并执行真实更新成功。
- 48/48 回归通过，另补真实近球目标修正与固定平面断言；Ruff 和 diff 空白检查通过。
- 同一 model_500、相同初始权重/观测/来球，CPU 三组各 10 次更新、1920 条 transition：旧奖励、仅时间修正（保留折扣后的旧手速项）、完整新实现。loss/参数有限，保存独立 model_510。
- 三组各 6 次、最多 2 秒的冻结回放尚无已确认 save，完整组出现 1 次倾斜，另外两组 0 次；仍有固定向右/提前离位。小预算、单 seed、短观察窗不足以证明改进或选出最优系数，当前不宣称已达到直接长训的证据标准。

详见 [实验 E 报告](goalkeeper_experiment_e_timed_body.md)，原奖励快照、三组配置、checkpoint、逐步数据和测试日志在 artifacts/goalkeeper_timed_body_20261109/。没有覆盖原始 checkpoint 或启动长期训练。

## 12：长训定期评估与最佳模型（2026-11-09）

按用户选中的建议接入正式 Goalkeeper AMP 训练：每 500 次完整更新、开始和结束时，用独立环境和冻结策略测试固定六类来球。验证 seed 100–119、独立检查 seed 10000–10019，各 120 球；后者只报告，不参与选择。

- 逐球记录真实 save/goal/fall/contact、miss/unresolved、终止/截断，以及首次实际过面或更早机器人接触时的双手/允许阻挡点误差与手速。到位与接触均不替代真实扑救。
- 优先六类宏平均 safe_save（扑救且未跌倒），再比较最差类别、跌倒、失球、未决和到达误差，原子保存完整 model_best.pt；原数字 checkpoint 保存保留。
- 自动续训默认只匹配数字模型，避免误选 model_best.pt；同目录 resume 恢复评估记录，新目录/warm start/协议变化建立新基线。
- 独立仿真与策略副本，恢复 Python/NumPy/Torch/CUDA RNG 和 PYTHONHASHSEED。真实 PPO/AMP 开关评估对照的网络、归一化、训练环境和随机数状态逐位相同；真实 K1 分批/填充及固定评估重复检查通过。
- 51 个回归脚本通过；另从已有 moving/model_500 执行真实联合更新，并在更新前后各评估两组六球、每球最多六秒，验证模型选择、报告和完整最佳/最终 checkpoint 保存。小样本仅验证接入，不宣称策略能力提升。没有启动长训。

参数、选择顺序、误差定义、续训行为与限制见 [定期评估报告](goalkeeper_periodic_evaluation.md)。机器结果在 artifacts/goalkeeper_periodic_evaluation_20261109/；docs 和 artifacts 沿用现有忽略规则，仅本地保存。

## 13：实验 F——倒地反馈与 5 cm 停止距离（2026-11-10）

用户授权同时修改两项：新增倒地终止惩罚，将身体移动引导停止距离从 20 cm 改成 5 cm。

- `fall_termination_cost` 重用配置中的 `excessive_body_tilt` 判定，当前为倾斜超过 60°。默认 fall_penalty=20，按事件补偿 dt 后 task 一次 −20、mixed 一次 −12；正常超时/恢复结束不扣分，倒地和失球同时发生则分别结算。
- 使用当前姿态避免自动 reset 后读取旧终止 mask 重复扣分；没有新增消费状态或影响读取顺序的缓存。
- 仅身体引导 reach_threshold 改为 0.05m；eereach 的 0.20m、success 的 0.15m、base 横向 0.30m 死区保持原样。10/20 cm 阻挡误差现在仍有身体引导，不添加手脚选择规则。
- 新增数学测试与真实三环境测试：倒地/超时/恢复的 task 贡献 `[-20,0,0]`，mixed `[-12,0,0]`，日志和自动 reset 正确；dt 开关与多个步长、左右对称和 5 cm 边界均通过。
- 另有 10 项相关回归通过，含一次真实 expert 接口下的 PPO/AMP 联合更新；合计 12/12 脚本，Ruff 和 diff 空白检查通过。
- 没有启动长期训练或更新已有 checkpoint。站稳、移动或扑救改善尚待训练验证；由于两项同时修改，后续变化不能单独归因于其中一项。

详情见 [实验 F 报告](goalkeeper_experiment_f_fall_movement.md)，回归结果在 `artifacts/goalkeeper_fall_movement_20261110/`。记录按现有 Git 规则本地保存。

## 14：倒地代价降至 5（2026-11-10）

按用户要求，仅将默认 fall_penalty 从 20 降至 5：一次倒地 task −5、当前 mixed −3。5 cm 的身体引导停止距离以及其他奖励、终止和控制配置保持原样。

对应数学和真实三环境脚本 2/2 通过，确认正常超时/恢复不受罚、事件尺度不随 dt 改变，自动 reset 后不重复扣分；Ruff 和 diff 检查通过。未启动训练，旧模型不因权重调整自动改变行为。初始 −20 方案保留为第 13 节的历史记录，详见 [实验 F 参数调整](goalkeeper_experiment_f_fall_movement.md)。

## 15：实验 G——扑救阶段连续倾斜代价（2026-11-11）

新增 `pre_recovery_body_tilt`：20° 内零代价，20–60° 平方增长，60° 饱和，
weight=−5，按控制 dt 积分；复用恢复 mask，进入恢复后关闭此项。
fall=−5、5 cm 移动截止、30 cm 根部横向死区及其余配置不变。

数学测试、真实三环境阶段/尺度/部分重置/日志测试，以及原恢复奖励和原倒地环境
回归共 4 个脚本通过。新测试 Ruff 与 diff 检查通过。未启动训练，行为改善待验证。
基线 model_4500；详细设计与验证见 [实验 G 记录](goalkeeper_experiment_g_pre_recovery_tilt.md)。

## 16：实验 H——全回合连续倾斜代价（2026-11-11）

将实验 G 的 `pre_recovery_body_tilt` 替换为 `body_tilt`，移除恢复阶段开关，
20°/60° 阈值与 weight=−5 保持不变；没有重复注册旧项。保留原恢复奖励和倒地代价，
不增加高度约束，也不调整 AMP 或平滑惩罚。

四个数学/真实环境/恢复/倒地回归脚本通过。40° 下接近、过身、射门已决均得到 .25；
成功代理不会关闭代价，部分重置仅使对应环境归零。dt 积分、新日志与旧项移除均通过。
Ruff（更新测试）及 diff 检查通过，未启动训练。
详情见 [实验 H 记录](goalkeeper_experiment_h_whole_episode_tilt.md)。

## 后续实验模板

### 日期、编号、目标

- 观察到的问题：
- 假设：
- 基线 checkpoint / log 路径：
- 本轮唯一变量及代码位置：
- 保持一致的配置：
- 执行命令、设备、seed、更新轮数：
- 测试结果：
- KL / clipping / 梯度 / 行为与任务指标：
- 结论（已证实 / 仍待验证）：
- 下一步：
