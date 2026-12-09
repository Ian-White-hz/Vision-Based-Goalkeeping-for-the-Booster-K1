# 实验 D：按剩余拦截误差引导移动

日期：2026-11-09。

## 1. 问题与范围

用户反馈：机器人能更大幅度向右跨步且能站稳，但左侧来球仍先向右，不会根据目标逐步调整位置。本轮修改 eereach 的运动引导，完成公式、真实环境、短 PPO/AMP 更新及冻结策略回放验证。

旧引导的问题是：远球只奖励躯干对齐；近球按固定 region 对单向躯干速度加成。反方向仅失去加成，仍可能获得正接近收益；越过目标后 region 也不会改变。实验 C 已统一允许阻挡部位，本轮沿用双手、躯干和双脚的定义。

本轮训练目标改为：最近允许部位接近拦截目标时加分，远离时降低奖励；进入允许距离后停止移动加成。动作由策略选择，允许伸手、抬脚、侧步、合理跳跃，不指定抬哪只脚、步序或步数。

只修改 eereach 的计算及其诊断。success 到位项、真实接触和 save/goal 判定、失球代价、转身代价、AMP 判别器/数据/混合比例、来球分布、物理、观测和 action 保持本轮开始时的实现。

## 2. 几何、接近速度与奖励

令拦截目标为 t，允许点为 p_i，点的世界线速度为 v_i。所有位置均先减去环境原点，落在同一固定场地坐标系。场地坐标轴与世界轴一致，因此线速度不需要旋转。

```text
e_i = t - p_i
d_i = ||e_i||₂
d = min_i d_i
c_i = dot(e_i, v_i) / d_i
c = max(c_i among points with d_i == d)
```

c 是最近距离的瞬时减小速度，单位 m/s：正为接近，负为远离，切向运动为零。目标在一次射门内固定，故在最近点唯一且距离非零时 c = -d(d)/dt。它使用当前剩余几何误差，机器人越过目标后，相同速度会自动得到相反反馈。高球同样依据实际三维误差处理，不再按类别固定奖励向上速度。

多个点精确等距时，取最大接近速度，对应最小距离的负右导数，并避免选点顺序改变结果。距离为零时设 c=0。手部使用 site_lin_vel_w，包含躯干/手臂旋转带来的 site 线速度；躯干和脚使用对应 body_link_lin_vel_w，不用躯干速度代替所有部位。

```text
p = sigmoid(5 * (0.2 - d))
g = clip((d - 0.2) / 0.3, 0, 1)
m = 3 * g * clip(c, -1, 1)
u = 1 - clip(gx² + gy², 0, 1)
r_eereach = active * u * (p + m)
```

- d≤0.2m：移动项为零，保留接近/保持到位收益。任一允许点到位均可关闭移动项，躯干不必继续追球。
- 0.2<d<0.5m：移动项线性减弱；d≥0.5m 使用完整移动项。
- 远离目标时 m<0，总 eereach 可以为负；不再把反方向简单截成“没有额外加成”。
- p 保留静止接近收益，因此轻微远离时总项不一定为负，但同一几何下必然低于静止值。该性质不等同“所有朝右的身体运动都该扣分”：如果手/脚仍有效接近目标，允许其获益。
- 取消 ball_x=1.5m 的远近公式切换，整个有效接近阶段使用同一误差反馈。
- 有效射门门控和直立乘子保持原定义：出射、越过拦截平面、速度代理成功、stop_flag 或 shot_resolved 时关闭；非有限输入也关闭。

这是一阶瞬时距离变化率，不是跨控制步距离差分，也不是严格的势函数奖励。无需新增前一帧缓存，因此没有首帧假进展、局部 reset 跨回合差分或重复读取消耗状态的问题。

## 3. 参数、尺度与兼容性

参数保存在 cfg.rewards["eereach"].params，可随 env.yaml 记录：

| 参数 | 默认值 | 含义 |
| --- | ---: | --- |
| distance_sigma | 5.0 | 原接近 sigmoid 系数 |
| reach_threshold | 0.2m | 移动项停止半径，沿用原 reach 半径 |
| movement_weight | 3.0 | 接近速度项系数，允许设 0 做消融 |
| movement_fade_distance | 0.3m | 停止半径外的衰减区间长度 |
| movement_speed_limit | 1.0m/s | 正负接近速度对称限幅 |

movement_weight 与 reach_threshold 必须有限且非负，衰减长度和速度上限必须有限且为正。总原始项的保守界为 [-3, 3.731059]，直立因子不扩大该界。eereach weight 仍为 10，按普通任务 reward 乘 dt 一次，再乘任务混合系数 0.6。

直立、有效射门、d=0.5m、dt=0.02s 时，独立手算：

| 接近速度 c | 基础 p | 移动 m | 原始 eereach | 每步混合贡献 |
| --- | ---: | ---: | ---: | ---: |
| +0.5m/s | 0.182426 | +1.5 | +1.682426 | +0.201891 |
| 0 | 0.182426 | 0 | +0.182426 | +0.021891 |
| −0.5m/s | 0.182426 | −1.5 | −1.317574 | −0.158109 |

d=0.35m 时 g=0.5；同样 +0.5m/s 仅获得 +0.75 移动项。d≤0.2m 时无论速度多大，移动项均为 0。success 仍使用原有更严格的 0.15m 到位半径，未混同两个阈值。

Actor/Critic/AMP 输入仍为 92/95/22，action 仍为 22。模型、归一化器与 checkpoint 结构未变，冻结回放实际加载已有 model_6000 的 Actor 和 AMP。奖励变化不会直接改变已有权重的推理动作；续训时 Critic 需适应新回报。原始 eereach 数值含义已改变，不应把修改前后曲线上升直接解释为性能提高。

## 4. 实现与验证

修改文件：

- mdp/shot_state.py：提取共用 blocker 场地坐标读取；增加最近距离与接近速度计算、等距处理。
- mdp/rewards.py：增加有符号移动项，替换固定 region 速度乘子与远近分支；保留有效阶段和直立门控。
- config/k1/env_cfgs.py：显式记录三个新移动参数。
- scripts/diagnose_goalkeeper_policy.py：移除过时 velocity_gain 诊断，记录 reach_closing_speed、reach_movement_raw，阶段改为 approach/attained。movement_raw 表示 active/直立门控之前的移动项，分析实际任务贡献使用 task_eereach，并结合 reach_active。
- 新增 intercept_kinematics、movement_env、movement_training 测试；更新原 intercept_reward、intercept_adapter、blocker_alignment 和 six_region_launch 的断言。

最终 **45/45 个脚本通过**：24 个 AMP 回归，加 21 个任务/环境脚本。初轮为 44/45；短更新测试的受控初始状态调整后单独重跑通过，regression.json 保留初轮失败及最终验证记录。Ruff 与 git diff --check 通过。

覆盖内容：

- 手算接近/静止/远离的数值、到位衰减、速度对称限幅、阶段与姿态门控、参数非法值及 0 权重。
- 左/右/上方向、越过目标后反馈反向、切向无加成、精确等距、零距离、候选点重排、镜像、平移；用独立距离差分验证瞬时变化率。
- 真实双 K1：非零环境原点，相同 +y 速度面对两侧目标产生相反反馈；只交换 region 标签不改变结果；site 旋转速度与独立刚体计算一致；实机型几何平移差分与接近速度一致。
- 真实同状态旧新 reward manager 对照：除 eereach 外，其余 24 项奖励相同；dt=0.01/0.02/0.04、开启/关闭 dt 缩放及 AMP task 系数 0.6 验证通过。
- 双手、躯干和双脚五个部位到位时移动项均归零，球 x=1.49/1.51 不再触发奖励跳变；同一步重复读取、部分 reset、射门结束门控通过。
- 真实 CPU 2 环境×4 步、1 次 PPO/AMP 联合更新：实际收集到正负 eereach，真实 expert sampler 自动绑定，Actor/Critic/AMP 均更新且 loss/参数有限。为隔离方向信号，该 smoke 使用两侧 ±2m 位移、+2m/s 横向初速、0.05m 初始离地、0.01 动作标准差及初始零动作均值；这些仅为测试初态，不是生产训练参数，也不评价扑救能力。

真实同状态探针：目标置于允许点横向范围之外，root_vy=+0.5m/s、ball_x=2m，左右两个环境分别指向 +y/-y 目标：

| 定义 | 左侧目标 raw | 右侧目标 raw |
| --- | ---: | ---: |
| 旧远球对齐 | +0.591259 | +0.591259 |
| 新误差引导 | +1.554080 | −1.338164 |

这是人工几何受控探针，不是有效射门成功率对照。

测试机器记录及逐脚本日志：artifacts/goalkeeper_experiment_d_remaining_error_20261109/regression.json。

## 5. 冻结 model_6000 的六类镜像回放

checkpoint：logs/rsl_rl/k1_goalkeeper_amp/2026-11-09_13-59-08_amp_experiment_b_turning/model_6000.pt。

CPU，seed42，0/1、2/3、4/5 三对镜像来球，确定性 Actor，最多 4 秒或到首次终止，共 830 个控制 transition。Actor、AMP 及归一化统计被冻结，前后 state_dict 一致。配对初始机器人状态一致，初始 Actor 观测仅球 y 镜像。

| region | 首次移动 | 累计 eereach 混合贡献 | active 中移动项为负的帧数 | goal / save / unresolved |
| --- | --- | ---: | ---: | --- |
| 0 左手 | 右 | +1.4411 | 0 / 19 | 1 / 0 / 0 |
| 1 右手 | 右 | +1.4338 | 0 / 18 | 0 / 1 / 0 |
| 2 左高球 | 右 | +2.7386 | 0 / 22 | 1 / 0 / 0 |
| 3 右高球 | 右 | +2.3572 | 0 / 22 | 0 / 1 / 0 |
| 4 左滚球 | 右 | −2.4557 | 59 / 85 | 0 / 0 / 1 |
| 5 右滚球 | 右 | +3.5386 | 18 / 71 | 0 / 0 / 1 |

两次滚球均倾斜终止，未决不是扑救成功。左手/高球仍可能由手部接近目标而获得正收益，不能把根部朝右与“所有阻挡点均远离目标”等同。左滚球的负移动反馈及累计负 eereach 证明新定义已实际生效。

六次仍固定右起步是旧权重的行为；本轮没有训练新长期策略，不能宣称已学会向左、连续侧步或提高最终扑救率。这批结果也不是旧新奖励训练后的因果对照。

原始 results.json、6 个逐步 CSV 与 3 张配对图在 artifacts/goalkeeper_experiment_d_remaining_error_20261109/frozen_model_6000/。

复现冻结回放（输出目录须为新目录）：

```bash
MPLCONFIGDIR=/tmp/booster-mpl OMP_NUM_THREADS=1 \
.venv/bin/python -m booster_mjlab.scripts.diagnose_goalkeeper_policy \
  --checkpoint logs/rsl_rl/k1_goalkeeper_amp/2026-11-09_13-59-08_amp_experiment_b_turning/model_6000.pt \
  --output-dir artifacts/goalkeeper_remaining_error_repeat \
  --seeds 42 --left-regions 0 2 4 --max-seconds 4
```

## 6. 后续训练与限制

### 6.1 起点选择补充：已有更新的 warm-start 分支

用户询问续训起点后，核对到更新的 checkpoint：2026-11-09_15-45-37_amp_experiment_b_moving/model_500.pt。agent.yaml 显示它从实验 A 的 model_5500 warm start，重新计数并训练 500 次，因此 model_500 不代表只从随机初始化训练过 500 次。该分支在新误差引导加入前启动，保存的 env.yaml 不含本轮三个移动参数。

使用本报告相同的新奖励、seed42、三对镜像球、4 秒观察窗冻结复测，与原 model_6000 对照：

| checkpoint | save | goal | unresolved | 倾斜终止 | 固定右起步 |
| --- | ---: | ---: | ---: | ---: | ---: |
| turning/model_6000 | 2/6 | 2/6 | 2/6 | 2/6 | 6/6 |
| moving/model_500 | 3/6 | 2/6 | 1/6 | 0/6 | 6/6 |

据此，**当前建议优先从 moving/model_500 完整 resume**，保留该分支已经形成的跨步和支撑能力，再检验新方向反馈。它仍未解决固定向右的问题。六次单 seed 回放仅支持选择实际可用起点，不能证明总体性能最优。

另用真实双环境实际调用 runner.load()，在本轮代码下完整恢复成功：iteration=500、total_timesteps=3072000、优化器状态非空，恢复学习率为 1.5e-5（继续按原 adaptive 策略调整）。本次只读加载与冻结评估未训练或覆盖 checkpoint。

比较结果、复测 CSV/图和完整恢复日志在 artifacts/goalkeeper_checkpoint_selection_20261109/，汇总为 comparison.json。

### 6.2 建议续训命令

从 moving/model_500 完整恢复，在独立日志目录新增 500 次更新，输出本分支 model_1000；本轮未启动此训练：

```bash
uv run --no-sync train Mjlab-Goalkeeper-AMP-Flat-Booster-K1 \
  --env.scene.num-envs 256 \
  --agent.resume True \
  --agent.warm-start False \
  --agent.load-run 2026-11-09_15-45-37_amp_experiment_b_moving \
  --agent.load-checkpoint model_500.pt \
  --agent.max-iterations 500 \
  --agent.run-name amp_experiment_d_remaining_error
```

固定初始 checkpoint、学习率、环境数和更新量，续训后重复相同镜像来球并增加独立 seed。重点检查目标距离随时间、首次有效位移方向、到位后的过冲/修正、实际 save/goal/fall/unresolved，不能只看 eereach。若要单独归因新引导，需保留修改前代码做等量旧奖励训练对照。

当前最近部位距离仍使用 site/body 原点，是粗略几何代理，并非球与碰撞面的精确可达范围。0.2/0.3m 与速度项系数是待训练评估的初始尺度；手部摆动也可产生正接近速度，未强制躯干移动。限幅和直立乘子下的瞬时奖励不保证多步轨迹无循环获益，更不保证最优步态；应结合净距离变化和实际挡球结果评估。

docs/ 和 artifacts/ 被当前 Git 忽略，报告与证据已本地保存；本轮未暂存、提交或推送。仓库原有未提交修改保留。

## 7. 续训完成后的日志与冻结复测（2026-11-09）

随后出现的新训练目录为 2026-11-09_20-13-14_amp_experiment_d_remaining_error，实际从 moving/model_500 完整 resume，新增 500 次更新，保存 model_1000。env.yaml 明确记录 movement_weight=3、movement_fade_distance=0.3、movement_speed_limit=1；本节复核的是这次实际续训结果。

### 7.1 训练量口径

- 当前 warm-start 分支累计 1000 次更新、6144000 条 transition；新误差奖励只训练了最后 500 次、3072000 条 transition。
- 当前 Actor 的已核实沿袭路径为：v4_5000 的 5000 次 → 实验 A 新增 500 次 → moving warm start 新增 500 次 → 实验 D 新增 500 次。因此约有 6500 次策略更新、39936000 条采样的经验沿袭；turning/model_6000 是另一分支，不能再额外加进来。不同阶段的奖励及优化状态不完全一致，这不是同一训练目标下的连续 6500 次更新。
- 实际读取原项目公开 goalkeeper.pt，内部 iter=25600。本地文件 Git blob SHA e148b9c23a1e154b8d0b439d54d781ffae8715ad，与在线公开文件一致。README 写的是约 20k episodes，不能直接当作更新次数；配置中的 max_iterations=200000 是上限，也不代表公开 checkpoint 已训练 20 万次。
- 我们每次采样 256×24=6144 条；原项目默认 6144×100=614400 条，是 100 倍。若其 checkpoint 使用这些默认值，25600 次对应约 157.29 亿条，我们沿袭样本约 3993.6 万条，估计相差约 394 倍。原 checkpoint 实际并行环境数与完整训练配置未提供，因此此处为按公开默认值推算，不能当作必须补齐的训练预算。

### 7.2 Loss 与实际表现

下表从最新实验 D 的 TensorBoard 直接提取；前/后窗口都位于新奖励下，不跨旧新奖励比较回报。

| 指标 | 第 501～550 次均值 | 第 951～1000 次均值 | 最后一次 |
| --- | ---: | ---: | ---: |
| Loss/value | 1.8645 | 1.8234 | 1.4391 |
| Loss/surrogate | −0.02110 | −0.02270 | −0.01895 |
| Loss/amp | 7.4014 | 2.1371 | 2.0547 |
| PPO KL | 0.01377 | 0.01380 | 0.01395 |
| PPO clip fraction | 20.47% | 20.06% | 18.30% |
| 平均回合混合回报 | −0.2967 | −5.9277 | −5.9852 |

AMP loss 是六个判别器的分类损失及梯度惩罚之和。其下降表明判别器优化有进展，不能等价为策略动作更像示范或扑救更好。PPO surrogate 也不是错误率，不以零为通用收敛终点。原项目未提供可对应比较的 loss 曲线，无法据此计算“还剩多少 loss 可降”。

对六类日志求和得到的训练回合指标，前 50 次更新平均 save≈28.95%、倾斜≈13.33%；最后 50 次为 save≈25.31%、倾斜≈32.18%。最后 100 次约为 save=25.75%、goal=49.09%、倾斜=28.69%、unresolved=19.48%。这些按日志窗口平均，并非对全体已结束回合加权的独立评估成功率；各类内比例还需除以 coverage。

确定性冻结复测继续使用相同 seed42、六类镜像球、至终止或 4 秒：

| checkpoint | save | goal | unresolved | 倾斜终止 | 首次横移方向 |
| --- | ---: | ---: | ---: | ---: | --- |
| moving/model_500 | 3/6 | 2/6 | 1/6 | 0/6 | 6 次右 |
| D/model_1000 | 0/6 | 3/6 | 3/6 | 2/6 | 4 次右、2 次未达 3cm 判据 |

模型和归一化统计全程冻结。这是同一初始条件的小样本回放，不能给出总体性能置信区间，但与训练日志中倾斜增多的方向一致。最新模型没有显示学会左起步，较小横移也可能只是减少动作，不能算作修复方向。

### 7.3 当前判断

采样量确实明显低于原项目默认规模，但本轮新引导训练尚未达到预期，loss 下降伴随稳定性和小样本扑救结果退步。当前不应仅以“还没训够”解释问题，也不应直接按原项目预算扩大同一训练。保留 moving/model_500 作为已验证的比较基线，下一步优先审查新移动项对手脚快速接近、支撑稳定和任务/AMP 收益竞争的影响，并扩大独立来球评估；具体权重或采样修改需单独消融验证。本次分析未更改训练实现、未启动新的长训练，也未替换已有 checkpoint。

证据：artifacts/goalkeeper_training_status_20261109/ 中的 tensorboard_summary.json、training_budget.json、training_curves.png、frozen_comparison.json 及 frozen_model_1000/ 的逐步 CSV、图和原始结果。
