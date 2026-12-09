# 实验 E：拦截时机对齐与身体/手部引导分离

日期：2026-11-09。

## 1. 请求、依据和范围

用户授权修改两项：让提前经过目标的动作不足以替代球到达时的有效覆盖，近球时修正拦截目标；审查原有速度项，将身体移位与手部接近分开，并测试、记录。

此前冻结回放已复现：左侧中球 0.12s 时距目标仅 4.2cm，球在 0.384s 到达时手已离开；部分高球出现提前抬高、球来时快速回落。实验 D 的正向速度项来自最近阻挡点，因此快速挥手也能获得运动加成。本轮处理这些反馈机制。

本轮改动：eereach、success，以及新增独立 body_intercept。AMP、接触/最终 save 判据、stopball、失球代价、朝向/转速代价、来球分布、物理参数、观测、action 和网络结构保持原实现。未加入跳跃课程或统一手高限制。

## 2. 固定平面与近球弹道修正

原始 target_position_e 保持不可变，尤其 x 拦截平面不随当前球移动。设场地坐标球位置 b、速度 v、原目标 t₀：

```text
tau = (b.x - t₀.x) / (-v.x)
active requires v.x < -1e-6 and b.x > t₀.x
```

仅在 tau<near_prediction_s=0.2s 时混入当前弹道到固定平面的预测：

```text
t_pred = b + v*tau + 0.5*g*tau²
t_pred.x = t₀.x
rolling shots: t_pred.z = t₀.z
alpha = clip(1 - tau/0.2, 0, 1)
t = t₀ + alpha * clip(t_pred - t₀, -0.2m, +0.2m)
```

gravity 读取实际 env.cfg.sim.mujoco.gravity。远球不使用长时预测；实现中预测时长上限为 0.2s，防止很慢或非法速度产生无限外推。滚地球保持目标地面高度，不按自由落体预测地面以下的位置。

修正逐轴限幅，不是总向量长度限幅。该预测不模拟未来碰撞、空气阻力或滚动摩擦，属于近球修正；不是高精度轨迹求解器。所有位置减去 env_origins，速度仍在与世界轴平行的场地坐标系中使用。

eereach、success 和 body_intercept 共用目标计算及有效阶段。出射、越过原固定拦截面、stop_flag、速度代理成功或 shot_resolved 后关闭，不让接近目标收益在球已经经过后继续累计。原最终 save/goal 状态机未修改；几何到位仍不代表真实扑救。

## 3. 到达时间权重与稳定覆盖

允许点仍为双手 site、Trunk 和双脚 body 原点；d 为到修正目标的最近三维距离。v_point 为最近点的世界速度模长，精确等距时采用其中最小速度：已有静止阻挡点到位，不应因另一个点高速扫过而失去其覆盖收益。

```text
u_time = clip(1 - tau/0.2s, 0, 1)
w_time = 0.2 + 0.8*u_time²
close = clip(1 - d/0.2m, 0, 1)
speed_cost = |v_point|² / (|v_point|² + (1m/s)²)
settling = 1 - 0.5*u_time*close*speed_cost

p = sigmoid(5*(0.2 - d))
r_eereach = active * upright * w_time * settling * p
r_success = active * w_time * settling * 1[d < 0.15m]
```

远处保留 0.2 倍准备收益，防止只在最后一瞬才有学习信号；到达前最后 0.2s 逐渐提高重要性。相同到位位置下，静止或低速覆盖比高速扫过收益更高。settling 是有界的正奖励折扣，不是全回合手部速度惩罚；离目标较远时不阻碍快速伸手，也不锁定手部高度。

success 不再沿用速度代理成功后从 1 翻到 2 的倍率：当前到位项在代理成功时已关闭，真正扑救结果继续由独立状态机统计。旧 target_success_reward 纯函数保留用于历史公式回归；生产 adapter 使用上述新定义。

无需前一帧缓存或新的到位锁存。提前接近后离开，不能把曾经到位的历史当作到达时覆盖。连续保持会在接近时窗内逐步得到收益，但本轮没有保证最短持续保持时长，也不宣称它是严格势函数或已消除所有奖励投机。

独立手算例子，d=0.1m、直立、有效来球：

| 状态 | w_time | settling | 原始 eereach | 原始 success |
| --- | ---: | ---: | ---: | ---: |
| tau≥0.2s，静止 | 0.2 | 1 | 0.124492 | 0.2 |
| tau→0，静止 | 1 | 1 | 0.622459 | 1 |
| tau→0，点速度 3m/s | 1 | 0.775 | 0.482406 | 0.775 |

tau=0 这一行表示平面前的数学极限；实际正好到平面或已越过时 active 关闭。

## 4. 独立身体移位项

生产路径删除最近手/脚接近速度的正向运动加成，新增 body_intercept，只读取真实 root 横向位移和世界 y 速度：

```text
e = t.y - root.y
excess = max(|e| - 0.3m, 0)
g_body = clip(excess/0.3m, 0, 1)
g_blocker = clip((d - 0.2m)/0.3m, 0, 1)
r_body = active * upright * 0.5 * g_body * g_blocker
         * clip(sign(e)*root_vy, -1m/s, +1m/s)
```

- 正确方向横移为正，反方向为负；越过目标后按当前误差反向。
- root 没有横移时，挥手无法凭手速获得身体移动收益。
- 任一允许部位在 0.2m 内，身体引导为零；横向目标在 root 周围 ±0.3m 走廊内也不强迫身体移动。
- 此项只引导横移，不额外奖励竖直速度、不指定哪只脚迈步。

±0.3m 走廊是初始近场近似，不是经过动力学验证的全姿态手臂可达集合。根部动起来也不等于已形成理想步态。

独立 raw 上限为 ±0.5，weight=10。默认 dt=0.02s、task 系数 0.6 时，其单步混合贡献上限为 ±0.06。root_vy=±0.5m/s、两门控均为 1 时为 ±0.03。旧最近阻挡点速度项系数为 3，最大对应 ±0.36；新系数 0.5 是保守初值，不能把六倍系数缩小解释成六倍行为改善，因为输入量和门控也已改变。

## 5. 配置、接口与日志

新增 mdp/interception.py，包含 InterceptionCfg、短时预测、覆盖折扣和 root 横移纯函数。配置在 env_cfgs.py 中生成一次，分别复制给三个 reward term，随 env.yaml 保存。

| guidance 参数 | 默认值 |
| --- | ---: |
| arrival_window_s | 0.2 |
| preparation_weight | 0.2 |
| near_prediction_s | 0.2 |
| prediction_limit_m | 0.2 |
| settling_weight | 0.5 |
| settling_speed_m_s | 1.0 |

时窗和速度标度要求有限且为正；概率型权重限定 [0,1]；修正限幅有限且非负。body_intercept 另有 lateral_reach=0.3、movement_weight=0.5、fade_distance=0.3、speed_limit=1.0、reach_threshold=0.2。

eereach/success/body_intercept 权重为 10/5/10，均为普通 reward rate，manager 按 dt 缩放一次，再进入原 AMP 混合。原始 eereach∈[0,0.731059]、success∈[0,1]、body_intercept∈[-0.5,0.5]。

新训练日志自动包含 Episode_Reward/body_intercept。冻结诊断新增 reach_time_to_plane、reach_time_weight、reach_settling、corrected_target_y/z、body_movement_raw；reach_movement_raw 在新路径为 0，表示没有正向手速加成。诊断保留名义目标的手部时机字段，同时记录修正后的奖励目标，二者不可混淆。

Actor/Critic/AMP 输入仍为 92/95/22、action=22，旧 checkpoint 结构兼容。实际短对照完整恢复 moving/model_500 的 Actor/Critic/AMP/优化器并训练成功。改变任务回报后 Critic 需重新适应，旧新 loss 和 return 不能直接当作同一标尺。

ee_reach_from_env 的原 movement_* 参数已从生产配置移除，改为 guidance；自定义直接调用需更新。旧速度纯函数保留供历史回归和隔离对照使用，不再被生产 eereach 调用。

## 6. 测试结果

48/48 脚本通过：24 个 AMP 回归及 24 个任务/环境脚本。改动后又单独通过真实近球目标偏移与固定平面断言。Ruff 与 git diff --check 通过。

- 独立手算：准备/临近到达权重、相同几何的扫过/静止收益、提前经过与保持的积分比较。
- 预测：真实重力、滚动/弹道差异、远近连续混合、限幅、镜像、原目标不变、零速/出射/越面/非有限输入关闭。
- 身体：正确/反向/越过目标后的符号、近场走廊、任意部位到位关闭、root 静止时零移动收益及权重 0 消融。
- 真实双 K1：非零环境原点、8rad/s 肩部运动不能替代 root 横移；近球同一姿态快速扫动的覆盖收益更低；当前弹道修正确实偏移目标，但不移动原平面、不误关 active。
- eereach/success 共用阻挡部位及目标；重复读取、部分 reset、成功后/射门结束门控和非法配置检查通过。
- dt=0.01/0.02/0.04、任务混合系数 0.6 验证通过。
- 真实 PPO/AMP 联合更新，正负 root 引导确实进入训练，真实 expert sampler 接入，参数/loss 有限。

机器结果与逐脚本日志：artifacts/goalkeeper_timed_body_20261109/regression.json。

## 7. 三组短训练对照与限制

共同起点：2026-11-09_15-45-37_amp_experiment_b_moving/model_500.pt，完整 resume，seed42，CPU，8 环境×24 步×10 次更新，每组 1920 条新 transition，合计 5760 条。初始 Actor/Critic/AMP state、观测和来球逐项一致；学习率恢复为 1.5e-5，保留原 adaptive 策略、5 epochs/4 minibatches。各组约 20 秒训练时间，并行执行。

| 组 | 定义 | 最后 value loss | 最后 surrogate | 最后 AMP loss |
| --- | --- | ---: | ---: | ---: |
| baseline | 修改前完整旧奖励，最近点速度系数 3 | 0.2427 | −0.07476 | 6.9110 |
| timing_only | 新时间/近球目标/覆盖折扣，保留经同样折扣的旧点速度项 | 0.2907 | −0.07648 | 7.1027 |
| timed_body | 完整新实现，移除正向手速、独立 root 系数 0.5 | 0.4437 | −0.07983 | 6.9887 |

三组均完成更新、保存各自 model_510，Actor/Critic/AMP 指纹变化，loss 有限。这些值仅验证不同定义的回报都能被优化；不能按 value loss 最小来选择奖励方案。

随后每组进行 seed42 六类镜像球冻结回放，共 18 次，每次至终止或最多 2 秒，统一使用当前环境，模型与归一化统计不变：

| 组 | 窗口内已满足 save | goal | unresolved | 倾斜终止 |
| --- | ---: | ---: | ---: | ---: |
| baseline | 0/6 | 2/6 | 4/6 | 0/6 |
| timing_only | 0/6 | 2/6 | 4/6 | 0/6 |
| timed_body | 0/6 | 3/6 | 3/6 | 1/6 |

2 秒窗口较短，未决不是失败或成功的自动判定。完整修改组出现一次倾斜，尚未显示性能提升；固定向右、提前离位的动作仍存在。单 seed、每组 10 次/1920 条采样非常小，不能据此建立总体优劣或最优系数结论，也不能归因某一项必然导致跌倒。0.5 当前只是保守且通过公式/接入测试的初值。

**本轮已完成两项实现和测试，但没有达到“已证明适合直接长训”的证据标准。** 长训前仍应做更有代表性的独立 seed 与中等预算对照，尤其关注完整新方案的稳定性。不要把测试通过或新 loss 数值当作动作改善的证明。

原奖励快照保存自 commit 7d6b92ee49d6a97337ffd94288a6daee934583db，并记录 SHA256；对照脚本、配置、所有 loss、checkpoint 和冻结回放位于同一 artifact 目录。原始训练 checkpoint 未被覆盖。

## 8. 复现与交付文件

公式/真实接入：

```bash
MPLCONFIGDIR=/tmp/booster-mpl OMP_NUM_THREADS=1 \
.venv/bin/python tests/test_goalkeeper_timed_interception.py
MPLCONFIGDIR=/tmp/booster-mpl OMP_NUM_THREADS=1 \
.venv/bin/python tests/test_goalkeeper_movement_env.py
```

短对照脚本为 artifacts/goalkeeper_timed_body_20261109/run_short_comparison.py，--mode 接受 baseline、timing_only、timed_body。它依赖同目录的 baseline_rewards.py 历史快照，输出目录存在时拒绝覆盖。指定新输出根目录即可复现，例如：

```bash
MPLCONFIGDIR=/tmp/booster-mpl OMP_NUM_THREADS=1 \
.venv/bin/python artifacts/goalkeeper_timed_body_20261109/run_short_comparison.py \
  --mode timed_body --iterations 10 \
  --output-root artifacts/goalkeeper_timed_body_repeat
```

主要生产变更为 mdp/interception.py、mdp/rewards.py、config/k1/env_cfgs.py；诊断脚本和相应测试已同步更新。docs/ 与 artifacts/ 被当前 Git 忽略，已本地保存，未暂存/提交/推送。
