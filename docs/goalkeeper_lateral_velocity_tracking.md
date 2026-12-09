# 横移目标速度跟踪实验

日期：2026-11-12。用户批准实现、测试与记录。未启动长期训练，未修改已有 checkpoint。

## 修改前提

本次开始时生产配置的 movement_weight 已由用户改为 2.0，本次保留；不是恢复到历史的 0.5。仅替换 body_intercept 的公式，保留失球 -2、倒地 -5、其他奖励、观测、控制与来球分布。

旧公式按方向速度加分，到位后把奖励门控关掉。新公式先生成有界目标速度，再计算相对静止的跟踪改善量。到位时目标速度归零，但有效拦截阶段内仍评价减速。

## 公式与参数

全部位置与速度使用场地坐标的 y 分量（场地轴与世界轴平行，位置减去 env_origins）。

```text
error = target_y - root_y
remaining = sign(error) * max(abs(error) - lateral_reach, 0)
coverage = clip((nearest_blocker_distance - reach_threshold) / fade_distance, 0, 1)
command = clip(position_gain * remaining, -max_speed, max_speed) * coverage
tracking = exp(-((root_vy - command) / velocity_std)^2)
standing = exp(-(command / velocity_std)^2)
raw = movement_weight * (tracking - standing)
reward = active * upright * raw
```

| 参数 | 值 |
| --- | ---: |
| lateral_reach | 0.30 m，沿用 |
| reach_threshold | 0.05 m，沿用 |
| fade_distance | 0.30 m，沿用 |
| movement_weight | 2.0，保留本次开始时磁盘值 |
| position_gain | 1.0 s^-1 |
| max_speed | 0.30 m/s |
| velocity_std | 0.20 m/s |
| RewardTerm weight | 10，沿用 |

停止目标有两个来源：进入根部横向容许范围，或最近阻挡点进入5cm范围；接近阻挡范围时目标速度渐减。覆盖系数不再直接乘到整个奖励上。速度不是越大越好，超速会失分。

upright 继续沿用 `1-clamp(gx²+gy²,0,1)`。它也会减弱倾斜时的负速度反馈，这不是严格稳定性保证；全回合倾斜和倒地项未改。

有效阶段沿用 interception_features：球朝负x运动且在固定拦截平面前、没有stop_flag/success_flag/shot_resolved，相关状态有限。阶段关闭后速度奖励为零，由原恢复奖励接管。无额外历史缓存。空中球与滚球共享公式；已有近球预测仍分别处理弹道与地面高度。

30cm不是已校准的手脚可达范围。近侧低球可能仍被判为无需横移，这个已知限制留给独立实验；本次优先测试远侧横移。目标速度只用于训练奖励，未提供给Actor，因此仍需从球历史观测学习动作。

## 尺度

原始跟踪改善量在 [-2,2] 内，不包含dt。RewardManager乘weight=10和dt，再乘任务混合系数0.6。dt=.02时，单步绝对混合贡献不超过.24。

满覆盖系数、目标速度.3、实际.3、完全直立时：raw=2*(1-exp(-2.25))≈1.7892；单步混合≈.2147。实际静止时恰为0；目标0而实际.2时 raw=2*(exp(-1)-1)≈-1.2642，混合≈-.1517。

即使movement_weight保留2，公式改变也改变实际奖励分布，不能声称与旧公式等尺度；这些是待验证初始参数。宽度过宽会削弱静止与移动的区分，过窄会令大误差区信号很弱。

## 文件

- mdp/interception.py：新增 lateral_velocity_command、lateral_velocity_tracking_reward。旧 body_lateral_progress 保留作历史回归，不再用于正式body_intercept。
- mdp/rewards.py：body_intercept_from_env改用新纯函数，保留active/upright。
- config/k1/env_cfgs.py：显式存储新增参数，删除旧speed_limit参数。
- scripts/diagnose_goalkeeper_policy.py：新增body_velocity_command_y和body_velocity_tracking_error逐帧列；应结合reach_active阅读，阶段关闭时计算出的几何命令不是有效指令。
- 新增两个测试，调整真实更新测试的注入速度从2m/s改为.3m/s，避免把超速错误地当作正例。

## 验证

以下6个脚本全部通过：

1. test_goalkeeper_lateral_velocity_tracking.py：独立手算、左右镜像、限速、静止基线、反向/超速、到位制动、非法输入与参数。
2. test_goalkeeper_lateral_velocity_tracking_env.py：真实双K1空中/滚球同几何同奖励，根部容许范围和部位到位均保留制动；停球代理、已处理、终局、出射、越面关闭；dt与混合、部分reset、真实step；输入92/95/22、动作22不变。
3. test_goalkeeper_movement_env.py：手臂运动不能替代根部速度、近球覆盖、目标预测、manager缩放与reset。
4. test_goalkeeper_movement_training.py：8条真实transition、真实expert采样和一次PPO/AMP联合更新，正负反馈进入训练，参数和loss有限。
5. test_goalkeeper_timed_interception.py：预测、时间与覆盖公式回归，历史进展函数保留。
6. test_goalkeeper_fall_and_movement_env.py：倒地/超时/恢复区分、倒地尺度与自动reset回归。

新增纯函数/测试、配置、诊断脚本、更新测试Ruff通过，git diff --check通过。测试说明计算与接入正确，不证明已学会横移或精准挡球。

日志存放 artifacts/goalkeeper_lateral_velocity_tracking_20261112/。后续应从稳定checkpoint开始受控训练，比较实际方向位移、脚接触与挪动、到球时误差、safe_save和倒地率，避免只比较总回报。没有改网络结构，checkpoint结构兼容，但旧critic需适应新回报。
