# 长训定期评估与最佳 checkpoint

日期：2026-11-09。对应用户要求：固定六类来球和独立 seed 的冻结评估，记录真实扑救、失球、跌倒、接触和到达时手部误差，按结果保存最佳模型。

## 默认行为

Goalkeeper AMP 正式配置默认启用；其他 categorical AMP 配置默认关闭。每完成 500 次 PPO 更新评估一次，开始训练及本次 learn() 结束时额外评估，同一次更新不重复评估。500 指完整 PPO/AMP 更新，不是环境 step 或 transition。

| 参数 | 默认值 |
| --- | --- |
| agent.evaluation.interval | 500；0 关闭 |
| validation-seeds | 100–119 |
| holdout-seeds | 10000–10019 |
| num-envs | 60，独立评估环境并行数 |
| max-seconds | 每球最多 6s，包含射门后的恢复 |
| evaluate-at-start / evaluate-at-end | True / True |

每个 seed 覆盖左手、右手、左跳、右跳、左侧步、右侧步各一球。验证集 120 球，独立检查集 120 球；每组每类 20 球，一次共 240 球。默认对称场景用三种左侧球的严格镜像构造右侧球，减少左右难度差异；自定义左右不对称范围或滚动概率时，分别按六类原配置采样。训练中的 fixed_motion_id 不限制评估类别。

独立检查集只报告，不参与最佳模型选择。长期反复查看、再据此改参数仍会造成对检查集的适应，因此这不是永不接触的最终测试集；正式比较还应另留新 seed。

评估复制当前训练环境的实际配置，包括最新奖励、物理、动作、初态和观测参数，只替换来球 reset 为保存的固定列表，并关闭自动 reset。不会额外改变训练奖励或加入跳跃课程。

只有带 log_dir 且未 disable_logs 的训练才启用自动评估。log_dir=None 的既有推理、诊断和无日志短测试不会自动创建评估环境。

## 结果判定与选择顺序

save 直接读取现有 GoalkeeperOutcomeState：实际接触后成功解围，或在安全位置满足速度/保持时长的停球；不以 reward、手到目标、速度代理成功或单次接触代替真实扑救。结束时重新读取结果，后续失球会使此前停球失效。

safe_save = save 且该球观察窗内未跌倒。跌倒读取实际配置的 excessive_body_tilt 参数，默认 60°。评估记录终止、超时和观察窗截断；提前跌倒或没有确认结果的球不会当作成功。miss 表示已经 resolved 但没有 save（包含失球），unresolved 表示既未 resolved 也未 save；这些列不是全部互斥的结果桶。

验证集上采用以下顺序的字典序，而不是未经标定的加权和：

1. 六类宏平均 safe_save_rate 更高；
2. 最差类别 safe_save_rate 更高；
3. 宏平均 fall_rate 更低；
4. 宏平均 goal_rate 更低；
5. 宏平均 unresolved_rate 更低；
6. 到达时误差更低，中/高球用最近一只手，低球用最近允许阻挡部位。

完全同分保留先前最佳。接触率只报告，不因乱挥手碰球直接提高排名。优先选择 safe_save 可避免“扑到了但随即倒地”的策略仅凭 save 数量获选；这也意味着结果相同时跌倒比失球有更高的比较优先级。需要不同部署取舍时，应明确修改选择规则并重建评估协议。

## 到达时手部误差

每球记录第一次向内穿过原 intercept_x 固定平面的实际位置；在相邻控制帧之间插值球和阻挡点位置。若此前先观察到真实机器人接触，则在该接触控制帧取样，避免成功提前拦截后因球不再过面而缺失。

arrival 内包括参考事件/时间、按类别同侧手的三维误差向量和距离、该手速度、最近任一手距离、最近任一合法阻挡点距离。允许点为双手 site、Trunk 和双脚 body 原点。选择只用最近手/阻挡点，不强制某只手完成扑救。

这些是控制频率（默认 50Hz）的几何诊断：接触时间不声称精确到物理子步，body 原点也不是实际接触表面的最近点距离。没有观测到过面/接触的 arrival 显式为 null，覆盖率单独记录；用于汇总/选择的误差封顶 2m，缺失也按 2m，避免提前跌倒造成缺失后反而获得更低平均误差。原始逐球距离不封顶，仍可复核。

## 文件、日志和续训

训练目录新增：

```text
model_best.pt
evaluation/iteration_00000500.json
evaluation/iteration_00001000.json
...
```

JSON 包含原始固定来球列表、seed、环境配置摘要、协议 SHA256、逐球结果、七组汇总（六类和宏平均）、选择分数、是否获选和耗时。TensorBoard 写入 Evaluation/validation/...、Evaluation/holdout/...、best_iteration 和 elapsed_seconds；评估横轴使用已完成的更新数。

model_best.pt 使用现有原子保存流程，包含完整 Actor/Critic/AMP、共享归一化、Adam、更新计数和评估选择状态，能完整 resume。原 model_N.pt 定期/结束保存照常保留。默认 load_checkpoint 已收紧为 model_[0-9]+\.pt$，自动续训选择最新数字 checkpoint；想回到最佳模型时显式指定 model_best.pt。

同一输出目录完整 resume 时恢复选择状态，并以实际 model_best.pt 的元数据为准，避免较旧数字 checkpoint 中的旧记录覆盖较新的最佳。评估协议改变后重建比较基线；新输出目录、warm start 或 actor-only load 不继承旧最佳分数，保证新目录有可用的本地最佳文件。旧 checkpoint 没有评估元数据也可继续训练，并在开始时建立基线。

评估按配置重建策略并复制完整 state_dict，eval() 和推理模式只作用于副本。独立仿真在完成/异常时关闭；所有 terminal 结果先读取，再仅 reset 已结束的 lane，后续填充回合不进入该球记录。最后不足一个并行批次的填充球也不计数。

评估前后恢复 Python、NumPy、Torch CPU/已初始化 CUDA RNG，以及 mjlab seed 修改的 PYTHONHASHSEED。训练环境、rollout、AMP 历史和训练网络模式不切换。CPU 测试验证精确重复与开启/关闭评估后的参数逐位一致；MuJoCo Warp 的 GPU 物理不作跨设备逐位一致保证。

评估发生在空 rollout 边界。JSON 与模型各自原子写入；最佳 checkpoint 写入失败不覆盖已有模型，并回滚内存选择状态。评估错误会保存当前已完成更新的普通 checkpoint 后抛出，避免悄悄停评仍继续长训。JSON 与 checkpoint 不构成跨文件事务，发生写入错误时应以实际 model_best.pt 的元数据为准。

## 使用

沿用原长训命令即可启用默认值。新增参数示例：

```bash
uv run train Mjlab-Goalkeeper-AMP-Flat-Booster-K1 \
  --agent.evaluation.interval 500 \
  --agent.evaluation.num-envs 60 \
  --agent.evaluation.max-seconds 6
```

关闭：--agent.evaluation.interval 0。调整评估频率不改变协议；来球 seed、并行批次、时限或环境配置改变会改变签名并重新比较。独立环境需要额外显存，num-envs 可按机器容量降低；运行耗时另行记录，不混入 PPO 学习耗时。

## 验证与证据

机器证据目录：artifacts/goalkeeper_periodic_evaluation_20261109/。

- 51 个回归脚本通过，结果见 regression.json 与逐脚本日志。包括原 48 个回归和三个新增评估脚本。
- 真实 PPO/AMP 五次更新，对比关闭/开启伪评估的 Actor、Critic、AMP 和归一化 state_dict、环境状态、Torch RNG，逐位一致；评估刻意扰动 RNG 和副本参数，以发现隔离失败。
- 检查开始/周期/结束去重、实际最佳早于最终迭代、同分不覆盖、完整/旧版本 resume、新目录、warm start、协议变化、旧数字 checkpoint 与新最佳并存、失败保护以及自动 checkpoint 匹配。
- 独立手算过面插值和提前接触，缺失误差惩罚、终止 lane 不再更新、接触但失球不成功、扑救且跌倒不计 safe_save；固定 seed、严格镜像、默认每类 20 球和非对称自定义范围检查通过。
- 真实 K1 的 4-lane 分批/尾批填充，用两组各六球重复评估，结果相同；训练环境位置、关节、观测、目标和 RNG 不变。
- 已有 moving/model_500 checkpoint 的真实联合更新及开始/结束两次六秒评估，见 checkpoint_smoke_summary.json 和 checkpoint_smoke_final/。该小预算仅验证接入与保存，不用于声称训练效果提升或比较最终能力。

代码入口：amp/runners/periodic_evaluation.py、tasks/goalkeeper/evaluation.py、tasks/goalkeeper/config/k1/rl_cfg.py。没有启动长期训练。
