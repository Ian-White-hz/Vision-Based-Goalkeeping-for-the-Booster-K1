# Goalkeeper AMP 接口约定草案

日期：2026-11-01
状态：Part B 数据接口仍待共同确认；学习端于 2026-11-04 切换为原项目 AMP 对齐版本，见文末实现说明。

Part A 负责 AMP 学习算法与训练集成，Part B 负责参考数据与环境接口。本文约定双方交换的数据、时间语义、类别含义和 reset 行为，使两个部分可以独立开发后进行联调。函数名称和接口均为拟定方案，不表示已经实现。

## 实现范围

- 使用串联 K1，22 个关节。
- 一个 Actor，六个按动作类别路由的判别器。
- 单帧 AMP 特征只包含绝对关节角，连续两帧构成一个运动样本。
- Actor 和 Critic 的输入保持现有定义，不额外拼入 AMP 特征或真实动作类别。
- 保留普通 PPO 任务，新增独立 AMP 任务。
- 第一版不加入镜像、随机动作变速、并联控制或真实视觉改造。

## 特征与时间约定

`N` 表示并行环境数量，`B` 表示一次 expert 采样的样本数量。

| 项目 | 第一版约定 |
| --- | --- |
| 关节数量 | 22 |
| 关节顺序 | `K1_JOINT_ORDER` |
| 数值含义 | 绝对关节角，不减默认姿态 |
| 单位 | 弧度 `rad` |
| 数据类型 | `torch.float32` |
| 环境单帧形状 | `(N, 22)` |
| 两帧间隔 | `env.step_dt`，当前为 `0.02 s` |
| 窗口顺序 | 旧帧在前，新帧在后 |
| 两帧窗口形状 | `(B, 2, 22)` 或 `(N, 2, 22)` |
| 判别器输入 | Part A 按帧展平为 `(B, 44)` 或 `(N, 44)` |
| 统计归一化 | 由 Part A 统一管理，Part B 输出原始物理量 |

关节顺序的唯一来源为 [k1_constants.py](../src/booster_mjlab/robots/booster_k1/k1_constants.py) 中的 `K1_JOINT_ORDER`。环境端应按关节名称获取并排列数据，不能假定仿真内部顺序一致，也不能仅截取前 22 列。

参考采样与实际运动必须使用相同时间间隔。如果控制周期发生变化，应将新的 `env.step_dt` 传给参考采样器；不能只修改环境频率而继续使用旧的 expert 时间间隔。

## 环境单帧观测接口

Part B 新增独立 observation group，Part A 从下列位置读取当前实际关节角：

```python
obs["amp"]
```

| 属性 | 约定 |
| --- | --- |
| 形状 | `(N, 22)` |
| 类型 | `torch.float32` |
| 设备 | 与环境设备一致 |
| 内容 | 按 `K1_JOINT_ORDER` 排列的实际绝对关节角 |
| 历史 | 不叠加历史，由 Part A 管理 |
| 预处理 | 不减默认姿态，不做统计归一化，不增加观测噪声 |

该组不参与 Actor 或 Critic 的输入拼接。Part A 若将数据转到另一训练设备，应保持特征、标签和 mask 的设备一致。

## 动作类别接口

Part B 提供读取函数，封装环境内部的类别存储方式。Part A 不直接读取 `_full_goal_shots` 等私有属性。

拟定签名如下，仅表示接口，不包含实现：

```python
def get_amp_motion_ids(env) -> torch.Tensor:
    ...
```

返回值为 `(N,)` 的 `torch.int64` 张量，位于环境设备上，取值范围为 `0` 到 `5`。

| motion_id | clip 名称 |
| --- | --- |
| 0 | `lefthand` |
| 1 | `righthand` |
| 2 | `leftjump` |
| 3 | `rightjump` |
| 4 | `leftstep` |
| 5 | `rightstep` |

类别在一个回合内保持不变，reset 时允许重新采样。类别是训练端路由判别器的标签，不额外提供给 Actor，也不从机器人当前姿态反推。

读取函数返回的张量可能引用环境内部缓冲。Part A 如需跨 `env.step()` 保留旧类别，应在 step 前使用 `.clone()` 保存，避免 reset 原地更新标签。

Part B 负责核对类别与机器人前方拦截平面的运动需求是否一致。不能仅凭球门平面的落点，将经过机器人时的高球标成低球或将左右类别错配。

## 参考窗口采样接口

Part B 按 Part A 请求的类别返回参考关节角窗口。拟定签名如下：

```python
def sample(
    motion_ids: torch.Tensor,
    *,
    frame_dt: float,
) -> torch.Tensor:
    ...
```

此函数作为参考采样器的方法使用，即 `sampler.sample(...)`。

| 项目 | 约定 |
| --- | --- |
| 输入类别 | `motion_ids`，形状 `(B,)`，类型 `torch.int64`，取值 `0` 到 `5` |
| 输入间隔 | `frame_dt`，单位秒，必须为有限正数 |
| 输出形状 | `(B, 2, 22)` |
| 输出类型 | `torch.float32` |
| 输出设备 | 采样器配置的训练设备；输入类别应位于同一设备 |
| 行对应关系 | 输出第 `i` 行属于输入 `motion_ids[i]` 的类别 |
| 帧对应关系 | 第 0 帧在时间 `t`，第 1 帧在 `t + frame_dt` |
| 关节定义 | 与环境 `obs["amp"]` 完全一致 |

例如，输入类别 `[0, 3, 3, 5]` 时，输出四个窗口依次来自 `lefthand`、`rightjump`、`rightjump`、`rightstep`。

采样器应满足：

- 从 `artifacts/goalkeeper_k1/serial/` 读取参考 clips，不混入并联版本。
- 在对应 clip 的有效时间范围内随机选择窗口起点。
- 原始 30 FPS 数据按物理时间插值，不能将相邻原始帧直接当作相邻控制步。
- 同一窗口的两帧来自同一 clip，第二帧不能越过末尾；不首尾循环拼接，不用跨文件拼帧补齐。
- 不减默认姿态，不做统计归一化，第一版不启用随机变速或镜像。
- 类别不存在、数据缺失、特征顺序不匹配或 clip 时长不足时，应明确报错，不静默切换其他类别。

采样器同时暴露 `joint_names`，其值应与 `K1_JOINT_ORDER` 一致，供 Part A 在启动时检查。

## 自动 reset 与窗口有效性

环境自动 reset 后，`env.step()` 返回的结束环境观测可能已经属于新回合。第一版不要求提供额外的 terminal AMP observation，而采用以下规则避免跨回合窗口。

1. Part A 在 step 前保存当前类别与必要的关节历史。
2. step 后，Part A 使用 RL wrapper 返回的 `dones`，其中包含终止或截断；将其规范为 `(N,)` 的布尔 mask。
3. 对 `done=False` 的环境，使用 step 前后的关节角构造正常窗口，以 step 前保存的类别计算 AMP 奖励并入库。正常情况下类别应保持不变。
4. 对 `done=True` 的环境，不使用跨 reset 的窗口计算 AMP 奖励，也不放入 AMP Replay；该步 AMP 奖励置零，环境任务奖励和 PPO 终止处理仍正常保留。
5. 使用 reset 后的关节角重新初始化对应环境的历史，其他环境的历史不受影响。
6. 初始化时可以重复首帧填充历史，但不将该填充窗口当作真实运动样本入库；下一次有效 step 产生真实两帧窗口。

reset 后新读取的类别对应新回合。不能把旧回合类别与新回合观测组成的样本交给判别器。

## 奖励与恢复阶段

AMP 奖励由 Part A 在 Runner 中与环境任务奖励组合，Part B 不在环境 reward 字典中再次添加同一项。

Part A 负责组合权重、风格奖励尺度和日志，并与环境的 `scale_rewards_by_dt` 规则保持一致，避免重复乘或漏乘控制周期。

恢复阶段的第一版提案是：保持本回合类别至 reset，在有效的非 done 步继续计算 AMP，不因 `shot_resolved` 自动关闭全部 AMP 奖励。Part B 需先核对参考 clips 是否覆盖预期恢复动作；双方确认后固定此规则。如需阶段 mask，应另行定义它的形状、时刻和生产方，不能仅由一侧隐式改变。

## 职责与修改边界

| 工作项 | 负责部分 |
| --- | --- |
| clip 读取、插值、参考窗口采样及元信息 | Part B |
| 环境单帧 AMP 观测、类别读取、发球与 reset | Part B |
| 环境配置和 AMP task 注册 | Part B，接入 Part A 提供的 Runner 与 RL 配置 |
| 学习端 loader 适配与窗口展平 | Part A |
| 策略历史、本轮 rollout 内的 AMP 特征/类别/mask 存储 | Part A |
| 判别器归一化、loss、更新和风格奖励 | Part A |
| 总奖励组合、PPO 集成与 checkpoint | Part A |
| reset 语义、恢复阶段规则和联合验收 | Part A 与 Part B 共同确认 |

现有 AMP 构造入口会直接创建通用 `MotionLoader`。Part A 负责学习端的接入适配，Part B 提供约定的采样接口。若确需修改公共 loader，先明确唯一修改负责人，避免两侧同时改变其特征布局。

## 接口验收与确认

接口冻结前共同确认：

- [ ] 接受本文的函数名称、张量形状、类型与设备约定。
- [ ] 关节顺序统一引用 `K1_JOINT_ORDER`，使用绝对弧度值。
- [ ] 六类标签映射固定，回合内类别保持不变。
- [ ] 参考与实际运动间隔统一使用 `env.step_dt`。
- [ ] 接受 done 步排除跨 reset AMP 窗口的第一版规则。
- [ ] 核对参考片段覆盖范围，确认恢复阶段 AMP 规则。
- [ ] 确定新接口所在模块及公共文件的修改负责人。

联合验收至少覆盖：

- 同一机器人姿态通过参考路径和环境路径生成相同的单帧特征。
- 指定类别采样的输出顺序、时间间隔与关节顺序正确。
- 单个环境 reset 时，其他环境历史不变，结束环境不存在跨回合样本。
- 标签不串类，填充窗口不作为真实策略样本入库。
- 仅新增 AMP 组和训练接口，不改变现有 Actor 与 Critic 的输入。

接口冻结后，Part A 可用模拟 expert 和环境数据推进学习端，Part B 可用模拟消费者验证真实输出。特征、类别或时间语义的后续变更需同步更新本约定和两侧测试。

## 学习端实现更新：原项目 AMP 对齐版（2026-11-04）

新的调用流程图：[SVG 图](goalkeeper_amp_source_aligned_flow.svg)，[可编辑 Graphviz 源文件](goalkeeper_amp_source_aligned_flow.dot)。旧架构图和分工图代表之前的设计，不再作为学习更新流程的依据。

**2026-11-08 更新：** 下文的噪声奖励描述代表 `source_noise` 对照模式。
正式 goalkeeper 配置现在显式使用 `amp.reward_mode="direct"`，直接评价实际运动窗口；
奖励模式以外的分类 loss、梯度惩罚、归一化更新、网络、联合 Adam 和混合权重均未改变。

### 实际窗口奖励消融（2026-11-08）

`CategoricalAmpCfg.reward_mode` 有两个值：

- `source_noise`：保留原项目 20 组噪声候选、标准差 0.3、取最优奖励的算法。
  通用配置和 `CategoricalAmpDiscriminator` 构造器仍以此为默认，旧配置字典缺少该字段时也使用此模式。
- `direct`：共享归一化之后直接计算 `max(0, 1 - 0.25 * (D(x) - 1)^2)`，
  输出 `(B,)`。不生成噪声、不取候选最大值、不消耗随机数，也不在奖励预测时更新统计量。
  `booster_k1_goalkeeper_amp_runner_cfg()` 显式启用此模式，原版对齐测试仍验证 `source_noise`。

此改动用于检验“噪声最优选择使静止姿态也获得高风格奖励”的问题，不意味着静止必然得到零分，
也不保证关闭噪声后自动学会跨步。六个类别使用同一奖励公式，region 仍只负责判别器路由。
通用 `Discriminator.predict_reward()` 未修改，其他 AMP 任务不受此开关影响。

`CategoricalAmpDiscriminator.reward_version` 是 Runner checkpoint 签名的来源：
原版为 `least_squares_noise20_sigma0.3`，实际窗口模式为 `least_squares_direct_v1`。
同模式完整 resume 正常；跨模式完整 resume 会在加载模型/优化器前拒绝。
Actor-only 推理和显式 Actor/Critic warm start 仍允许跨模式加载；warm start 不恢复旧判别器、AMP 统计或 Adam。
如需保留旧 D 做跨模式消融，需要另行定义显式迁移流程，不应删除版本检查来静默混用。

测试 `test_goalkeeper_amp_direct_reward.py` 覆盖手算公式、六类路由、单行/空批次、done mask、
无噪声/RNG、共享归一化、原版路径、旧配置兼容、一轮 PPO 更新、保存恢复和跨模式拒绝。

### 四项对齐与设计考量

1. **归一化共享且只做一次。** `CategoricalAmpDiscriminator.amp_normalizer` 是唯一的 `GoalkeeperAmpNormalizer`。六个子判别器不各自持有 normalizer，AMP 奖励和训练共用统计尺度。公式为 `clip((x-mean)/sqrt(var+1e-4), -10, 10)`，统计量使用 float64 buffers，初始 count 为 1e-4。两组输入均使用更新前的同一快照。
2. **只用当前 PPO minibatch。** `CategoricalAmpPPO.configure_amp()` 在 RSL-RL `RolloutStorage.observations` 中注册 `_amp_transition`、`_amp_motion_id`、`_amp_valid`。`record_amp_transition()` 和 `process_env_step()` 将其与相同的策略转移一同保存，因此 `mini_batch_generator()` 的打乱排列天然一致。标签和 AMP 特征不加入 Actor/Critic 的 observation groups。按每类实际有效行数请求 expert，不进行类别均衡重采样。当前轮数据可以随 PPO epochs 重复使用，但更新结束后 clear，不混入上一轮样本。
3. **网络与联合优化。** 默认每个判别器为 `44→512→256→1`，ReLU；第一层使用 PyTorch 默认初始化，后续隐藏层和输出层权重使用 U[-1,1]、bias=0。六个网络从同一个新建原型复制，初值相同但参数存储独立。使用一个 Adam：Actor+Critic 一组，六个 trunk/head 各一组，共 13 组；trunk weight decay=1e-3，head=0.1，Actor/Critic=0。学习率唯一来源为 `algorithm.learning_rate`，自适应 KL 调整同步到全部组。每个 minibatch 把各类均值 AMP loss 相加，再与 PPO loss 相加，只 backward/step 一次。合并裁剪 Actor/Critic 梯度，不裁剪判别器梯度。
4. **奖励按原 Runner 直接混合。** `r=(1-w)*env_reward+w*amp_reward`，不再额外给 AMP 乘 `step_dt`。`env_reward` 是环境已经返回的奖励，不重复缩放或反向除以 dt。该决定用于对齐原版奖励比例，不代表奖励对控制频率自动不变；控制频率改变时仍需重新核对奖励尺度。

**有意保留的源码行为：** 原 HIMPPO 用已经归一化的 policy 特征、再用已经归一化的 expert 特征更新统计量。本版忠实保留；更新发生在整个 minibatch 的 AMP loss 构造完后、联合 backward 前，不是在每类计算前逐个更新。不能将其称为通常的原始特征统计，更不能未经说明改为 raw 输入更新；修正应作为独立消融实验。

“联合优化”不意味着把判别器 loss 对 Actor 反向传播：运动特征来自已执行的仿真并已 detach，判别器 loss 更新 D，Actor 通过混合奖励对应的 PPO 目标学习。共享的是 minibatch 时序、优化器及学习率管理。

### 入口和配置迁移

- Runner：`booster_mjlab.amp.runners.categorical_on_policy_runner.CategoricalAmpOnPolicyRunner`。
- 配置：`CategoricalAmpRunnerCfg`；它默认选择 `CategoricalAmpPpoAlgorithmCfg` 和 `CategoricalAmpPPO`，不要配回普通 `PPO`。
- 外部接口可显式调用 `runner.bind_amp_interfaces(expert_sampler, read_motion_ids)` 绑定，也可由配置在第一次 `learn()` 前自动绑定；采样器必须暴露 `joint_names`，输入输出约定不变。
- 移除了本方案的 `amp.capacity_per_class`、`amp.batch_size`、`amp.learning_rate`。批大小由 PPO rollout 与 `num_mini_batches` 决定；判别器与策略共用 `algorithm.learning_rate`。`hidden_layer_sizes` 可以为单元测试缩小，baseline 使用默认 512/256。
- 旧 `categorical_replay.py` 留作已有独立工具/测试，不再参与本 Runner 的训练。项目其他 velocity AMP / FastSAC 的 Replay 不受影响。
- `CategoricalAmpUpdater` 现在只负责当前 minibatch 的 expert 配对、loss 和统计更新；不再有独立 optimizer、`update_class()` 或 `update_all()`。

### 配置入口与延迟绑定（2026-11-05）

`CategoricalAmpCfg` 的两个可选字段均使用可信的 `模块路径:对象名` 字符串：

- `expert_sampler_factory`：创建 expert sampler 的函数或类。
- `motion_id_reader`：读取当前环境类别的函数。

`utils/interface_loading.py` 的 `resolve_amp_callable()` 只解析并验证可调用对象，不执行该函数。Python 导入仍会执行模块顶层代码，因此不能将不可信来源的字符串作为配置入口。导入失败保留原来的异常类型/调用栈，并添加具体配置字段的说明。

学习端对 **factory 适配层** 约定以下签名，并非要求 Part B 的底层类必须有相同构造函数：

```python
def create_sampler(*, dataset_root: str, device: torch.device):
    # 返回满足 sample()/joint_names 约定的 sampler。
    ...

def read_motion_ids(env) -> torch.Tensor:
    # env 是 env.unwrapped；返回 int64 (N,)，类别为 0～5。
    ...
```

如果真实 sampler 构造方式不同，Part B 可以提供一个薄 factory 包装；`frame_dt` 仍由训练时的 `sample(..., frame_dt=env.step_dt)` 传入，不在 factory 中固定控制周期。`dataset_root` 直接来自配置，相对路径按训练进程的工作目录解释。

`CategoricalAmpOnPolicyRunner._ensure_amp_interfaces()` 只在 `learn()` 开始前调用，规则如下：

1. sampler 和 reader 已显式绑定时直接复用，优先于配置，不覆盖现有对象。
2. 只绑定一项属于不完整状态，直接报错，不自动猜测另一项。
3. 尚未绑定时，必须同时提供两个配置入口。先解析两者，再调用 factory，避免 reader 路径写错却已经触发数据集加载。
4. factory 接收 `dataset_root` 和 `torch.device(self.device)`；返回值经已有的 `bind_amp_interfaces()` 检查 `sample()`、reader 可调用性及 `K1_JOINT_ORDER`，全部通过后才同时写入两个对象。
5. 配置、导入、factory 或返回对象验证失败时，不开始环境采集，不留下半绑定状态。再次 `learn()` 时，已经成功绑定的对象继续复用，不重复创建。
6. `__init__()`、`load()` 和 Actor 推理不解析入口、不创建 sampler。完整 resume 也等到下一次 `learn()` 再绑定；Actor-only play 不需要安装参考数据模块或读取动作 clips。

这次只完成学习端可配置接入，没有虚构或注册 Part B 的真实模块路径。`tests/goalkeeper_amp_test_utils.py` 的 factory/reader 仅供测试，不能填写到正式任务配置。真实训练前仍需 Part B 提供真实 sampler、类别 reader 和环境 `obs["amp"]`，并按前文约定联调。

### 已保留的边界处理与明确不包含的内容

- 保留 step 前 clone 类别，以及 done 行 AMP 奖励为零、AMP loss 不采样、不更新统计量的保护；这是本移植版的 reset 边界处理，不声称原 Runner 已有等价保护。done 行依然进入 PPO，保留原任务奖励和 timeout bootstrap。
- 使用当前 RSL-RL 的 Actor/Critic API、GAE 和观察归一化。此处对齐的是上述四项 AMP 行为，不是完整复现原 HIMPPO：球状态估计头、区域分类辅助 loss、策略/价值平滑 loss、全部 PPO 超参数及真实场景发球分布没有在本次新增。
- 联合算法 `save()/load()` 使用 `categorical_amp.schema_version=2`，包含六个 D、唯一归一化器和联合优化器。旧分桶 Replay/独立优化器 checkpoint 不能直接完整 resume；允许显式 actor-only 加载。部分模型加载时不要恢复不匹配的联合优化器。
- 没有新增 AMP task 注册或真实 Part B sampler/reader；现有普通 PPO goalkeeper 注册保持不变。Runner 的周期日志与自动 checkpoint 调度已在下一节接入。

### Runner 日志、保存和恢复（2026-11-04）

`CategoricalAmpOnPolicyRunner.learn()` 现在复用 RSL-RL Logger：每个控制步经 `on_env_step=logger.process_env_step` 累积回合奖励、长度和环境 `extras["log"]`/`extras["episode"]`；每轮经 `_log_iteration()` 调用 `logger.log()`，并记录以下 AMP 指标。采集耗时和学习耗时由 `run_categorical_amp_iteration()` 返回，后者包括 returns 和联合更新。

| TensorBoard tag | 含义 |
| --- | --- |
| `Loss/value`, `Loss/surrogate`, `Loss/entropy`, `Loss/amp` | 当前轮 PPO/联合 AMP 的 loss 统计 |
| `AMP/step_reward/amp_raw` | 未乘风格权重的 AMP 每步均值，含 done 行的零值 |
| `AMP/step_reward/task_component` / `style_component` / `total` | 加权任务分量、风格分量与混合奖励的每步均值，不是回合累计奖励 |
| `AMP/valid_fraction` | 本轮有效两帧窗口占全部转移的比例 |
| `AMP/normalizer_count` | 共享 normalizer 的累计统计计数，含初始 1e-4 |
| `Discriminator/<clip_name>/<metric>` | 各类别的分类 loss、梯度惩罚、分数等；`sample_count` 是该类出现时的 minibatch 样本数均值 |
| `Train/mean_reward`, `Train/mean_episode_length` | RSL-RL 对已结束回合的累计奖励、长度统计 |
| `Train/completed_iterations`, `Perf/total_timesteps` | 已完成联合更新轮数、累计 PPO 转移数 |

日志横轴沿用 RSL-RL 的零基 iteration：完成第 1 轮时 step=0，第 4 轮时 step=3。`current_learning_iteration` 和 checkpoint 文件名则表示**已完成轮数**。每轮转移数为 `num_envs * num_steps_per_env`，并非单个环境控制步数。resume 后继续累计这些计数，不重复从零写横轴。

#### 自动与手动保存

- `save_interval` 必须为正整数。设置 `log_dir` 后，每完成该数量的更新保存一次，并在正常结束时保存最终模型；同一结束轮数不会重复保存。
- 文件名为 `model_<已完成轮数>.pt`。例如 interval=2、训练 3 轮，得到 `model_2.pt`、`model_3.pt`。
- `runner.save(path, infos=...)` 也可手动调用，只允许在完整更新后的空 rollout 边界保存。先写同目录临时文件，再 `os.replace()` 原子替换；写失败不会破坏此前 checkpoint，也不遗留临时文件。
- 保存内容包含算法 v2 状态（Actor/Critic、六个 D、唯一 normalizer、联合 Adam），以及 `infos.categorical_amp_runner` v1 元信息（累计轮数语义、转移数、耗时、关节/类别顺序、奖励权重和计算版本）、环境 `common_step_counter`。实际轮数在顶层 `iter`。
- 自动 checkpoint 不再顺带执行 velocity Runner 的 ONNX 导出；需要部署时仍可显式调用已有 `export_policy_to_onnx()`，避免周期保存依赖场景导出元信息或 ONNX 支持。
- `log_dir=None` 时不写日志文件、不自动保存；训练计数仍正确更新，手动 `save()` 仍可用。writer 在正常结束和异常退出时均关闭；第二次 `learn()` 会重新打开 writer，继续使用全局 iteration。

#### 恢复与 warm start

1. **完整 resume：** `warm_start=False`（默认），调用 `runner.load(path)`。恢复模型、共享统计、联合 Adam、累计计数和环境 common counter；检查 frame_dt、梯度惩罚系数、关节/类别顺序、奖励权重和版本。下一轮继续原 iteration。为避免默默改变奖励语义，不匹配时直接报错。
2. **从普通 PPO 初始化：** 在创建新的 Runner 前设置 `cfg.warm_start=True`，再 `runner.load(ppo_checkpoint)`。仅加载 Actor/Critic，要求网络结构和观测定义匹配；D、normalizer、Adam、iteration 从新 Runner 起点开始，不覆盖当前环境的 common counter。warm start 不允许在已训练过的 Runner 上调用。
3. **仅用于 play 的显式加载：** `runner.load(path, load_cfg={"actor": True})`。不要求 expert 已绑定，不恢复 AMP、优化器、计数和环境 common counter；场景构造仍需符合对应 task 的 observation 定义。

不保存或恢复物理姿态、接触求解器、环境/采样器 RNG、参考采样器内部状态、rollout 和 History；恢复后以当前环境观测重建 History、清空回合日志累积。这是学习状态续训，不是仿真轨迹逐位重放。采样器和类别 reader 可手动绑定，或由两个配置入口在 `learn()` 前延迟创建并绑定。

Runner 完整 resume 需要新 checkpoint 的 `infos.categorical_amp_runner`。旧的仅算法 v2 checkpoint 仍可经 `alg.load()` 使用，或显式加载权重；不要假装其中不存在的累计计数已经恢复。普通 PPO baseline 用 warm start，不要当作完整 AMP checkpoint resume。

### 测试与再生成图

```bash
uv run python tests/run_goalkeeper_amp_tests.py
dot -Tsvg docs/goalkeeper_amp_source_aligned_flow.dot -o docs/goalkeeper_amp_source_aligned_flow.svg
```

测试包含独立公式、共享统计/更新顺序、类别路由、同 minibatch 排列、一次联合 Adam 更新、默认网络 smoke、reset/timeout、算法及 Runner checkpoint 恢复。`test_goalkeeper_amp_runner_logging.py` 使用真实 TensorBoard event 文件验证指标、跨 resume 的横轴、周期/结束保存、warm start、写入失败保护及异常关闭 writer。配置接入由 `test_goalkeeper_amp_interface_loading.py` 和 `test_goalkeeper_amp_auto_binding.py` 覆盖：字符串解析、手动优先、延迟创建、错误前置、非法 factory 返回值、Actor-only 推理、resume 和重复训练复用。若邻接目录存在 `Humanoid-Goalkeeper`，`test_goalkeeper_amp_source_parity.py` 还会直接加载其 AMP 和 Normalizer，比对相同权重/输入/随机种子下的数值；不存在时明确标记 SKIP。真实物理训练表现仍需 Part B 联调和训练实验验证。
