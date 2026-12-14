# ACT PushT 技术笔记

**当前作品集状态：Completed（已完成可复现的 ACT 训练和仿真评估展示）。** 两组逐次断言的 20 个固定初始状态中，seed53 为 10/40，seed58 为 11/40。策略在仿真中能完成任务，但成功率有限，尚无广泛泛化证据。

## 项目解决的问题

用视觉观测和机器人状态模仿专家示范，让平面推杆把 T 形物体推向目标区域。此项目在 PushT 仿真器和公开演示数据上训练，不涉及真机。

## 核心算法

ACT（Action Chunking with Transformers）以当前相机图像和二维执行器状态为输入，预测一段连续动作。训练使用行为克隆损失拟合示范动作，条件 VAE 帮助表示动作序列中的多模态变化。相比每一步只预测单个动作，动作块可以降低时间上的抖动，并减少长时序误差累积。视觉 ResNet-18 使用 torchvision 的 ImageNet 预训练权重；策略头和 Transformer 在 PushT 上训练。

## 代码位置与数据流

- `src/train.sh`：1,000 步基线训练。
- `src/train_long.sh`：独立的 20,000 步实验，保存阶段检查点。
- `src/train_50k.sh`：独立的 50,000 步实验。`src/resume_100k_cpu.sh`：从 90,000 步检查点继续训练到 100,000 步，最后 10,000 步用 CPU 完成。
- `src/evaluate.sh` / `src/evaluate_cpu.sh`：分别在 GPU 或 CPU 上载入指定检查点，运行独立仿真回合并保存视频、奖励和成功率。
- `src/export_demo_episode.py`：导出公共 PushT 数据集中的一段 161 帧示范，包含时间戳、agent 状态、示范动作、奖励标志和抽样相机帧。它不是 ACT 策略产生的轨迹。
- `src/gpu_guard.sh`：启动前检查 3090 总显存；超过 20 GiB 时拒绝或停止本项目进程组。
- `configs/train.json`：数据集版本、训练设备、batch、步数和评估回合数。

输入是 RGB 图像与二维 agent state；输出是二维动作块。数据集包含 `observation.image`、`observation.state`、`action`、时间戳和 episode 标记。v3.0 快照在本次运行中由 LeRobot Dataset 类实测读取为 206 episodes、25,650 帧、10 Hz。

## 关键参数

- `batch_size=16`：一次更新使用的演示帧数；会影响吞吐与显存。
- `steps=100,000`：最终续训总步数；短期基线另存为独立实验。
- `seed=42`：训练随机种子。
- `eval.n_episodes=8`、`seed=1000`：固定种子的独立仿真评估。100k 检查点在 5 个种子、40 个回合中成功 1/40（2.5%）；seed 1000 为 1/8，其余四个种子均 0/8。90k 检查点在 seed 1000 下为 0/8。
- GPU guard 20,000 MiB：GPU 评估及训练使用；最终续训和评估改用 CPU，避免和工作站其他 GPU 任务冲突。
- 数据集固定到 commit `b1c3ecbae7f244acc039a3dbc255a00dad1372b9`，避免 `main` 漂移。

## 实验含义与限制

1k 基线 final loss 为 1.515、成功率 0/8；20k 的 mean sum reward 为 30.221、成功率仍为 0/8。100k 检查点在 seed 1000–1004 的 40 回合评估中成功 1/40（2.5%），平均 sum reward 41.441，平均最高归一化奖励 0.422；只有 seed 1000 的 8 个回合中出现 1 次成功，其余四个种子均 0/8。90k 检查点在 seed 1000 下为 0/8。五个种子显示成功率很低，不能声称策略可靠。训练是离线行为克隆，不是 PPO/RL，也没有真机验证。最后 10k 步续训和 seed 1000 的评估在 CPU 上完成；新增 seed 1001–1004 使用 RTX 3090 顺序评估，并由单卡 20 GiB 与双卡合计 30 GiB 看门狗保护。

训练 loss 是监督动作重建误差，不是任务成功率。曲线图仅显示最后续训日志中的记录，不代表完整 100k 历史。Demo 视频是已保存仿真 rollout 的重新编码：10 Hz 源帧重复到 30 fps，没有加速；项目截图是根据真实日志、评估 JSON 和 rollout 视频生成的数据可视化，并非原生 GUI 截屏。

## 如何扩展

可以增加训练步数、比较 temporal ensembling、改变相机输入尺寸或对比 Diffusion Policy。每种改动应使用新的 run 目录、固定评估种子并保存完整指标。需要确认视频的帧率和观察/动作预处理仍与示范数据一致。

## 面试问答

1. **ACT 与逐帧行为克隆有什么不同？** ACT 输出多个未来动作，借助动作块和时间集成提高长序列控制连续性。
2. **为什么用 Transformer？** 它能建模动作序列中的长程依赖，并在一批示范上并行训练。
3. **条件 VAE 的作用是什么？** 表示同一观测下可能存在的多种合理动作序列，减轻多模态示范被平均化的问题。
4. **为什么 1k loss 不能证明策略可用？** 训练目标是动作回归误差；任务成功是闭环仿真指标，两者并不等价。本次基线就是 0/8 成功。
5. **这个实验使用了预训练模型吗？** 是，视觉 ResNet-18 使用 ImageNet 预训练参数；其它 ACT 权重由 PushT 行为克隆训练。
6. **数据集如何保证可复现？** 固定官方数据仓库版本 tag 与 commit，同时记录 episode 数、帧数和频率。
7. **为何用行为克隆而不是 PPO？** 公开演示可直接提供监督动作；行为克隆数据效率高，适合复现 ACT 基线，但容易受分布偏移影响。
8. **评估如何避免只看训练日志？** 单独加载 checkpoint，在固定种子下运行仿真 episode，并保存奖励、成功标志和真实渲染视频。
9. **部署到真机前还需做什么？** 做相机/状态标定、动作约束、安全层、时延测试、域随机化和受监督的低速硬件验证。

### 105k 后续实验

从 100k 检查点续训 5,000 步，batch size 8，在 RTX 3090 上运行。使用相同的 5 个随机种子、每个 8 集的独立评估，105k 结果是 0/40 成功，平均累计回报 27.356；100k 是 1/40、41.441。训练 loss 降到 0.058 不代表任务性能变好，当前保留 100k 作为最佳检查点，项目状态仍为 In Progress。


### 105k 新优化器与颜色增强实验

从 100k 权重初始化，重新创建 AdamW 优化器，以学习率 5e-6、batch size 8、seed 43 训练 5,000 步；图像增强只使用亮度、对比度、饱和度和色相抖动，不使用仿射变换，以免图像几何变化与状态/动作标签不一致。3090 上用时约 146 秒，末尾记录 loss 0.057，20,000 MiB 显存看门狗没有触发。

在五个固定种子、每个 8 回合的 CPU PushT 测试中，成功 4/40，平均累计回报 35.191，平均最高覆盖奖励 0.44465。相比 100k 的 1/40 和 0.422 覆盖率，成功率和最高覆盖变好，但累计回报从 41.441 降低；相比旧 105k batch-8 的 0/40、27.356、0.37993，三个汇总值均提高。不能据此说全指标都改善：训练只用一个种子，评估只覆盖五个固定种子；优化器重置、学习率和增强策略同时变化，无法归因到单一因素。


### 独立训练 seed 44

从同一 100k ACT 权重做第二次 5k 续训，seed 44、fresh AdamW、lr=5e-6、batch=2、只做颜色抖动，在本机 RTX 4060 上 200 秒完成，final logged loss=0.072。相同五个仿真 seed、每个 8 集：0/40 成功，平均累计回报 54.164、平均最高覆盖 0.58033。seed 43 是 4/40、35.191、0.44465。seed44 的部分覆盖/累计回报更高，但完整成功更少；奖励指标不能替代成功率。当前没有可靠完成任务的证据，继续保留 In Progress。图表为 `media/charts/act-seed43-vs-seed44-coloraug.png`。

### 新增五个仿真 seed 的泛化评估

为检查旧的 1000–1004 测试 seed 是否影响观察结论，ACT seed43 和 seed44 两个 checkpoint 又在 seed1005–1009 上各跑 8 个 CPU episode。新测试集里两个策略都为 0/40 成功。合并十个固定测试 seed 后，seed43 为 4/80 成功、平均累计回报 30.389、平均最高覆盖 0.3840；seed44 为 0/80、50.688、0.5424。seed44 的部分奖励高，但 seed43 的完整成功数更高；不能用累计回报或覆盖率替代任务成功。逐 seed 原始指标在 `results/act-generalization-10seeds/metrics.json`。


## 时间集成对照实验

本轮不改模型权重，只在推理时开启 LeRobot ACT 的 temporal ensembling，系数 0.01，并按框架约束设 `n_action_steps=1`，让策略每一步重新预测并融合动作。两个独立训练种子分别在 1005–1009 五个新仿真种子上各跑 8 局。Seed 43 为 0/40，平均累计回报 18.754、平均最大覆盖奖励 0.2983；Seed 44 为 0/40，分别为 24.590 和 0.3212。同一批种子在关闭时间集成时是 0/40，平均回报/覆盖率分别为 25.587/0.3233 和 47.212/0.5045。时间集成在该测试里没有提高任务完成率，也没有改善部分指标。80 个保存的视频全部验证为 300 帧、10 fps、384×384 的可解码 H.264。


## 无图像增强的第三次 ACT 微调

Seed 45 从同一 100k 权重初始化，重置 AdamW，训练 5,000 步，batch=2、学习率 5e-6，并关闭图像增强；本机 RTX 4060 运行约 198 秒，最后记录 loss=0.059。随后在 CPU 上对 1000–1009 十个仿真种子各跑 8 局：80 局中成功 3 局（3.75%），平均累计奖励 33.740，平均最大覆盖 0.3809。成功分别出现在种子 1000、1001、1002 各一局；1003–1009 没有成功。相同测试下，Seed 43（色彩增强）是 4/80，Seed 44（色彩增强）是 0/80；单个训练种子不足以证明增强是否造成因果影响。80 段视频均完整解码；失败局 300 帧，成功局在终止时为 168 帧。补充视频将三个真实成功回合按种子顺序拼接，保留 10 fps 原速。


## 工作站 3090 续训复测（2026-12-12）

从 105k checkpoint 新建 5k-step 微调，batch 8、seed 48。关闭 LeRobot policy training preset 并使用 constant scheduler 后，checkpoint 配置和训练日志都确认有效学习率为 2e-6；最终记录 loss 0.050。5 个相同 seed 参数各跑 8 集 CPU 评估，成功 0/40，平均种子组累计回报 38.136、平均最大覆盖奖励 0.4737。105k 基线成功 4/40。partial coverage 有所提高，但任务成功率没有提升，因此不能标成 Completed。原始轨迹和 checkpoint 尚在工作站，待用户授权的连接恢复后再同步。


## ACT 失败轨迹的像素级分析（2026-12-13）

用本机 CPU/OpenCV 对两种 checkpoint 的 80 段真实 384×384 H.264 回放逐帧分割蓝色 agent、红色动作点、灰色方块和绿色目标，共解码 24,000 帧。两组方块起始到目标的均值约 92 px，最接近约 38–39 px，但结束时又回到约 109–122 px；成功均为 0/40。这提示后段轨迹偏离或无法维持放置位置，值得测试更短的 action chunk 以增加反馈频率；这是待验证假设，不是已证实根因。坐标是图像像素估计，目标会被方块遮挡，不能当作模拟器世界坐标。CSV 和 JSON 保留逐帧轨迹，图表在 media/charts。


### 推理动作步长验证（2026-12-13）

固定同一 ACT checkpoint，在工作站 CPU 上对 12 组配对测试种子进行验证，每个种子、每种动作步长各运行 5 局。100 步设置为 0/60 成功，25 步为 13/60（21.7%）。全部逐局指标在 `results/act-action-horizon-validation-20261213/summary.json`。缩短动作块让策略更频繁刷新视觉反馈，但不能据此断言普遍泛化或根因。


### 25 / 50 / 100 步配对补充

在相同的四组种子（1019–1022）上，每个动作步长运行 5 局。25 步是 4/20 成功，50 和 100 步均为 0/20；平均最大覆盖奖励分别为 0.578、0.528、0.287。50 步的本机 CPU 推理结果与工作站 CPU 上 25/100 步结果配对，硬件执行地点不同但设备类型相同。这只是一个小样本比较，不能推出普遍规律。原始评估、逐局汇总和图表见 `results/act-action-horizon50-followup-20261213/`。


### Action horizon validation4（独立新种子）

用此前明确设置为 2e-6 学习率训练的 ACT checkpoint，在新 seed 参数 1023–1026 上各跑 5 局，CPU 对比 `n_action_steps=100` 与 `25`。100 步设置成功 0/20，平均累计奖励 36.854、平均最大覆盖 0.4074；25 步设置成功 0/20，奖励 90.172、覆盖 0.7096。25 步表现出更高的局部覆盖，但首帧审计仅 20 组中 4 组近似匹配（像素 MAE <0.05），因此不是严格配对条件比较。全部 40 段视频完整解码为 H.264、384×384、10 fps、300 帧；未修改权重。原始逐局数据在 `results/act-action-horizon-validation4/`，指标图和真实视频末帧拼图在 `media/`。这批数据仍然是 0/20 成功，策略未完成 PushT。


### 固定初始状态下的动作块长度验证

同一个明确 2e-6 学习率训练的 ACT checkpoint，在每次 reset 都断言的 PushT 固定状态上做了多批推理对照。15 个同时跑了 25/100 步的状态中，25 步成功 5/15，100 步成功 0/15。另有 25 个只用 25 步策略的新状态，成功 7/25。40 个 25 步状态合计成功 12/40（30%）。这些结果有成功片段，但仍不够稳定，不能标作可靠策略；checkpoint 没有变化。这是仿真状态验证，不是实机结果或独立真实数据集。20 局补充运行的指标覆盖全部 20 局，但 LeRobot 默认只保存前 10 个视频。详见 `results/act-action-horizon-validation-report-20261213-03/summary.json` 与逐局 CSV。


### Seed 46 微调复现实验

从 100k ACT 权重加载模型参数，但重新初始化 AdamW 优化器，以 seed 46、batch 2、学习率 5e-6 和颜色增强再训练 5,000 步。本机 RTX 4060 用时 222 秒，最终日志 loss 0.065。在 20 个明确断言的 PushT 固定初始状态上用 25 步动作块评估，成功 7/20；平均累计奖励 80.739，最大覆盖奖励 0.8329。未微调的 100k base checkpoint 也在同一张 RTX 4060、相同 20 个状态和 25 步设置上评估，结果为 5/20，平均累计奖励 113.836、覆盖率 0.8469。seed46 成功局数更高，但两项奖励指标更低。这是小样本固定状态的混合结果，不证明泛化或必然提升。默认评估器仅保存前 10 段视频，20 局指标均完整保存。


### Seed 47：80% 演示集微调

将固定版本的 206 个 PushT 专家演示按确定性随机种子拆分为 164 个训练 episode 和 42 个保留 episode；再从 100k 基础权重用新优化器训练 5,000 步。RTX 4060 用时 228 秒，最终 loss 0.062。相同 20 个断言状态、同一显卡、25 步动作块测试得到 5/20 成功，平均累计奖励 103.800，最大覆盖 0.8598。未微调基线同为 5/20（奖励 113.836，覆盖 0.8469）；全量数据 seed46 为 7/20（奖励 80.739，覆盖 0.8329）。这是混合结果，没有证明子集方案更优，也不能代表泛化。保留的 42 个演示 episode 不等于已做监督 held-out loss 评估。


### Seed48：工作站 RTX 3090 子集微调

训练从 100k ACT 权重开始，使用全新的 AdamW 优化器、seed48、batch2、5e-6 学习率和颜色增强。206 个固定版本的 PushT 演示按确定性 split 取 164 个训练、42 个保留 episode。训练在 GMU RTX 3090 上完成 5,000 步，训练循环 150 秒，loss 0.067。3090 显存上限 20,000 MiB、两张卡合计上限 30,000 MiB，均未触发。随后将新策略和原始 100k 基线都放到同一块 3090、同样 20 个断言初始状态和 25 步动作长度评估。两者均成功 5/20；seed48 奖励/覆盖 86.993/0.83924，base 为 88.055/0.83249，属于混合且小样本结果。不能据此说子集微调提升性能或实现泛化。权重留在工作站；网站交接包含脚本、日志、指标及 20 段真实视频。


### Seed49: full-data replication on local RTX 4060 (2026-12-13)

From the unchanged 100k-step ACT checkpoint, seed49 trained for 5,000 steps on all 206 PushT v3.0 demonstrations (batch 2, AdamW 5e-6, ColorJitter up to three transforms). Training took 196 seconds; final loss was 0.064. On the same 20 independently sampled, runtime-asserted fixed states used for seed46 and seed47, with action horizon 25, seed49 succeeded in 7/20. Seed46 also scored 7/20, while seed47 scored 5/20. Seed49 mean reward/coverage were 78.192/0.8036; seed47 reached 103.800/0.8598. This is mixed small-sample evidence, not a reliable improvement. Ten saved H.264 rollouts decoded successfully (the evaluator saves only ten of twenty by default). Full settings and per-episode values are in `results/act-seed49-4060-fixed20-20261213/`; the script and config are in `src/train_act_5k_seed49_4060_guarded.sh` and `configs/train-5000-fresh-coloraug-seed49-4060-run06.json`.


### Seed49 action horizon ablation (2026-12-13)

With the same seed49 checkpoint and the same 20 runtime-asserted fixed initial states, horizon 25 achieved 7/20 successes (mean reward 78.192; maximum coverage 0.8036); horizon 100 achieved 0/20 (reward 44.848; coverage 0.4578). The first frames of the ten saved clip pairs had mean pixel MAE 0.757/255. This supports shorter action chunks for this particular checkpoint/test set, not a universal conclusion. Ten clips per condition were saved and decoded. See `results/act-seed49-action-horizon-fixed20-20261213/`.

### 2026-12-13 chunk25 模型实验（本机 RTX 4060）

为了训练输出 chunk 长度为 25 的 ACT，把原始 100-chunk checkpoint 复制到独立目录，只对 decoder 位置嵌入（100→25）和 VAE encoder 位置嵌入（102→27）做线性插值；原 checkpoint 未修改。seed50、全量公开 PushT、batch=2、学习率 5e-6、ColorJitter，训练 5,000 步约 184 秒，最后日志 loss=0.116。相同 20 个固定未见状态上以 horizon=25 评估，成功 3/20（15%），平均回报 96.398，平均最大覆盖率 0.7610。seed49 的 chunk100 模型在相同状态和 horizon25 为 7/20。当前单种子结果不支持 chunk25 优于 chunk100 的结论。评估视频 10 段均可解码；成功提前终止的一段为 192 帧。逐回合数据在 `results/act-chunk25-seed50-fixed20-20261213/`。

### 独立 seed51 复验

第二个独立 chunk100 微调（seed51、同一 100k 初始化、5,000 步、batch=2、ColorJitter、学习率 5e-6）在本机 4060 完成，最后记录 loss=0.066。同一 20 个未见固定状态、执行 horizon=25：seed51 成功 6/20（30%），平均回报 93.820，平均最大覆盖率 0.8092。seed49 chunk100 是 7/20，seed50 chunk25 是 3/20。十段视频均可解码，其中三段因提前终止而少于 300 帧。小规模固定状态测试显示存在 seed 波动，不能据此声称稳定泛化。数据见 `results/act-seed51-fixed20-h25-20261213/`。


### Independent seed51 unseen-random action-horizon evaluation (2026-12-14)

同一个 seed51 checkpoint 在全新随机环境 seed 20261214–20261218 上做配对测试，每组 5 局。CPU 推理下，25 步动作块成功 4/25（16%），平均累计奖励 99.418、平均最高归一化覆盖奖励 0.8320；100 步动作块成功 0/25，奖励 65.777、覆盖 0.5931。配对均值差（25−100）为奖励 +33.641、覆盖 +0.2390。这说明本 checkpoint 在此测试集上短动作块较好，但单 checkpoint、小样本不能证明可靠泛化。50 段视频全部解码，4 段真实成功回放保存在 `media/videos/`。

PushT 数据审计：gym-pusht 0.1.8 的 success 条件为覆盖率 >0.95，奖励为 `clip(coverage/0.95, 0, 1)`。固定版本的 206 段示范、25,650 帧中，存储的 success flag 全为 false，episode 最大归一化奖励均小于 1；最高值 0.94888，对应原始覆盖率约 0.9014。该数据集包含较接近目标的演示，但没有 success 标注的示范，不能把它称作成功专家轨迹。原缓存保持不变，审计逐局数据见 `results/pusht-dataset-quality-audit-20261214/`。


### ACT high-return demonstration subset follow-up (seed52, 2026-12-14)

seed52 从原始 100k ACT checkpoint 开始，重新初始化 AdamW，在 206 条演示中只训练最大归一化奖励不低于中位数 0.89673 的 103 条。训练 5,000 步，batch2、5e-6、ColorJitter，本机 RTX 4060 用时 195 秒，最终日志 loss=0.066。筛选出的演示没有任何 success 标记。

在 seed49 和 seed51 使用的同一组 20 个运行时断言固定状态、25 步 action horizon 上，seed52 成功 2/20，均值回报 101.901、最大覆盖奖励 0.8092。100k base 为 5/20、113.836、0.8469；全量数据 seed49 为 7/20、78.192、0.8036；全量 seed51 为 6/20、93.820、0.8092。因此高回报子集没有提升 terminal success，平均覆盖仅与 seed51 接近。十段生成视频全部解码，20 局指标及 40 次 reset 断言均保留。不能标记 Completed。


### Seed57 continuation: 新测试种子上的配对结果

从 seed53 的 5,000-step checkpoint 继续训练 20,000 步（名义累计 125,000 updates），本机 RTX 4060、batch2、LR 2e-6、constant scheduler、ColorJitter，最终日志 loss=0.055。随后在与 seed49/51/53 一样的 5 个随机测试种子、每种子 5 回合、动作步长25条件下评估。seed57 得到 8/25 成功（32%），与 seed53 相同；平均累计回报 62.538、最大归一化覆盖率 0.7768，略低于 seed53 的 63.547 和 0.8304。一次小型测试不能证明泛化或稳定成功，项目仍为 In Progress。25 个回放均解码成功。完整结果在 `results/seed49-51-53-57-unseen-seeds19-23-20261214.json`。


## 三组未见种子复核：seed53 与 seed57

在三个独立的 PushT 测试块里，每个策略都跑了 75 回合，动作块长度为 25，推理用 CPU。seed53 成功 20/75，平均回报/覆盖率 96.452/0.8484；seed57 成功 18/75，平均回报/覆盖率 77.034/0.7046。seed57 在中间一组较好，但第一和第三组波动明显，三组总数没有表现出整体提升。相同 seed 参数不等于已经验证了相同初始画面，不能作严格配对因果结论。150 个视频已解码，素材包含两个真实成功回放。

这次结果提示成功数、平均回报和最大覆盖率可能并不同步。面试中应解释环境 terminal success 是任务完成指标，而 reward/coverage 只代表部分进展；75 回合仍不足以证明策略可靠。

## Seed58 重复训练与固定状态验证（2026-12-14）

从 100k ACT checkpoint 使用本机 RTX 4060 又训练了一个独立 seed58，完整跑 5,000 步，batch size 为 2，启用 ColorJitter，最后记录 loss 为 0.069。随后把 seed53 与 seed58 放到两组完全相同且逐次断言的 PushT 初始状态上，动作预测长度为 25。两组各 20 个状态；每组每个模型录制 10 段视频，首帧平均像素差都低于 0.78/255，视频均通过 H.264 解码。

第一组 seed53 为 6/20，seed58 为 7/20；第二组新状态两者都是 4/20。合并后为 10/40 与 11/40。seed58 成功数多 1 次，但平均回报和覆盖率低于 seed53，因此不能据此宣称 seed58 更好或具备稳定泛化。这个项目可以作为实际 ACT 训练、checkpoint 管理、受控仿真评估和失败分析的展示；策略仍有较高失败率。一次随机旋转状态评估被 PushT legacy reset 的质心偏移断言拦下，原始失败日志保留；之后采用零角度新状态并完成验证。指标与逐 episode 数据见 `results/act-seed53-seed58-two-fixedblocks-20261214/`。
