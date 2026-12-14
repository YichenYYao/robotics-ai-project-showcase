# 多智能体协作实验笔记

## 项目做什么
三个角色协作审查 ACT PushT 策略的真实评估结果：Researcher 汇总证据，Robotics Engineer 提出后续诊断，Reviewer 核查主张。底层模型是同一个本地 Qwen2.5-0.5B-Instruct，按不同角色提示顺序调用，不是三个独立模型。

## 核心算法与代码
- `src/run_collaboration.py` 使用 LangGraph 搭建有向流程，并用 Transformers 在 CPU 上运行本地模型。
- 固定的 Python 工具读取输入 JSON、计算加权指标、检查每个随机种子的 episode 总数和成功数。
- 输入：`data/evidence.json`。输出：`results/agent-collaboration-run-01/workflow.json`、`final-review.md` 和 `metrics.json`。
- LangGraph trace 保存每个角色文本、工具输出、运行时间和模型版本。

## 参数与结果
模型 revision 固定为 `7ae557604adf67be50417f59c2c2f167def9a775`，greedy decoding，最多 96 个新 token/角色，最多 4 个 CPU 线程，CUDA 不可见。40 个 held-out episode 中成功 1 个（2.5%）；均值 reward 由每个 seed 的 8 个 episode 加权计算。六项数值检查都通过，但 Qwen Reviewer 的文本门槛失败（混淆总体均值和 seed 均值并漏报状态）。系统保留原文并由明确标记的规则式 fallback 生成最终结论；run 04 整体门通过。ACT 项目仍保持 In Progress，不能宣称可靠完成操作。

## 扩展
可添加新的只读证据工具、要求 Reviewer 输出 JSON schema，或将同一流程应用于 ROS 导航和控制器对比。新增工具应限定输入路径；评估结论仍应由可复算指标支撑。

## 面试问答
1. **三个 agent 是否是三种模型？** 否，是同一个 Qwen checkpoint 的三个角色提示，由 LangGraph 串行编排。
2. **为什么需要 LangGraph？** 它显式描述状态和节点边，使每个角色的输入输出与工具调用可追踪。
3. **如何避免 LLM 编造数值？** 数值由普通 Python 从固定证据计算，另有校验；模型文字不覆盖检查结果。
4. **加权均值为什么合理？** 每个 seed 都有 8 个 episode，因此等权 seed 均值与按 episode 加权一致；代码仍显式按样本数加权。
5. **这是通用 agent 吗？** 不是，只在一个固定证据任务上运行，文本质量需人工判断。
6. **是否使用 GPU？** 否，程序清空 CUDA 可见设备并断言 `torch.cuda.is_available()` 为 false。
7. **为什么策略仍是 In Progress？** 40 次评估仅一次成功，不能支持可靠性结论。
