# 技术笔记：小模型 GPU 推理服务

## 这个项目解决什么问题

把缓存的指令微调模型封装成仅在本机监听的流式 HTTP 服务，测量并发请求增加时的吞吐、首段输出时间、响应延迟和 GPU 显存。

## 核心算法与数据流

流程是 HTTP JSON 请求 → Qwen chat template → tokenizer → GPU FP16 `model.generate` → `TextIteratorStreamer` → Server-Sent Events。多个请求通过线程锁排队，避免在一张共享 GPU 上并发分配 KV cache。客户端实际读取第一个有内容的 SSE 事件，作为用户可见的首段输出时间。

## 关键代码

- `src/server.py`：模型装载、显存分配上限、FastAPI `/v1/chat/completions` 和流式生成。
- `src/benchmark_client.py`：并发客户端、真实流式首段时间、请求延迟和总吞吐测量。
- `src/run_guarded.sh`：指定 3090、核对每卡空闲显存并运行看门狗。
- `src/render_media.py`：由保存的测量结果生成网站图表和证据卡。

## 输入、输出与关键参数

输入为 role/content 消息；输出为兼容 OpenAI 常见字段形状的 chat completion 或 SSE 增量文本。Run 04 使用 16 个新 token 上限、并发 1/2/4、每级 4 个请求、FP16 和预训练 Qwen2.5-0.5B-Instruct。实际 PyTorch peak allocated/reserved 为 962/1016 MiB。进程 allocator cap 为 15% 显存，即 3,686 MiB；free-memory 低于 8,192 MiB 即停止本任务。

## 实验说明与限制

并发 1/2/4 的 token 吞吐是 53.65/56.70/62.43 tokens/s，平均首段内容时间是 56/272/422 ms，p95 请求时延是 339/586/1024 ms。请求由锁串行执行，所以更高并发提高总利用率但增加等待时间。测试每个并发级只有 4 个请求，不能外推到生产负载。这里实际使用 Transformers 和 FastAPI，项目候选名含 vLLM 但并未安装或运行 vLLM，也没有模型微调。GPU 由多用户共享，采样到的整卡空闲显存会随别人的任务变化。

## 如何扩展

可以对比 vLLM 的 continuous batching、改变 prompt/output 长度、加入批处理和请求队列、测试多轮长上下文，并在同一模型/提示/硬件条件下重复多次，报告置信区间和 tokenization 差异。

## 面试问答

1. **TTFT/首段时间怎样测？** 客户端从发起请求计时，到读取第一个含生成文本的 SSE 事件；不是模型初始化时间。
2. **为什么并发高时吞吐增加、延迟也增加？** 请求共享一个 GPU 和生成锁；排队提高 GPU 连续工作比例，但每条请求等待更久。
3. **FP16 权重约占多少显存？** 参数约 0.988 GB 十进制，约 942 MiB；激活、KV cache 和 CUDA context 还需要额外空间。
4. **PyTorch allocated 和 reserved 有何不同？** allocated 是张量当前/峰值实际占用；reserved 是 caching allocator 向 CUDA 申请并保留的块，通常更大。
5. **这个 API 是完整 OpenAI 兼容服务吗？** 只实现了常见的 models 与 chat completion 请求/响应形状，没有覆盖完整字段、鉴权、工具调用或生产级错误语义。
6. **为什么用锁？** 避免多个线程同时生成造成显存超额；代价是没有真正的 continuous batching。
7. **为什么不用 vLLM？** 这次复用了工作站已有 CUDA 与模型依赖，优先以低显存方式验证可用推理服务；因此项目明确归为 Transformers/FastAPI 实现。
8. **怎样让基准更可靠？** 更多独立轮次、区分冷启动/热请求、固定 GPU 竞争状态、使用多种输入输出长度，并报告 p50/p95 与误差范围。
