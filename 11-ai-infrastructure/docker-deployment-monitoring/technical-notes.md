# 技术笔记：Docker 化的 Qwen 推理与 Prometheus 监控

## 项目解决什么问题

把已有的 Qwen 小模型包装为本地 HTTP 推理服务，再用 Prometheus 采集请求数、生成 token 数、延迟和主机资源信息。Compose 将推理和监控服务隔离，并限制容器 CPU、RAM 和端口暴露范围。

## 核心算法与代码

- `src/app.py`：加载固定版本的 Qwen2.5-0.5B-Instruct，在 CPU 上执行贪心生成；用 Prometheus `Counter`、`Histogram`、`Gauge` 记录指标。
- `src/benchmark.py`：固定 prompt 和 16 个新 token，测 3 次顺序请求，再测 2 路并发。
- `Dockerfile`：构建 CPU-only 镜像，使用非 root 应用用户。
- `compose.yaml`：部署推理 API 和 Prometheus，限制 CPU、内存，只把端口绑定到 localhost。
- `prometheus.yml`：每 2 秒抓取一次 `/metrics`。

输入是 JSON 字符串 prompt 和生成长度；输出含模型回答、输入/输出 token 数、服务端耗时和 token/s。部署使用的权重不是项目自行训练，属于公开预训练模型推理。

## 关键参数与实测结果

容器最多 2 个 CPU 核和 4 GiB RAM，PyTorch 使用 2 线程，batch size 为 1，模型输出上限 16 token。三次顺序请求平均 10.07 token/s、每次 1.597 秒。两路并发时单请求平均 3.408 秒。Prometheus 实际采到服务 `up=1`、6 个成功请求、144 个生成 token。10 秒、1 Hz 采样包含 20 条容器观察；Docker CPU 峰值为 175.4%，内存峰值 3.097/4 GiB。GPU 没有参与。

输出严格截断在 16 token，因此文本回答质量没有测试；端到端耗时包含 prefill 和生成，本项目没有单独测 TTFT。两路并发只是小规模验证，不是服务容量结论。

## 为什么这么设计

把模型权重放在只读挂载的 HF 缓存中，避免将模型复制到镜像或传输到本机；服务端关闭联网模型下载。容器 CPU 和内存上限降低对其他工作站任务的干扰。Prometheus scrape 使服务指标与 Docker stats 采样有可比较的时间记录。服务不挂 GPU，避免和其他用户的 GPU 进程冲突。

## 面试问题与简答

1. **Prometheus Counter 和 Histogram 有什么区别？** Counter 单调递增，适合累计请求/token 数；Histogram 按桶统计观测值，适合分析延迟分布。
2. **为什么不用模型镜像内置权重？** 权重已有缓存，单独只读挂载节省重复存储、构建和复制，也将模型资产与软件镜像解耦。
3. **镜像首次启动为什么失败？** HF snapshot 的文件符号链接指向相邻的 `blobs/`；只挂载 snapshots 后链接目标不可见。挂载该模型自身的缓存仓库并保持只读后正常启动。
4. **为何 Compose 限制 CPU 和 RAM？** 防止推理服务无限使用主机资源，也让性能结果关联到明确资源上限。
5. **顺序与并发数据说明什么？** 2 路并发让每条请求的平均延迟从约 1.60 秒升至 3.41 秒，说明 CPU 争用明显；样本太小，不能推断最大吞吐。
6. **175.4% CPU 表示什么？** Docker stats 用单核 100% 作为单位，175.4% 约等于使用 1.75 核；容器限制为 2 核。
7. **这里是否有 GPU 显存数据？** 没有。服务是 CPU-only 且未请求 GPU，因此 GPU 显存指标不适用，不能把主机 GPU 状态当作本项目测量。
8. **怎么进一步做可靠的负载测试？** 固定输入长度，先 warm-up，多轮测吞吐、P50/P95 延迟和错误率，分阶段提升并发，记录资源曲线并在独立运行目录保存结果。
