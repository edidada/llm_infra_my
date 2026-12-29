# README

目前 LLM Infra 领域正在发生的真实变化：工具链成熟带来的效率暴增，倒逼从业者知识更新速度必须同步加快。结合截图内容和最新的行业招聘要求，为你梳理岗位列表、核心要求与学习路线。

### 社招岗位有哪些

目前市场上比较典型的 LLM Infra 社招岗位大致分为三个方向，需要根据自己的积累选择（以下按经验要求归纳）：

*   推理系统/引擎研发（核心方向）：负责模型部署与推理性能优化。要求熟悉 vLLM/SGLang/TensorRT-LLM，解决并发延迟与吞吐瓶颈 。
*   算力平台与调度：负责 GPU 集群资源管理。要求熟悉 K8s、GPU Operator、MIG 及容器编排，实现多租户调度与资源池化 。
*   推理平台与工程化：负责构建云原生推理平台。要求具备系统设计能力，构建监控告警、弹性扩缩容及网关路由 。

### 核心要求

从招聘信息来看，企业更看重在特定技术栈上的深度积累，而不只是泛泛的“会用”：

*   推理引擎实战：深入掌握 vLLM、SGLang 的调度机制与源码（如 PagedAttention、RadixAttention）。
*   GPU 与算子能力：熟悉 CUDA 编程，能使用 Triton 写高性能算子；理解 GPU 架构（SM、Warp、Tensor Core）。
*   系统优化硬指标：能优化并衡量 TTFT（首Token延迟）、TPOT（吞吐效率）、KV Cache 管理及显存利用率 。
*   云原生生态：熟练使用 Kubernetes、容器化部署，了解 Kueue、Volcano 等调度方案 。

### 学习路线

在 AI 编码工具已经非常普及的今天，建议直接从“工程实践”切入，带着问题再回看理论。

*   打底：系统与模型基础：巩固 Python、C++、操作系统（虚拟内存/分页）、计算机网络，以及 Transformer 结构（Attention、KV Cache、显存计算）。
*   上手：推理引擎实战：用 vLLM/SGLang 部署小模型，做对比压测分析指标差异。参考 nano-vllm 等迷你实现理解核心流程 。
*   深入：核心机制与论文：理解 KV Cache 分页管理（PagedAttention）、前缀缓存（RadixAttention）及连续批处理原理 。
*   进阶：GPU 编程与优化：学习 CUDA/Triton，从向量加法到矩阵乘法，用 Nsight 工具定位瓶颈 。
*   实战：分布式与生产化：学习张量并行（TP）、流水线并行（PP）及 PD 分离；在 K8s 上配置监控与推理指标 。

### 值得注意的趋势

从截图提到的“以前一年的活现在一周干完”和行业动向看，当前的趋势是：
1.  工具链大幅提效：持续集成与自动化测试成了标配，工程实现的耗时要远小于系统设计思考。
2.  应用导向明确：企业不仅看代码实现，更看重通过 KV Cache 优化、PD 分离等手段，在保证延迟下降低 Token 成本 。

2026 年 LLM Infra 的顶级成果呈现出清晰的分野：海外在“系统架构与互联协议”上定义标准，国内则在“芯模协同与极致压缩”上开辟实战路径。两者并非简单的追赶关系，而是面对不同约束条件演化出的两种解法。

### 海外顶级成果：定义“分离式推理”的底层规则

海外阵营的核心逻辑是：当单卡算力逼近物理极限，就把推理拆开，让 Prefill（读题）和 Decode（作答）在各自最合适的硬件上运行，再用极致的互联技术把搬运开销压到最低。

*   Google TPU Sync（零拷贝互联）：直接绕开 CPU 和 Python，在 HBM、内存、SSD 与网络间建立零拷贝通道。在 Qwen3 235B 上，分离式推理的 KV 传输延迟从数秒压至约 230ms，首 Token 延迟最高降 60%。
*   SGLang 联盟与 v1.0（生态聚合）：英伟达、AMD、Intel、Google、Meta 悉数入局，建立半年一次的路线图协作。v1.0 将缓存、低延迟模式、多硬件插件收敛为统一标准。
*   学术前沿（SOSP/OSDI/SIGCOMM）：集中攻克分离式架构的副作用。例如 KVServe 做服务感知的 KV 压缩，TurboBus 解决 PCIe 带宽闲置问题，DirectKV 实现零拷贝卸载。

### 国内顶级成果：在“显存与互联”约束下做系统级对冲

国内阵营面对的现实是：单卡 HBM 容量/带宽与卡间互联效率存在短板。因此，顶级成果集中在用算法和系统创新，把同样的硬件堆出更高的有效算力。

*   DeepSeek V4.1-Flash + 昇腾 950DT（芯模协同标杆）：在平均输入 98K Tokens 下，P50 首字时延 277ms，单流输出 138 Tokens/s。通过 CED 架构、跨层缓存复用与 FP4 量化，将全局 KV 缓存压至每词元约 890 字节（仅为上一代四分之一）。
*   国产算力集群的规模化验证：美团 LongCat-2.0 在五万卡国产集群上完成万亿参数模型的全流程训练与推理；智谱 GLM-5.3-Flash 在超大规模真实流量中全面使用国产芯片，单 Token 推理成本与进口芯片性价比相当。
*   超节点架构（以规模换效率）：华为昇腾 950 超节点（Atlas 950 SuperPoD）单集群可达 1024 张卡，通过重构芯片协同逻辑，专门解决超大模型与海量智能体并发的“数据堵塞”问题。

### 如何对标：两条路径的实质差异

*   对标“分离式推理”：海外做的是协议层标准化（TPU Sync 的零拷贝、SGLang 联盟的跨硬件路线图）。国内的对标点在于国产框架的适配深度——vLLM-Ascend 已支持 DeepSeek-V4.1-Flash 的 P/D 分离、MXFP 权重与 1M 上下文，但算子开发者与文档生态仍需壮大。
*   对标“长上下文 KV 成本”：海外靠分层存储与互联（TPU Sync 把 SSD/远端节点纳入缓存体系）。国内靠极致压缩（DeepSeek 的 FP4 + 跨层复用）和存储卸载（MiniMax 将冷数据下放 SSD）。
*   对标“生产级多模型服务”：SOSP 2026 上的 Janus（北大+京东）和 Prism（UCLA+字节）已在做多 LLM 共存与显存气球调度。国内大厂在超节点集群调度上更有积累，但学术界的系统级抽象成果相对分散。

如果你在准备面试或选方向，可以这样判断：海外顶级成果的“通用性”更强（TPU Sync 的思路可迁移到任何分离式架构），而国内顶级成果的“场景性”更强（芯模协同的经验高度依赖具体芯片与模型）。对标时，前者看协议与抽象，后者看压榨与适配。


ZOOM美国西雅图：真正的 LLM Infra 核心岗
如果你对标的是截图里的 LLM Infra 方向，Zoom 的硬核岗位在西雅图：

AI Engineer（推理系统方向）

负责 100B+ 及 MoE 架构的高性能推理服务。

要求精通 vLLM/TensorRT-LLM/SGLang 之一（需 serving 经验，非仅导出）。

深度掌握 speculative decoding、continuous batching、KV cache、PD 分离、量化（INT4/INT8/FP8）中的至少两项。

需要 CUDA kernel 开发与 Nsight profiling 经验。

薪资范围：$151,800 - $332,200。

我们可以把这位从业者的描述“翻译”成当前 LLM Infra 岗位的实际工作需求与能力画像。截图信息量很大，直接反映了行业从“堆人力造轮子”向“AI 辅助高密度交付”的转变。

一、从截图事实反推：实际工作内容是什么
截图作者背景是 LLM Infra（工作 5 年），他的日常实际工作已经从传统的“手写底层”变成了以下形态：

极速迭代交付：“以前一年能干的活，几个月前一个月干完，现在一周就能干完，token is all you need。”

实际工作：大量依赖 AI 编程工具/大模型生成代码，工作重心从“写代码”变成“定架构、做 Code Review、设计验证方案、调优系统瓶颈”。

核心能力：能清晰定义问题、拆解任务，并快速验证 AI 产出代码的正确性与性能。

实习生快速产出：“实习一个月就能有不错产出，能力和兴趣强的成长飞快。”

实际工作：基础工程（如写算子胶水代码、配 K8s、搭监控、写压测脚本）已被工具抹平。团队对初级人员的要求变成“快速学习+能借力工具解决实际问题”，而不是死记硬背 API。

招聘只看最近半年：“校招和招实习生只看最近半年他在做什么。”

实际工作需求：技术迭代极快，过去几年的经验如果不在当下技术栈（如最新的 vLLM/SGLang 特性、PD 分离、DeepSeek 架构优化）里，价值会迅速贬值。企业看重的是当下是否紧跟 SOTA、是否在真实折腾。

一年不到从立项到万亿 Token 上线，人员无大规模扩招：

实际工作：单人/小团队的交付杠杆极高。Infra 不再是靠堆几十人去做重复适配，而是靠极少数懂核心系统与工具的工程师，配合 AI 工具完成端到端落地。

二、当前 LLM Infra 的实际岗位需求（按工作拆解）
结合截图背景和行业现状，企业实际招人后要你干的活分为四层：

1. 架构设计与瓶颈定位（最核心、最值钱）

针对万亿 Token 流量场景，定位吞吐（Throughput）、首字延迟（TTFT）、TPOT 瓶颈。

设计 PD 分离（Prefill/Decode 分离）、KV Cache 复用、多级缓存、动态批处理策略。

评估不同模型结构（MoE、长上下文、多模态）在集群上的最优并行方案（TP/PP/EP）。

需求：懂系统全链路，能画出架构图并做压测数据归因。

2. AI 辅助工程与源码级二次开发

利用大模型快速读懂/修改 vLLM、SGLang、TensorRT-LLM 等框架源码。

针对业务场景开发定制化算子（Triton/CUDA）、调度插件、量化模块（FP8/INT4）。

需求：不再是逐行手写，而是会提需求、拆模块、验收 AI 生成的代码，并做性能回归。

3. 算力平台与生产化部署

K8s 集群调度、GPU 虚拟化/MIG、多租户隔离、弹性扩缩容。

万亿 Token 下的稳定性保障：监控告警、故障自愈、灰度发布、成本核算。

需求：熟悉云原生与国产芯片适配（如昇腾、寒武纪）的落地经验。

4. 快速验证与技术雷达

截图强调“只看最近半年做什么”，说明岗位要求持续跟进最新论文/框架版本，并在几天内做出 PoC（概念验证）。

需求：对 DeepSeek、Qwen 等新模型发布后迅速完成推理适配与性能调优的能力。

三、对求职者的实际启示
经验保质期极短：不要再拿三五年前的“分布式经验”说事，简历必须体现最近 6-12 个月在 LLM Infra 最新技术栈（vLLM/SGLang、PD 分离、FP8、KV Cache 优化、AI 辅助编程）上的实战。

“会用工具”比“会手写”更关键：面试会重点考察你如何用 AI 工具把原本一个月的工程压缩到一周，以及你如何保证生成代码的性能与可靠性。

小团队全栈化：万亿 Token 上线不扩招，意味着一个人要能覆盖“推理框架调优 + 调度部署 + 压测定位”多个环节，纯做某一小块的岗位在减少。

金融行业对标时要注意：金融客户多要求私有化、合规、高可用，虽然不直接做万亿 Token，但同样需要能快速把开源推理框架落地、做国产化适配和成本压缩的人，这与截图中的“高杠杆、快交付”需求本质一致。

---

## 配套教学工程（多语言 · 面向新手 · step-by-step）

本仓库在以上行业分析之外，提供一套可直接照着学的 LLM Infra 入门工程，覆盖推理引擎核心机制、推理网关与部署：

| 目录 | 语言/技术 | 内容 |
| --- | --- | --- |
| [`docs/`](docs/) | Markdown | [需求细节](docs/需求细节.md) · [PRD](docs/PRD.md) · [概要设计](docs/概要设计.md) · [详细设计](docs/详细设计.md) · [测试计划](docs/测试计划.md) · [部署计划](docs/部署计划.md) · [CI 运行记录](docs/github_action/CI运行记录.md) |
| [`python/`](python/) | Python 3.15（零依赖） | ByteBPE 分词器、PagedKVCache、RadixCache 前缀缓存、连续批处理调度器（chunked prefill / 抢占）、采样器、TTFT/TPOT 指标、迷你推理引擎 + CLI `demo`/`simulate` |
| [`cpp/`](cpp/) | C++17 + CMake | 分页块分配器、Radix 前缀树、环形队列、CPU 版 Paged Attention（朴素 + online softmax） |
| [`go/`](go/) | Go 1.27（标准库） | 令牌桶限流器、推理网关（`/healthz`、`/metrics`、`/v1/completions` 轮询转发与限流） |
| [`rust/`](rust/) | Rust 1.100（零依赖） | 令牌桶限流器、Prometheus 风格延迟直方图（分桶 + 分位数估计） |
| [`gpu/`](gpu/) | CUDA / Triton（**不在 CI 运行，需 GPU 机器实测**） | CUDA：向量加、行 softmax、Paged Attention decode kernel；Triton：Paged Attention decode + pytest + decode 基准脚本 |
| [`deploy/`](deploy/) | Docker / Docker Compose / Kubernetes | CPU 演示镜像、网关镜像、K8s 清单（Deployment/Service/HPA/Kueue Job 示例） |

### 快速开始

- **Python 主线**（可在本机直接运行，无需编译）：
  ```bash
  PYTHONPATH=python/src python -m llm_infra demo
  PYTHONPATH=python/src python -m llm_infra simulate
  ```
- **学习顺序**：先读 `docs/需求细节.md` → `docs/PRD.md` → `docs/概要设计.md` → `docs/详细设计.md`，再按 `python/` → `cpp/` → `go/` → `rust/` → `deploy/` 看代码与测试；每个功能独立 commit，可 `git log --oneline` 逐步对照。
- **编译验证**：C++ / Go / Rust / Docker / K8s 清单均由 GitHub Actions 在云端编译测试（`.github/workflows/ci-*.yml`），本机不需要装编译器；运行结论见 [docs/github_action/CI运行记录.md](docs/github_action/CI运行记录.md)。
- **GPU 实验**：见 [`gpu/README.md`](gpu/README.md)，在 NVIDIA GPU 机器上手动执行 `make ARCH=sm_XX run` 与 `pytest gpu/triton -q`。
- **部署**：见 [`docs/部署计划.md`](docs/部署计划.md) 与 [`deploy/k8s/README.md`](deploy/k8s/README.md)。
