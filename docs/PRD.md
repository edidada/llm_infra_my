# PRD（产品需求文档）

| 项目 | 内容 |
| --- | --- |
| 产品名称 | `llm_infra_my` —— 面向新手的 LLM Infra 多语言动手工程 |
| 文档版本 | v1.0 |
| 日期 | 2026-12-29 |
| 关联文档 | [需求细节](需求细节.md) · [概要设计](概要设计.md) · [详细设计](详细设计.md) · [测试计划](测试计划.md) · [部署计划](部署计划.md) |

## 1. 产品定位

一个**代码即教材**的开源学习仓库：把 `README.md` 里 LLM Infra 岗位的核心概念（分词、KV Cache、PagedAttention、RadixAttention 前缀缓存、连续批处理、采样、TTFT/TPOT 指标、CUDA/Triton 算子、推理网关、K8s 部署）用 Python / C++ / Go / Rust / CUDA / Triton 各自最小可运行的实现拆解出来，每个功能点一次提交、每个模块自动测试、每次推送 CI 全量编译验证。

一句话：**用不同语言各写一遍“推理引擎的一小块”，让新手能按 step 从概念走到代码。**

## 2. 用户画像

| 画像 | 特征 | 核心诉求 |
| --- | --- | --- |
| A. LLM Infra 求职新手（应届 / 转行） | 会一门语言，没做过推理系统；面试被问 PagedAttention、continuous batching、TTFT 答不全 | 代码能看懂、概念有对应实现、能对着 JD 复述 |
| B. 应用 / 平台工程师 | 用过 vLLM/SGLang API，没读过源码 | 理解请求在引擎内部的生命周期与关键数据结构 |
| C. 仓库维护者（用户本人） | 要持续扩展、验证、在 GPU 机器上补测试 | 小步提交、CI 自动验证、GPU 代码单独拿走即可跑 |

## 3. 痛点与机会

| 痛点 | 现状 | 本产品的解法 |
| --- | --- | --- |
| 源码门槛高 | vLLM / SGLang 代码百万行级、强依赖 GPU | 每个概念 100~300 行最小实现，纯 CPU 可测 |
| 概念零散 | 面试题、论文、博客各讲各的 | 用一条“请求生命周期”主线把分词 → 调度 → KV Cache → 采样 → 指标串起来 |
| 缺少工程验证 | 学了但不知道对不对 | 每模块确定性单元测试 + GitHub Actions 自动编译跑测 |
| GPU 代码难以本地验证 | 开发机没有 GPU | `gpu/` 目录单独隔离，CPU CI 不受影响，随时拿到 GPU 机器上跑 |

## 4. 产品目标与成功指标

| 目标 | 指标 | 目标值 |
| --- | --- | --- |
| 概念覆盖 | 对应 README 学习路线的核心概念覆盖数 | ≥ 10 个（BPE、KV Cache 分页、Radix 前缀缓存、连续批处理、chunked prefill、抢占、采样策略、TTFT/TPOT、推理网关、限流、直方图、CUDA/Triton 算子） |
| 工程可验证 | 5 条 CI workflow 全绿 | 100% 通过并归档 |
| 新手可读 | 单文件规模与注释 | 单文件 ≤ 约 350 行；关键函数有中文注释 |
| 可复现 | 测试确定性 | 重复运行结果一致，不依赖时间/网络/GPU |
| 可演进 | 提交粒度 | 一功能一 commit，历史可读 |

## 5. 功能地图（按学习路线）

| 学习阶段（来自 README） | 产品功能 | 语言 | 优先级 | 交付里程碑 |
| --- | --- | --- | --- | --- |
| 打底：系统与模型基础 | Byte-level BPE 分词器（FR-02） | Python | P0 | M1 |
| 深入：KV Cache 分页管理 | 分页 KV Cache 块管理器（FR-03） | Python | P0 | M1 |
| 深入：前缀缓存 RadixAttention | Radix 前缀缓存树（FR-04） | Python | P0 | M1 |
| 深入：连续批处理 / chunked prefill / 抢占 | 连续批处理调度器（FR-05） | Python | P0 | M1 |
| 打底：模型输出采样 | 采样器（FR-06） | Python | P0 | M1 |
| 硬指标：TTFT / TPOT / 吞吐 | 指标统计（FR-07） | Python | P0 | M1 |
| 上手：推理引擎迷你实现 | 迷你引擎 + CLI demo（FR-08） | Python | P0 | M1 |
| 打底：C++ 与操作系统内存管理 | 分页块分配器（FR-09） | C++ | P0 | M2 |
| 深入：前缀树与批处理队列 | Radix 前缀树 + 环形队列（FR-10） | C++ | P0 | M2 |
| 深入：PagedAttention 计算原理 | CPU 版 Paged Attention + online softmax（FR-11） | C++ | P0 | M2 |
| 实战：推理平台与网关 | 推理网关：路由/限流/指标（FR-12） | Go | P0 | M3 |
| 实战：稳定性基础设施 | 令牌桶 + 延迟直方图（FR-13） | Rust | P0 | M4 |
| 进阶：GPU 编程与优化 | CUDA/Triton paged attention kernel（FR-14） | CUDA/Triton | P1 | M5（用户后测） |
| 实战：K8s 生产化部署 | Dockerfile + K8s 清单（FR-15） | Docker/K8s | P1 | M6 |
| 工程化：CI 与自动化 | 多语言 CI + 运行记录归档（FR-16） | GitHub Actions | P0 | 贯穿 M1~M6 |

## 6. 典型用户旅程（Step by Step）

1. **读 README**：了解 LLM Infra 的岗位、要求、趋势（已有内容，保持不变）。
2. **读文档链**：需求细节 → PRD → 概要设计 → 详细设计 → 测试计划 → 部署计划，建立整体地图。
3. **跑 Python 主线**：查看 `python/src/llm_infra/`，按模块阅读代码与对应测试；在 CI 日志里看到 `pytest` 与 `python -m llm_infra demo` 的输出。
4. **读 C++**：对照 Python 的块分配器与 Radix 树，理解 C++ 版本的容器与内存回收差异；阅读 CPU 版 Paged Attention 的 online softmax 实现。
5. **读 Go 网关**：理解控制面如何做路由、限流、指标暴露。
6. **读 Rust 组件**：理解令牌桶与直方图如何在无第三方依赖下实现。
7. **GPU 实测（可选）**：按 `gpu/README.md` 在有 GPU 的机器上运行 CUDA 与 Triton 测试。
8. **部署体验（可选）**：按 `deploy/` 与部署计划构建镜像、在 K8s 中 dry-run 或部署。

## 7. 范围外

- 不实现真正的 Transformer 权重与前向计算；迷你引擎使用玩具模型验证工程链路。
- 不实现 HTTP 到 vLLM/SGLang 的完整 OpenAI 鉴权、流式 SSE 协议（网关只做最小可用转发与指标）。
- 不提供生产级 K8s Operator / GPU 调度器实现；Kueue / Volcano 仅以清单和文档形式说明。
- GPU 代码不承诺在 CI 中编译，必须由用户在 GPU 机器实测（见测试计划）。

## 8. 风险与对策

| 风险 | 影响 | 对策 |
| --- | --- | --- |
| 新版运行时（Python 3.15 等）在 Actions 不可用 | CI 失败 | 用 freshpin 重新解析回退版本并在 `docs/github_action/` 记录；不凭记忆写版本 |
| GPU 代码无法在 CI 验证 | 可能存在编译/数值错误 | 目录隔离 + `gpu/README.md` 明确标注“未验证”；提供主机端对照测试便于用户快速定位 |
| 本机不编译导致低级语法错误后知后觉 | 返工 | 每功能一次 push 并立即用 `gh run watch`/`gh run view --log-failed` 确认 |
| 文档与代码漂移 | 降低可信度 | 功能提交同步更新文档；最终归档时按实际实现修订 |
| 迷你引擎调度逻辑复杂容易有 bug | 测试失败 | 调度器采用清晰状态机 + 确定性用例逐条覆盖 |

## 9. 发布节奏（与提交对应）

| 版本 | 内容 | 验收 |
| --- | --- | --- |
| v0.1.0 | M0 文档体系 | 六份文档提交 |
| v0.2.0 | M1 Python 主线 | ci-python 全绿 |
| v0.3.0 | M2 C++ | ci-cpp 全绿 |
| v0.4.0 | M3 Go | ci-go 全绿 |
| v0.5.0 | M4 Rust | ci-rust 全绿 |
| v0.6.0 | M5 GPU 隔离代码 | 文件齐全，待 GPU 实测 |
| v0.7.0 | M6 部署产物 + 归档 | ci-deploy 全绿，归档完成 |

## 10. 待确认问题

- 是否需要继续扩展 Java / C# 实现（当前多语言已覆盖 Python、C++、Go、Rust + CUDA/Triton）？待用户确认。
- GPU 实测后的结果是否归档到 `docs/gpu_test/`？待用户确认。