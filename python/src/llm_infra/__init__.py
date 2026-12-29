"""llm_infra：面向新手的 LLM Infra 最小实现集合。

模块与 README 学习路线的对应关系：
- tokenizer   : Byte-level BPE 分词器（打底：模型基础）
- kv_cache    : 分页 KV Cache 块管理器（深入：KV Cache 分页管理）
- radix_cache : RadixAttention 风格前缀缓存树（深入：前缀缓存）
- scheduler   : 连续批处理调度器（深入：连续批处理 / chunked prefill / 抢占）
- sampler     : 采样策略（打底：模型输出）
- metrics     : TTFT / TPOT / 吞吐等硬指标
- engine      : 把以上模块串成端到端迷你推理引擎
"""

__version__ = "0.1.0"