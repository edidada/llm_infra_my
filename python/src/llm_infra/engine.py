"""迷你推理引擎（教学版）：把前面所有模块串成端到端生成流程。

请求生命周期（对应 README 里的“推理引擎核心流程”）：
    prompt 文本
      -> ByteBPE.encode                    （分词器）
      -> scheduler.add_request             （进入等待队列）
      -> scheduler.step() 循环：
           prefill chunk -> KV 块分配     （PagedKVCache）
           decode        -> KV 块追加/抢占
      -> ToyModel.logits                   （模型前向，这里用确定性玩具模型代替）
      -> Sampler.sample                    （采样下一个 token）
      -> MetricsTracker 记录 TTFT/TPOT     （指标）
      -> ByteBPE.decode -> 输出文本

ToyModel 不是真正的 Transformer：它用 (最后一个 token, 上下文长度) 做整数散列，
为词表中每个 token 生成确定性的“分数”，这样可以在没有权重、没有 GPU 的情况下
完整测试调度、KV 管理、采样、指标这些工程链路。
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass
from typing import Sequence

from .metrics import MetricsTracker, RequestMetrics
from .sampler import Sampler, SamplingParams
from .scheduler import ContinuousBatchScheduler, SchedulerConfig
from .tokenizer import ByteBPE


class ToyModel:
    """确定性的玩具语言模型：同一上下文总是输出同样的 logits。"""

    def __init__(self, vocab_size: int = 256) -> None:
        if vocab_size <= 0:
            raise ValueError("vocab_size 必须为正整数")
        self.vocab_size = vocab_size

    def logits(self, context: Sequence[int]) -> list[float]:
        """根据上下文返回长度为 vocab_size 的分数列表，范围 [-2, 2]。"""
        last = context[-1] if context else 0
        pos = len(context)
        # 用整数散列保证跨进程、跨平台结果一致（Python 内置 hash 对字符串有随机盐）
        seed = (last * 2654435761 + pos * 40503) % (2**31)
        rng = random.Random(seed)
        return [rng.uniform(-2.0, 2.0) for _ in range(self.vocab_size)]


@dataclass
class GenerationResult:
    """单条请求的生成结果与指标。"""

    text: str
    prompt_ids: list[int]
    output_ids: list[int]
    metrics: RequestMetrics
    preemptions: int = 0


class MiniEngine:
    """把分词器、玩具模型、调度器、采样器、指标统计组合在一起的迷你引擎。"""

    def __init__(
        self,
        vocab_size: int = 256,
        config: SchedulerConfig | None = None,
        seed: int = 0,
    ) -> None:
        self.tokenizer = ByteBPE()
        self.model = ToyModel(vocab_size)
        self.config = config or SchedulerConfig()
        self.scheduler = ContinuousBatchScheduler(self.config)
        self.sampler = Sampler(seed=seed)
        self.metrics = MetricsTracker()
        self._next_seq = 0

    def _new_seq_id(self) -> str:
        self._next_seq += 1
        return f"req-{self._next_seq}"

    def generate_batch(
        self,
        prompts: Sequence[str],
        max_new_tokens: int = 8,
        params: SamplingParams | None = None,
    ) -> list[GenerationResult]:
        """批量生成：所有 prompt 一次性加入调度器，由连续批处理统一调度到完成。"""
        prompt_list = list(prompts)
        if not prompt_list:
            return []
        params = params or SamplingParams()

        seq_ids: list[str] = []
        prompt_ids: dict[str, list[int]] = {}
        outputs: dict[str, list[int]] = {}
        preemptions: dict[str, int] = {}

        for prompt in prompt_list:
            ids = self.tokenizer.encode(prompt) or [0]  # 空 prompt 用 token 0 占位
            seq_id = self._new_seq_id()
            self.scheduler.add_request(seq_id, prompt_len=len(ids), max_new_tokens=max_new_tokens)
            self.metrics.record_arrival(seq_id, len(ids), time.perf_counter())
            seq_ids.append(seq_id)
            prompt_ids[seq_id] = ids
            outputs[seq_id] = []
            preemptions[seq_id] = 0

        while not self.scheduler.is_idle():
            plan = self.scheduler.step()

            # 被抢占的序列：简化模型丢弃已输出 token 并重新生成（与调度器“重算”一致）
            for pid in plan.preempted:
                outputs[pid].clear()
                self.metrics.reset_output_tokens(pid)
                preemptions[pid] += 1

            # 本 step 需要采样的序列：prefill 最后一块 → 采样第 1 个 token；decode → 采样下一个
            for pid in plan.sampled:
                context = prompt_ids[pid] + outputs[pid]
                logits = self.model.logits(context)
                token = self.sampler.sample(logits, params, history=context)
                outputs[pid].append(token)
                now = time.perf_counter()
                if len(outputs[pid]) == 1:
                    self.metrics.record_first_token(pid, now)
                self.metrics.record_token(pid)

            for pid in plan.finished:
                self.metrics.record_finished(pid, time.perf_counter())

            if plan.is_empty():
                # 调度器既不空闲又给不出任何工作：多半是配置不合理，直接报错避免死循环
                raise RuntimeError("调度无进展：请检查 SchedulerConfig 与请求参数")

        results: list[GenerationResult] = []
        for seq_id in seq_ids:  # 按输入顺序返回
            output_ids = outputs[seq_id]
            results.append(
                GenerationResult(
                    text=self.tokenizer.decode(output_ids),
                    prompt_ids=prompt_ids[seq_id],
                    output_ids=output_ids,
                    metrics=self.metrics.get(seq_id),
                    preemptions=preemptions[seq_id],
                )
            )
        return results