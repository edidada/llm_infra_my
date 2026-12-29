"""推理服务硬指标统计（TTFT / TPOT / 吞吐 / 前缀缓存命中率）。

面试和岗位 JD 里经常出现的几个指标：

- TTFT（Time To First Token）：请求到达 → 第一个输出 token 产生的时间，受 prefill 与排队影响。
- TPOT（Time Per Output Token）：首 token 之后，平均每生成一个输出 token 的耗时，反映 decode 速度。
       TPOT = (finish_time - first_token_time) / (output_tokens - 1)
- 输出吞吐（output_throughput）：单位时间内生成的 token 数（tokens/s）。
- 请求吞吐（request_throughput）：单位时间内完成的请求数（req/s）。
- 前缀缓存命中率（cache_hit_rate）：命中的前缀 token 数 / 查询的 token 数。

设计：MetricsTracker 只被动接收时间戳事件，不依赖系统时钟（时间由调用方传入），
因此单元测试可以手算核对。
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class RequestMetrics:
    """单个请求的指标记录。"""

    seq_id: str
    prompt_tokens: int
    arrival_time: float
    first_token_time: float | None = None
    finish_time: float | None = None
    output_tokens: int = 0

    @property
    def ttft(self) -> float | None:
        """首 token 延迟；还没有产出首 token 时为 None。"""
        if self.first_token_time is None:
            return None
        return self.first_token_time - self.arrival_time

    @property
    def latency(self) -> float | None:
        """端到端延迟；未完成时为 None。"""
        if self.finish_time is None:
            return None
        return self.finish_time - self.arrival_time

    @property
    def tpot(self) -> float | None:
        """平均每输出 token 耗时；只有一个输出 token 时定义为 0.0。"""
        if self.first_token_time is None or self.finish_time is None:
            return None
        if self.output_tokens <= 1:
            return 0.0
        return (self.finish_time - self.first_token_time) / (self.output_tokens - 1)


def _mean(values: list[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)


def _percentile(values: list[float], percentile: float) -> float | None:
    """最近秩法分位数：排序后取下标 ceil(p/100 * n) - 1（clamp 到 [0, n-1]）。"""
    if not values:
        return None
    ordered = sorted(values)
    n = len(ordered)
    rank = math.ceil(percentile / 100.0 * n) - 1
    index = min(max(rank, 0), n - 1)
    return ordered[index]


class MetricsTracker:
    """请求指标收集与汇总。"""

    def __init__(self) -> None:
        self._requests: dict[str, RequestMetrics] = {}
        self._order: list[str] = []  # 记录登记顺序，保证 summary 统计可控
        self._cache_query_tokens = 0
        self._cache_matched_tokens = 0

    # ---------- 内部 ----------
    def _get(self, seq_id: str) -> RequestMetrics:
        if seq_id not in self._requests:
            raise KeyError(seq_id)
        return self._requests[seq_id]

    # ---------- 事件记录 ----------
    def record_arrival(self, seq_id: str, prompt_tokens: int, now: float) -> None:
        """登记一个新到达的请求；重复的 seq_id 抛 ValueError。"""
        if seq_id in self._requests:
            raise ValueError(f"请求已存在: {seq_id}")
        self._requests[seq_id] = RequestMetrics(
            seq_id=seq_id, prompt_tokens=prompt_tokens, arrival_time=now
        )
        self._order.append(seq_id)

    def record_first_token(self, seq_id: str, now: float) -> None:
        """记录首个输出 token 的时间；幂等（已记录过则忽略，兼容抢占后重算）。"""
        metrics = self._get(seq_id)
        if metrics.first_token_time is None:
            metrics.first_token_time = now

    def record_token(self, seq_id: str, n: int = 1) -> None:
        """累计输出 token 数。"""
        if n < 0:
            raise ValueError("n 不能为负数")
        self._get(seq_id).output_tokens += n

    def record_finished(self, seq_id: str, now: float) -> None:
        """记录请求结束时间。"""
        self._get(seq_id).finish_time = now

    def reset_output_tokens(self, seq_id: str) -> None:
        """抢占重算时清空该请求已统计的输出 token 数（首 token 时间保留）。"""
        self._get(seq_id).output_tokens = 0

    def record_prefix_cache(self, query_tokens: int, matched_tokens: int) -> None:
        """累计前缀缓存查询 token 数与命中 token 数。"""
        if query_tokens < 0 or matched_tokens < 0:
            raise ValueError("token 数不能为负数")
        self._cache_query_tokens += query_tokens
        self._cache_matched_tokens += matched_tokens

    # ---------- 查询与汇总 ----------
    def get(self, seq_id: str) -> RequestMetrics:
        return self._get(seq_id)

    @property
    def cache_hit_rate(self) -> float:
        if self._cache_query_tokens == 0:
            return 0.0
        return self._cache_matched_tokens / self._cache_query_tokens

    def summary(self) -> dict:
        """汇总所有请求的指标；没有样本的统计量返回 None。"""
        reqs = [self._requests[seq_id] for seq_id in self._order]
        completed = [r for r in reqs if r.finish_time is not None]
        ttfts = [r.ttft for r in reqs if r.ttft is not None]
        tpots = [r.tpot for r in completed if r.tpot is not None]
        output_tokens = sum(r.output_tokens for r in reqs)
        completed_output_tokens = sum(r.output_tokens for r in completed)

        if completed:
            first_arrival = min(r.arrival_time for r in completed)
            last_finish = max(r.finish_time for r in completed if r.finish_time is not None)
            span = last_finish - first_arrival
        else:
            span = 0.0
        if span > 0:
            output_throughput = completed_output_tokens / span
            request_throughput = len(completed) / span
        else:
            output_throughput = 0.0
            request_throughput = 0.0

        return {
            "requests": len(reqs),
            "completed": len(completed),
            "prompt_tokens": sum(r.prompt_tokens for r in reqs),
            "output_tokens": output_tokens,
            "ttft_mean": _mean(ttfts),
            "ttft_p50": _percentile(ttfts, 50),
            "ttft_p95": _percentile(ttfts, 95),
            "tpot_mean": _mean(tpots),
            "output_throughput": output_throughput,
            "request_throughput": request_throughput,
            "cache_hit_rate": self.cache_hit_rate,
        }