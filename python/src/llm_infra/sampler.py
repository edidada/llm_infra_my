"""采样器（教学版）：把模型输出的 logits 变成下一个 token ID。

logits 是模型对词表中每个 token 打的“未归一化分数”，越大越可能被选中。
真实推理引擎支持多种采样策略，本文件实现最常用的四种：

1. temperature（温度）：logits / T。T→0 退化为贪心（取最大）；T>1 更随机；T<1 更保守。
2. top_k：只在分数最高的 k 个 token 里采样。
3. top_p（nucleus）：按概率从高到低累加，只保留累计概率刚达到 p 的最小集合。
4. repetition_penalty（重复惩罚）：对历史中出现过的 token 降权，缓解复读机现象。

确定性：使用内部 random.Random(seed)，相同 seed + 相同调用顺序 → 相同结果。
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class SamplingParams:
    """采样参数。"""

    temperature: float = 1.0  # 0 表示贪心
    top_k: int = 0  # 0 表示不启用
    top_p: float = 1.0  # 1.0 表示不启用
    repetition_penalty: float = 1.0  # 1.0 表示不惩罚

    def __post_init__(self) -> None:
        if self.temperature < 0:
            raise ValueError("temperature 必须 >= 0")
        if self.top_k < 0:
            raise ValueError("top_k 必须 >= 0")
        if not (0.0 < self.top_p <= 1.0):
            raise ValueError("top_p 必须在 (0, 1] 内")
        if self.repetition_penalty <= 0:
            raise ValueError("repetition_penalty 必须 > 0")


class Sampler:
    """有状态的采样器：内部持有随机数生成器，保证可复现。"""

    def __init__(self, seed: int = 0) -> None:
        self.rng = random.Random(seed)

    def sample(
        self,
        logits: Sequence[float],
        params: SamplingParams | None = None,
        history: Sequence[int] = (),
    ) -> int:
        """从 logits 中采样一个 token ID。

        参数：
            logits  : 长度为词表大小的分数序列
            params  : 采样参数，None 使用默认值（temperature=1, 不裁剪）
            history : 历史 token（prompt + 已生成），用于 repetition_penalty
        返回：
            选中的 token 下标
        """
        if len(logits) == 0:
            raise ValueError("logits 不能为空")
        p = params or SamplingParams()
        scores = [float(v) for v in logits]

        # 1) 重复惩罚：history 中出现的每个不同 token 只惩罚一次
        if p.repetition_penalty != 1.0 and history:
            seen: set[int] = set()
            for token_id in history:
                if token_id in seen:
                    continue
                seen.add(token_id)
                if 0 <= token_id < len(scores):
                    if scores[token_id] > 0:
                        scores[token_id] /= p.repetition_penalty
                    else:
                        scores[token_id] *= p.repetition_penalty

        # 2) temperature == 0：贪心解码（并列时取下标最小）
        if p.temperature == 0.0:
            best = 0
            for i in range(1, len(scores)):
                if scores[i] > scores[best]:
                    best = i
            return best

        # 3) 温度缩放
        scaled = [s / p.temperature for s in scores]
        n = len(scaled)

        # 4) top_k：按分数降序（同分下标升序）取前 k 个候选
        order = sorted(range(n), key=lambda i: (-scaled[i], i))
        if p.top_k > 0 and p.top_k < n:
            order = order[: p.top_k]

        # 5) softmax（先减最大值防 exp 溢出）
        max_score = max(scaled[i] for i in order)
        exps = [math.exp(scaled[i] - max_score) for i in order]
        total = sum(exps)
        probs = [e / total for e in exps]

        # 6) top_p：按概率降序累加，保留累计概率首次 >= top_p 为止的候选（至少 1 个）
        if p.top_p < 1.0:
            kept_order: list[int] = []
            kept_probs: list[float] = []
            cumulative = 0.0
            for idx, prob in zip(order, probs):
                kept_order.append(idx)
                kept_probs.append(prob)
                cumulative += prob
                if cumulative >= p.top_p:
                    break
            kept_total = sum(kept_probs)
            order = kept_order
            probs = [prob / kept_total for prob in kept_probs]

        # 7) 轮盘赌采样
        r = self.rng.random()
        acc = 0.0
        for idx, prob in zip(order, probs):
            acc += prob
            if r < acc:
                return idx
        return order[-1]  # 浮点误差兜底