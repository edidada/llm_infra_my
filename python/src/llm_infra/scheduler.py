"""连续批处理调度器（教学版）：vLLM continuous batching 的核心思想。

为什么需要连续批处理？
    传统“静态批处理”要等一批请求全部生成完才能收下一批，短请求等长请求、GPU 空转。
    连续批处理以“一次模型前向（一个 step）”为调度粒度：
        - 每个 step 先让所有 running 中的序列各解码 1 个 token；
        - 剩余的 token 预算再接纳 waiting 中的新请求做 prefill；
        - 请求生成的 token 数达到 max_new_tokens 后立即结束并释放 KV 块。

关键概念：
    - token 预算（max_num_batched_tokens）：一次 step 最多处理多少个 token；
    - chunked prefill：长 prompt 的 prefill 可以拆成多个 chunk，逐步写入 KV；
    - 抢占（preemption）：KV 块不够时，把优先级最低（running 末尾）的序列移出、
      释放它的块并放回 waiting 队首（本教学实现采用“重算”策略：丢弃已有进度重跑）。

约定（与 engine.py 配合）：
    - prefill 完成（is_last=True）时，引擎基于 prompt 采样第 1 个输出 token（generated=1）；
    - 之后每个 decode step 追加 1 个 KV 槽并再采样 1 个 token（generated += 1）；
    - generated == max_new_tokens 时序列完成，KV 块立刻回收。
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

from .kv_cache import PagedKVCache


@dataclass(frozen=True)
class SchedulerConfig:
    """调度器配置。"""

    max_num_seqs: int = 4  # 同时运行的序列数上限
    max_num_batched_tokens: int = 256  # 每个 step 的 token 预算
    max_model_len: int = 1024  # prompt_len + max_new_tokens 上限
    block_size: int = 16  # KV 块大小（每块容纳的 token 数）
    num_blocks: int = 64  # 物理块总数
    chunked_prefill: bool = True  # 是否允许把 prefill 拆成多个 chunk


@dataclass
class Sequence:
    """一个推理请求的调度状态。"""

    seq_id: str
    prompt_len: int
    max_new_tokens: int
    generated: int = 0  # 已采样的输出 token 数
    computed_tokens: int = 0  # 已写入 KV Cache 的 token 数（prompt 部分）
    state: str = "waiting"  # waiting / prefill / running / finished


@dataclass
class PrefillChunk:
    """本 step 要为一个序列 prefill 的 token 区间 [start, end)。"""

    seq_id: str
    start: int
    end: int
    is_last: bool


@dataclass
class StepPlan:
    """一个调度步的执行计划，由引擎按此调用模型与采样器。"""

    prefills: list[PrefillChunk] = field(default_factory=list)
    decodes: list[str] = field(default_factory=list)
    sampled: list[str] = field(default_factory=list)
    finished: list[str] = field(default_factory=list)
    preempted: list[str] = field(default_factory=list)

    def is_empty(self) -> bool:
        return not (self.prefills or self.decodes or self.sampled or self.finished or self.preempted)


class ContinuousBatchScheduler:
    """迭代级批处理调度器。"""

    def __init__(self, config: SchedulerConfig | None = None) -> None:
        self.config = config or SchedulerConfig()
        cfg = self.config
        if (
            cfg.max_num_seqs <= 0
            or cfg.max_num_batched_tokens <= 0
            or cfg.max_model_len <= 0
            or cfg.block_size <= 0
            or cfg.num_blocks <= 0
        ):
            raise ValueError("SchedulerConfig 的所有数值配置必须为正整数")
        self.kv = PagedKVCache(cfg.num_blocks, cfg.block_size)
        self.waiting: deque[Sequence] = deque()  # 等待 prefill（或被抢占重算）的序列
        self.running: list[Sequence] = []  # 正在 decode 的序列，末尾优先级最低
        self._sequences: dict[str, Sequence] = {}
        self._kv_seqs: set[str] = set()  # 已经在 PagedKVCache 中建立块表的序列

    # ---------- 观察接口 ----------
    @property
    def num_waiting(self) -> int:
        return len(self.waiting)

    @property
    def num_running(self) -> int:
        return len(self.running)

    def is_idle(self) -> bool:
        return not self.waiting and not self.running

    def get_sequence(self, seq_id: str) -> Sequence | None:
        return self._sequences.get(seq_id)

    # ---------- 内部辅助 ----------
    def _ensure_kv(self, seq_id: str) -> None:
        if seq_id not in self._kv_seqs:
            self.kv.allocate(seq_id, 0)
            self._kv_seqs.add(seq_id)

    def _free_kv(self, seq_id: str) -> int:
        freed = self.kv.free(seq_id)
        self._kv_seqs.discard(seq_id)
        return freed

    def _pick_victim(self, exclude: str, scheduled: set[str]) -> Sequence | None:
        """从 running 末尾向前找一个可抢占的序列（优先级最低且本步尚未执行）。"""
        for seq in reversed(self.running):
            if seq.seq_id == exclude or seq.seq_id in scheduled:
                continue
            return seq
        return None

    def _preempt(self, seq: Sequence, plan: StepPlan) -> None:
        """抢占：释放 KV 块、清空进度、放回 waiting 队首（简化：重算）。"""
        self._free_kv(seq.seq_id)
        seq.state = "waiting"
        seq.computed_tokens = 0
        seq.generated = 0
        self.running.remove(seq)
        self.waiting.appendleft(seq)
        plan.preempted.append(seq.seq_id)

    # ---------- 公开接口 ----------
    def add_request(self, seq_id: str, prompt_len: int, max_new_tokens: int) -> Sequence:
        """把一个新请求加入 waiting 队尾。参数非法抛 ValueError。"""
        if seq_id in self._sequences:
            raise ValueError(f"seq_id 已存在: {seq_id}")
        if prompt_len < 1:
            raise ValueError("prompt_len 必须 >= 1")
        if max_new_tokens < 1:
            raise ValueError("max_new_tokens 必须 >= 1")
        if prompt_len + max_new_tokens > self.config.max_model_len:
            raise ValueError(
                f"prompt_len + max_new_tokens 超过 max_model_len={self.config.max_model_len}"
            )
        capacity = self.config.num_blocks * self.config.block_size
        if prompt_len + max_new_tokens > capacity:
            raise ValueError(
                f"单个请求最多占用 {capacity} 个 token 的 KV 容量，请求需要 {prompt_len + max_new_tokens}"
            )
        seq = Sequence(seq_id=seq_id, prompt_len=prompt_len, max_new_tokens=max_new_tokens)
        self.waiting.append(seq)
        self._sequences[seq_id] = seq
        return seq

    def step(self) -> StepPlan:
        """执行一个调度步，返回本步计划；KV 块分配/回收与序列状态同步更新。"""
        plan = StepPlan()
        budget = self.config.max_num_batched_tokens

        # ---------- 1) Decode 阶段：运行中的序列每个分配 1 个 token 预算 ----------
        scheduled: set[str] = set()  # 本步已调度过的序列，防止重置下标后重复调度
        idx = 0
        while budget > 0 and idx < len(self.running):
            seq = self.running[idx]
            if seq.seq_id in scheduled:
                idx += 1
                continue
            need = self.kv.blocks_to_append(seq.seq_id, 1)
            if need > self.kv.num_free_blocks:
                # KV 块不足：抢占一个低优先级序列
                victim = self._pick_victim(exclude=seq.seq_id, scheduled=scheduled)
                if victim is None:
                    break  # 没有可抢占的对象，本步无法再解码该序列
                self._preempt(victim, plan)
                idx = 0  # running 列表发生了变化，从头重新扫描（已调度的会被跳过）
                continue
            self.kv.append_tokens(seq.seq_id, 1)
            seq.computed_tokens += 1
            seq.generated += 1
            budget -= 1
            scheduled.add(seq.seq_id)
            plan.decodes.append(seq.seq_id)
            plan.sampled.append(seq.seq_id)
            if seq.generated >= seq.max_new_tokens:
                # 本 step 采到了最后一个 token：结束并回收 KV 块
                self._free_kv(seq.seq_id)
                seq.state = "finished"
                plan.finished.append(seq.seq_id)
                self.running.remove(seq)
                idx = 0
            else:
                idx += 1

        # ---------- 2) Prefill 阶段：用剩余预算接纳 waiting 中的请求 ----------
        while budget > 0 and self.waiting and len(self.running) < self.config.max_num_seqs:
            seq = self.waiting[0]
            remaining = seq.prompt_len - seq.computed_tokens
            if not self.config.chunked_prefill:
                if remaining > budget:
                    break
                chunk = remaining
            else:
                chunk = min(remaining, budget)
            if chunk <= 0:
                break

            self._ensure_kv(seq.seq_id)
            need = self.kv.blocks_to_append(seq.seq_id, chunk)
            if need > self.kv.num_free_blocks:
                if not self.config.chunked_prefill:
                    # 本步放不下完整 prompt：归还空块表，下一 step 再试
                    self._free_kv(seq.seq_id)
                    break
                # chunked prefill：把 chunk 缩小到当前空闲块 + 已分配块能容纳的最大 token 数
                current_blocks = len(self.kv.block_table(seq.seq_id))
                max_fit = (
                    (current_blocks + self.kv.num_free_blocks) * self.config.block_size
                    - seq.computed_tokens
                )
                if max_fit <= 0:
                    self._free_kv(seq.seq_id)
                    break
                chunk = min(chunk, max_fit)

            self.kv.append_tokens(seq.seq_id, chunk)
            start = seq.computed_tokens
            end = start + chunk
            seq.computed_tokens = end
            budget -= chunk
            is_last = end >= seq.prompt_len
            plan.prefills.append(PrefillChunk(seq.seq_id, start, end, is_last))
            self.waiting.popleft()
            if is_last:
                # prompt 算完，立刻产生第 1 个输出 token
                seq.generated = 1
                plan.sampled.append(seq.seq_id)
                if seq.generated >= seq.max_new_tokens:
                    self._free_kv(seq.seq_id)
                    seq.state = "finished"
                    plan.finished.append(seq.seq_id)
                else:
                    seq.state = "running"
                    self.running.append(seq)
            else:
                # prompt 还没算完：保留在队首，下个 step 继续 prefill（独占剩余预算）
                seq.state = "prefill"
                self.waiting.appendleft(seq)
                break

        return plan