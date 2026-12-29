"""分页 KV Cache 块管理器（教学版）。

背景：自回归解码时，每个 token 都要保存它自己的 Key / Value 向量（KV Cache）。
如果每个请求按最大长度预分配连续显存，会造成巨大浪费。

PagedAttention 的思路（操作系统分页的翻版）：
    1. 把 KV Cache 切成固定大小的物理块（block），每块可放 block_size 个 token；
    2. 每个序列维护一张 block table：逻辑块号 -> 物理块号；
    3. 块可以按需分配，最后一块允许只用一部分（内部碎片）；
    4. 前缀共享 / beam search 时用 fork 复制块表，并给每个块加引用计数，
       最后一个持有者释放时物理块才真正回到空闲池。

本模块只管理“块的归属与数量”，不保存具体的 K/V 数值（数值计算见 C++ 版 Paged Attention）。
"""

from __future__ import annotations


class OutOfBlocksError(RuntimeError):
    """空闲物理块不足，无法满足本次分配 / 追加。"""


class PagedKVCache:
    """分页 KV Cache 的物理块管理器。"""

    def __init__(self, num_blocks: int, block_size: int = 16) -> None:
        if num_blocks <= 0:
            raise ValueError("num_blocks 必须为正整数")
        if block_size <= 0:
            raise ValueError("block_size 必须为正整数")
        self.num_blocks = num_blocks
        self.block_size = block_size
        # 空闲块栈：先弹出编号小的块，方便测试观察
        self._free_blocks: list[int] = list(range(num_blocks - 1, -1, -1))
        self._ref_counts: list[int] = [0] * num_blocks
        self._tables: dict[str, list[int]] = {}  # seq_id -> 物理块列表（即 block table）
        self._lens: dict[str, int] = {}  # seq_id -> 已占用的 token 数

    # ---------- 统计属性 ----------
    @property
    def num_free_blocks(self) -> int:
        return len(self._free_blocks)

    @property
    def num_used_blocks(self) -> int:
        return self.num_blocks - len(self._free_blocks)

    @property
    def utilization(self) -> float:
        """块利用率 = 在用块数 / 总块数，范围 [0, 1]。"""
        return self.num_used_blocks / self.num_blocks

    # ---------- 计算与查询 ----------
    def blocks_needed(self, num_tokens: int) -> int:
        """存放 num_tokens 个 token 需要多少物理块：ceil(num_tokens / block_size)。"""
        if num_tokens < 0:
            raise ValueError("num_tokens 不能为负数")
        if num_tokens == 0:
            return 0
        return (num_tokens + self.block_size - 1) // self.block_size

    def can_allocate(self, seq_id: str, num_tokens: int) -> bool:
        """新序列 seq_id 申请 num_tokens 个位置时，空闲块是否足够。"""
        if seq_id in self._tables:
            raise ValueError(f"序列已存在: {seq_id}")
        return self.blocks_needed(num_tokens) <= self.num_free_blocks

    def blocks_to_append(self, seq_id: str, n: int = 1) -> int:
        """追加 n 个 token 需要新分配多少块（用于调度器提前检查容量）。"""
        if n < 0:
            raise ValueError("n 不能为负数")
        if seq_id not in self._tables:
            raise KeyError(seq_id)
        old_len = self._lens[seq_id]
        return self.blocks_needed(old_len + n) - len(self._tables[seq_id])

    def block_table(self, seq_id: str) -> list[int]:
        """返回序列的 block table 副本（逻辑块号 -> 物理块号）。"""
        return list(self._tables[seq_id])

    def seq_len(self, seq_id: str) -> int:
        return self._lens[seq_id]

    def ref_count(self, block_id: int) -> int:
        """某个物理块的引用计数（fork 共享后会大于 1）。"""
        return self._ref_counts[block_id]

    def allocated_slots(self) -> int:
        """所有在用块能容纳的 token 槽位总数。"""
        return self.num_used_blocks * self.block_size

    def internal_waste(self) -> int:
        """内部碎片：已分配槽位数 - 实际 token 数（每个序列最后一块没用满的部分）。"""
        return self.allocated_slots() - sum(self._lens.values())

    # ---------- 分配 / 追加 / 共享 / 释放 ----------
    def allocate(self, seq_id: str, num_tokens: int = 0) -> list[int]:
        """为新序列分配可容纳 num_tokens 个 token 的物理块，返回新分配的块号。

        块不足时抛 OutOfBlocksError，且不改变任何状态（原子性）。
        """
        if seq_id in self._tables:
            raise ValueError(f"序列已存在: {seq_id}")
        need = self.blocks_needed(num_tokens)
        if need > self.num_free_blocks:
            raise OutOfBlocksError(
                f"需要 {need} 块，空闲仅 {self.num_free_blocks} 块"
            )
        new_blocks = [self._free_blocks.pop() for _ in range(need)]
        for block in new_blocks:
            self._ref_counts[block] = 1
        self._tables[seq_id] = new_blocks
        self._lens[seq_id] = num_tokens
        return list(new_blocks)

    def append_tokens(self, seq_id: str, n: int = 1) -> list[int]:
        """给已有序列追加 n 个 token 的容量；跨块时分配新块。返回新分配的块号。

        先检查再分配：块不足抛 OutOfBlocksError 时不改变任何状态。
        """
        if n <= 0:
            raise ValueError("n 必须为正整数")
        if seq_id not in self._tables:
            raise KeyError(seq_id)
        need = self.blocks_to_append(seq_id, n)
        if need > self.num_free_blocks:
            raise OutOfBlocksError(
                f"追加 {n} 个 token 需要 {need} 块，空闲仅 {self.num_free_blocks} 块"
            )
        new_blocks = [self._free_blocks.pop() for _ in range(need)]
        for block in new_blocks:
            self._ref_counts[block] = 1
        self._tables[seq_id].extend(new_blocks)
        self._lens[seq_id] += n
        return list(new_blocks)

    def fork(self, seq_id: str, new_seq_id: str) -> None:
        """共享复制：new_seq_id 与原序列共用同一批物理块，引用计数 +1（写时复制的基础）。"""
        if seq_id not in self._tables:
            raise KeyError(seq_id)
        if new_seq_id in self._tables:
            raise ValueError(f"序列已存在: {new_seq_id}")
        shared = self._tables[seq_id]
        for block in shared:
            self._ref_counts[block] += 1
        self._tables[new_seq_id] = list(shared)
        self._lens[new_seq_id] = self._lens[seq_id]

    def free(self, seq_id: str) -> int:
        """释放序列：每个块引用计数 -1，归零的块回到空闲池。返回真正释放的物理块数。"""
        if seq_id not in self._tables:
            raise KeyError(seq_id)
        freed = 0
        for block in self._tables.pop(seq_id):
            self._ref_counts[block] -= 1
            if self._ref_counts[block] == 0:
                self._free_blocks.append(block)
                freed += 1
        del self._lens[seq_id]
        return freed