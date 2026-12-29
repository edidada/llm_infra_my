"""Byte-level BPE 分词器（教学版）。

为什么要分词？
    模型只认识整数 ID，不认识字符串。分词器负责把文本切成 token 列表，
    推理时模型每次预测的也是“下一个 token 的 ID”。

什么是 Byte-level BPE？
    1. 先把文本按 UTF-8 转成字节序列（0~255），所以任何字符（中文、emoji）都能表示；
    2. 统计相邻字节对的出现次数，把最高频的一对合并成一个新 token（ID 256、257……）；
    3. 重复合并直到达到目标词表大小。
    解码时按合并规则反过来拼回字节，再按 UTF-8 解码成字符串。

新手对照点：
    - 真实大模型（如 Qwen、Llama）的词表有 10 万+，但算法就是这个“训练合并规则 + 按规则编码”。
    - 推理引擎里的 prompt_len / output_tokens 就是以 token 为单位的计数。
"""

from __future__ import annotations

from typing import Sequence

BASE_VOCAB_SIZE = 256  # 0..255 表示单个字节


class ByteBPE:
    """Byte-level BPE 分词器，纯标准库实现。"""

    def __init__(self, merges: Sequence[tuple[int, int]] | None = None) -> None:
        self.merges: list[tuple[int, int]] = [(int(a), int(b)) for a, b in (merges or [])]
        # rank 越小优先级越高：编码时总是先合并 rank 最小的相邻对
        self._rank: dict[tuple[int, int], int] = {
            pair: rank for rank, pair in enumerate(self.merges)
        }
        # 每个 id 对应的字节片段，便于 O(1) 解码
        self._id_to_bytes: list[bytes] = [bytes([b]) for b in range(BASE_VOCAB_SIZE)]
        for idx, (a, b) in enumerate(self.merges):
            limit = BASE_VOCAB_SIZE + idx  # 合并规则只能引用已经存在的 id
            if not (0 <= a < limit and 0 <= b < limit):
                raise ValueError(f"第 {idx} 条合并规则引用了尚未存在的 id: ({a}, {b})")
            self._id_to_bytes.append(self._id_to_bytes[a] + self._id_to_bytes[b])

    @property
    def vocab_size(self) -> int:
        """当前词表大小 = 256 个基础字节 + 合并规则数。"""
        return BASE_VOCAB_SIZE + len(self.merges)

    @classmethod
    def train(cls, text: str, vocab_size: int = 300) -> "ByteBPE":
        """在给定文本上学习合并规则。

        规则：
        - 每次统计相邻对频次，选择出现次数最多且 >= 2 的对；
        - 频次并列时选字典序最小的对，保证训练结果确定；
        - 合并所有不重叠的出现（从左到右），新增一个 id；
        - 达到 vocab_size 或没有可合并的相邻对时停止。
        """
        ids = list(text.encode("utf-8"))
        merges: list[tuple[int, int]] = []
        while BASE_VOCAB_SIZE + len(merges) < vocab_size:
            counts: dict[tuple[int, int], int] = {}
            for left, right in zip(ids, ids[1:]):
                pair = (left, right)
                counts[pair] = counts.get(pair, 0) + 1
            best_pair: tuple[int, int] | None = None
            best_count = 1  # 至少出现 2 次才有合并价值
            for pair in sorted(counts):  # 排序保证并列时取字典序最小的对
                if counts[pair] > best_count:
                    best_count = counts[pair]
                    best_pair = pair
            if best_pair is None:
                break
            new_id = BASE_VOCAB_SIZE + len(merges)
            merges.append(best_pair)
            merged: list[int] = []
            i = 0
            while i < len(ids):
                if (
                    i + 1 < len(ids)
                    and ids[i] == best_pair[0]
                    and ids[i + 1] == best_pair[1]
                ):
                    merged.append(new_id)
                    i += 2
                else:
                    merged.append(ids[i])
                    i += 1
            ids = merged
        return cls(merges)

    def encode(self, text: str) -> list[int]:
        """把文本编码成 token ID 列表。空串返回空列表。"""
        ids = list(text.encode("utf-8"))
        while len(ids) >= 2:
            # 1) 找到当前序列里 rank 最小的已知相邻对
            best_rank: int | None = None
            best_pair: tuple[int, int] | None = None
            for left, right in zip(ids, ids[1:]):
                pair = (left, right)
                rank = self._rank.get(pair)
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank = rank
                    best_pair = pair
            if best_pair is None or best_rank is None:
                break
            # 2) 把该对的所有不重叠出现合并成新 id
            new_id = BASE_VOCAB_SIZE + best_rank
            merged: list[int] = []
            i = 0
            while i < len(ids):
                if (
                    i + 1 < len(ids)
                    and ids[i] == best_pair[0]
                    and ids[i + 1] == best_pair[1]
                ):
                    merged.append(new_id)
                    i += 2
                else:
                    merged.append(ids[i])
                    i += 1
            ids = merged
        return ids

    def decode(self, ids: Sequence[int]) -> str:
        """把 token ID 列表还原为文本。非法 id 抛 ValueError。"""
        chunks: list[bytes] = []
        for token_id in ids:
            if not isinstance(token_id, int) or token_id < 0 or token_id >= len(self._id_to_bytes):
                raise ValueError(f"非法 token id: {token_id!r}")
            chunks.append(self._id_to_bytes[token_id])
        # 某些字节序列可能不是合法 UTF-8（例如被截断的中文），用替换字符兜底，保证不抛异常
        return b"".join(chunks).decode("utf-8", errors="replace")

    def to_dict(self) -> dict:
        """序列化为 JSON 可保存的字典。"""
        return {
            "merges": [[a, b] for a, b in self.merges],
            "vocab_size": self.vocab_size,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "ByteBPE":
        """从 to_dict 的结果恢复分词器。"""
        merges = [(int(a), int(b)) for a, b in data.get("merges", [])]
        return cls(merges)