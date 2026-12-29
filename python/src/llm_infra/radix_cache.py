"""RadixAttention 风格前缀缓存树（教学版）。

为什么需要前缀缓存？
    多轮对话、few-shot 提示里，很多请求共享相同的开头（system prompt / 历史轮次）。
    如果每次都重新计算这些前缀的 KV Cache，算力就白费了。

RadixAttention 的核心数据结构是压缩基数树（radix tree）：
    - 树的每条边（edge）存一段 token 序列（key），而不是单个 token；
    - 根到某个节点的路径 = 一段前缀；节点上挂 value（例如这段前缀的 KV 块）；
    - match(tokens) 找最长匹配前缀，命中后直接复用其 value；
    - 新序列插入时若在某条边中途失配，就把这条边一分为二；
    - 树的总容量有限时，按 LRU 淘汰最久未访问的叶子节点。

本文件实现纯内存的逻辑树，不存真正的 KV 张量，便于理解“匹配 / 分裂 / 淘汰”。
"""

from __future__ import annotations

from typing import Any, Sequence


class RadixNode:
    """基数树节点：一条边对应一个节点，key 是从父节点到本节点的 token 段。"""

    __slots__ = ("key", "parent", "children", "value", "last_access")

    def __init__(
        self,
        key: tuple[int, ...],
        parent: "RadixNode | None" = None,
        value: Any = None,
        last_access: int = 0,
    ) -> None:
        self.key = tuple(key)
        self.parent = parent
        self.children: dict[int, RadixNode] = {}  # 子边首个 token -> 子节点
        self.value = value
        self.last_access = last_access

    @property
    def is_leaf(self) -> bool:
        return not self.children


class RadixCache:
    """压缩基数树 + LRU 淘汰的前缀缓存。"""

    def __init__(self) -> None:
        self.root = RadixNode(())
        self.root.last_access = 0
        self._total_tokens = 0  # 树中所有边 token 数之和（不含根）
        self._num_nodes = 1  # 含根
        self._clock = 0  # 逻辑时钟，每次访问/插入 +1

    # ---------- 观察接口 ----------
    @property
    def total_tokens(self) -> int:
        """树中缓存的 token 总数（所有边长度之和）。"""
        return self._total_tokens

    def num_nodes(self) -> int:
        return self._num_nodes

    # ---------- 内部工具 ----------
    def _tick(self) -> int:
        self._clock += 1
        return self._clock

    @staticmethod
    def _common_len(edge: tuple[int, ...], tokens: tuple[int, ...], pos: int) -> int:
        """edge 与 tokens[pos:] 的最长公共前缀长度。"""
        limit = min(len(edge), len(tokens) - pos)
        i = 0
        while i < limit and edge[i] == tokens[pos + i]:
            i += 1
        return i

    def _attach(self, parent: RadixNode, key: tuple[int, ...], value: Any) -> RadixNode:
        """在 parent 下挂一个新叶子节点。"""
        node = RadixNode(key, parent=parent, value=value, last_access=self._tick())
        parent.children[key[0]] = node
        self._total_tokens += len(key)
        self._num_nodes += 1
        return node

    # ---------- 核心接口 ----------
    def match(self, tokens: Sequence[int]) -> tuple[int, RadixNode | None]:
        """查找最长匹配前缀。

        返回 (matched_len, node)：
        - node 是“完整匹配”的最深节点；
        - 如果只匹配到某条边的内部（包括 tokens 比边短），返回 (matched_len, None)；
        - 没有任何匹配时返回 (0, None)。
        访问路径上经过的子节点会刷新 last_access（LRU 依据）。
        """
        tokens = tuple(tokens)
        node = self.root
        pos = 0
        last_full_node: RadixNode | None = None
        while pos < len(tokens):
            child = node.children.get(tokens[pos])
            if child is None:
                break
            common = self._common_len(child.key, tokens, pos)
            if common < len(child.key):
                # 只匹配到边内部，无法复用该节点完整 value
                child.last_access = self._tick()
                pos += common
                return pos, None
            pos += common
            child.last_access = self._tick()
            last_full_node = child
            node = child
        if last_full_node is None:
            return 0, None
        return pos, last_full_node

    def insert(self, tokens: Sequence[int], value: Any) -> bool:
        """插入一段 token 及其 value。

        返回值：新建了叶子节点返回 True；仅更新已有节点的 value 返回 False；
        空序列直接返回 False。
        """
        tokens = tuple(tokens)
        if not tokens:
            return False
        node = self.root
        pos = 0
        while pos < len(tokens):
            child = node.children.get(tokens[pos])
            if child is None:
                self._attach(node, tokens[pos:], value)
                return True
            common = self._common_len(child.key, tokens, pos)
            if common == len(child.key):
                child.last_access = self._tick()
                node = child
                pos += common
                continue
            # 在公共前缀 common 处分裂边：新建 mid 节点，把原 child 挂到 mid 下
            mid = RadixNode(
                child.key[:common],
                parent=node,
                value=child.value,
                last_access=self._tick(),
            )
            node.children[tokens[pos]] = mid
            remainder = child.key[common:]
            child.key = remainder
            child.parent = mid
            mid.children[remainder[0]] = child
            self._num_nodes += 1
            pos += common
            if pos == len(tokens):
                mid.value = value  # 插入的序列刚好在分裂点结束
            else:
                self._attach(mid, tokens[pos:], value)
            return True
        # 走到已有节点末尾：只更新 value
        node.value = value
        node.last_access = self._tick()
        return False

    def evict(self, num_tokens: int) -> int:
        """按 LRU 淘汰叶子节点，直到累计释放的 token 数 >= num_tokens 或树被清空。

        返回实际释放的 token 数。父节点在子节点全部删完后成为新的叶子，
        所以一次淘汰可能沿树向上连锁删除（见测试）。
        """
        if num_tokens <= 0:
            return 0
        freed = 0
        while freed < num_tokens:
            leaf = self._find_lru_leaf()
            if leaf is None:
                break
            parent = leaf.parent
            assert parent is not None
            del parent.children[leaf.key[0]]
            self._total_tokens -= len(leaf.key)
            self._num_nodes -= 1
            freed += len(leaf.key)
        return freed

    def _find_lru_leaf(self) -> RadixNode | None:
        """遍历整棵树找到 last_access 最小的叶子节点。"""
        best: RadixNode | None = None
        stack: list[RadixNode] = [self.root]
        while stack:
            node = stack.pop()
            if node is not self.root and node.is_leaf:
                if best is None or node.last_access < best.last_access:
                    best = node
            else:
                stack.extend(node.children.values())
        return best