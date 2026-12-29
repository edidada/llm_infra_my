"""RadixCache 单元测试（对应测试计划 PY-T08 ~ PY-T10）。"""

from llm_infra.radix_cache import RadixCache


def _sum_edge_tokens(cache: RadixCache) -> int:
    """遍历整棵树统计所有边 token 数之和，用于校验 total_tokens 守恒。"""
    total = 0
    stack = [cache.root]
    while stack:
        node = stack.pop()
        if node is not cache.root:
            total += len(node.key)
        stack.extend(node.children.values())
    return total


def test_empty_match_and_insert():
    cache = RadixCache()
    assert cache.match([1, 2, 3]) == (0, None)
    assert cache.total_tokens == 0
    assert cache.num_nodes() == 1
    assert cache.insert([], "x") is False
    assert cache.total_tokens == 0


def test_insert_then_full_and_prefix_match():
    cache = RadixCache()
    assert cache.insert([1, 2, 3], "v1") is True
    assert cache.total_tokens == 3
    assert cache.num_nodes() == 2

    matched_len, node = cache.match([1, 2, 3])
    assert matched_len == 3
    assert node is not None and node.value == "v1"

    # 更长序列：匹配到前缀长度 3
    matched_len, node = cache.match([1, 2, 3, 4, 5])
    assert matched_len == 3
    assert node is not None and node.value == "v1"

    # 比边短：只匹配到边内部，返回 (长度, None)
    assert cache.match([1, 2]) == (2, None)
    # 首个 token 就不匹配
    assert cache.match([9, 9]) == (0, None)


def test_edge_split():
    cache = RadixCache()
    assert cache.insert([1, 2, 3, 4], "a") is True
    assert cache.insert([1, 2, 5], "b") is True

    assert cache.total_tokens == 5  # mid(1,2) + child(3,4) + leaf(5)
    assert cache.num_nodes() == 4  # root, mid, child, leaf
    assert _sum_edge_tokens(cache) == cache.total_tokens

    matched_len, node = cache.match([1, 2, 3, 4])
    assert matched_len == 4 and node is not None and node.value == "a"

    matched_len, node = cache.match([1, 2, 5])
    assert matched_len == 3 and node is not None and node.value == "b"

    # [1,2,3] 只到 child 边内部
    assert cache.match([1, 2, 3]) == (3, None)

    # 匹配到分裂出的 mid 节点（正好等于 [1,2]）
    matched_len, node = cache.match([1, 2])
    assert matched_len == 2 and node is not None and node.value == "a"


def test_insert_existing_updates_value_only():
    cache = RadixCache()
    cache.insert([1, 2, 3], "old")
    nodes_before = cache.num_nodes()
    assert cache.insert([1, 2, 3], "new") is False
    assert cache.num_nodes() == nodes_before
    assert cache.total_tokens == 3
    _, node = cache.match([1, 2, 3])
    assert node is not None and node.value == "new"


def test_insert_ending_at_split_point():
    cache = RadixCache()
    cache.insert([1, 2, 3, 4], "a")
    # 分裂 [1,2,3,4] 并在分裂点结束：mid.value 被更新
    assert cache.insert([1, 2], "mid") is True
    assert cache.total_tokens == 4
    matched_len, node = cache.match([1, 2])
    assert matched_len == 2 and node is not None and node.value == "mid"
    matched_len, node = cache.match([1, 2, 3, 4])
    assert matched_len == 4 and node is not None and node.value == "a"


def test_lru_evicts_least_recently_used_leaf():
    cache = RadixCache()
    cache.insert([1, 2], "a")  # tick 1
    cache.insert([3, 4], "b")  # tick 2
    cache.insert([5], "c")  # tick 3
    cache.match([1, 2])  # tick 4：刷新 [1,2] 最近访问时间

    # [3,4] 最久未访问 → 先淘汰它
    freed = cache.evict(2)
    assert freed == 2
    assert cache.total_tokens == 3
    assert cache.match([3, 4]) == (0, None)
    matched_len, node = cache.match([1, 2])
    assert matched_len == 2 and node is not None
    assert cache.match([5])[0] == 1

    # 继续淘汰剩余全部
    assert cache.evict(10) == 3
    assert cache.total_tokens == 0
    assert cache.num_nodes() == 1
    assert cache.evict(5) == 0


def test_evict_chains_up_to_parent():
    cache = RadixCache()
    cache.insert([1, 2], "a")
    cache.insert([1, 2, 3, 4], "ab")
    assert cache.total_tokens == 4
    assert cache.num_nodes() == 3

    # 只能先删叶子 (3,4) 释放 2 个 token；不够 3 个，于是父节点成为叶子继续被删
    freed = cache.evict(3)
    assert freed == 4
    assert cache.total_tokens == 0
    assert cache.num_nodes() == 1
    assert _sum_edge_tokens(cache) == 0


def test_evict_non_positive_is_noop():
    cache = RadixCache()
    cache.insert([1, 2], "a")
    assert cache.evict(0) == 0
    assert cache.evict(-3) == 0
    assert cache.total_tokens == 2