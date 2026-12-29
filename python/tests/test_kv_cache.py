"""PagedKVCache 单元测试（对应测试计划 PY-T04 ~ PY-T07）。"""

import pytest

from llm_infra.kv_cache import OutOfBlocksError, PagedKVCache


def test_allocate_and_block_counts():
    cache = PagedKVCache(num_blocks=4, block_size=4)
    assert cache.blocks_needed(0) == 0
    assert cache.blocks_needed(1) == 1
    assert cache.blocks_needed(4) == 1
    assert cache.blocks_needed(5) == 2

    blocks = cache.allocate("a", 5)
    assert len(blocks) == 2
    assert cache.seq_len("a") == 5
    assert len(cache.block_table("a")) == 2
    assert cache.num_used_blocks == 2
    assert cache.num_free_blocks == 2
    assert cache.utilization == pytest.approx(0.5)
    assert cache.allocated_slots() == 8
    assert cache.internal_waste() == 3  # 8 个槽位只用了 5 个 token


def test_append_crosses_block_boundary():
    cache = PagedKVCache(num_blocks=4, block_size=4)
    cache.allocate("a", 4)
    assert len(cache.block_table("a")) == 1

    new_blocks = cache.append_tokens("a", 1)  # 4 -> 5，需要新块
    assert len(new_blocks) == 1
    assert cache.seq_len("a") == 5
    assert len(cache.block_table("a")) == 2

    assert cache.append_tokens("a", 3) == []  # 5 -> 8，块内还有空位
    assert cache.seq_len("a") == 8

    new_blocks = cache.append_tokens("a", 1)  # 8 -> 9，再开一块
    assert len(new_blocks) == 1
    assert len(cache.block_table("a")) == 3


def test_append_out_of_blocks_is_atomic():
    cache = PagedKVCache(num_blocks=2, block_size=4)
    cache.allocate("a", 4)
    cache.allocate("b", 4)
    assert cache.num_free_blocks == 0

    with pytest.raises(OutOfBlocksError):
        cache.append_tokens("a", 1)

    # 失败后状态不变
    assert cache.seq_len("a") == 4
    assert len(cache.block_table("a")) == 1
    assert cache.num_free_blocks == 0


def test_allocate_out_of_blocks_is_atomic():
    cache = PagedKVCache(num_blocks=2, block_size=4)
    with pytest.raises(OutOfBlocksError):
        cache.allocate("a", 12)  # 需要 3 块，只有 2 块
    assert cache.num_free_blocks == 2
    assert cache.num_used_blocks == 0


def test_fork_reference_counting():
    cache = PagedKVCache(num_blocks=3, block_size=4)
    blocks = cache.allocate("a", 8)  # 2 块
    assert [cache.ref_count(b) for b in blocks] == [1, 1]

    cache.fork("a", "b")
    assert [cache.ref_count(b) for b in blocks] == [2, 2]
    assert cache.block_table("b") == cache.block_table("a")
    assert cache.seq_len("b") == 8

    # 释放原序列：共享块不回收
    assert cache.free("a") == 0
    assert cache.num_free_blocks == 1
    assert cache.num_used_blocks == 2
    assert cache.seq_len("b") == 8
    assert [cache.ref_count(b) for b in blocks] == [1, 1]

    # 释放最后一个持有者：两块都回收
    assert cache.free("b") == 2
    assert cache.num_free_blocks == 3
    assert cache.num_used_blocks == 0
    assert cache.utilization == 0.0


def test_free_all_restores_capacity():
    cache = PagedKVCache(num_blocks=4, block_size=4)
    cache.allocate("a", 6)
    cache.allocate("b", 3)
    cache.fork("a", "a2")
    cache.free("a")
    cache.free("a2")
    cache.free("b")
    assert cache.num_free_blocks == 4
    assert cache.internal_waste() == 0
    # 空闲池里的块号仍然覆盖全部 0..3
    assert sorted(cache.allocate("c", 16)) == [0, 1, 2, 3]


def test_can_allocate():
    cache = PagedKVCache(num_blocks=2, block_size=4)
    assert cache.can_allocate("a", 8) is True
    assert cache.can_allocate("a", 9) is False
    cache.allocate("a", 4)
    assert cache.can_allocate("b", 5) is False
    assert cache.can_allocate("b", 4) is True


def test_errors():
    with pytest.raises(ValueError):
        PagedKVCache(0, 4)
    with pytest.raises(ValueError):
        PagedKVCache(2, 0)
    with pytest.raises(ValueError):
        PagedKVCache(2, 4).blocks_needed(-1)

    cache = PagedKVCache(num_blocks=2, block_size=4)
    cache.allocate("a", 1)
    with pytest.raises(ValueError):
        cache.allocate("a", 1)
    with pytest.raises(ValueError):
        cache.can_allocate("a", 1)
    with pytest.raises(KeyError):
        cache.free("missing")
    with pytest.raises(KeyError):
        cache.append_tokens("missing", 1)
    with pytest.raises(KeyError):
        cache.blocks_to_append("missing", 1)
    with pytest.raises(ValueError):
        cache.append_tokens("a", 0)
    with pytest.raises(ValueError):
        cache.append_tokens("a", -1)
    with pytest.raises(KeyError):
        cache.fork("missing", "b")
    cache.fork("a", "b")
    with pytest.raises(ValueError):
        cache.fork("a", "b")  # 目标已存在