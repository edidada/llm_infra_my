"""ContinuousBatchScheduler 单元测试（对应测试计划 PY-T11 ~ PY-T15）。"""

import pytest

from llm_infra.scheduler import ContinuousBatchScheduler, SchedulerConfig


def _small_config(**overrides) -> SchedulerConfig:
    base = dict(
        max_num_seqs=4,
        max_num_batched_tokens=16,
        max_model_len=64,
        block_size=4,
        num_blocks=8,
        chunked_prefill=True,
    )
    base.update(overrides)
    return SchedulerConfig(**base)


def test_single_request_lifecycle():
    sched = ContinuousBatchScheduler(_small_config())
    sched.add_request("r1", prompt_len=5, max_new_tokens=3)

    # step 1：prefill 完成并采样第 1 个 token
    plan1 = sched.step()
    assert len(plan1.prefills) == 1
    chunk = plan1.prefills[0]
    assert (chunk.seq_id, chunk.start, chunk.end, chunk.is_last) == ("r1", 0, 5, True)
    assert plan1.decodes == []
    assert plan1.sampled == ["r1"]
    assert plan1.finished == []
    seq = sched.get_sequence("r1")
    assert seq.state == "running" and seq.generated == 1 and seq.computed_tokens == 5
    assert sched.num_running == 1 and sched.num_waiting == 0
    # 5 个 token 需要 2 个块
    assert sched.kv.num_used_blocks == 2

    # step 2：decode 1 个 token
    plan2 = sched.step()
    assert plan2.prefills == []
    assert plan2.decodes == ["r1"] and plan2.sampled == ["r1"]
    assert plan2.finished == []
    assert seq.generated == 2 and seq.computed_tokens == 6
    assert sched.kv.num_used_blocks == 2

    # step 3：decode 第 3 个 token 后完成并释放 KV
    plan3 = sched.step()
    assert plan3.decodes == ["r1"] and plan3.sampled == ["r1"]
    assert plan3.finished == ["r1"]
    assert seq.state == "finished"
    assert sched.is_idle()
    assert sched.kv.num_free_blocks == sched.kv.num_blocks == 8

    total_generated = 1 + len(plan2.decodes) + len(plan3.decodes)
    assert total_generated == 3


def test_budget_and_chunked_prefill():
    config = _small_config(max_num_batched_tokens=4, max_num_seqs=2)
    sched = ContinuousBatchScheduler(config)
    sched.add_request("r1", prompt_len=6, max_new_tokens=2)
    sched.add_request("r2", prompt_len=3, max_new_tokens=2)

    # step 1：r1 的 prompt 被拆成 4 个 token 的 chunk，预算用尽
    plan1 = sched.step()
    assert len(plan1.prefills) == 1
    c = plan1.prefills[0]
    assert (c.seq_id, c.start, c.end, c.is_last) == ("r1", 0, 4, False)
    assert plan1.sampled == [] and plan1.decodes == []
    assert sched.get_sequence("r1").state == "prefill"
    assert sched.num_waiting == 2  # r1 仍在队首等待继续 prefill

    # step 2：r1 剩余 2 个 token 完成 prefill；剩余预算 2 给 r2 的 chunk；r2 还被 max_num_seqs 限制住
    plan2 = sched.step()
    assert [(c.seq_id, c.start, c.end, c.is_last) for c in plan2.prefills] == [
        ("r1", 4, 6, True),
        ("r2", 0, 2, False),
    ]
    assert plan2.sampled == ["r1"]
    assert [s.seq_id for s in sched.running] == ["r1"]
    assert sched.get_sequence("r2").state == "prefill"

    # step 3：r1 完成最后一次 decode；r2 的剩余 1 个 token prefill 完成
    plan3 = sched.step()
    assert plan3.decodes == ["r1"]
    assert plan3.sampled == ["r1", "r2"]
    assert plan3.finished == ["r1"]
    assert [(c.seq_id, c.start, c.end, c.is_last) for c in plan3.prefills] == [
        ("r2", 2, 3, True)
    ]

    # step 4：r2 最后一个 decode
    plan4 = sched.step()
    assert plan4.decodes == ["r2"] and plan4.finished == ["r2"]
    assert sched.is_idle()
    assert sched.kv.num_free_blocks == 8

    # 每步消耗的 token 数都不超过预算 4
    for plan in (plan1, plan2, plan3, plan4):
        used = sum(c.end - c.start for c in plan.prefills) + len(plan.decodes)
        assert used <= config.max_num_batched_tokens


def test_non_chunked_prefill_does_not_split():
    config = _small_config(chunked_prefill=False, max_num_batched_tokens=8, max_num_seqs=2)
    sched = ContinuousBatchScheduler(config)
    sched.add_request("r1", prompt_len=6, max_new_tokens=1)
    sched.add_request("r2", prompt_len=5, max_new_tokens=1)

    plan1 = sched.step()
    assert [(c.seq_id, c.start, c.end, c.is_last) for c in plan1.prefills] == [
        ("r1", 0, 6, True)
    ]
    assert plan1.finished == ["r1"]  # max_new_tokens == 1：prefill 完即结束
    assert sched.num_waiting == 1

    plan2 = sched.step()
    assert [(c.seq_id, c.start, c.end, c.is_last) for c in plan2.prefills] == [
        ("r2", 0, 5, True)
    ]
    assert plan2.finished == ["r2"]
    assert sched.is_idle()


def test_max_num_seqs_limit():
    config = _small_config(max_num_seqs=1, max_num_batched_tokens=16)
    sched = ContinuousBatchScheduler(config)
    sched.add_request("r1", prompt_len=4, max_new_tokens=2)
    sched.add_request("r2", prompt_len=4, max_new_tokens=2)

    # step 1：r1 prefill 完成进入 running，达到 max_num_seqs=1，r2 只能在 waiting 等
    plan1 = sched.step()
    assert [c.seq_id for c in plan1.prefills] == ["r1"]
    assert plan1.sampled == ["r1"]
    assert sched.num_running == 1 and sched.num_waiting == 1

    # step 2：r1 decode 完最后一个 token 并结束；空出的名额让 r2 在本步完成 prefill
    plan2 = sched.step()
    assert plan2.decodes == ["r1"] and plan2.finished == ["r1"]
    assert [c.seq_id for c in plan2.prefills] == ["r2"]
    assert "r2" in plan2.sampled

    # step 3：r2 decode 最后一个 token
    plan3 = sched.step()
    assert plan3.decodes == ["r2"] and plan3.finished == ["r2"]
    assert sched.is_idle()


def test_max_new_tokens_one_finishes_at_prefill():
    sched = ContinuousBatchScheduler(_small_config())
    sched.add_request("r1", prompt_len=4, max_new_tokens=1)
    plan = sched.step()
    assert plan.prefills[0].is_last is True
    assert plan.sampled == ["r1"]
    assert plan.finished == ["r1"]
    seq = sched.get_sequence("r1")
    assert seq.state == "finished" and seq.generated == 1
    assert sched.is_idle()
    assert sched.kv.num_free_blocks == 8


def test_preemption_when_blocks_exhausted():
    config = _small_config(num_blocks=2, block_size=4, max_num_seqs=2, max_num_batched_tokens=8)
    sched = ContinuousBatchScheduler(config)
    sched.add_request("r1", prompt_len=4, max_new_tokens=3)
    sched.add_request("r2", prompt_len=4, max_new_tokens=3)

    # step 1：两个请求都完成 prefill，各占 1 块（共 2 块，空闲 0）
    plan1 = sched.step()
    assert [c.seq_id for c in plan1.prefills] == ["r1", "r2"]
    assert plan1.sampled == ["r1", "r2"]
    assert sched.kv.num_free_blocks == 0
    assert [s.seq_id for s in sched.running] == ["r1", "r2"]

    # step 2：r1 decode 需要新块 → 抢占低优先级的 r2；r2 尝试重算但已无空闲块
    plan2 = sched.step()
    assert plan2.preempted == ["r2"]
    assert plan2.decodes == ["r1"]
    assert plan2.sampled == ["r1"]
    assert [s.seq_id for s in sched.running] == ["r1"]
    r2 = sched.get_sequence("r2")
    assert r2.state in ("waiting", "prefill") and r2.generated == 0 and r2.computed_tokens == 0

    # 后续 step 直到全部完成
    r1_tokens = 1 + (1 if "r1" in plan2.sampled else 0)
    r2_tokens = 0
    seen_more_preempt = False
    for _ in range(20):
        if sched.is_idle():
            break
        plan = sched.step()
        seen_more_preempt = seen_more_preempt or ("r2" in plan.preempted)
        r1_tokens += 1 if "r1" in plan.sampled else 0
        r2_tokens = 0 if "r2" in plan.preempted else r2_tokens + (1 if "r2" in plan.sampled else 0)
    assert sched.is_idle(), "所有请求最终都必须完成"
    assert r1_tokens == 3 and r2_tokens == 3
    assert sched.get_sequence("r1").state == "finished"
    assert sched.get_sequence("r2").state == "finished"
    assert sched.kv.num_free_blocks == 2


def test_add_request_validation():
    sched = ContinuousBatchScheduler(_small_config(max_model_len=10, num_blocks=2, block_size=4))
    with pytest.raises(ValueError):
        sched.add_request("r0", prompt_len=0, max_new_tokens=1)
    with pytest.raises(ValueError):
        sched.add_request("r0", prompt_len=1, max_new_tokens=0)
    with pytest.raises(ValueError):
        sched.add_request("r0", prompt_len=8, max_new_tokens=3)  # 11 > max_model_len 10
    with pytest.raises(ValueError):
        sched.add_request("r0", prompt_len=5, max_new_tokens=4)  # 9 > 容量 8
    sched.add_request("r0", prompt_len=2, max_new_tokens=2)
    with pytest.raises(ValueError):
        sched.add_request("r0", prompt_len=2, max_new_tokens=2)


def test_invalid_config():
    with pytest.raises(ValueError):
        ContinuousBatchScheduler(_small_config(max_num_seqs=0))
    with pytest.raises(ValueError):
        ContinuousBatchScheduler(_small_config(max_num_batched_tokens=0))
    with pytest.raises(ValueError):
        ContinuousBatchScheduler(_small_config(max_model_len=0))
    with pytest.raises(ValueError):
        ContinuousBatchScheduler(_small_config(block_size=0))
    with pytest.raises(ValueError):
        ContinuousBatchScheduler(_small_config(num_blocks=0))