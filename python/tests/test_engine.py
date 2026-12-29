"""MiniEngine 单元测试（对应测试计划 PY-T20 ~ PY-T21）。"""

import pytest

from llm_infra.engine import MiniEngine
from llm_infra.sampler import SamplingParams
from llm_infra.scheduler import SchedulerConfig


def _engine(**config_overrides) -> MiniEngine:
    base = dict(
        max_num_seqs=4,
        max_num_batched_tokens=32,
        max_model_len=128,
        block_size=4,
        num_blocks=16,
        chunked_prefill=True,
    )
    base.update(config_overrides)
    return MiniEngine(vocab_size=256, config=SchedulerConfig(**base), seed=0)


def test_single_prompt_generation():
    engine = _engine()
    params = SamplingParams(temperature=0.8)
    results = engine.generate_batch(["hello"], max_new_tokens=4, params=params)
    assert len(results) == 1
    result = results[0]
    assert result.prompt_ids == list(b"hello")
    assert len(result.output_ids) == 4
    assert all(0 <= token < 256 for token in result.output_ids)
    assert isinstance(result.text, str)
    assert result.preemptions == 0
    assert result.metrics.output_tokens == 4
    assert result.metrics.ttft is not None and result.metrics.ttft >= 0
    assert result.metrics.finish_time is not None
    assert result.metrics.tpot is not None and result.metrics.tpot >= 0


def test_batch_order_and_lengths():
    engine = _engine()
    prompts = ["a", "bb", "你好"]
    results = engine.generate_batch(prompts, max_new_tokens=3, params=SamplingParams(temperature=0.5))
    assert len(results) == 3
    for prompt, result in zip(prompts, results):
        assert engine.tokenizer.decode(result.prompt_ids) == prompt
        assert len(result.output_ids) == 3
        assert result.metrics.output_tokens == 3
    summary = engine.metrics.summary()
    assert summary["requests"] == 3 and summary["completed"] == 3
    assert summary["output_tokens"] == 9


def test_same_seed_is_reproducible():
    params = SamplingParams(temperature=0.9, top_k=20, top_p=0.95)
    r1 = _engine().generate_batch(["deterministic", "test"], max_new_tokens=5, params=params)
    r2 = _engine().generate_batch(["deterministic", "test"], max_new_tokens=5, params=params)
    assert [r.output_ids for r in r1] == [r.output_ids for r in r2]
    assert [r.text for r in r1] == [r.text for r in r2]


def test_empty_prompts():
    engine = _engine()
    assert engine.generate_batch([]) == []
    assert engine.metrics.summary()["requests"] == 0


def test_preemption_still_completes_all_requests():
    # 容量极小：2 块 × 2 token = 4 token；每个请求 2 字节 prompt + 2 输出 = 4 token
    engine = _engine(
        max_num_seqs=2,
        max_num_batched_tokens=4,
        block_size=2,
        num_blocks=2,
        chunked_prefill=True,
    )
    results = engine.generate_batch(
        ["hi", "ab"], max_new_tokens=2, params=SamplingParams(temperature=0.8)
    )
    assert len(results) == 2
    assert all(len(r.output_ids) == 2 for r in results)
    assert all(r.metrics.output_tokens == 2 for r in results)
    assert sum(r.preemptions for r in results) >= 1
    assert engine.metrics.summary()["completed"] == 2
    assert engine.scheduler.kv.num_free_blocks == engine.scheduler.kv.num_blocks


def test_no_progress_raises_runtime_error():
    # 非 chunked prefill 且 prompt 长度 > token 预算：调度器永远无法准入，引擎应报错而不是死循环
    config = SchedulerConfig(
        max_num_seqs=2,
        max_num_batched_tokens=2,
        max_model_len=64,
        block_size=16,
        num_blocks=8,
        chunked_prefill=False,
    )
    engine = MiniEngine(vocab_size=256, config=config, seed=0)
    with pytest.raises(RuntimeError):
        engine.generate_batch(["hello"], max_new_tokens=1)


def test_toy_model_is_deterministic():
    engine = _engine()
    ctx = [1, 2, 3]
    assert engine.model.logits(ctx) == engine.model.logits(ctx)
    assert engine.model.logits(ctx) != engine.model.logits([1, 2, 4])