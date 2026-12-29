"""Sampler 单元测试（对应测试计划 PY-T16 ~ PY-T17）。"""

import pytest

from llm_infra.sampler import Sampler, SamplingParams


def test_greedy_when_temperature_zero():
    sampler = Sampler(seed=0)
    params = SamplingParams(temperature=0.0)
    assert sampler.sample([0.1, 0.9, 0.3], params) == 1
    # 并列取下标最小
    assert sampler.sample([1.0, 1.0, 0.5], params) == 0


def test_top_k_one_is_greedy():
    sampler = Sampler(seed=0)
    params = SamplingParams(temperature=1.0, top_k=1)
    logits = [0.2, 5.0, 1.0, 3.0]
    for _ in range(10):
        assert sampler.sample(logits, params) == 1


def test_top_p_tiny_keeps_only_best():
    sampler = Sampler(seed=0)
    params = SamplingParams(temperature=1.0, top_p=1e-9)
    logits = [0.0, 3.0, 1.0]
    for _ in range(20):
        assert sampler.sample(logits, params) == 1


def test_top_p_filters_to_nucleus():
    sampler = Sampler(seed=0)
    # token 2 的分数远高于其他，top_p=0.5 只保留它
    params = SamplingParams(temperature=1.0, top_p=0.5)
    logits = [0.0, 0.0, 10.0]
    for _ in range(20):
        assert sampler.sample(logits, params) == 2


def test_sampling_covers_multiple_tokens_when_unfiltered():
    sampler = Sampler(seed=0)
    params = SamplingParams(temperature=1.0)
    seen = {sampler.sample([0.0, 0.0], params) for _ in range(100)}
    assert seen == {0, 1}


def test_same_seed_reproducible():
    def run(seed: int) -> list[int]:
        sampler = Sampler(seed=seed)
        params = SamplingParams(temperature=0.8, top_k=3, top_p=0.9)
        logits = [0.5, 1.5, 0.2, 2.0, 0.1]
        return [sampler.sample(logits, params) for _ in range(30)]

    assert run(42) == run(42)
    assert run(42) != run(43)


def test_repetition_penalty_positive_logits():
    params_plain = SamplingParams(temperature=0.0)
    params_pen = SamplingParams(temperature=0.0, repetition_penalty=2.0)
    sampler = Sampler(seed=0)
    logits = [3.0, 2.0]
    assert sampler.sample(logits, params_plain) == 0
    # 3.0 / 2 = 1.5 < 2.0 → 选 1
    assert sampler.sample(logits, params_pen, history=[0]) == 1


def test_repetition_penalty_negative_logits():
    params_plain = SamplingParams(temperature=0.0)
    params_pen = SamplingParams(temperature=0.0, repetition_penalty=2.0)
    sampler = Sampler(seed=0)
    logits = [-0.1, -0.15]
    assert sampler.sample(logits, params_plain) == 0
    # 负分乘以 2：-0.1 * 2 = -0.2 < -0.15 → 选 1
    assert sampler.sample(logits, params_pen, history=[0]) == 1


def test_repetition_penalty_applied_once_per_unique_token():
    params = SamplingParams(temperature=0.0, repetition_penalty=2.0)
    sampler = Sampler(seed=0)
    # 只惩罚一次：4.0/2=2.0 > 1.5 → 0；若重复惩罚 3 次会变成 0.5 < 1.5
    assert sampler.sample([4.0, 1.5], params, history=[0, 0, 0]) == 0


def test_history_out_of_range_is_ignored():
    params = SamplingParams(temperature=0.0, repetition_penalty=2.0)
    sampler = Sampler(seed=0)
    assert sampler.sample([0.1, 0.9], params, history=[999]) == 1


def test_validation_errors():
    with pytest.raises(ValueError):
        SamplingParams(temperature=-0.1)
    with pytest.raises(ValueError):
        SamplingParams(top_k=-1)
    with pytest.raises(ValueError):
        SamplingParams(top_p=0.0)
    with pytest.raises(ValueError):
        SamplingParams(top_p=1.5)
    with pytest.raises(ValueError):
        SamplingParams(repetition_penalty=0.0)
    with pytest.raises(ValueError):
        Sampler(seed=0).sample([])