"""MetricsTracker 单元测试（对应测试计划 PY-T18 ~ PY-T19）。"""

import pytest

from llm_infra.metrics import MetricsTracker, RequestMetrics


def test_request_metrics_basic():
    m = RequestMetrics(seq_id="a", prompt_tokens=5, arrival_time=1.0)
    assert m.ttft is None and m.tpot is None and m.latency is None

    m.first_token_time = 1.25
    assert m.ttft == pytest.approx(0.25)
    assert m.tpot is None  # 还没结束

    m.output_tokens = 4
    m.finish_time = 2.05
    assert m.latency == pytest.approx(1.05)
    # (2.05 - 1.25) / (4 - 1) = 0.2666...
    assert m.tpot == pytest.approx(0.8 / 3)


def test_request_metrics_single_token_tpot_zero():
    m = RequestMetrics(
        seq_id="a",
        prompt_tokens=5,
        arrival_time=0.0,
        first_token_time=0.5,
        finish_time=0.5,
        output_tokens=1,
    )
    assert m.tpot == 0.0
    assert m.ttft == pytest.approx(0.5)


def test_summary_values():
    tracker = MetricsTracker()
    # r1
    tracker.record_arrival("r1", 10, 0.0)
    tracker.record_first_token("r1", 0.5)
    tracker.record_token("r1", 5)
    tracker.record_finished("r1", 1.0)
    # r2
    tracker.record_arrival("r2", 20, 0.2)
    tracker.record_first_token("r2", 1.0)
    tracker.record_token("r2", 3)
    tracker.record_finished("r2", 2.0)

    s = tracker.summary()
    assert s["requests"] == 2 and s["completed"] == 2
    assert s["prompt_tokens"] == 30 and s["output_tokens"] == 8
    # ttft: [0.5, 0.8]
    assert s["ttft_mean"] == pytest.approx(0.65)
    assert s["ttft_p50"] == pytest.approx(0.5)  # n=2: rank=ceil(1)-1=0 → 0.5
    assert s["ttft_p95"] == pytest.approx(0.8)  # n=2: rank=ceil(1.9)-1=1 → 0.8
    # tpot: r1=(1.0-0.5)/4=0.125；r2=(2.0-1.0)/2=0.5
    assert s["tpot_mean"] == pytest.approx((0.125 + 0.5) / 2)
    # 墙钟跨度 = 2.0 - 0.0 = 2.0
    assert s["output_throughput"] == pytest.approx(8 / 2.0)
    assert s["request_throughput"] == pytest.approx(2 / 2.0)
    assert s["cache_hit_rate"] == 0.0


def test_incomplete_request_excluded_from_ttft_and_throughput():
    tracker = MetricsTracker()
    tracker.record_arrival("done", 4, 0.0)
    tracker.record_first_token("done", 0.1)
    tracker.record_token("done", 2)
    tracker.record_finished("done", 1.0)

    tracker.record_arrival("running", 4, 5.0)
    tracker.record_token("running", 1)  # 没有 first_token_time，不计入 TTFT

    s = tracker.summary()
    assert s["requests"] == 2 and s["completed"] == 1
    assert s["ttft_mean"] == pytest.approx(0.1)
    assert s["ttft_p50"] == pytest.approx(0.1)
    assert s["ttft_p95"] == pytest.approx(0.1)
    assert s["output_tokens"] == 3
    # 吞吐只按完成请求统计：output_tokens=2 / span=1.0
    assert s["output_throughput"] == pytest.approx(2.0)
    assert s["request_throughput"] == pytest.approx(1.0)


def test_empty_summary():
    s = MetricsTracker().summary()
    assert s["requests"] == 0 and s["completed"] == 0
    assert s["ttft_mean"] is None and s["ttft_p50"] is None and s["ttft_p95"] is None
    assert s["tpot_mean"] is None
    assert s["output_throughput"] == 0.0
    assert s["request_throughput"] == 0.0
    assert s["cache_hit_rate"] == 0.0


def test_record_first_token_is_idempotent():
    tracker = MetricsTracker()
    tracker.record_arrival("a", 2, 0.0)
    tracker.record_first_token("a", 0.5)
    tracker.record_first_token("a", 0.9)  # 抢占后重新采样：保留首次时间
    assert tracker.get("a").first_token_time == 0.5
    assert tracker.get("a").ttft == pytest.approx(0.5)


def test_duplicate_arrival_and_unknown_ids():
    tracker = MetricsTracker()
    tracker.record_arrival("a", 2, 0.0)
    with pytest.raises(ValueError):
        tracker.record_arrival("a", 2, 0.0)
    with pytest.raises(KeyError):
        tracker.record_first_token("missing", 0.1)
    with pytest.raises(KeyError):
        tracker.record_token("missing", 1)
    with pytest.raises(KeyError):
        tracker.record_finished("missing", 0.2)
    with pytest.raises(KeyError):
        tracker.get("missing")
    with pytest.raises(ValueError):
        tracker.record_token("a", -1)


def test_prefix_cache_hit_rate():
    tracker = MetricsTracker()
    tracker.record_prefix_cache(100, 40)
    tracker.record_prefix_cache(50, 10)
    assert tracker.cache_hit_rate == pytest.approx(50 / 150)
    with pytest.raises(ValueError):
        tracker.record_prefix_cache(-1, 0)
    with pytest.raises(ValueError):
        tracker.record_prefix_cache(0, -1)