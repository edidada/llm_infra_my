"""命令行入口：python -m llm_infra [demo|simulate]。"""

from __future__ import annotations

import argparse
import json
import sys

from .engine import MiniEngine
from .sampler import SamplingParams
from .scheduler import ContinuousBatchScheduler, SchedulerConfig
from .tokenizer import ByteBPE


def _run_demo() -> int:
    """demo：训练分词器 → 迷你引擎批量生成 → 打印每条结果与汇总指标。"""
    corpus = (
        "llm infra 推理引擎 从零开始。"
        "hello llm infra, kv cache, paged attention, continuous batching. "
    ) * 4
    tokenizer = ByteBPE.train(corpus, vocab_size=300)
    sample_text = "hello llm infra"
    encoded = tokenizer.encode(sample_text)
    print(
        f"[tokenizer] vocab_size={tokenizer.vocab_size} "
        f"sample={sample_text!r} tokens={len(encoded)} "
        f"roundtrip_ok={tokenizer.decode(encoded) == sample_text}"
    )

    config = SchedulerConfig(
        max_num_seqs=4,
        max_num_batched_tokens=16,
        max_model_len=64,
        block_size=4,
        num_blocks=8,
        chunked_prefill=True,
    )
    engine = MiniEngine(vocab_size=256, config=config, seed=7)
    prompts = ["hello llm", "你好，推理", "infra"]
    results = engine.generate_batch(
        prompts,
        max_new_tokens=6,
        params=SamplingParams(temperature=0.8, top_k=50),
    )
    for prompt, result in zip(prompts, results):
        m = result.metrics
        ttft = 0.0 if m.ttft is None else m.ttft
        tpot = 0.0 if m.tpot is None else m.tpot
        print(
            f"[engine] prompt={prompt!r} output_tokens={len(result.output_ids)} "
            f"preemptions={result.preemptions} ttft={ttft:.6f}s tpot={tpot:.6f}s"
        )
    print("[metrics] " + json.dumps(engine.metrics.summary(), ensure_ascii=False))
    return 0


def _run_simulate() -> int:
    """simulate：只跑调度器（不跑模型），打印每一步的 StepPlan 观察连续批处理。"""
    config = SchedulerConfig(
        max_num_seqs=2,
        max_num_batched_tokens=8,
        max_model_len=64,
        block_size=4,
        num_blocks=4,
        chunked_prefill=True,
    )
    sched = ContinuousBatchScheduler(config)
    sched.add_request("A", prompt_len=10, max_new_tokens=3)
    sched.add_request("B", prompt_len=4, max_new_tokens=2)

    step = 0
    while not sched.is_idle() and step < 50:
        step += 1
        plan = sched.step()
        prefill_desc = ",".join(
            f"{c.seq_id}[{c.start}:{c.end}]{'*' if c.is_last else ''}"
            for c in plan.prefills
        )
        print(
            f"[step {step}] prefill=({prefill_desc}) decode={plan.decodes} "
            f"sampled={plan.sampled} finished={plan.finished} "
            f"preempted={plan.preempted} waiting={sched.num_waiting} "
            f"running={sched.num_running} free_blocks={sched.kv.num_free_blocks}"
        )
        if plan.is_empty():
            print("[simulate] 调度无进展，退出")
            return 1
    if not sched.is_idle():
        print("[simulate] 超过最大步数仍未完成")
        return 1
    print(
        f"[simulate] 完成，共 {step} 步；"
        f"KV 空闲块={sched.kv.num_free_blocks}/{sched.kv.num_blocks}"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m llm_infra", description="LLM Infra 迷你实验（教学版）"
    )
    subparsers = parser.add_subparsers(dest="command")
    subparsers.add_parser("demo", help="训练分词器并运行迷你推理引擎")
    subparsers.add_parser("simulate", help="运行调度器步进模拟")
    parser.set_defaults(command="demo")
    args = parser.parse_args(argv)
    try:
        if args.command == "simulate":
            return _run_simulate()
        return _run_demo()
    except Exception as exc:  # CLI 顶层兜底：打印原因并返回非零退出码
        print(f"运行失败: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())