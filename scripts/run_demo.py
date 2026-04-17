#!/usr/bin/env python3
"""Quick demo — run baseline + short RL training + comparison.

This script serves as the project's executable demo.  It:

1. Runs the fixed-time baseline for a short episode.
2. Trains RL agents for a small number of episodes.
3. Evaluates the trained MADDPG policy (exploration off).
4. Prints a side-by-side comparison of the two controllers.

Usage::

    python scripts/run_demo.py                   # default: 5 RL episodes, 200 steps
    python scripts/run_demo.py --episodes 50     # longer training
    python scripts/run_demo.py --steps 3600      # full-length episode
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Ensure the project root is on sys.path so that `marl` can be imported
# regardless of working directory.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from marl.baseline import FixedTimeBaseline
from marl.benchmark import Benchmark


def _banner(text: str) -> None:
    width = max(len(text) + 4, 60)
    print()
    print("=" * width)
    print(f"  {text}")
    print("=" * width)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Delhi Eco-Traffic RL — quick demo",
    )
    parser.add_argument(
        "--episodes", type=int, default=5,
        help="Number of RL training episodes (default: 5)",
    )
    parser.add_argument(
        "--steps", type=int, default=200,
        help="Simulation steps per episode (default: 200)",
    )
    parser.add_argument(
        "--interval", type=int, default=10,
        help="Decision / sample interval (default: 10)",
    )
    parser.add_argument(
        "--save", type=str, default=None,
        help="Path to save the JSON benchmark report",
    )
    args = parser.parse_args()

    # ── 1. Baseline ───────────────────────────────────────────────────
    _banner("Phase 1 / 3 — Running fixed-time baseline")
    bl = FixedTimeBaseline(max_steps=args.steps, sample_interval=args.interval)
    baseline_metrics = bl.run()
    print(f"  avg_waiting_time  : {baseline_metrics['avg_waiting_time']:.4f} s")
    print(f"  avg_queue_length  : {baseline_metrics['avg_queue_length']:.4f}")
    print(f"  total_co2         : {baseline_metrics['total_co2']:.2f} mg")
    print(f"  total_reward      : {baseline_metrics['total_reward']:.4f}")
    print(f"  avg_ambulance_delay: {baseline_metrics['avg_ambulance_delay']:.4f} s")

    # ── 2. RL Training + Evaluation ──────────────────────────────────
    _banner(f"Phase 2 / 3 — Training RL agents ({args.episodes} episodes)")
    bench = Benchmark(
        max_steps=args.steps,
        sample_interval=args.interval,
        rl_episodes=args.episodes,
    )
    rl_metrics = bench.run_rl()
    print(f"  avg_waiting_time  : {rl_metrics['avg_waiting_time']:.4f} s")
    print(f"  avg_queue_length  : {rl_metrics['avg_queue_length']:.4f}")
    print(f"  total_co2         : {rl_metrics.get('total_co2', 0.0):.2f} mg")
    print(f"  total_reward      : {rl_metrics['total_reward']:.4f}")
    print(f"  avg_ambulance_delay: {rl_metrics['avg_ambulance_delay']:.4f} s")

    # ── 3. Comparison ────────────────────────────────────────────────
    _banner("Phase 3 / 3 — Comparison (RL vs. Baseline)")
    comparison = Benchmark.compare(baseline_metrics, rl_metrics)

    _COMPARISON_METRICS = [
        "avg_waiting_time", "avg_queue_length", "total_reward", "avg_ambulance_delay",
    ]

    header = f"{'Metric':<25} {'Baseline':>12} {'RL':>12} {'Change':>10}"
    print(header)
    print("-" * len(header))
    for metric in _COMPARISON_METRICS:
        bl_val = comparison["baseline"].get(metric, 0.0)
        rl_val = comparison["rl"].get(metric, 0.0)
        pct = comparison["pct_change"].get(metric, 0.0)
        print(f"  {metric:<23} {bl_val:>12.4f} {rl_val:>12.4f} {pct:>+9.1f}%")

    # ── Save ─────────────────────────────────────────────────────────
    if args.save:
        path = Path(args.save)
        Benchmark.save_report(comparison, path)
        print(f"\nReport saved to {path}")

    # ── Verdict ──────────────────────────────────────────────────────
    wait_pct = comparison["pct_change"].get("avg_waiting_time", 0.0)
    print()
    if wait_pct <= -25.0:
        print(f"✅ PASS — Waiting time reduced by {abs(wait_pct):.1f}% (target ≥ 25%)")
    else:
        print(f"ℹ️  Waiting time change: {wait_pct:+.1f}% (target ≤ -25%)")
        print("   Tip: increase --episodes for longer training.")

    print()


if __name__ == "__main__":
    main()
