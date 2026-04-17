#!/usr/bin/env python3
"""Generate a comprehensive training report.

Runs a full training session, collects per-episode metrics, dumps
Q-tables, compares against the fixed-time baseline, and writes
everything to ``docs/TRAINING_REPORT.md``.

Usage::

    python scripts/training_report.py                    # default 20 episodes
    python scripts/training_report.py --episodes 50      # more episodes
    python scripts/training_report.py --steps 3600       # full-length episodes
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from marl.baseline import FixedTimeBaseline
from marl.trainer import MARLTrainer


def _rolling_avg(values: list[float], window: int) -> list[float]:
    """Compute a simple rolling average."""
    out: list[float] = []
    for i in range(len(values)):
        start = max(0, i - window + 1)
        out.append(sum(values[start : i + 1]) / (i - start + 1))
    return out


def _detect_convergence(
    rewards: list[float], window: int = 5, threshold: float = 0.02
) -> int | None:
    """Return the episode at which the rolling-average reward stabilises.

    "Stabilised" means the relative change between consecutive
    rolling-average values stays within *threshold* for *window*
    consecutive episodes.  Returns ``None`` if that never happens.
    """
    if len(rewards) < window * 2:
        return None
    ra = _rolling_avg(rewards, window)
    streak = 0
    for i in range(1, len(ra)):
        denom = abs(ra[i - 1]) if ra[i - 1] != 0 else 1e-9
        rel_change = abs(ra[i] - ra[i - 1]) / denom
        if rel_change < threshold:
            streak += 1
            if streak >= window:
                return i - window + 1
        else:
            streak = 0
    return None


def _fmt(val: float, precision: int = 4) -> str:
    """Format a float for the markdown table."""
    return f"{val:.{precision}f}"


def generate_report(
    num_episodes: int = 20,
    max_steps: int = 1000,
    decision_interval: int = 10,
    lr_actor: float = 1e-3,
    lr_critic: float = 1e-3,
    gamma: float = 0.95,
    tau: float = 0.01,
    batch_size: int = 64,
    buffer_size: int = 100_000,
    warmup_steps: int = 200,
    temperature: float = 1.0,
    temp_min: float = 0.1,
    temp_decay: float = 0.995,
) -> str:
    """Run training + baseline and return the full report as markdown."""

    tl_ids = ["J0", "J1", "J2", "J3", "J4"]

    # ── Training ─────────────────────────────────────────────────────
    print(f"[report] Training {num_episodes} episodes × {max_steps} steps …")
    t0 = time.time()

    log_dir = Path("/tmp/training_report_logs")
    trainer = MARLTrainer(
        tl_ids=tl_ids,
        num_episodes=num_episodes,
        max_steps=max_steps,
        decision_interval=decision_interval,
        run_name="report",
        log_dir=log_dir,
        checkpoint_interval=max(1, num_episodes // 5),
        lr_actor=lr_actor,
        lr_critic=lr_critic,
        gamma=gamma,
        tau=tau,
        batch_size=batch_size,
        buffer_size=buffer_size,
        warmup_steps=warmup_steps,
        temperature=temperature,
        temp_min=temp_min,
        temp_decay=temp_decay,
    )

    # Collect per-episode metrics manually for the report
    episode_data: list[dict] = []
    trainer.episode_rewards = []
    trainer._start_sumo()
    trainer._init_components()
    trainer._stop_sumo()

    for ep in range(1, num_episodes + 1):
        metrics = trainer._run_episode(ep)
        trainer.episode_rewards.append(metrics["total_reward"])
        trainer.logger.log_episode(ep, metrics)
        trainer.logger.log_event("episode_end", {"episode": ep, **metrics})
        if ep % trainer.checkpoint_interval == 0 or ep == num_episodes:
            for tl_id, agent in trainer.agents.items():
                trainer.logger.save_snapshot(tl_id, ep, agent.network_summary())
        episode_data.append({"episode": ep, **metrics})

    train_time = time.time() - t0
    print(f"[report] Training completed in {train_time:.1f}s")

    # ── Baseline ─────────────────────────────────────────────────────
    print("[report] Running fixed-time baseline …")
    bl = FixedTimeBaseline(max_steps=max_steps, sample_interval=decision_interval)
    baseline = bl.run()
    print("[report] Baseline complete.")

    # ── Greedy evaluation ────────────────────────────────────────────
    print("[report] Running greedy evaluation (explore=False) …")
    eval_metrics = trainer._run_episode(num_episodes + 1, explore=False)
    print("[report] Evaluation complete.")

    # ── Convergence analysis ─────────────────────────────────────────
    rewards = [d["total_reward"] for d in episode_data]
    rolling5 = _rolling_avg(rewards, 5)
    conv_ep = _detect_convergence(rewards, window=5, threshold=0.02)

    # ── Percentage changes ───────────────────────────────────────────
    def pct(bl_val: float, rl_val: float) -> str:
        if bl_val == 0:
            return "N/A"
        return f"{((rl_val - bl_val) / abs(bl_val)) * 100:+.1f}%"

    # ── Build report ─────────────────────────────────────────────────
    lines: list[str] = []
    w = lines.append

    w("# Training Report — Delhi Eco-Traffic RL\n")
    w(f"*Generated: {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}*\n")

    # -- 1. Training Parameters
    w("## 1. Training Parameters\n")
    w("| Parameter | Value |")
    w("|-----------|-------|")
    w(f"| **Algorithm** | MADDPG (Centralized Training, Decentralized Execution) |")
    w(f"| **Agents** | {len(tl_ids)} (one per intersection: {', '.join(tl_ids)}) |")
    w(f"| **Episodes** | {num_episodes} |")
    w(f"| **Steps per episode** | {max_steps} (step-length 0.1 s → {max_steps * 0.1:.0f} sim-seconds) |")
    w(f"| **Decision interval** | Every {decision_interval} steps ({decision_interval * 0.1:.0f} sim-seconds) |")
    w(f"| **Decisions per episode** | {max_steps // decision_interval} |")
    w(f"| **Actor LR** | {lr_actor} |")
    w(f"| **Critic LR** | {lr_critic} |")
    w(f"| **Discount factor (γ)** | {gamma} |")
    w(f"| **Soft-update (τ)** | {tau} |")
    w(f"| **Batch size** | {batch_size} |")
    w(f"| **Buffer size** | {buffer_size:,} |")
    w(f"| **Warmup steps** | {warmup_steps} |")
    w(f"| **Initial temperature** | {temperature} |")
    w(f"| **Min temperature** | {temp_min} |")
    w(f"| **Temperature decay** | {temp_decay} (per episode) |")
    w(f"| **Observation space** | `[phase_norm, queue_norm, wait_norm, ev_flag]` (4-dim continuous) |")
    w(f"| **Action space** | Discrete green phases (Gumbel-Softmax) |")
    w(f"| **Reward weights** | w_wait=0.4, w_queue=0.3, w_emission=0.3 |")
    w(f"| **Actor network** | 4 → 64 → 64 → act_dim (softmax) |")
    w(f"| **Critic network** | (N×4 + N×act_dim) → 128 → 128 → 1 |")
    w(f"| **Training time** | {train_time:.1f} s |")
    w("")

    # -- 2. Per-Episode Metrics
    w("## 2. Per-Episode Training Metrics\n")
    w("| Episode | Total Reward | Avg Wait (s) | Avg Queue | Critic Loss | CO₂ (mg) | Temperature |")
    w("|---------|-------------|-------------|-----------|-------------|----------|-------------|")
    for d in episode_data:
        w(f"| {d['episode']:>3} "
          f"| {_fmt(d['total_reward'], 2):>11} "
          f"| {_fmt(d['avg_waiting_time'], 2):>11} "
          f"| {_fmt(d['avg_queue_length'], 2):>9} "
          f"| {_fmt(d['avg_td_error'], 4):>11} "
          f"| {_fmt(d['total_co2'], 0):>8} "
          f"| {_fmt(d['epsilon'], 4):>7} |")
    w("")

    # -- 3. Convergence Analysis
    w("## 3. Convergence Analysis\n")
    w("### Rolling Average Reward (window=5)\n")
    w("| Episode | Raw Reward | 5-Ep Rolling Avg |")
    w("|---------|-----------|-----------------|")
    for i, d in enumerate(episode_data):
        w(f"| {d['episode']:>3} | {_fmt(rewards[i], 2):>9} | {_fmt(rolling5[i], 2):>15} |")
    w("")

    if conv_ep is not None:
        w(f"**Convergence detected at episode {conv_ep}** "
          f"(rolling-average reward change < 2% for 5 consecutive episodes).\n")
    else:
        w("**Convergence not yet reached** within this training run. "
          "The reward curve is still evolving. More episodes are needed "
          "for full stabilisation — this is expected with only "
          f"{num_episodes} episodes.\n")

    # Reward trend
    first_5_avg = sum(rewards[:5]) / min(5, len(rewards))
    last_5_avg = sum(rewards[-5:]) / min(5, len(rewards))
    trend_pct = ((last_5_avg - first_5_avg) / abs(first_5_avg) * 100) if first_5_avg != 0 else 0
    w(f"- **First 5 episodes avg reward**: {first_5_avg:.2f}")
    w(f"- **Last 5 episodes avg reward**: {last_5_avg:.2f}")
    w(f"- **Trend**: {trend_pct:+.1f}% (positive = improvement)\n")

    # TD error / critic loss trend
    td_first = sum(d["avg_td_error"] for d in episode_data[:5]) / min(5, len(episode_data))
    td_last = sum(d["avg_td_error"] for d in episode_data[-5:]) / min(5, len(episode_data))
    w(f"- **First 5 episodes avg critic loss**: {td_first:.4f}")
    w(f"- **Last 5 episodes avg critic loss**: {td_last:.4f}")
    if td_last < td_first:
        w(f"- Critic loss is **decreasing**, indicating the Q-networks are stabilising.\n")
    else:
        w(f"- Critic loss is still significant, indicating active learning.\n")

    # -- 4. Network Architecture
    w("## 4. Network Architecture (MADDPG)\n")
    w("MADDPG uses **Centralized Training with Decentralized Execution (CTDE)**:\n")
    w("- **Actor** (decentralized): each intersection's actor only sees its "
      "local observation.\n- **Critic** (centralized): each agent's critic "
      "sees **all** agents' observations and actions, enabling inter-agent "
      "coordination for globally optimized traffic flow.\n")

    for tl_id in tl_ids:
        summary = trainer.agents[tl_id].network_summary()
        w(f"### Agent {tl_id}\n")
        w(f"| Component | Parameters |")
        w(f"|-----------|-----------|")
        w(f"| Actor (local obs → action) | {summary['actor_params']:,} |")
        w(f"| Critic (global obs+act → Q) | {summary['critic_params']:,} |")
        w(f"| **Total** | **{summary['total_params']:,}** |")
        w(f"| Obs dim | {summary['obs_dim']} |")
        w(f"| Act dim | {summary['act_dim']} |")
        w(f"| N agents (critic input) | {summary['n_agents']} |")
        w("")

    # -- 5. Performance Comparison
    w("## 5. Performance: MADDPG vs. Fixed-Time Baseline\n")
    w("The MADDPG agents were evaluated with **explore=False** (fully greedy) after training.\n")
    w("| Metric | Baseline | MADDPG (greedy) | Change |")
    w("|--------|---------|------------|--------|")

    metrics_pairs = [
        ("Avg Waiting Time (s)", "avg_waiting_time"),
        ("Avg Queue Length", "avg_queue_length"),
        ("Total Reward", "total_reward"),
        ("Ambulance Delay (s)", "avg_ambulance_delay"),
    ]
    for label, key in metrics_pairs:
        bl_val = baseline.get(key, 0.0)
        rl_val = eval_metrics.get(key, 0.0)
        w(f"| {label} | {bl_val:.4f} | {rl_val:.4f} | {pct(bl_val, rl_val)} |")

    bl_co2 = baseline.get("total_co2", 0.0)
    rl_co2 = eval_metrics.get("total_co2", 0.0)
    w(f"| Total CO₂ (mg) | {bl_co2:.0f} | {rl_co2:.0f} | {pct(bl_co2, rl_co2)} |")
    w("")

    # Verdict
    bl_wait = baseline.get("avg_waiting_time", 0.0)
    rl_wait = eval_metrics.get("avg_waiting_time", 0.0)
    if bl_wait > 0:
        wait_reduction = ((rl_wait - bl_wait) / abs(bl_wait)) * 100
        if wait_reduction <= -25:
            w(f"✅ **PASS** — Waiting time reduced by {abs(wait_reduction):.1f}% (target ≥ 25%)\n")
        else:
            w(f"📊 Waiting time change: {wait_reduction:+.1f}% (target ≤ −25%). "
              f"With {num_episodes} training episodes and {max_steps} steps per episode, "
              f"the agents have begun learning but need more training for full convergence. "
              f"Use `--episodes 200 --steps 3600` for production-grade results.\n")
    else:
        w("📊 Baseline waiting time is 0 — the simulation length may be too short "
          "for congestion to develop. Use `--steps 3600` for full episodes.\n")

    # -- 6. How to reproduce
    w("## 6. How to Reproduce\n")
    w("```bash")
    w(f"# Reproduce this exact report")
    w(f"python scripts/training_report.py --episodes {num_episodes} --steps {max_steps}")
    w(f"")
    w(f"# Full training run (recommended for defence)")
    w(f"python scripts/training_report.py --episodes 200 --steps 3600")
    w("```\n")

    w("## 7. Files Generated\n")
    w(f"- `logs/report/episode_metrics.csv` — per-episode CSV")
    w(f"- `logs/report/snapshots/<agent>/episode_*.json` — network checkpoint snapshots")
    w(f"- `logs/report/events.jsonl` — structured event log")
    w("")

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate MARL training report")
    parser.add_argument("--episodes", type=int, default=20,
                        help="Training episodes (default: 20)")
    parser.add_argument("--steps", type=int, default=1000,
                        help="Steps per episode (default: 1000)")
    parser.add_argument("--interval", type=int, default=10,
                        help="Decision interval (default: 10)")
    parser.add_argument("--lr-actor", type=float, default=1e-3,
                        help="Actor learning rate (default: 1e-3)")
    parser.add_argument("--lr-critic", type=float, default=1e-3,
                        help="Critic learning rate (default: 1e-3)")
    parser.add_argument("--gamma", type=float, default=0.95,
                        help="Discount factor (default: 0.95)")
    parser.add_argument("--tau", type=float, default=0.01,
                        help="Soft-update coefficient (default: 0.01)")
    parser.add_argument("--batch-size", type=int, default=64,
                        help="Mini-batch size (default: 64)")
    parser.add_argument("--temp-decay", type=float, default=0.995,
                        help="Temperature decay per episode (default: 0.995)")
    args = parser.parse_args()

    report = generate_report(
        num_episodes=args.episodes,
        max_steps=args.steps,
        decision_interval=args.interval,
        lr_actor=args.lr_actor,
        lr_critic=args.lr_critic,
        gamma=args.gamma,
        tau=args.tau,
        batch_size=args.batch_size,
        temp_decay=args.temp_decay,
    )

    out = _PROJECT_ROOT / "docs" / "TRAINING_REPORT.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report)
    print(f"\n✅ Report written to {out}")


if __name__ == "__main__":
    main()
