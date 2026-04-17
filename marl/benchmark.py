"""Benchmarking harness — compare RL policy against fixed-time baseline.

Runs both controllers on the same SUMO network and produces a
side-by-side comparison of waiting time, queue length, CO₂ emissions,
and ambulance delay.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from marl.baseline import FixedTimeBaseline
from marl.trainer import MARLTrainer


def _pct_change(baseline: float, rl: float) -> float:
    """Return the percentage change from *baseline* to *rl*.

    A negative value means *rl* is better (lower).
    Returns ``0.0`` if *baseline* is zero to avoid division errors.
    """
    if baseline == 0.0:
        return 0.0
    return ((rl - baseline) / abs(baseline)) * 100.0


class Benchmark:
    """Run baseline and RL evaluations and compare metrics.

    Parameters
    ----------
    tl_ids : list[str] | None
        Traffic light IDs (default J0–J4).
    sumo_cfg : str | Path | None
        Path to ``.sumocfg``.
    max_steps : int
        Steps per evaluation episode (default 3 600).
    sample_interval : int
        Metric sampling interval (default 10).
    rl_episodes : int
        Number of training episodes before evaluation (default 50).
        Set low for quick smoke tests; use 500+ for real benchmarks.
    gui : bool
        Use ``sumo-gui``.
    log_dir : Path | None
        Override log directory.
    """

    def __init__(
        self,
        tl_ids: list[str] | None = None,
        sumo_cfg: str | Path | None = None,
        max_steps: int = 3_600,
        sample_interval: int = 10,
        rl_episodes: int = 50,
        gui: bool = False,
        log_dir: Path | None = None,
    ) -> None:
        self.tl_ids = tl_ids
        self.sumo_cfg = sumo_cfg
        self.max_steps = max_steps
        self.sample_interval = sample_interval
        self.rl_episodes = rl_episodes
        self.gui = gui
        self.log_dir = log_dir

    # ------------------------------------------------------------------
    # Run components
    # ------------------------------------------------------------------

    def run_baseline(self) -> dict[str, Any]:
        """Run the fixed-time baseline and return metrics."""
        bl = FixedTimeBaseline(
            tl_ids=self.tl_ids,
            sumo_cfg=self.sumo_cfg,
            max_steps=self.max_steps,
            sample_interval=self.sample_interval,
            gui=self.gui,
        )
        return bl.run()

    def run_rl(self) -> dict[str, Any]:
        """Train RL agents, then evaluate with exploration off.

        The trainer runs *rl_episodes* of training, then a final
        evaluation episode is executed with exploration disabled.
        The evaluation episode collects the same metrics as the
        baseline (CO₂, ambulance delay) for a fair comparison.
        """
        trainer = MARLTrainer(
            tl_ids=self.tl_ids,
            sumo_cfg=self.sumo_cfg,
            num_episodes=self.rl_episodes,
            max_steps=self.max_steps,
            decision_interval=self.sample_interval,
            gui=self.gui,
            run_name="benchmark_rl",
            log_dir=self.log_dir,
        )

        # Train
        trainer.train()

        # Run one greedy evaluation episode (explore=False)
        eval_metrics = trainer._run_episode(
            self.rl_episodes + 1, explore=False,
        )

        return {
            "avg_waiting_time": eval_metrics["avg_waiting_time"],
            "avg_queue_length": eval_metrics["avg_queue_length"],
            "total_co2": eval_metrics.get("total_co2", 0.0),
            "total_reward": eval_metrics["total_reward"],
            "avg_ambulance_delay": eval_metrics.get("avg_ambulance_delay", 0.0),
            "samples": eval_metrics["decisions"],
        }

    # ------------------------------------------------------------------
    # Comparison
    # ------------------------------------------------------------------

    @staticmethod
    def compare(
        baseline: dict[str, Any],
        rl: dict[str, Any],
    ) -> dict[str, Any]:
        """Produce a side-by-side comparison with percentage changes.

        Parameters
        ----------
        baseline : dict
            Metrics from :meth:`run_baseline`.
        rl : dict
            Metrics from :meth:`run_rl`.

        Returns
        -------
        dict[str, Any]
            ``baseline``, ``rl``, and ``pct_change`` sub-dicts for the
            comparison metrics (waiting_time, queue_length, reward).
        """
        metrics = ["avg_waiting_time", "avg_queue_length", "total_reward"]
        result: dict[str, Any] = {
            "baseline": {k: baseline.get(k, 0.0) for k in metrics},
            "rl": {k: rl.get(k, 0.0) for k in metrics},
            "pct_change": {},
        }
        for m in metrics:
            result["pct_change"][m] = _pct_change(
                baseline.get(m, 0.0), rl.get(m, 0.0)
            )

        # Ambulance delay comparison if available
        bl_amb = baseline.get("avg_ambulance_delay", 0.0)
        rl_amb = rl.get("avg_ambulance_delay", 0.0)
        result["baseline"]["avg_ambulance_delay"] = bl_amb
        result["rl"]["avg_ambulance_delay"] = rl_amb
        result["pct_change"]["avg_ambulance_delay"] = _pct_change(bl_amb, rl_amb)

        return result

    # ------------------------------------------------------------------
    # Full benchmark
    # ------------------------------------------------------------------

    def run(self) -> dict[str, Any]:
        """Run both controllers and return the comparison.

        Returns
        -------
        dict[str, Any]
            Result of :meth:`compare`.
        """
        baseline_metrics = self.run_baseline()
        rl_metrics = self.run_rl()
        return self.compare(baseline_metrics, rl_metrics)

    @staticmethod
    def save_report(comparison: dict[str, Any], path: Path) -> Path:
        """Write the comparison dict to a JSON file.

        Parameters
        ----------
        comparison : dict
            Output from :meth:`compare` or :meth:`run`.
        path : Path
            File to write (will be created / overwritten).

        Returns
        -------
        Path
            The written file.
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(comparison, f, indent=2, default=str)
        return path
