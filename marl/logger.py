"""High-transparency logging module for MARL training.

Writes Q-tables, training metrics, and per-episode statistics to the
``logs/`` directory so that every internal RL state can be inspected in
real time.
"""

from __future__ import annotations

import csv
import json
import logging
import os
import time
from pathlib import Path
from typing import Any


_LOG_DIR = Path(__file__).resolve().parent.parent / "logs"


def _ensure_log_dir(log_dir: Path | None = None) -> Path:
    """Create the log directory if it does not exist and return its path."""
    d = log_dir or _LOG_DIR
    d.mkdir(parents=True, exist_ok=True)
    return d


class MARLLogger:
    """Centralised logger that persists training artefacts to disk.

    Parameters
    ----------
    run_name : str
        Human-readable name for this training run (used as a sub-folder).
    log_dir : Path | None
        Root log directory.  Defaults to ``<project>/logs/``.
    """

    def __init__(self, run_name: str = "default", log_dir: Path | None = None) -> None:
        self.run_name = run_name
        self.root = _ensure_log_dir(log_dir) / run_name
        self.root.mkdir(parents=True, exist_ok=True)

        # Per-episode CSV
        self._episode_csv = self.root / "episode_metrics.csv"
        self._episode_header_written = self._episode_csv.exists()

        # Python logger for real-time console output
        self._logger = logging.getLogger(f"marl.{run_name}")
        if not self._logger.handlers:
            handler = logging.StreamHandler()
            handler.setFormatter(
                logging.Formatter("[%(asctime)s %(name)s] %(message)s", datefmt="%H:%M:%S")
            )
            self._logger.addHandler(handler)
            self._logger.setLevel(logging.INFO)

    # ------------------------------------------------------------------
    # Episode-level metrics
    # ------------------------------------------------------------------

    def log_episode(self, episode: int, metrics: dict[str, Any]) -> None:
        """Append a row of episode-level metrics to ``episode_metrics.csv``.

        Parameters
        ----------
        episode : int
            Current episode number.
        metrics : dict
            Arbitrary key-value pairs (reward, loss, waiting_time, …).
        """
        row = {"episode": episode, "timestamp": time.time(), **metrics}
        fieldnames = list(row.keys())

        write_header = not self._episode_header_written
        with open(self._episode_csv, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            if write_header:
                writer.writeheader()
                self._episode_header_written = True
            writer.writerow(row)

        self._logger.info("Episode %d  %s", episode, metrics)

    # ------------------------------------------------------------------
    # Q-table / policy snapshots
    # ------------------------------------------------------------------

    def save_q_table(self, agent_id: str, episode: int, q_table: Any) -> Path:
        """Serialise a Q-table (or any JSON-able structure) to disk.

        .. deprecated::
            Use :meth:`save_snapshot` instead.
        """
        return self.save_snapshot(agent_id, episode, q_table)

    def save_snapshot(self, agent_id: str, episode: int, data: Any) -> Path:
        """Serialise agent data (network summary, Q-table, etc.) to disk.

        Parameters
        ----------
        agent_id : str
            Identifier of the agent (e.g. ``"J0"``).
        episode : int
            Episode at which the snapshot is taken.
        data : Any
            Must be JSON-serialisable (dict, list, nested numerics).

        Returns
        -------
        Path
            The file that was written.
        """
        agent_dir = self.root / "snapshots" / agent_id
        agent_dir.mkdir(parents=True, exist_ok=True)
        path = agent_dir / f"episode_{episode}.json"
        with open(path, "w") as f:
            json.dump(data, f, indent=2, default=str)
        self._logger.info("Snapshot  agent=%s  episode=%d  -> %s", agent_id, episode, path)
        return path

    # ------------------------------------------------------------------
    # Model checkpoints
    # ------------------------------------------------------------------

    def save_checkpoint(self, episode: int, state_dict: dict[str, Any]) -> Path:
        """Save an arbitrary state dictionary as a JSON checkpoint.

        For PyTorch models, convert tensors to lists before calling this
        method, or use ``torch.save`` directly with a path from
        :pyattr:`checkpoint_dir`.

        Returns
        -------
        Path
            The file that was written.
        """
        ckpt_dir = self.root / "checkpoints"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        path = ckpt_dir / f"checkpoint_ep{episode}.json"
        with open(path, "w") as f:
            json.dump(state_dict, f, indent=2, default=str)
        self._logger.info("Checkpoint saved  episode=%d  -> %s", episode, path)
        return path

    @property
    def checkpoint_dir(self) -> Path:
        """Return the checkpoint directory (for use with ``torch.save``)."""
        d = self.root / "checkpoints"
        d.mkdir(parents=True, exist_ok=True)
        return d

    # ------------------------------------------------------------------
    # Structured event log
    # ------------------------------------------------------------------

    def log_event(self, event_type: str, data: dict[str, Any]) -> None:
        """Append a structured JSON-lines event to ``events.jsonl``."""
        record = {"ts": time.time(), "type": event_type, **data}
        with open(self.root / "events.jsonl", "a") as f:
            f.write(json.dumps(record, default=str) + "\n")
