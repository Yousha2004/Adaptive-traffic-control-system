"""Unit tests for the benchmark harness.

Tests cover:
- Percentage change calculation
- Comparison logic
- Report saving
- Default configuration
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from marl.benchmark import Benchmark, _pct_change


class TestPctChange(unittest.TestCase):
    """Test the percentage change helper."""

    def test_negative_improvement(self):
        # RL is better: 10 → 7 = -30%
        self.assertAlmostEqual(_pct_change(10.0, 7.0), -30.0)

    def test_positive_degradation(self):
        # RL is worse: 10 → 13 = +30%
        self.assertAlmostEqual(_pct_change(10.0, 13.0), 30.0)

    def test_no_change(self):
        self.assertAlmostEqual(_pct_change(10.0, 10.0), 0.0)

    def test_zero_baseline(self):
        self.assertAlmostEqual(_pct_change(0.0, 5.0), 0.0)

    def test_negative_baseline(self):
        # baseline=-10, rl=-7 → (-7 - (-10)) / |-10| * 100 = 30%
        self.assertAlmostEqual(_pct_change(-10.0, -7.0), 30.0)


class TestCompare(unittest.TestCase):
    """Test the compare() static method."""

    def test_compare_returns_expected_keys(self):
        baseline = {
            "avg_waiting_time": 50.0,
            "avg_queue_length": 10.0,
            "total_reward": -100.0,
            "avg_ambulance_delay": 20.0,
        }
        rl = {
            "avg_waiting_time": 30.0,
            "avg_queue_length": 6.0,
            "total_reward": -60.0,
            "avg_ambulance_delay": 12.0,
        }
        result = Benchmark.compare(baseline, rl)

        self.assertIn("baseline", result)
        self.assertIn("rl", result)
        self.assertIn("pct_change", result)

    def test_compare_waiting_time_improvement(self):
        baseline = {"avg_waiting_time": 50.0, "avg_queue_length": 10.0,
                    "total_reward": -100.0, "avg_ambulance_delay": 20.0}
        rl = {"avg_waiting_time": 35.0, "avg_queue_length": 7.0,
              "total_reward": -70.0, "avg_ambulance_delay": 14.0}
        result = Benchmark.compare(baseline, rl)

        # 50 → 35 = -30%
        self.assertAlmostEqual(result["pct_change"]["avg_waiting_time"], -30.0)

    def test_compare_reward_improvement(self):
        baseline = {"avg_waiting_time": 50.0, "avg_queue_length": 10.0,
                    "total_reward": -100.0, "avg_ambulance_delay": 0.0}
        rl = {"avg_waiting_time": 50.0, "avg_queue_length": 10.0,
              "total_reward": -60.0, "avg_ambulance_delay": 0.0}
        result = Benchmark.compare(baseline, rl)

        # -100 → -60 = +40% (less negative is better, positive change)
        self.assertAlmostEqual(result["pct_change"]["total_reward"], 40.0)


class TestSaveReport(unittest.TestCase):
    """Test report serialisation."""

    def test_save_creates_json(self):
        comparison = {
            "baseline": {"avg_waiting_time": 50.0},
            "rl": {"avg_waiting_time": 35.0},
            "pct_change": {"avg_waiting_time": -30.0},
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.json"
            Benchmark.save_report(comparison, path)
            self.assertTrue(path.exists())

            with open(path) as f:
                loaded = json.load(f)
            self.assertEqual(loaded["pct_change"]["avg_waiting_time"], -30.0)


class TestBenchmarkDefaults(unittest.TestCase):
    """Verify default configuration."""

    def test_default_rl_episodes(self):
        b = Benchmark()
        self.assertEqual(b.rl_episodes, 50)

    def test_default_max_steps(self):
        b = Benchmark()
        self.assertEqual(b.max_steps, 3_600)

    def test_default_sample_interval(self):
        b = Benchmark()
        self.assertEqual(b.sample_interval, 10)


if __name__ == "__main__":
    unittest.main()
