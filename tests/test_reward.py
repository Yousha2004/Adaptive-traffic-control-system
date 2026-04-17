"""Unit tests for the multi-objective reward module.

Tests cover:
- Default weight configuration
- Reward formula correctness (using mocked TraCI)
- Edge-case behaviour (zero traffic, all zeros)
- ``compute_all_rewards`` consistency
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

# Ensure the project root is on sys.path so ``marl`` can be imported.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from marl.reward import RewardCalculator


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------

def _build_lane_side_effects(lane_data: dict[str, dict[str, float]]):
    """Return a dict of side_effect functions keyed by TraCI method name.

    ``lane_data`` maps lane IDs to metric dicts, e.g.::

        {"lane_0": {"waiting": 5.0, "halting": 2, "vehicles": 3,
                     "CO2": 100.0, "CO": 10.0, "HC": 5.0,
                     "NOx": 8.0, "PMx": 3.0}}
    """
    def _get(key):
        def _side_effect(lane_id):
            return lane_data.get(lane_id, {}).get(key, 0.0)
        return _side_effect

    return {
        "getWaitingTime": _get("waiting"),
        "getLastStepHaltingNumber": _get("halting"),
        "getLastStepVehicleNumber": _get("vehicles"),
        "getCO2Emission": _get("CO2"),
        "getCOEmission": _get("CO"),
        "getHCEmission": _get("HC"),
        "getNOxEmission": _get("NOx"),
        "getPMxEmission": _get("PMx"),
    }


class TestRewardDefaults(unittest.TestCase):
    """Verify default weight configuration."""

    def setUp(self):
        self.calc = RewardCalculator(tl_ids=["J0"])

    def test_traffic_weights_sum_to_one(self):
        total = self.calc.w_wait + self.calc.w_queue + self.calc.w_emission
        self.assertAlmostEqual(total, 1.0)

    def test_emission_weights_sum_to_one(self):
        total = sum(self.calc.emission_weights.values())
        self.assertAlmostEqual(total, 1.0)

    def test_default_emission_normalisation(self):
        self.assertEqual(self.calc.emission_normalisation, 1000.0)

    def test_default_values(self):
        self.assertAlmostEqual(self.calc.w_wait, 0.4)
        self.assertAlmostEqual(self.calc.w_queue, 0.3)
        self.assertAlmostEqual(self.calc.w_emission, 0.3)


class TestRewardComputation(unittest.TestCase):
    """Test reward formula with mocked TraCI data."""

    def _patch_traci(self, lane_data: dict):
        """Patch ``traci.trafficlight`` and ``traci.lane`` for one junction."""
        effects = _build_lane_side_effects(lane_data)
        lanes = list(lane_data.keys())

        patcher_tl = patch("marl.reward.traci.trafficlight")
        patcher_lane = patch("marl.reward.traci.lane")
        mock_tl = patcher_tl.start()
        mock_lane = patcher_lane.start()

        mock_tl.getControlledLanes.return_value = lanes
        for method_name, fn in effects.items():
            getattr(mock_lane, method_name).side_effect = fn

        self.addCleanup(patcher_tl.stop)
        self.addCleanup(patcher_lane.stop)

    def test_zero_traffic_gives_zero_reward(self):
        """With no traffic the reward should be exactly 0.0."""
        self._patch_traci({
            "lane_0": {"waiting": 0, "halting": 0, "vehicles": 0,
                        "CO2": 0, "CO": 0, "HC": 0, "NOx": 0, "PMx": 0},
        })
        calc = RewardCalculator(tl_ids=["J0"])
        self.assertAlmostEqual(calc.compute_reward("J0"), 0.0)

    def test_reward_is_negative_with_traffic(self):
        """Any positive waiting / queue / emissions must yield a negative reward."""
        self._patch_traci({
            "lane_0": {"waiting": 10.0, "halting": 3, "vehicles": 5,
                        "CO2": 500.0, "CO": 50.0, "HC": 20.0,
                        "NOx": 30.0, "PMx": 10.0},
        })
        calc = RewardCalculator(tl_ids=["J0"])
        reward = calc.compute_reward("J0")
        self.assertLess(reward, 0.0)

    def test_exact_reward_value(self):
        """Verify the reward formula against a manual calculation."""
        lane_data = {
            "lane_0": {"waiting": 10.0, "halting": 4, "vehicles": 6,
                        "CO2": 1000.0, "CO": 200.0, "HC": 100.0,
                        "NOx": 150.0, "PMx": 50.0},
        }
        self._patch_traci(lane_data)
        calc = RewardCalculator(tl_ids=["J0"])

        # Manual calculation:
        # total_emissions = 0.5*1000 + 0.15*200 + 0.1*100 + 0.15*150 + 0.1*50
        #                 = 500 + 30 + 10 + 22.5 + 5 = 567.5  mg/s
        # normalised = 567.5 / 1000 = 0.5675 g/s
        # reward = -(0.4*10 + 0.3*4 + 0.3*0.5675)
        #        = -(4.0 + 1.2 + 0.17025) = -5.37025
        expected = -(0.4 * 10.0 + 0.3 * 4 + 0.3 * 567.5 / 1000.0)
        reward = calc.compute_reward("J0")
        self.assertAlmostEqual(reward, expected, places=6)

    def test_multiple_lanes_sum(self):
        """Metrics from multiple lanes should be summed."""
        lane_data = {
            "lane_0": {"waiting": 5.0, "halting": 2, "vehicles": 3,
                        "CO2": 100.0, "CO": 10.0, "HC": 5.0,
                        "NOx": 8.0, "PMx": 3.0},
            "lane_1": {"waiting": 3.0, "halting": 1, "vehicles": 2,
                        "CO2": 50.0, "CO": 5.0, "HC": 2.0,
                        "NOx": 4.0, "PMx": 1.0},
        }
        self._patch_traci(lane_data)
        calc = RewardCalculator(tl_ids=["J0"])
        metrics = calc.compute_junction_metrics("J0")

        self.assertAlmostEqual(metrics["waiting_time"], 8.0)
        self.assertEqual(metrics["queue_length"], 3)
        self.assertEqual(metrics["vehicle_count"], 5)
        self.assertAlmostEqual(metrics["CO2"], 150.0)

    def test_compute_all_rewards_keys(self):
        """``compute_all_rewards`` should return a dict with all TL IDs."""
        self._patch_traci({
            "lane_0": {"waiting": 1.0, "halting": 0, "vehicles": 1,
                        "CO2": 10.0, "CO": 1.0, "HC": 0.5,
                        "NOx": 0.5, "PMx": 0.1},
        })
        tl_ids = ["J0", "J1", "J2"]
        calc = RewardCalculator(tl_ids=tl_ids)
        rewards = calc.compute_all_rewards()
        self.assertEqual(set(rewards.keys()), set(tl_ids))

    def test_custom_weights(self):
        """Custom weights should be used in the reward calculation."""
        self._patch_traci({
            "lane_0": {"waiting": 10.0, "halting": 5, "vehicles": 7,
                        "CO2": 1000.0, "CO": 0.0, "HC": 0.0,
                        "NOx": 0.0, "PMx": 0.0},
        })
        calc = RewardCalculator(
            tl_ids=["J0"],
            w_wait=1.0, w_queue=0.0, w_emission=0.0,
        )
        reward = calc.compute_reward("J0")
        # Only waiting_time matters: -(1.0 * 10.0) = -10.0
        self.assertAlmostEqual(reward, -10.0)

    def test_junction_metrics_contains_all_keys(self):
        """``compute_junction_metrics`` should return all expected keys."""
        self._patch_traci({
            "lane_0": {"waiting": 0, "halting": 0, "vehicles": 0,
                        "CO2": 0, "CO": 0, "HC": 0, "NOx": 0, "PMx": 0},
        })
        calc = RewardCalculator(tl_ids=["J0"])
        metrics = calc.compute_junction_metrics("J0")
        expected_keys = {
            "waiting_time", "queue_length", "vehicle_count",
            "CO2", "CO", "HC", "NOx", "PMx", "total_emissions",
        }
        self.assertEqual(set(metrics.keys()), expected_keys)


if __name__ == "__main__":
    unittest.main()
