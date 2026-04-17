"""Unit tests for the fixed-time baseline controller.

Tests cover:
- Default configuration
- SUMO command construction
- Metric collection with mocked TraCI
- Ambulance delay calculation
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from marl.baseline import FixedTimeBaseline


# We must patch traci in every module that imports it.
_TRACI_TARGETS = [
    "marl.baseline.traci",
    "marl.reward.traci",
]


class TestBaselineDefaults(unittest.TestCase):
    """Verify default configuration."""

    def test_default_tl_ids(self):
        bl = FixedTimeBaseline()
        self.assertEqual(bl.tl_ids, ["J0", "J1", "J2", "J3", "J4"])

    def test_default_max_steps(self):
        bl = FixedTimeBaseline()
        self.assertEqual(bl.max_steps, 3_600)

    def test_default_sample_interval(self):
        bl = FixedTimeBaseline()
        self.assertEqual(bl.sample_interval, 10)

    def test_headless_by_default(self):
        bl = FixedTimeBaseline()
        self.assertFalse(bl.gui)


class TestBaselineSumoCmd(unittest.TestCase):
    """Test SUMO command construction."""

    def test_headless_uses_sumo(self):
        bl = FixedTimeBaseline(gui=False)
        cmd = bl._sumo_cmd()
        self.assertEqual(cmd[0], "sumo")

    def test_gui_uses_sumo_gui(self):
        bl = FixedTimeBaseline(gui=True)
        cmd = bl._sumo_cmd()
        self.assertEqual(cmd[0], "sumo-gui")

    def test_config_in_cmd(self):
        bl = FixedTimeBaseline(sumo_cfg="/some/path.sumocfg")
        cmd = bl._sumo_cmd()
        self.assertIn("-c", cmd)
        self.assertIn("/some/path.sumocfg", cmd)


class TestBaselineRun(unittest.TestCase):
    """Test metric collection with mocked TraCI."""

    def _setup_mock(self, mock_traci,
                    wait=5.0, halt=2, vehs=3,
                    co2=100.0, co=10.0, hc=5.0, nox=8.0, pmx=3.0):
        mock_traci.trafficlight.getControlledLanes.return_value = ["lane_0"]
        mock_traci.lane.getWaitingTime.return_value = wait
        mock_traci.lane.getLastStepHaltingNumber.return_value = halt
        mock_traci.lane.getLastStepVehicleNumber.return_value = vehs
        mock_traci.lane.getCO2Emission.return_value = co2
        mock_traci.lane.getCOEmission.return_value = co
        mock_traci.lane.getHCEmission.return_value = hc
        mock_traci.lane.getNOxEmission.return_value = nox
        mock_traci.lane.getPMxEmission.return_value = pmx
        mock_traci.vehicle.getIDList.return_value = []
        mock_traci.isLoaded.return_value = True

    def test_run_returns_all_keys(self):
        mock_traci = MagicMock()
        self._setup_mock(mock_traci)

        patchers = [patch(t, mock_traci) for t in _TRACI_TARGETS]
        for p in patchers:
            p.start()
        try:
            bl = FixedTimeBaseline(
                tl_ids=["J0"],
                max_steps=20,
                sample_interval=10,
            )
            result = bl.run()

            expected_keys = {
                "avg_waiting_time", "avg_queue_length", "total_co2",
                "total_reward", "avg_ambulance_delay", "samples",
            }
            self.assertEqual(set(result.keys()), expected_keys)
        finally:
            for p in patchers:
                p.stop()

    def test_run_computes_correct_samples(self):
        mock_traci = MagicMock()
        self._setup_mock(mock_traci)

        patchers = [patch(t, mock_traci) for t in _TRACI_TARGETS]
        for p in patchers:
            p.start()
        try:
            bl = FixedTimeBaseline(
                tl_ids=["J0"],
                max_steps=30,
                sample_interval=10,
            )
            result = bl.run()
            self.assertEqual(result["samples"], 3)  # 30/10
        finally:
            for p in patchers:
                p.stop()

    def test_run_with_traffic_gives_negative_reward(self):
        mock_traci = MagicMock()
        self._setup_mock(mock_traci, wait=10.0, halt=5, co2=500.0)

        patchers = [patch(t, mock_traci) for t in _TRACI_TARGETS]
        for p in patchers:
            p.start()
        try:
            bl = FixedTimeBaseline(
                tl_ids=["J0"],
                max_steps=10,
                sample_interval=10,
            )
            result = bl.run()
            self.assertLess(result["total_reward"], 0.0)
            self.assertGreater(result["avg_waiting_time"], 0.0)
        finally:
            for p in patchers:
                p.stop()

    def test_run_zero_traffic(self):
        mock_traci = MagicMock()
        self._setup_mock(mock_traci, wait=0.0, halt=0, vehs=0,
                         co2=0.0, co=0.0, hc=0.0, nox=0.0, pmx=0.0)

        patchers = [patch(t, mock_traci) for t in _TRACI_TARGETS]
        for p in patchers:
            p.start()
        try:
            bl = FixedTimeBaseline(
                tl_ids=["J0"],
                max_steps=10,
                sample_interval=10,
            )
            result = bl.run()
            self.assertAlmostEqual(result["total_reward"], 0.0)
            self.assertAlmostEqual(result["avg_waiting_time"], 0.0)
        finally:
            for p in patchers:
                p.stop()


class TestAmbulanceDelay(unittest.TestCase):
    """Test ambulance delay calculation."""

    def test_no_ambulances_returns_zero(self):
        with patch("marl.baseline.traci") as mock_traci:
            mock_traci.vehicle.getIDList.return_value = []
            result = FixedTimeBaseline._compute_ambulance_delay()
            self.assertAlmostEqual(result, 0.0)

    def test_ambulance_delay_computed(self):
        with patch("marl.baseline.traci") as mock_traci:
            mock_traci.vehicle.getIDList.return_value = ["amb_0", "car_1"]
            mock_traci.vehicle.getVehicleClass.side_effect = (
                lambda vid: "emergency" if vid == "amb_0" else "passenger"
            )
            mock_traci.vehicle.getWaitingTime.side_effect = (
                lambda vid: 25.0 if vid == "amb_0" else 10.0
            )
            result = FixedTimeBaseline._compute_ambulance_delay()
            self.assertAlmostEqual(result, 25.0)


if __name__ == "__main__":
    unittest.main()
