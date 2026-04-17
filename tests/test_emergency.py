"""Unit tests for the emergency vehicle preemption module.

Tests cover:
- Approach edge/lane discovery
- Emergency vehicle detection (with distance filtering)
- Phase selection for preemption
- Preempt / restore state machine
- ``step()`` integration
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from marl.emergency import EmergencyPreemption


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------

def _make_phase(duration: float, state: str):
    """Create a phase-like object compatible with TraCI logic."""
    return SimpleNamespace(duration=duration, state=state)


def _make_logic(phases: list):
    """Create a program-logic-like object with given phases."""
    return SimpleNamespace(phases=phases)


class TestApproachEdges(unittest.TestCase):
    """Test get_approach_edges and get_approach_lanes."""

    @patch("marl.emergency.traci")
    def test_returns_unique_edges(self, mock_traci):
        mock_traci.trafficlight.getControlledLinks.return_value = [
            [("E_N_to_Center_0", "outgoing_0", "via_0")],
            [("E_N_to_Center_1", "outgoing_1", "via_1")],
            [("E_S_to_Center_0", "outgoing_2", "via_2")],
        ]
        ep = EmergencyPreemption(tl_ids=["J0"])
        edges = ep.get_approach_edges("J0")
        self.assertEqual(edges, ["E_N_to_Center", "E_S_to_Center"])

    @patch("marl.emergency.traci")
    def test_returns_unique_lanes(self, mock_traci):
        mock_traci.trafficlight.getControlledLinks.return_value = [
            [("E_N_to_Center_0", "out_0", "via_0")],
            [("E_N_to_Center_0", "out_1", "via_1")],
            [("E_S_to_Center_0", "out_2", "via_2")],
        ]
        ep = EmergencyPreemption(tl_ids=["J0"])
        lanes = ep.get_approach_lanes("J0")
        self.assertEqual(lanes, ["E_N_to_Center_0", "E_S_to_Center_0"])


class TestDetection(unittest.TestCase):
    """Test detect_emergency_vehicles."""

    def _setup_mocks(self, mock_traci, vehicles_on_edges, veh_details):
        """Wire up all the mock side-effects."""
        mock_traci.trafficlight.getControlledLinks.return_value = [
            [("E_N_to_Center_0", "out_0", "via_0")],
            [("E_S_to_Center_0", "out_1", "via_1")],
        ]
        mock_traci.edge.getLastStepVehicleIDs.side_effect = (
            lambda eid: vehicles_on_edges.get(eid, [])
        )
        mock_traci.vehicle.getVehicleClass.side_effect = (
            lambda vid: veh_details[vid]["vclass"]
        )
        mock_traci.vehicle.getLaneID.side_effect = (
            lambda vid: veh_details[vid]["lane"]
        )
        mock_traci.vehicle.getLanePosition.side_effect = (
            lambda vid: veh_details[vid]["pos"]
        )
        mock_traci.vehicle.getSpeed.side_effect = (
            lambda vid: veh_details[vid]["speed"]
        )
        mock_traci.lane.getLength.return_value = 500.0

    @patch("marl.emergency.traci")
    def test_detects_ambulance_within_range(self, mock_traci):
        self._setup_mocks(
            mock_traci,
            vehicles_on_edges={"E_N_to_Center": ["amb_0"]},
            veh_details={
                "amb_0": {"vclass": "emergency", "lane": "E_N_to_Center_0",
                          "pos": 400.0, "speed": 10.0},
            },
        )
        ep = EmergencyPreemption(tl_ids=["J0"], detection_range=200.0)
        detected = ep.detect_emergency_vehicles("J0")
        self.assertEqual(len(detected), 1)
        self.assertEqual(detected[0]["vehicle_id"], "amb_0")
        self.assertAlmostEqual(detected[0]["distance"], 100.0)

    @patch("marl.emergency.traci")
    def test_ignores_ambulance_outside_range(self, mock_traci):
        self._setup_mocks(
            mock_traci,
            vehicles_on_edges={"E_N_to_Center": ["amb_far"]},
            veh_details={
                "amb_far": {"vclass": "emergency", "lane": "E_N_to_Center_0",
                            "pos": 50.0, "speed": 5.0},
            },
        )
        ep = EmergencyPreemption(tl_ids=["J0"], detection_range=200.0)
        detected = ep.detect_emergency_vehicles("J0")
        # distance = 500 - 50 = 450 > 200 → not detected
        self.assertEqual(len(detected), 0)

    @patch("marl.emergency.traci")
    def test_ignores_non_emergency_vehicles(self, mock_traci):
        self._setup_mocks(
            mock_traci,
            vehicles_on_edges={"E_N_to_Center": ["car_0"]},
            veh_details={
                "car_0": {"vclass": "passenger", "lane": "E_N_to_Center_0",
                          "pos": 400.0, "speed": 8.0},
            },
        )
        ep = EmergencyPreemption(tl_ids=["J0"], detection_range=200.0)
        detected = ep.detect_emergency_vehicles("J0")
        self.assertEqual(len(detected), 0)

    @patch("marl.emergency.traci")
    def test_sorts_by_distance_closest_first(self, mock_traci):
        self._setup_mocks(
            mock_traci,
            vehicles_on_edges={"E_N_to_Center": ["amb_far", "amb_close"]},
            veh_details={
                "amb_far": {"vclass": "emergency", "lane": "E_N_to_Center_0",
                            "pos": 350.0, "speed": 8.0},
                "amb_close": {"vclass": "emergency", "lane": "E_N_to_Center_0",
                              "pos": 450.0, "speed": 12.0},
            },
        )
        ep = EmergencyPreemption(tl_ids=["J0"], detection_range=200.0)
        detected = ep.detect_emergency_vehicles("J0")
        self.assertEqual(len(detected), 2)
        self.assertEqual(detected[0]["vehicle_id"], "amb_close")  # 50m
        self.assertEqual(detected[1]["vehicle_id"], "amb_far")    # 150m


class TestPreemption(unittest.TestCase):
    """Test preempt, restore, and is_preempted."""

    def _setup_phases(self, mock_traci):
        """Two green phases (0 and 2), two yellow (1 and 3)."""
        phases = [
            _make_phase(41, "GGGrrr"),   # phase 0: green for links 0–2
            _make_phase(4,  "yyyrrr"),   # phase 1: yellow
            _make_phase(41, "rrrGGG"),   # phase 2: green for links 3–5
            _make_phase(4,  "rrryyy"),   # phase 3: yellow
        ]
        logic = _make_logic(phases)
        mock_traci.trafficlight.getAllProgramLogics.return_value = [logic]
        # Link 0 comes from edge_A, link 3 from edge_B
        mock_traci.trafficlight.getControlledLinks.return_value = [
            [("edge_A_0", "out_0", "via_0")],
            [("edge_A_1", "out_1", "via_1")],
            [("edge_A_2", "out_2", "via_2")],
            [("edge_B_0", "out_3", "via_3")],
            [("edge_B_1", "out_4", "via_4")],
            [("edge_B_2", "out_5", "via_5")],
        ]

    @patch("marl.emergency.traci")
    def test_preempt_sets_correct_phase(self, mock_traci):
        self._setup_phases(mock_traci)
        mock_traci.trafficlight.getPhase.return_value = 2  # current phase

        ep = EmergencyPreemption(tl_ids=["J0"])
        result = ep.preempt("J0", "edge_A")

        self.assertTrue(result)
        mock_traci.trafficlight.setPhase.assert_called_with("J0", 0)

    @patch("marl.emergency.traci")
    def test_preempt_for_other_direction(self, mock_traci):
        self._setup_phases(mock_traci)
        mock_traci.trafficlight.getPhase.return_value = 0

        ep = EmergencyPreemption(tl_ids=["J0"])
        result = ep.preempt("J0", "edge_B")

        self.assertTrue(result)
        mock_traci.trafficlight.setPhase.assert_called_with("J0", 2)

    @patch("marl.emergency.traci")
    def test_preempt_returns_false_for_unknown_edge(self, mock_traci):
        self._setup_phases(mock_traci)
        mock_traci.trafficlight.getPhase.return_value = 0

        ep = EmergencyPreemption(tl_ids=["J0"])
        result = ep.preempt("J0", "edge_UNKNOWN")

        self.assertFalse(result)

    @patch("marl.emergency.traci")
    def test_restore_reverts_phase(self, mock_traci):
        self._setup_phases(mock_traci)
        mock_traci.trafficlight.getPhase.return_value = 2

        ep = EmergencyPreemption(tl_ids=["J0"])
        ep.preempt("J0", "edge_A")  # saves phase 2, sets phase 0
        ep.restore("J0")

        # Restore should set phase back to 2
        calls = mock_traci.trafficlight.setPhase.call_args_list
        self.assertEqual(calls[-1].args, ("J0", 2))

    @patch("marl.emergency.traci")
    def test_is_preempted_flag(self, mock_traci):
        self._setup_phases(mock_traci)
        mock_traci.trafficlight.getPhase.return_value = 0

        ep = EmergencyPreemption(tl_ids=["J0"])
        self.assertFalse(ep.is_preempted("J0"))

        ep.preempt("J0", "edge_A")
        self.assertTrue(ep.is_preempted("J0"))

        ep.restore("J0")
        self.assertFalse(ep.is_preempted("J0"))

    @patch("marl.emergency.traci")
    def test_restore_noop_if_not_preempted(self, mock_traci):
        ep = EmergencyPreemption(tl_ids=["J0"])
        ep.restore("J0")  # should not raise
        mock_traci.trafficlight.setPhase.assert_not_called()


class TestStep(unittest.TestCase):
    """Test the step() integration method."""

    def _setup_full(self, mock_traci, ev_on_edges, veh_details):
        """Wire up mocks for a complete step() call."""
        phases = [
            _make_phase(41, "GGGrrr"),
            _make_phase(4,  "yyyrrr"),
            _make_phase(41, "rrrGGG"),
            _make_phase(4,  "rrryyy"),
        ]
        logic = _make_logic(phases)
        mock_traci.trafficlight.getAllProgramLogics.return_value = [logic]
        mock_traci.trafficlight.getControlledLinks.return_value = [
            [("E_N_0", "o0", "v0")],
            [("E_N_1", "o1", "v1")],
            [("E_N_2", "o2", "v2")],
            [("E_S_0", "o3", "v3")],
            [("E_S_1", "o4", "v4")],
            [("E_S_2", "o5", "v5")],
        ]
        mock_traci.trafficlight.getPhase.return_value = 2
        mock_traci.edge.getLastStepVehicleIDs.side_effect = (
            lambda eid: ev_on_edges.get(eid, [])
        )
        mock_traci.vehicle.getVehicleClass.side_effect = (
            lambda vid: veh_details[vid]["vclass"]
        )
        mock_traci.vehicle.getLaneID.side_effect = (
            lambda vid: veh_details[vid]["lane"]
        )
        mock_traci.vehicle.getLanePosition.side_effect = (
            lambda vid: veh_details[vid]["pos"]
        )
        mock_traci.vehicle.getSpeed.side_effect = (
            lambda vid: veh_details[vid]["speed"]
        )
        mock_traci.lane.getLength.return_value = 500.0

    @patch("marl.emergency.traci")
    def test_step_preempts_on_detection(self, mock_traci):
        self._setup_full(
            mock_traci,
            ev_on_edges={"E_N": ["amb_1"]},
            veh_details={
                "amb_1": {"vclass": "emergency", "lane": "E_N_0",
                          "pos": 400.0, "speed": 10.0},
            },
        )
        ep = EmergencyPreemption(tl_ids=["J0"], detection_range=200.0)
        result = ep.step()

        self.assertEqual(len(result["J0"]), 1)
        self.assertTrue(ep.is_preempted("J0"))
        mock_traci.trafficlight.setPhase.assert_called_with("J0", 0)

    @patch("marl.emergency.traci")
    def test_step_restores_when_ev_clears(self, mock_traci):
        self._setup_full(
            mock_traci,
            ev_on_edges={"E_N": ["amb_1"]},
            veh_details={
                "amb_1": {"vclass": "emergency", "lane": "E_N_0",
                          "pos": 400.0, "speed": 10.0},
            },
        )
        ep = EmergencyPreemption(tl_ids=["J0"], detection_range=200.0)
        ep.step()  # preempt
        self.assertTrue(ep.is_preempted("J0"))

        # Now ambulance has left
        mock_traci.edge.getLastStepVehicleIDs.side_effect = lambda eid: []
        ep.step()  # should restore
        self.assertFalse(ep.is_preempted("J0"))

    @patch("marl.emergency.traci")
    def test_step_no_ev_no_change(self, mock_traci):
        self._setup_full(mock_traci, ev_on_edges={}, veh_details={})
        ep = EmergencyPreemption(tl_ids=["J0"], detection_range=200.0)
        result = ep.step()

        self.assertEqual(result["J0"], [])
        self.assertFalse(ep.is_preempted("J0"))
        mock_traci.trafficlight.setPhase.assert_not_called()


if __name__ == "__main__":
    unittest.main()
