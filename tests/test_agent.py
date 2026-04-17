"""Unit tests for the Q-learning traffic signal agent.

Tests cover:
- State discretisation (bin helper)
- ε-greedy action selection
- Q-learning update rule
- Epsilon decay
- Q-table serialisation
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from marl.agent import QLearningAgent


class TestDigitize(unittest.TestCase):
    """Test the static _digitize helper."""

    def test_below_first_bin(self):
        # value < bins[0]  →  index 0 (only if bins starts at >0)
        self.assertEqual(QLearningAgent._digitize(-1, [0, 5, 10]), 0)

    def test_exact_bin_edge(self):
        # value == edge is NOT less-than, so moves to next bin
        self.assertEqual(QLearningAgent._digitize(5, [0, 5, 10]), 2)

    def test_above_last_bin(self):
        self.assertEqual(QLearningAgent._digitize(100, [0, 5, 10]), 3)

    def test_between_bins(self):
        self.assertEqual(QLearningAgent._digitize(7, [0, 5, 10]), 2)

    def test_zero_value(self):
        self.assertEqual(QLearningAgent._digitize(0, [0, 5, 10]), 1)


class TestActionSelection(unittest.TestCase):
    """Test ε-greedy action selection without TraCI."""

    def _make_agent(self, **kwargs):
        return QLearningAgent(
            tl_id="J0",
            green_phases=[0, 2],
            **kwargs,
        )

    def test_greedy_picks_best(self):
        agent = self._make_agent(epsilon=0.0)
        state = (0, 1, 1, 0)
        agent.q_table[state] = {0: -5.0, 2: -1.0}
        self.assertEqual(agent.choose_action(state), 2)

    def test_full_exploration(self):
        agent = self._make_agent(epsilon=1.0)
        state = (0, 1, 1, 0)
        actions = {agent.choose_action(state) for _ in range(200)}
        self.assertEqual(actions, {0, 2})

    def test_action_comes_from_green_phases(self):
        agent = self._make_agent(epsilon=1.0)
        state = (0, 0, 0, 0)
        for _ in range(100):
            a = agent.choose_action(state)
            self.assertIn(a, [0, 2])


class TestQLearningUpdate(unittest.TestCase):
    """Test the Q-value update rule."""

    def test_td_error_is_correct(self):
        agent = QLearningAgent(
            tl_id="J0",
            green_phases=[0, 2],
            alpha=0.1,
            gamma=0.99,
        )
        state = (0, 1, 1, 0)
        next_state = (2, 1, 1, 0)
        action = 0

        # Before: Q(s,a) = 0, Q(s',*) = 0
        td = agent.update(state, action, -5.0, next_state)
        # td = -5 + 0.99*0 - 0 = -5.0
        self.assertAlmostEqual(td, -5.0)
        # Q(s,a) = 0 + 0.1*(-5) = -0.5
        self.assertAlmostEqual(agent.q_table[state][action], -0.5)

    def test_update_with_nonzero_next(self):
        agent = QLearningAgent(
            tl_id="J0",
            green_phases=[0, 2],
            alpha=0.5,
            gamma=0.9,
        )
        next_state = (2, 0, 0, 0)
        agent.q_table[next_state] = {0: -2.0, 2: -1.0}

        state = (0, 1, 1, 0)
        td = agent.update(state, 0, -3.0, next_state)
        # td = -3 + 0.9*(-1.0) - 0 = -3.9
        self.assertAlmostEqual(td, -3.9)
        # Q(s,0) = 0 + 0.5*(-3.9) = -1.95
        self.assertAlmostEqual(agent.q_table[state][0], -1.95)


class TestEpsilonDecay(unittest.TestCase):
    """Test exploration decay."""

    def test_decay_reduces_epsilon(self):
        agent = QLearningAgent(
            tl_id="J0",
            green_phases=[0, 2],
            epsilon=1.0,
            epsilon_decay=0.5,
        )
        agent.decay_epsilon()
        self.assertAlmostEqual(agent.epsilon, 0.5)

    def test_epsilon_does_not_go_below_min(self):
        agent = QLearningAgent(
            tl_id="J0",
            green_phases=[0, 2],
            epsilon=0.02,
            epsilon_min=0.01,
            epsilon_decay=0.1,
        )
        agent.decay_epsilon()
        self.assertAlmostEqual(agent.epsilon, 0.01)


class TestSerialisation(unittest.TestCase):
    """Test q_table_as_dict."""

    def test_returns_plain_dict(self):
        agent = QLearningAgent(tl_id="J0", green_phases=[0, 2])
        state = (0, 1, 1, 0)
        agent.q_table[state][0] = -2.5
        d = agent.q_table_as_dict()
        self.assertIsInstance(d, dict)
        self.assertIn(str(state), d)
        self.assertAlmostEqual(d[str(state)][0], -2.5)


class TestGetState(unittest.TestCase):
    """Test get_state with mocked TraCI."""

    @patch("marl.agent.traci")
    def test_returns_correct_tuple(self, mock_traci):
        mock_traci.trafficlight.getPhase.return_value = 2
        mock_traci.trafficlight.getControlledLanes.return_value = [
            "lane_0", "lane_0", "lane_1",
        ]
        mock_traci.lane.getLastStepHaltingNumber.side_effect = lambda l: {
            "lane_0": 3, "lane_1": 2,
        }[l]
        mock_traci.lane.getWaitingTime.side_effect = lambda l: {
            "lane_0": 25.0, "lane_1": 10.0,
        }[l]
        mock_traci.edge.getLastStepVehicleIDs.return_value = []

        agent = QLearningAgent(tl_id="J0", green_phases=[0, 2])
        state = agent.get_state()

        # current_phase=2, queue=5 → bin 2 (5 < 15), wait=35 → bin 2 (20 < 35 < 60), ev=0
        self.assertEqual(state[0], 2)
        self.assertEqual(state[3], 0)

    @patch("marl.agent.traci")
    def test_ev_flag_is_set(self, mock_traci):
        mock_traci.trafficlight.getPhase.return_value = 0
        mock_traci.trafficlight.getControlledLanes.return_value = ["lane_0"]
        mock_traci.lane.getLastStepHaltingNumber.return_value = 0
        mock_traci.lane.getWaitingTime.return_value = 0.0
        mock_traci.edge.getLastStepVehicleIDs.return_value = ["amb_1"]
        mock_traci.vehicle.getVehicleClass.return_value = "emergency"

        agent = QLearningAgent(tl_id="J0", green_phases=[0, 2])
        state = agent.get_state()
        self.assertEqual(state[3], 1)


if __name__ == "__main__":
    unittest.main()
