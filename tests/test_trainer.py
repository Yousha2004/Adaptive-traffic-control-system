"""Unit tests for the multi-agent training loop.

Tests cover:
- Trainer initialisation and defaults
- SUMO command construction
- Component wiring (MADDPG agents, replay buffer)
- Episode metrics aggregation (with mocked SUMO)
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

from marl.trainer import MARLTrainer


class TestTrainerDefaults(unittest.TestCase):
    """Verify default configuration."""

    def test_default_tl_ids(self):
        t = MARLTrainer()
        self.assertEqual(t.tl_ids, ["J0", "J1", "J2", "J3", "J4"])

    def test_default_episodes(self):
        t = MARLTrainer()
        self.assertEqual(t.num_episodes, 1_000)

    def test_default_max_steps(self):
        t = MARLTrainer()
        self.assertEqual(t.max_steps, 3_600)

    def test_default_decision_interval(self):
        t = MARLTrainer()
        self.assertEqual(t.decision_interval, 10)

    def test_headless_by_default(self):
        t = MARLTrainer()
        self.assertFalse(t.gui)

    def test_checkpoint_interval(self):
        t = MARLTrainer()
        self.assertEqual(t.checkpoint_interval, 100)

    def test_default_maddpg_params(self):
        t = MARLTrainer()
        self.assertEqual(t.obs_dim, 4)
        self.assertAlmostEqual(t.lr_actor, 1e-3)
        self.assertAlmostEqual(t.gamma, 0.95)
        self.assertAlmostEqual(t.tau, 0.01)
        self.assertEqual(t.batch_size, 64)


class TestSumoCmd(unittest.TestCase):
    """Test SUMO command construction."""

    def test_headless_uses_sumo(self):
        t = MARLTrainer(gui=False)
        cmd = t._sumo_cmd()
        self.assertEqual(cmd[0], "sumo")

    def test_gui_uses_sumo_gui(self):
        t = MARLTrainer(gui=True)
        cmd = t._sumo_cmd()
        self.assertEqual(cmd[0], "sumo-gui")

    def test_config_in_cmd(self):
        t = MARLTrainer(sumo_cfg="/some/path.sumocfg")
        cmd = t._sumo_cmd()
        self.assertIn("-c", cmd)
        self.assertIn("/some/path.sumocfg", cmd)


class TestInitComponents(unittest.TestCase):
    """Test lazy component creation."""

    @patch("marl.trainer.traci")
    def test_creates_agents_for_all_tls(self, mock_traci):
        # Mock the phase inference
        phase0 = SimpleNamespace(duration=41, state="GGGrrr")
        phase1 = SimpleNamespace(duration=4, state="yyyrrr")
        logic = SimpleNamespace(phases=[phase0, phase1])
        mock_traci.trafficlight.getAllProgramLogics.return_value = [logic]
        mock_traci.trafficlight.getControlledLanes.return_value = ["lane_0"]

        t = MARLTrainer(tl_ids=["J0", "J1"])
        t._init_components()

        self.assertEqual(set(t.agents.keys()), {"J0", "J1"})
        self.assertIsNotNone(t.reward_calc)
        self.assertIsNotNone(t.emergency)
        self.assertIsNotNone(t.buffer)

    @patch("marl.trainer.traci")
    def test_creates_maddpg_agents(self, mock_traci):
        phase0 = SimpleNamespace(duration=41, state="GGGrrr")
        phase1 = SimpleNamespace(duration=4, state="yyyrrr")
        logic = SimpleNamespace(phases=[phase0, phase1])
        mock_traci.trafficlight.getAllProgramLogics.return_value = [logic]
        mock_traci.trafficlight.getControlledLanes.return_value = ["lane_0"]

        from marl.maddpg_agent import MADDPGAgent

        t = MARLTrainer(tl_ids=["J0", "J1"])
        t._init_components()

        for agent in t.agents.values():
            self.assertIsInstance(agent, MADDPGAgent)


class TestEpisodeMetrics(unittest.TestCase):
    """Test a minimal episode run with mocked SUMO."""

    # We must patch traci in *every* module that imports it.
    _TRACI_TARGETS = [
        "marl.trainer.traci",
        "marl.reward.traci",
        "marl.emergency.traci",
    ]

    def _setup_mock_traci(self, mock_traci):
        """Wire up a single mock for all traci-using modules."""
        phase0 = SimpleNamespace(duration=41, state="GGGrrr")
        phase1 = SimpleNamespace(duration=4, state="yyyrrr")
        logic = SimpleNamespace(phases=[phase0, phase1])
        mock_traci.trafficlight.getAllProgramLogics.return_value = [logic]
        mock_traci.trafficlight.getControlledLanes.return_value = ["lane_0"]
        mock_traci.trafficlight.getPhase.return_value = 0
        mock_traci.trafficlight.getControlledLinks.return_value = [
            [("lane_0", "out_0", "via_0")],
        ]
        mock_traci.isLoaded.return_value = True

    def _setup_lane_data(self, mock_traci,
                         wait=5.0, halt=2, vehs=3,
                         co2=100.0, co=10.0, hc=5.0, nox=8.0, pmx=3.0):
        mock_traci.lane.getWaitingTime.return_value = wait
        mock_traci.lane.getLastStepHaltingNumber.return_value = halt
        mock_traci.lane.getLastStepVehicleNumber.return_value = vehs
        mock_traci.lane.getCO2Emission.return_value = co2
        mock_traci.lane.getCOEmission.return_value = co
        mock_traci.lane.getHCEmission.return_value = hc
        mock_traci.lane.getNOxEmission.return_value = nox
        mock_traci.lane.getPMxEmission.return_value = pmx
        mock_traci.edge.getLastStepVehicleIDs.return_value = []

    def test_run_episode_returns_metrics(self):
        mock_traci = MagicMock()
        self._setup_mock_traci(mock_traci)
        self._setup_lane_data(mock_traci)

        patchers = [patch(t, mock_traci) for t in self._TRACI_TARGETS]
        for p in patchers:
            p.start()
        try:
            t = MARLTrainer(
                tl_ids=["J0"],
                num_episodes=1,
                max_steps=20,
                decision_interval=10,
            )
            metrics = t._run_episode(1)

            self.assertIn("total_reward", metrics)
            self.assertIn("avg_waiting_time", metrics)
            self.assertIn("avg_queue_length", metrics)
            self.assertIn("avg_td_error", metrics)
            self.assertIn("epsilon", metrics)
            self.assertIn("decisions", metrics)

            self.assertLess(metrics["total_reward"], 0.0)
            self.assertEqual(metrics["decisions"], 2)  # 20/10
        finally:
            for p in patchers:
                p.stop()

    def test_train_returns_reward_list(self):
        """Full train() with 2 episodes returns list of length 2."""
        mock_traci = MagicMock()
        self._setup_mock_traci(mock_traci)
        self._setup_lane_data(mock_traci, wait=0.0, halt=0, vehs=0,
                              co2=0.0, co=0.0, hc=0.0, nox=0.0, pmx=0.0)

        patchers = [patch(t, mock_traci) for t in self._TRACI_TARGETS]
        for p in patchers:
            p.start()
        try:
            import tempfile
            with tempfile.TemporaryDirectory() as tmp:
                t = MARLTrainer(
                    tl_ids=["J0"],
                    num_episodes=2,
                    max_steps=10,
                    decision_interval=10,
                    log_dir=Path(tmp),
                )
                rewards = t.train()
            self.assertEqual(len(rewards), 2)
        finally:
            for p in patchers:
                p.stop()


if __name__ == "__main__":
    unittest.main()
