"""Unit tests for the MADDPG traffic signal agent.

Tests cover:
- Actor network forward pass and output properties
- Critic network forward pass and output shape
- Action selection (explore vs. greedy)
- Network update (critic + actor losses)
- Soft target update
- Serialisation (network summary, state dict)
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import torch

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from marl.maddpg_agent import Actor, Critic, MADDPGAgent


class TestActor(unittest.TestCase):
    """Test the decentralized actor network."""

    def test_output_shape(self):
        actor = Actor(obs_dim=4, act_dim=2)
        out = actor(torch.randn(1, 4))
        self.assertEqual(out.shape, (1, 2))

    def test_output_sums_to_one(self):
        actor = Actor(obs_dim=4, act_dim=2)
        out = actor(torch.randn(1, 4))
        self.assertAlmostEqual(out.sum().item(), 1.0, places=5)

    def test_batch_forward(self):
        actor = Actor(obs_dim=4, act_dim=3)
        out = actor(torch.randn(32, 4))
        self.assertEqual(out.shape, (32, 3))

    def test_output_non_negative(self):
        actor = Actor(obs_dim=4, act_dim=2)
        out = actor(torch.randn(16, 4))
        self.assertTrue((out >= 0).all())


class TestCritic(unittest.TestCase):
    """Test the centralized critic network."""

    def test_output_shape(self):
        critic = Critic(total_obs_dim=20, total_act_dim=10)
        out = critic(torch.randn(1, 20), torch.randn(1, 10))
        self.assertEqual(out.shape, (1, 1))

    def test_batch_forward(self):
        critic = Critic(total_obs_dim=20, total_act_dim=10)
        out = critic(torch.randn(32, 20), torch.randn(32, 10))
        self.assertEqual(out.shape, (32, 1))


class TestActionSelection(unittest.TestCase):
    """Test action selection from the MADDPG agent."""

    def _make_agent(self, **kwargs):
        defaults = dict(agent_idx=0, obs_dim=4, act_dim=2, n_agents=5)
        defaults.update(kwargs)
        return MADDPGAgent(**defaults)

    def test_explore_action_shape(self):
        agent = self._make_agent()
        obs = np.zeros(4, dtype=np.float32)
        action = agent.select_action(obs, explore=True)
        self.assertEqual(action.shape, (2,))

    def test_greedy_action_is_onehot(self):
        agent = self._make_agent()
        obs = np.array([0.5, 0.3, 0.1, 0.0], dtype=np.float32)
        action = agent.select_action(obs, explore=False)
        self.assertAlmostEqual(action.sum(), 1.0, places=5)
        self.assertAlmostEqual(float(action.max()), 1.0, places=5)

    def test_explore_action_is_onehot(self):
        agent = self._make_agent()
        obs = np.zeros(4, dtype=np.float32)
        action = agent.select_action(obs, explore=True, temperature=1.0)
        self.assertAlmostEqual(action.sum(), 1.0, places=5)

    def test_action_values_are_valid(self):
        agent = self._make_agent()
        obs = np.zeros(4, dtype=np.float32)
        for _ in range(20):
            a = agent.select_action(obs, explore=True)
            self.assertTrue(np.all(a >= 0))
            self.assertTrue(np.all(a <= 1))


class TestNetworkUpdate(unittest.TestCase):
    """Test the MADDPG update procedure."""

    def _make_agents(self, n=3, obs_dim=4, act_dim=2):
        return [
            MADDPGAgent(i, obs_dim, act_dim, n)
            for i in range(n)
        ]

    def _make_batch(self, n_agents=3, obs_dim=4, act_dim=2, batch=16):
        return {
            "obs": np.random.randn(batch, n_agents, obs_dim).astype(np.float32),
            "actions": np.eye(act_dim)[
                np.random.randint(0, act_dim, (batch, n_agents))
            ].astype(np.float32),
            "rewards": np.random.randn(batch, n_agents).astype(np.float32),
            "next_obs": np.random.randn(batch, n_agents, obs_dim).astype(np.float32),
            "dones": np.zeros((batch, 1), dtype=np.float32),
        }

    def test_update_returns_losses(self):
        agents = self._make_agents()
        batch = self._make_batch()
        cl, al = agents[0].update(batch, agents)
        self.assertIsInstance(cl, float)
        self.assertIsInstance(al, float)

    def test_update_changes_parameters(self):
        agents = self._make_agents()
        before = [p.clone() for p in agents[0].actor.parameters()]
        batch = self._make_batch()
        agents[0].update(batch, agents)
        after = list(agents[0].actor.parameters())
        changed = any(not torch.equal(b, a) for b, a in zip(before, after))
        self.assertTrue(changed)


class TestSoftUpdate(unittest.TestCase):
    """Test target network soft update."""

    def test_soft_update_moves_target(self):
        agent = MADDPGAgent(0, 4, 2, 5, tau=0.5)
        with torch.no_grad():
            for p in agent.actor.parameters():
                p.fill_(1.0)
        agent.soft_update_targets()
        for tp in agent.target_actor.parameters():
            self.assertTrue(torch.all(tp > 0))


class TestSerialisation(unittest.TestCase):
    """Test network summary and state saving."""

    def test_network_summary(self):
        agent = MADDPGAgent(0, 4, 2, 5)
        summary = agent.network_summary()
        self.assertIn("actor_params", summary)
        self.assertIn("critic_params", summary)
        self.assertIn("total_params", summary)
        self.assertGreater(summary["total_params"], 0)

    def test_save_state(self):
        agent = MADDPGAgent(0, 4, 2, 5)
        state = agent.save_state()
        self.assertIn("actor", state)
        self.assertIn("critic", state)
        self.assertIn("target_actor", state)
        self.assertIn("target_critic", state)


if __name__ == "__main__":
    unittest.main()
