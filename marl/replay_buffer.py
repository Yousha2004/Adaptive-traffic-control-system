"""Multi-agent experience replay buffer for MADDPG training.

Stores transitions ``(obs, actions, rewards, next_obs, done)`` for all
agents simultaneously, enabling centralized critic training.
"""

from __future__ import annotations

import numpy as np


class MultiAgentReplayBuffer:
    """Fixed-size replay buffer for multi-agent transitions.

    Parameters
    ----------
    capacity : int
        Maximum number of transitions to store.
    n_agents : int
        Number of agents.
    obs_dim : int
        Observation dimension per agent.
    act_dim : int
        Action dimension per agent (number of discrete actions).
    """

    def __init__(
        self,
        capacity: int,
        n_agents: int,
        obs_dim: int,
        act_dim: int,
    ) -> None:
        self.capacity = capacity
        self.n_agents = n_agents
        self.obs_dim = obs_dim
        self.act_dim = act_dim

        self.obs = np.zeros((capacity, n_agents, obs_dim), dtype=np.float32)
        self.actions = np.zeros(
            (capacity, n_agents, act_dim), dtype=np.float32,
        )
        self.rewards = np.zeros((capacity, n_agents), dtype=np.float32)
        self.next_obs = np.zeros(
            (capacity, n_agents, obs_dim), dtype=np.float32,
        )
        self.dones = np.zeros((capacity, 1), dtype=np.float32)

        self._ptr = 0
        self._size = 0

    def store(
        self,
        obs: np.ndarray,
        actions: np.ndarray,
        rewards: np.ndarray,
        next_obs: np.ndarray,
        done: float,
    ) -> None:
        """Store a multi-agent transition.

        Parameters
        ----------
        obs : np.ndarray
            Observations for all agents, shape ``(n_agents, obs_dim)``.
        actions : np.ndarray
            One-hot actions for all agents, shape ``(n_agents, act_dim)``.
        rewards : np.ndarray
            Rewards for all agents, shape ``(n_agents,)``.
        next_obs : np.ndarray
            Next observations, shape ``(n_agents, obs_dim)``.
        done : float
            1.0 if the episode ended, else 0.0.
        """
        self.obs[self._ptr] = obs
        self.actions[self._ptr] = actions
        self.rewards[self._ptr] = rewards
        self.next_obs[self._ptr] = next_obs
        self.dones[self._ptr] = done
        self._ptr = (self._ptr + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)

    def sample(self, batch_size: int) -> dict[str, np.ndarray]:
        """Sample a random batch of transitions.

        Parameters
        ----------
        batch_size : int
            Number of transitions to sample.

        Returns
        -------
        dict[str, np.ndarray]
            Batch with keys ``obs``, ``actions``, ``rewards``,
            ``next_obs``, ``dones``.
        """
        idx = np.random.choice(self._size, batch_size, replace=False)
        return {
            "obs": self.obs[idx],
            "actions": self.actions[idx],
            "rewards": self.rewards[idx],
            "next_obs": self.next_obs[idx],
            "dones": self.dones[idx],
        }

    def __len__(self) -> int:
        return self._size

    def ready(self, batch_size: int) -> bool:
        """Return ``True`` if the buffer has at least *batch_size* samples."""
        return self._size >= batch_size
