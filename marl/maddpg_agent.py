"""MADDPG agent for multi-agent traffic signal control.

Implements Multi-Agent Deep Deterministic Policy Gradient (MADDPG)
with Centralized Training and Decentralized Execution (CTDE):

- **Actor** (decentralized): maps local observation → action probabilities.
- **Critic** (centralized): maps all agents' observations + actions → Q-value.

This enables inter-agent coordination for globally optimised traffic flow,
unlike Independent Q-Learning where agents cannot reason about each other.

Reference
---------
Lowe et al., "Multi-Agent Actor-Critic for Mixed Cooperative-Competitive
Environments", NeurIPS 2017.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class Actor(nn.Module):
    """Decentralized actor: local observation → action probabilities.

    Parameters
    ----------
    obs_dim : int
        Dimension of the local observation vector.
    act_dim : int
        Number of discrete actions (green phases).
    hidden : int
        Hidden layer width (default 64).
    """

    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, act_dim),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """Return action probabilities (softmax over logits)."""
        return F.softmax(self.net(obs), dim=-1)


class Critic(nn.Module):
    """Centralized critic: all agents' observations + actions → Q-value.

    During training, the critic sees the *global* state (all agents'
    observations and actions), enabling coordination across intersections.

    Parameters
    ----------
    total_obs_dim : int
        Sum of all agents' observation dimensions.
    total_act_dim : int
        Sum of all agents' action dimensions.
    hidden : int
        Hidden layer width (default 128).
    """

    def __init__(
        self, total_obs_dim: int, total_act_dim: int, hidden: int = 128,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(total_obs_dim + total_act_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(
        self, obs_all: torch.Tensor, act_all: torch.Tensor,
    ) -> torch.Tensor:
        """Return Q-value for the joint observation-action."""
        return self.net(torch.cat([obs_all, act_all], dim=-1))


class MADDPGAgent:
    """Single MADDPG agent (one per intersection).

    Each agent has its own actor and critic, plus target copies for
    stable training.  The actor is decentralised (local obs only) while
    the critic is centralised (all agents' obs + actions).

    Parameters
    ----------
    agent_idx : int
        Index of this agent in the list of all agents.
    obs_dim : int
        Dimension of a single agent's observation.
    act_dim : int
        Number of discrete actions (green phases).
    n_agents : int
        Total number of agents in the system.
    lr_actor : float
        Actor learning rate (default 1e-3).
    lr_critic : float
        Critic learning rate (default 1e-3).
    gamma : float
        Discount factor (default 0.95).
    tau : float
        Soft-update coefficient for target networks (default 0.01).
    """

    def __init__(
        self,
        agent_idx: int,
        obs_dim: int,
        act_dim: int,
        n_agents: int,
        lr_actor: float = 1e-3,
        lr_critic: float = 1e-3,
        gamma: float = 0.95,
        tau: float = 0.01,
    ) -> None:
        self.agent_idx = agent_idx
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.n_agents = n_agents
        self.gamma = gamma
        self.tau = tau

        total_obs = obs_dim * n_agents
        total_act = act_dim * n_agents

        # Online networks
        self.actor = Actor(obs_dim, act_dim)
        self.critic = Critic(total_obs, total_act)

        # Target networks (frozen copies for stable training)
        self.target_actor = Actor(obs_dim, act_dim)
        self.target_critic = Critic(total_obs, total_act)
        self.target_actor.load_state_dict(self.actor.state_dict())
        self.target_critic.load_state_dict(self.critic.state_dict())

        # Optimizers
        self.actor_optimizer = torch.optim.Adam(
            self.actor.parameters(), lr=lr_actor,
        )
        self.critic_optimizer = torch.optim.Adam(
            self.critic.parameters(), lr=lr_critic,
        )

    # ------------------------------------------------------------------
    # Action selection
    # ------------------------------------------------------------------

    @torch.no_grad()
    def select_action(
        self,
        obs: np.ndarray,
        explore: bool = True,
        temperature: float = 1.0,
    ) -> np.ndarray:
        """Select a one-hot action from the actor.

        Parameters
        ----------
        obs : np.ndarray
            Local observation vector of shape ``(obs_dim,)``.
        explore : bool
            If ``True``, use Gumbel-Softmax for stochastic exploration.
            If ``False``, take the greedy (argmax) action.
        temperature : float
            Gumbel-Softmax temperature (higher = more random).

        Returns
        -------
        np.ndarray
            One-hot encoded action of shape ``(act_dim,)``.
        """
        obs_t = torch.FloatTensor(obs).unsqueeze(0)
        probs = self.actor(obs_t)
        if explore:
            logits = torch.log(probs + 1e-8)
            action = F.gumbel_softmax(logits, tau=temperature, hard=True)
        else:
            action = torch.zeros_like(probs)
            action[0, probs.argmax(dim=-1)] = 1.0
        return action.squeeze(0).numpy()

    # ------------------------------------------------------------------
    # Learning
    # ------------------------------------------------------------------

    def update(
        self,
        sample: dict[str, np.ndarray],
        all_agents: list[MADDPGAgent],
    ) -> tuple[float, float]:
        """Update critic and actor using a sampled batch.

        Parameters
        ----------
        sample : dict
            Batch from the replay buffer with keys ``obs``, ``actions``,
            ``rewards``, ``next_obs``, ``dones``.
        all_agents : list[MADDPGAgent]
            All agents in the system (needed for joint target actions).

        Returns
        -------
        tuple[float, float]
            ``(critic_loss, actor_loss)``
        """
        batch_size = sample["obs"].shape[0]

        obs = torch.FloatTensor(sample["obs"])
        actions = torch.FloatTensor(sample["actions"])
        rewards = torch.FloatTensor(sample["rewards"])
        next_obs = torch.FloatTensor(sample["next_obs"])
        dones = torch.FloatTensor(sample["dones"])

        obs_flat = obs.reshape(batch_size, -1)
        acts_flat = actions.reshape(batch_size, -1)

        # ── Critic update ──────────────────────────────────────
        with torch.no_grad():
            target_actions = []
            for j, agent in enumerate(all_agents):
                ta = agent.target_actor(next_obs[:, j])
                target_actions.append(ta)
            target_acts_flat = torch.cat(target_actions, dim=-1)
            next_obs_flat = next_obs.reshape(batch_size, -1)
            target_q = self.target_critic(next_obs_flat, target_acts_flat)
            r_i = rewards[:, self.agent_idx : self.agent_idx + 1]
            target_y = r_i + self.gamma * target_q * (1 - dones)

        current_q = self.critic(obs_flat, acts_flat)
        critic_loss = F.mse_loss(current_q, target_y)

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        nn.utils.clip_grad_norm_(self.critic.parameters(), 0.5)
        self.critic_optimizer.step()

        # ── Actor update ───────────────────────────────────────
        curr_actions = []
        for j, agent in enumerate(all_agents):
            if j == self.agent_idx:
                p = agent.actor(obs[:, j])
                curr_act = F.gumbel_softmax(
                    torch.log(p + 1e-8), hard=True,
                )
            else:
                curr_act = actions[:, j].detach()
            curr_actions.append(curr_act)
        curr_acts_flat = torch.cat(curr_actions, dim=-1)

        actor_loss = -self.critic(obs_flat.detach(), curr_acts_flat).mean()

        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        nn.utils.clip_grad_norm_(self.actor.parameters(), 0.5)
        self.actor_optimizer.step()

        return critic_loss.item(), actor_loss.item()

    # ------------------------------------------------------------------
    # Target network update
    # ------------------------------------------------------------------

    def soft_update_targets(self) -> None:
        """Polyak-average online → target networks."""
        for tp, p in zip(
            self.target_actor.parameters(), self.actor.parameters(),
        ):
            tp.data.copy_(self.tau * p.data + (1 - self.tau) * tp.data)
        for tp, p in zip(
            self.target_critic.parameters(), self.critic.parameters(),
        ):
            tp.data.copy_(self.tau * p.data + (1 - self.tau) * tp.data)

    # ------------------------------------------------------------------
    # Serialisation
    # ------------------------------------------------------------------

    def network_summary(self) -> dict[str, Any]:
        """Return a JSON-serialisable summary of the network architecture."""

        def _count(module: nn.Module) -> int:
            return sum(p.numel() for p in module.parameters())

        return {
            "actor_params": _count(self.actor),
            "critic_params": _count(self.critic),
            "total_params": _count(self.actor) + _count(self.critic),
            "obs_dim": self.obs_dim,
            "act_dim": self.act_dim,
            "n_agents": self.n_agents,
        }

    def save_state(self) -> dict[str, Any]:
        """Return state dictionaries for checkpointing."""
        return {
            "actor": {k: v.tolist() for k, v in self.actor.state_dict().items()},
            "critic": {
                k: v.tolist() for k, v in self.critic.state_dict().items()
            },
            "target_actor": {
                k: v.tolist()
                for k, v in self.target_actor.state_dict().items()
            },
            "target_critic": {
                k: v.tolist()
                for k, v in self.target_critic.state_dict().items()
            },
        }
