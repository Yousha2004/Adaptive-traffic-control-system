"""Multi-agent training loop for the ITO Delhi traffic network.

Orchestrates MADDPG (Multi-Agent Deep Deterministic Policy Gradient)
agents with Centralized Training and Decentralized Execution (CTDE)
across all signalised intersections.

Each actor observes only local state (decentralized execution), while
each critic sees all agents' states and actions (centralized training),
enabling globally coordinated traffic optimization.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import traci

from marl.emergency import EmergencyPreemption
from marl.logger import MARLLogger
from marl.maddpg_agent import MADDPGAgent
from marl.replay_buffer import MultiAgentReplayBuffer
from marl.reward import RewardCalculator


_SUMO_CFG = (
    Path(__file__).resolve().parent.parent / "sumo_network" / "ito_delhi.sumocfg"
)

# Default traffic-light IDs in the ITO Delhi network
_DEFAULT_TL_IDS = ["J0", "J1", "J2", "J3", "J4"]


class MARLTrainer:
    """Train MADDPG agents across the ITO Delhi network.

    Centralized Training with Decentralized Execution (CTDE): each
    actor observes only local state while the centralized critic sees
    all agents' states and actions, enabling globally optimized traffic
    signal coordination.

    Each episode:

    1. Start SUMO via TraCI.
    2. At every *decision_interval* steps, each actor selects an action
       from its local observation.
    3. Emergency preemption overrides signals when ambulances approach.
    4. Transitions are stored in a shared replay buffer.
    5. Actor and critic networks are updated via mini-batch sampling.
    6. Per-episode metrics and network checkpoints are written to ``logs/``.

    Parameters
    ----------
    tl_ids : list[str] | None
        Traffic light IDs (default: J0–J4).
    sumo_cfg : str | Path | None
        Path to the ``.sumocfg`` file.
    num_episodes : int
        Total training episodes (default 1 000).
    max_steps : int
        Maximum simulation steps per episode (default 3 600).
    decision_interval : int
        Steps between agent decisions (default 10).
    gui : bool
        If ``True`` use ``sumo-gui``; otherwise headless ``sumo``.
    run_name : str
        Sub-folder name inside ``logs/`` for this run.
    log_dir : Path | None
        Override the default log directory.
    checkpoint_interval : int
        Save network checkpoints every *n* episodes (default 100).
    obs_dim : int
        Observation dimension per agent (default 4).
    lr_actor : float
        Actor learning rate (default 1e-3).
    lr_critic : float
        Critic learning rate (default 1e-3).
    gamma : float
        Discount factor (default 0.95).
    tau : float
        Soft-update coefficient for target networks (default 0.01).
    batch_size : int
        Mini-batch size for network updates (default 64).
    buffer_size : int
        Replay buffer capacity (default 100 000).
    warmup_steps : int
        Minimum transitions before training starts (default 200).
    temperature : float
        Initial Gumbel-Softmax temperature (default 1.0).
    temp_min : float
        Minimum temperature (default 0.1).
    temp_decay : float
        Temperature decay per episode (default 0.995).
    """

    def __init__(
        self,
        tl_ids: list[str] | None = None,
        sumo_cfg: str | Path | None = None,
        num_episodes: int = 1_000,
        max_steps: int = 3_600,
        decision_interval: int = 10,
        gui: bool = False,
        run_name: str = "default",
        log_dir: Path | None = None,
        checkpoint_interval: int = 100,
        obs_dim: int = 4,
        lr_actor: float = 1e-3,
        lr_critic: float = 1e-3,
        gamma: float = 0.95,
        tau: float = 0.01,
        batch_size: int = 64,
        buffer_size: int = 100_000,
        warmup_steps: int = 200,
        temperature: float = 1.0,
        temp_min: float = 0.1,
        temp_decay: float = 0.995,
    ) -> None:
        self.tl_ids = tl_ids or list(_DEFAULT_TL_IDS)
        self.sumo_cfg = str(sumo_cfg or _SUMO_CFG)
        self.num_episodes = num_episodes
        self.max_steps = max_steps
        self.decision_interval = decision_interval
        self.gui = gui
        self.checkpoint_interval = checkpoint_interval

        # MADDPG hyperparameters
        self.obs_dim = obs_dim
        self.n_agents = len(self.tl_ids)
        self.lr_actor = lr_actor
        self.lr_critic = lr_critic
        self.gamma = gamma
        self.tau = tau
        self.batch_size = batch_size
        self.buffer_size = buffer_size
        self.warmup_steps = warmup_steps

        # Exploration temperature (decays like epsilon)
        self.temperature = temperature
        self.temp_min = temp_min
        self.temp_decay = temp_decay

        # Components — created lazily when SUMO is running
        self.agents: dict[str, MADDPGAgent] = {}
        self._agent_list: list[MADDPGAgent] = []
        self.green_phases: dict[str, list[int]] = {}
        self.act_dim: int = 2  # Updated during init
        self.buffer: MultiAgentReplayBuffer | None = None
        self.reward_calc: RewardCalculator | None = None
        self.emergency: EmergencyPreemption | None = None
        self.logger = MARLLogger(run_name=run_name, log_dir=log_dir)

        # Episode history (for analysis)
        self.episode_rewards: list[float] = []

    # ------------------------------------------------------------------
    # SUMO lifecycle
    # ------------------------------------------------------------------

    def _sumo_cmd(self) -> list[str]:
        binary = "sumo-gui" if self.gui else "sumo"
        return [
            binary,
            "-c", self.sumo_cfg,
            "--no-step-log", "true",
            "--waiting-time-memory", "1000",
            "--no-warnings", "true",
        ]

    def _start_sumo(self) -> None:
        traci.start(self._sumo_cmd())

    @staticmethod
    def _stop_sumo() -> None:
        if traci.isLoaded():
            traci.close()

    # ------------------------------------------------------------------
    # Component initialisation (requires running SUMO)
    # ------------------------------------------------------------------

    def _infer_green_phases(self, tl_id: str) -> list[int]:
        """Query SUMO for green phases (duration > 5 s)."""
        logics = traci.trafficlight.getAllProgramLogics(tl_id)
        phases = logics[0].phases
        return [i for i, p in enumerate(phases) if p.duration > 5]

    def _init_components(self) -> None:
        """Create MADDPG agents, replay buffer, and supporting modules."""
        # Infer green phases from SUMO
        for tl_id in self.tl_ids:
            self.green_phases[tl_id] = self._infer_green_phases(tl_id)

        # Use the max number of green phases as act_dim
        self.act_dim = max(len(gp) for gp in self.green_phases.values())

        self.agents = {}
        self._agent_list = []
        for i, tl_id in enumerate(self.tl_ids):
            agent = MADDPGAgent(
                agent_idx=i,
                obs_dim=self.obs_dim,
                act_dim=self.act_dim,
                n_agents=self.n_agents,
                lr_actor=self.lr_actor,
                lr_critic=self.lr_critic,
                gamma=self.gamma,
                tau=self.tau,
            )
            self.agents[tl_id] = agent
            self._agent_list.append(agent)

        self.buffer = MultiAgentReplayBuffer(
            capacity=self.buffer_size,
            n_agents=self.n_agents,
            obs_dim=self.obs_dim,
            act_dim=self.act_dim,
        )
        self.reward_calc = RewardCalculator(tl_ids=self.tl_ids)
        self.emergency = EmergencyPreemption(tl_ids=self.tl_ids)

    # ------------------------------------------------------------------
    # Observation extraction
    # ------------------------------------------------------------------

    def _get_controlled_lanes(self, tl_id: str) -> list[str]:
        """Return unique incoming lanes for a traffic light."""
        lanes = traci.trafficlight.getControlledLanes(tl_id)
        seen: set[str] = set()
        unique: list[str] = []
        for lane in lanes:
            if lane not in seen:
                seen.add(lane)
                unique.append(lane)
        return unique

    def _get_obs(self, tl_id: str) -> np.ndarray:
        """Extract a continuous observation vector for an agent.

        Returns
        -------
        np.ndarray
            ``[phase_norm, queue_norm, wait_norm, ev_flag]`` — shape ``(4,)``.
        """
        current_phase = traci.trafficlight.getPhase(tl_id)
        lanes = self._get_controlled_lanes(tl_id)

        total_queue = sum(
            traci.lane.getLastStepHaltingNumber(l) for l in lanes
        )
        total_wait = sum(traci.lane.getWaitingTime(l) for l in lanes)

        ev_flag = 0.0
        for lane in lanes:
            edge_id = lane.rsplit("_", 1)[0]
            for vid in traci.edge.getLastStepVehicleIDs(edge_id):
                if traci.vehicle.getVehicleClass(vid) == "emergency":
                    ev_flag = 1.0
                    break
            if ev_flag:
                break

        n_phases = len(self.green_phases.get(tl_id, [0, 1]))
        return np.array([
            current_phase / max(n_phases, 1),
            min(total_queue / 30.0, 1.0),
            min(total_wait / 120.0, 1.0),
            ev_flag,
        ], dtype=np.float32)

    def _get_all_obs(self) -> np.ndarray:
        """Get observations for all agents.  Shape ``(n_agents, obs_dim)``."""
        return np.array([self._get_obs(tl_id) for tl_id in self.tl_ids])

    # ------------------------------------------------------------------
    # Action helpers
    # ------------------------------------------------------------------

    def _action_to_phase(self, action_onehot: np.ndarray, tl_id: str) -> int:
        """Convert a one-hot action to a SUMO phase index."""
        action_idx = int(np.argmax(action_onehot))
        gp = self.green_phases[tl_id]
        return gp[min(action_idx, len(gp) - 1)]

    # ------------------------------------------------------------------
    # Single episode
    # ------------------------------------------------------------------

    def _run_episode(
        self, episode: int, explore: bool = True,
    ) -> dict[str, Any]:
        """Run one training episode and return aggregated metrics."""
        self._start_sumo()
        try:
            # Lazy-init on first episode (needs SUMO for phase inference)
            if not self.agents:
                self._init_components()

            assert self.reward_calc is not None
            assert self.emergency is not None
            assert self.buffer is not None

            ep_reward = 0.0
            ep_waiting = 0.0
            ep_queue = 0.0
            ep_critic_loss = 0.0
            ep_co2 = 0.0
            decision_count = 0
            update_count = 0

            # Initial observations and actions
            obs_all = self._get_all_obs()
            actions_all = np.zeros(
                (self.n_agents, self.act_dim), dtype=np.float32,
            )
            for i, tl_id in enumerate(self.tl_ids):
                action = self.agents[tl_id].select_action(
                    obs_all[i], explore=explore, temperature=self.temperature,
                )
                actions_all[i] = action
                phase = self._action_to_phase(action, tl_id)
                traci.trafficlight.setPhase(tl_id, phase)

            for step in range(self.max_steps):
                traci.simulationStep()

                # Emergency preemption runs every step
                self.emergency.step()

                # Agent decisions at fixed intervals
                if (step + 1) % self.decision_interval == 0:
                    decision_count += 1

                    # Compute rewards
                    rewards_dict = self.reward_calc.compute_all_rewards()
                    rewards_arr = np.array(
                        [rewards_dict[tl] for tl in self.tl_ids],
                        dtype=np.float32,
                    )

                    # Collect metrics
                    for tl_id in self.tl_ids:
                        m = self.reward_calc.compute_junction_metrics(tl_id)
                        ep_waiting += m["waiting_time"]
                        ep_queue += m["queue_length"]
                        ep_co2 += m["CO2"]

                    # Next observations
                    next_obs_all = self._get_all_obs()
                    done = 1.0 if step + 1 >= self.max_steps else 0.0

                    # Store transition in replay buffer
                    self.buffer.store(
                        obs_all, actions_all, rewards_arr, next_obs_all, done,
                    )
                    ep_reward += float(rewards_arr.sum())

                    # Update networks if buffer is ready
                    if explore and self.buffer.ready(self.batch_size):
                        batch = self.buffer.sample(self.batch_size)
                        for agent in self._agent_list:
                            cl, _al = agent.update(batch, self._agent_list)
                            ep_critic_loss += cl
                            agent.soft_update_targets()
                        update_count += 1

                    # Next step
                    obs_all = next_obs_all
                    actions_all = np.zeros(
                        (self.n_agents, self.act_dim), dtype=np.float32,
                    )
                    for i, tl_id in enumerate(self.tl_ids):
                        action = self.agents[tl_id].select_action(
                            obs_all[i],
                            explore=explore,
                            temperature=self.temperature,
                        )
                        actions_all[i] = action
                        phase = self._action_to_phase(action, tl_id)
                        traci.trafficlight.setPhase(tl_id, phase)

            # Decay exploration temperature
            if explore:
                self.temperature = max(
                    self.temp_min, self.temperature * self.temp_decay,
                )

            # Ambulance delay (mean waiting time of active EVs)
            avg_amb_delay = self._compute_ambulance_delay()

            # Aggregate
            n = decision_count * self.n_agents if decision_count else 1
            avg_cl = (
                ep_critic_loss / (update_count * self.n_agents)
                if update_count else 0.0
            )

            return {
                "total_reward": ep_reward,
                "avg_waiting_time": ep_waiting / n,
                "avg_queue_length": ep_queue / n,
                "avg_td_error": avg_cl,
                "total_co2": ep_co2,
                "avg_ambulance_delay": avg_amb_delay,
                "epsilon": self.temperature,
                "decisions": decision_count,
            }
        finally:
            self._stop_sumo()

    # ------------------------------------------------------------------
    # Ambulance delay
    # ------------------------------------------------------------------

    @staticmethod
    def _compute_ambulance_delay() -> float:
        """Return mean waiting time of currently active emergency vehicles."""
        active = traci.vehicle.getIDList()
        delays: list[float] = []
        for vid in active:
            try:
                if traci.vehicle.getVehicleClass(vid) == "emergency":
                    delays.append(traci.vehicle.getWaitingTime(vid))
            except traci.exceptions.TraCIException:
                continue
        return sum(delays) / len(delays) if delays else 0.0

    # ------------------------------------------------------------------
    # Full training run
    # ------------------------------------------------------------------

    def train(self) -> list[float]:
        """Run the full training loop and return per-episode total rewards.

        Returns
        -------
        list[float]
            Total reward per episode.
        """
        self.episode_rewards = []

        for ep in range(1, self.num_episodes + 1):
            metrics = self._run_episode(ep)
            self.episode_rewards.append(metrics["total_reward"])

            # Log
            self.logger.log_episode(ep, metrics)
            self.logger.log_event("episode_end", {"episode": ep, **metrics})

            # Network checkpoints
            if ep % self.checkpoint_interval == 0 or ep == self.num_episodes:
                for tl_id, agent in self.agents.items():
                    self.logger.save_snapshot(
                        tl_id, ep, agent.network_summary(),
                    )

        return self.episode_rewards
