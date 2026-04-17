"""Independent Q-learning agent for traffic signal control.

Each agent controls one traffic light intersection, selecting among
the available signal phases.  The state is discretised into a compact
tuple so that a tabular Q-table can be used.
"""

from __future__ import annotations

import random
from collections import defaultdict
from typing import Any

import traci


class QLearningAgent:
    """Tabular Q-learning agent for a single traffic light.

    The agent observes a discretised local state (current phase, total
    queue length bin, total waiting-time bin, emergency-vehicle flag)
    and selects a green-phase action.

    Parameters
    ----------
    tl_id : str
        Traffic light ID (e.g. ``"J0"``).
    green_phases : list[int] | None
        Indices of valid green phases.  If ``None`` they are inferred
        from the SUMO network (phases with ``duration > 5``).
    alpha : float
        Learning rate (default 0.1).
    gamma : float
        Discount factor (default 0.99).
    epsilon : float
        Initial exploration rate (default 1.0).
    epsilon_min : float
        Minimum exploration rate (default 0.01).
    epsilon_decay : float
        Multiplicative decay applied after each episode (default 0.995).
    queue_bins : list[int]
        Bin edges for queue-length discretisation
        (default ``[0, 5, 15, 30]``).
    wait_bins : list[float]
        Bin edges for waiting-time discretisation
        (default ``[0, 20, 60, 120]``).
    """

    def __init__(
        self,
        tl_id: str,
        green_phases: list[int] | None = None,
        alpha: float = 0.1,
        gamma: float = 0.99,
        epsilon: float = 1.0,
        epsilon_min: float = 0.01,
        epsilon_decay: float = 0.995,
        queue_bins: list[int] | None = None,
        wait_bins: list[float] | None = None,
    ) -> None:
        self.tl_id = tl_id
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay

        self.queue_bins = queue_bins or [0, 5, 15, 30]
        self.wait_bins = wait_bins or [0.0, 20.0, 60.0, 120.0]

        # Will be populated on first call to get_green_phases()
        self._green_phases = green_phases
        # Q-table: state → {action: value}
        self.q_table: dict[tuple, dict[int, float]] = defaultdict(
            lambda: {a: 0.0 for a in self.green_phases}
        )

    # ------------------------------------------------------------------
    # Phase helpers
    # ------------------------------------------------------------------

    @property
    def green_phases(self) -> list[int]:
        """Return the list of valid green-phase indices."""
        if self._green_phases is None:
            self._green_phases = self._infer_green_phases()
        return self._green_phases

    def _infer_green_phases(self) -> list[int]:
        """Query SUMO for all green phases (duration > 5 s)."""
        logics = traci.trafficlight.getAllProgramLogics(self.tl_id)
        phases = logics[0].phases
        return [i for i, p in enumerate(phases) if p.duration > 5]

    # ------------------------------------------------------------------
    # State observation
    # ------------------------------------------------------------------

    @staticmethod
    def _digitize(value: float, bins: list[float]) -> int:
        """Return the bin index for *value* given sorted *bins*."""
        for i, edge in enumerate(bins):
            if value < edge:
                return i
        return len(bins)

    def get_controlled_lanes(self) -> list[str]:
        """Return unique incoming lanes for this traffic light."""
        lanes = traci.trafficlight.getControlledLanes(self.tl_id)
        seen: set[str] = set()
        unique: list[str] = []
        for lane in lanes:
            if lane not in seen:
                seen.add(lane)
                unique.append(lane)
        return unique

    def get_state(self) -> tuple:
        """Observe the current discretised state from SUMO.

        Returns a tuple ``(current_phase, queue_bin, wait_bin, ev_flag)``
        suitable as a Q-table key.
        """
        current_phase = traci.trafficlight.getPhase(self.tl_id)
        lanes = self.get_controlled_lanes()

        total_queue = sum(
            traci.lane.getLastStepHaltingNumber(l) for l in lanes
        )
        total_wait = sum(traci.lane.getWaitingTime(l) for l in lanes)

        # Emergency vehicle flag: 1 if any EV on an approach edge
        ev_flag = 0
        for lane in lanes:
            edge_id = lane.rsplit("_", 1)[0]
            for vid in traci.edge.getLastStepVehicleIDs(edge_id):
                if traci.vehicle.getVehicleClass(vid) == "emergency":
                    ev_flag = 1
                    break
            if ev_flag:
                break

        queue_bin = self._digitize(total_queue, self.queue_bins)
        wait_bin = self._digitize(total_wait, self.wait_bins)

        return (current_phase, queue_bin, wait_bin, ev_flag)

    # ------------------------------------------------------------------
    # Action selection
    # ------------------------------------------------------------------

    def choose_action(self, state: tuple) -> int:
        """ε-greedy action selection.

        Parameters
        ----------
        state : tuple
            Current discretised state.

        Returns
        -------
        int
            Index of the chosen green phase.
        """
        if random.random() < self.epsilon:
            return random.choice(self.green_phases)
        q_vals = self.q_table[state]
        return max(q_vals, key=q_vals.get)  # type: ignore[arg-type]

    def apply_action(self, action: int) -> None:
        """Set the traffic light to the chosen green phase."""
        traci.trafficlight.setPhase(self.tl_id, action)

    # ------------------------------------------------------------------
    # Learning
    # ------------------------------------------------------------------

    def update(
        self,
        state: tuple,
        action: int,
        reward: float,
        next_state: tuple,
    ) -> float:
        """Q-learning update.

        Parameters
        ----------
        state : tuple
            State before the action.
        action : int
            Action taken.
        reward : float
            Reward received.
        next_state : tuple
            State after the action.

        Returns
        -------
        float
            The temporal-difference error (for logging).
        """
        best_next = max(self.q_table[next_state].values())
        td_error = reward + self.gamma * best_next - self.q_table[state][action]
        self.q_table[state][action] += self.alpha * td_error
        return td_error

    def decay_epsilon(self) -> None:
        """Decay the exploration rate (call once per episode)."""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    # ------------------------------------------------------------------
    # Serialisation
    # ------------------------------------------------------------------

    def q_table_as_dict(self) -> dict[str, dict[int, float]]:
        """Return the Q-table as a JSON-serialisable dict."""
        return {str(k): dict(v) for k, v in self.q_table.items()}
