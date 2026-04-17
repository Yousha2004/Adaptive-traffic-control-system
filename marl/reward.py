"""Multi-objective reward module for traffic signal control.

Computes rewards for traffic light controllers by balancing traffic
efficiency metrics (waiting time, queue length) with environmental impact
(HBEFA emissions from SUMO).
"""

from __future__ import annotations

import traci


class RewardCalculator:
    """Calculate multi-objective rewards for traffic light controllers.

    Combines traffic efficiency metrics (waiting time, queue length) with
    environmental metrics (CO2, CO, HC, NOx, PMx emissions) using
    configurable weights.

    Parameters
    ----------
    tl_ids : list[str]
        List of traffic light IDs (e.g., ``['J0', 'J1', 'J2', 'J3', 'J4']``).
    w_wait : float
        Weight for waiting time penalty (default: 0.4).
    w_queue : float
        Weight for queue length penalty (default: 0.3).
    w_emission : float
        Weight for emission penalty (default: 0.3).
    emission_weights : dict[str, float] | None
        Weights for different pollutants. Defaults to:
        ``{'CO2': 0.5, 'CO': 0.15, 'HC': 0.1, 'NOx': 0.15, 'PMx': 0.1}``.
    emission_normalisation : float
        Factor to normalise emissions from mg/s to g/s (default: 1000.0).
    """

    def __init__(
        self,
        tl_ids: list[str],
        w_wait: float = 0.4,
        w_queue: float = 0.3,
        w_emission: float = 0.3,
        emission_weights: dict[str, float] | None = None,
        emission_normalisation: float = 1000.0,
    ) -> None:
        self.tl_ids = tl_ids
        self.w_wait = w_wait
        self.w_queue = w_queue
        self.w_emission = w_emission

        if emission_weights is None:
            self.emission_weights = {
                "CO2": 0.5,
                "CO": 0.15,
                "HC": 0.1,
                "NOx": 0.15,
                "PMx": 0.1,
            }
        else:
            self.emission_weights = emission_weights

        self.emission_normalisation = emission_normalisation

    # ------------------------------------------------------------------
    # Lane-level data retrieval
    # ------------------------------------------------------------------

    def get_controlled_lanes(self, tl_id: str) -> list[str]:
        """Get the list of lanes controlled by a traffic light.

        Parameters
        ----------
        tl_id : str
            Traffic light ID.

        Returns
        -------
        list[str]
            Unique lane IDs controlled by this traffic light.
        """
        controlled_lanes = traci.trafficlight.getControlledLanes(tl_id)
        # Remove duplicates while preserving order
        seen: set[str] = set()
        unique_lanes: list[str] = []
        for lane in controlled_lanes:
            if lane not in seen:
                seen.add(lane)
                unique_lanes.append(lane)
        return unique_lanes

    # ------------------------------------------------------------------
    # Junction-level metrics
    # ------------------------------------------------------------------

    def compute_junction_metrics(self, tl_id: str) -> dict[str, float | int]:
        """Compute raw traffic and emission metrics for a junction.

        Parameters
        ----------
        tl_id : str
            Traffic light ID.

        Returns
        -------
        dict[str, float | int]
            Dictionary containing:

            - ``waiting_time``: Total waiting time on controlled lanes (s)
            - ``queue_length``: Total number of halting vehicles
            - ``vehicle_count``: Total number of vehicles on controlled lanes
            - ``CO2``: Total CO2 emissions (mg/s)
            - ``CO``: Total CO emissions (mg/s)
            - ``HC``: Total HC emissions (mg/s)
            - ``NOx``: Total NOx emissions (mg/s)
            - ``PMx``: Total PMx emissions (mg/s)
            - ``total_emissions``: Weighted sum of emissions (mg/s)
        """
        controlled_lanes = self.get_controlled_lanes(tl_id)

        metrics: dict[str, float | int] = {
            "waiting_time": 0.0,
            "queue_length": 0,
            "vehicle_count": 0,
            "CO2": 0.0,
            "CO": 0.0,
            "HC": 0.0,
            "NOx": 0.0,
            "PMx": 0.0,
            "total_emissions": 0.0,
        }

        for lane in controlled_lanes:
            # Traffic metrics
            metrics["waiting_time"] += traci.lane.getWaitingTime(lane)
            metrics["queue_length"] += traci.lane.getLastStepHaltingNumber(lane)
            metrics["vehicle_count"] += traci.lane.getLastStepVehicleNumber(lane)

            # Emission metrics (mg/s)
            metrics["CO2"] += traci.lane.getCO2Emission(lane)
            metrics["CO"] += traci.lane.getCOEmission(lane)
            metrics["HC"] += traci.lane.getHCEmission(lane)
            metrics["NOx"] += traci.lane.getNOxEmission(lane)
            metrics["PMx"] += traci.lane.getPMxEmission(lane)

        # Compute weighted total emissions
        metrics["total_emissions"] = (
            self.emission_weights["CO2"] * metrics["CO2"]
            + self.emission_weights["CO"] * metrics["CO"]
            + self.emission_weights["HC"] * metrics["HC"]
            + self.emission_weights["NOx"] * metrics["NOx"]
            + self.emission_weights["PMx"] * metrics["PMx"]
        )

        return metrics

    # ------------------------------------------------------------------
    # Reward computation
    # ------------------------------------------------------------------

    def compute_reward(self, tl_id: str) -> float:
        """Compute the reward for a single traffic light junction.

        The reward is negative (penalty-based) and combines:

        - Waiting time penalty
        - Queue length penalty
        - Emission penalty (normalised from mg/s to g/s)

        Parameters
        ----------
        tl_id : str
            Traffic light ID.

        Returns
        -------
        float
            Scalar reward value (negative, higher is better).
        """
        metrics = self.compute_junction_metrics(tl_id)

        # Normalise emissions from mg/s to g/s
        normalised_emissions = metrics["total_emissions"] / self.emission_normalisation

        # Compute weighted penalty (negative reward)
        reward = -(
            self.w_wait * metrics["waiting_time"]
            + self.w_queue * metrics["queue_length"]
            + self.w_emission * normalised_emissions
        )

        return reward

    def compute_all_rewards(self) -> dict[str, float]:
        """Compute rewards for all traffic light junctions.

        Returns
        -------
        dict[str, float]
            Dictionary mapping traffic light IDs to their reward values.
        """
        rewards: dict[str, float] = {}
        for tl_id in self.tl_ids:
            rewards[tl_id] = self.compute_reward(tl_id)
        return rewards
