"""Fixed-time baseline controller for performance comparison.

Runs the ITO Delhi simulation with the default static signal plan
(no RL, no preemption) and collects the same metrics used by the
MARL trainer so that a fair comparison can be made.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import traci

from marl.reward import RewardCalculator


_SUMO_CFG = (
    Path(__file__).resolve().parent.parent / "sumo_network" / "ito_delhi.sumocfg"
)

_DEFAULT_TL_IDS = ["J0", "J1", "J2", "J3", "J4"]


class FixedTimeBaseline:
    """Run the simulation under the default fixed-time signal plan.

    No agent actions are applied — the traffic lights cycle through
    their pre-programmed phases exactly as defined in the ``.net.xml``.

    Parameters
    ----------
    tl_ids : list[str] | None
        Traffic light IDs to monitor (default J0–J4).
    sumo_cfg : str | Path | None
        Path to the ``.sumocfg`` file.
    max_steps : int
        Simulation steps per episode (default 3 600).
    sample_interval : int
        Steps between metric samples (default 10 — same as the
        RL decision interval for a fair comparison).
    gui : bool
        Use ``sumo-gui`` instead of headless ``sumo``.
    """

    def __init__(
        self,
        tl_ids: list[str] | None = None,
        sumo_cfg: str | Path | None = None,
        max_steps: int = 3_600,
        sample_interval: int = 10,
        gui: bool = False,
    ) -> None:
        self.tl_ids = tl_ids or list(_DEFAULT_TL_IDS)
        self.sumo_cfg = str(sumo_cfg or _SUMO_CFG)
        self.max_steps = max_steps
        self.sample_interval = sample_interval
        self.gui = gui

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

    # ------------------------------------------------------------------
    # Single run
    # ------------------------------------------------------------------

    def run(self) -> dict[str, Any]:
        """Execute one full simulation and return aggregated metrics.

        Returns
        -------
        dict[str, Any]
            Keys:

            - ``avg_waiting_time`` (float): Mean waiting time across
              junctions and samples (s).
            - ``avg_queue_length`` (float): Mean halting vehicles.
            - ``total_co2`` (float): Total CO₂ accumulated over the
              run (mg).
            - ``total_reward`` (float): Sum of per-sample rewards
              (same formula as RL).
            - ``avg_ambulance_delay`` (float): Mean waiting time of
              completed emergency vehicles (s).  ``0.0`` if none
              completed.
            - ``samples`` (int): Number of metric samples taken.
        """
        traci.start(self._sumo_cmd())
        try:
            reward_calc = RewardCalculator(tl_ids=self.tl_ids)

            total_wait: float = 0.0
            total_queue: float = 0.0
            total_co2: float = 0.0
            total_reward: float = 0.0
            samples = 0

            for step in range(self.max_steps):
                traci.simulationStep()

                if (step + 1) % self.sample_interval == 0:
                    samples += 1
                    for tl_id in self.tl_ids:
                        m = reward_calc.compute_junction_metrics(tl_id)
                        total_wait += m["waiting_time"]
                        total_queue += m["queue_length"]
                        total_co2 += m["CO2"]
                        total_reward += reward_calc.compute_reward(tl_id)

            # Ambulance delay from trip-info
            avg_amb_delay = self._compute_ambulance_delay()

            n = samples * len(self.tl_ids) if samples else 1
            return {
                "avg_waiting_time": total_wait / n,
                "avg_queue_length": total_queue / n,
                "total_co2": total_co2,
                "total_reward": total_reward,
                "avg_ambulance_delay": avg_amb_delay,
                "samples": samples,
            }
        finally:
            if traci.isLoaded():
                traci.close()

    # ------------------------------------------------------------------
    # Ambulance delay
    # ------------------------------------------------------------------

    @staticmethod
    def _compute_ambulance_delay() -> float:
        """Return mean waiting time of currently active emergency vehicles.

        Scans the list of vehicles still in the simulation and returns
        the average accumulated waiting time of those with
        ``vClass="emergency"``.  Returns ``0.0`` if none are present.
        """
        active = traci.vehicle.getIDList()
        delays: list[float] = []
        for vid in active:
            try:
                if traci.vehicle.getVehicleClass(vid) == "emergency":
                    delays.append(traci.vehicle.getWaitingTime(vid))
            except traci.exceptions.TraCIException:
                continue
        return sum(delays) / len(delays) if delays else 0.0
