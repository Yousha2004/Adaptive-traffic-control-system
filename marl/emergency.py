"""Emergency vehicle preemption module for traffic signal control.

Detects ambulances (``vClass="emergency"``) approaching signalised
intersections and overrides the current phase to give them a green
corridor, implementing Vehicle-to-Infrastructure (V2I) communication.
"""

from __future__ import annotations

import traci


class EmergencyPreemption:
    """Detect emergency vehicles and preempt traffic signals.

    For each traffic light the module monitors its incoming (approach)
    edges.  When a vehicle with ``vClass="emergency"`` is found on an
    approach edge, the traffic light phase is overridden so that the
    ambulance's direction receives green.

    Parameters
    ----------
    tl_ids : list[str]
        Traffic light IDs to monitor (e.g. ``["J0", "J1", …]``).
    detection_range : float
        Maximum distance (m) from the stop line at which an ambulance
        is considered "approaching" (default 200 m).
    """

    def __init__(
        self,
        tl_ids: list[str],
        detection_range: float = 200.0,
    ) -> None:
        self.tl_ids = list(tl_ids)
        self.detection_range = detection_range

        # {tl_id: original_phase_index} — stored when preemption starts
        self._saved_phases: dict[str, int] = {}
        # {tl_id: set(vehicle_ids)} — EVs that triggered preemption
        self._active_evs: dict[str, set[str]] = {tl: set() for tl in tl_ids}

    # ------------------------------------------------------------------
    # Network topology helpers
    # ------------------------------------------------------------------

    def get_approach_edges(self, tl_id: str) -> list[str]:
        """Return the incoming (approach) edges for a traffic light.

        These are the ``from`` edges of the connections controlled by
        the traffic light, with duplicates removed.

        Parameters
        ----------
        tl_id : str
            Traffic light ID.

        Returns
        -------
        list[str]
            Unique incoming edge IDs.
        """
        links = traci.trafficlight.getControlledLinks(tl_id)
        seen: set[str] = set()
        edges: list[str] = []
        for link_group in links:
            for incoming_lane, _, _ in link_group:
                edge_id = incoming_lane.rsplit("_", 1)[0]
                if edge_id not in seen:
                    seen.add(edge_id)
                    edges.append(edge_id)
        return edges

    def get_approach_lanes(self, tl_id: str) -> list[str]:
        """Return the incoming (approach) lanes for a traffic light.

        Parameters
        ----------
        tl_id : str
            Traffic light ID.

        Returns
        -------
        list[str]
            Unique incoming lane IDs.
        """
        links = traci.trafficlight.getControlledLinks(tl_id)
        seen: set[str] = set()
        lanes: list[str] = []
        for link_group in links:
            for incoming_lane, _, _ in link_group:
                if incoming_lane not in seen:
                    seen.add(incoming_lane)
                    lanes.append(incoming_lane)
        return lanes

    # ------------------------------------------------------------------
    # Emergency vehicle detection
    # ------------------------------------------------------------------

    def detect_emergency_vehicles(self, tl_id: str) -> list[dict[str, object]]:
        """Scan approach edges for emergency vehicles within range.

        Each detected vehicle is returned as a dict with keys:

        - ``vehicle_id`` (str)
        - ``edge_id`` (str)
        - ``lane_id`` (str)
        - ``distance`` (float) — metres from the junction stop-line
        - ``speed`` (float) — current speed in m/s

        Parameters
        ----------
        tl_id : str
            Traffic light ID.

        Returns
        -------
        list[dict[str, object]]
            One entry per detected emergency vehicle, sorted by
            ascending distance (closest first).
        """
        approach_edges = self.get_approach_edges(tl_id)
        detected: list[dict[str, object]] = []

        for edge_id in approach_edges:
            vehicle_ids = traci.edge.getLastStepVehicleIDs(edge_id)
            for veh_id in vehicle_ids:
                vclass = traci.vehicle.getVehicleClass(veh_id)
                if vclass != "emergency":
                    continue

                lane_id = traci.vehicle.getLaneID(veh_id)
                # Distance to the end of the lane ≈ distance to stop-line
                lane_length = traci.lane.getLength(lane_id)
                lane_pos = traci.vehicle.getLanePosition(veh_id)
                distance = lane_length - lane_pos

                if distance <= self.detection_range:
                    detected.append({
                        "vehicle_id": veh_id,
                        "edge_id": edge_id,
                        "lane_id": lane_id,
                        "distance": distance,
                        "speed": traci.vehicle.getSpeed(veh_id),
                    })

        detected.sort(key=lambda d: d["distance"])
        return detected

    # ------------------------------------------------------------------
    # Phase selection for preemption
    # ------------------------------------------------------------------

    def _find_green_phase_for_edge(self, tl_id: str, edge_id: str) -> int | None:
        """Find the phase index that gives green to lanes from *edge_id*.

        Iterates over the traffic light's phase definitions and returns
        the index of the first green phase (``duration > 5 s``) where at
        least one link from *edge_id* has a green (``G`` or ``g``) signal.

        Returns ``None`` if no suitable phase is found.
        """
        links = traci.trafficlight.getControlledLinks(tl_id)
        # Map link-index → True if the link's incoming lane is on edge_id
        edge_link_indices: list[int] = []
        for idx, link_group in enumerate(links):
            for incoming_lane, _, _ in link_group:
                if incoming_lane.rsplit("_", 1)[0] == edge_id:
                    edge_link_indices.append(idx)
                    break  # one match per link index is enough

        if not edge_link_indices:
            return None

        logic = traci.trafficlight.getAllProgramLogics(tl_id)
        if not logic:
            return None

        phases = logic[0].phases
        for phase_idx, phase in enumerate(phases):
            # Skip short yellow/all-red phases
            if phase.duration <= 5:
                continue
            # Check if any link from edge_id has green
            for li in edge_link_indices:
                if li < len(phase.state) and phase.state[li] in ("G", "g"):
                    return phase_idx

        return None

    # ------------------------------------------------------------------
    # Preemption control
    # ------------------------------------------------------------------

    def preempt(self, tl_id: str, edge_id: str) -> bool:
        """Override the traffic light to give green to *edge_id*.

        Saves the current phase so it can be restored later.

        Parameters
        ----------
        tl_id : str
            Traffic light ID.
        edge_id : str
            The approach edge that the ambulance is on.

        Returns
        -------
        bool
            ``True`` if preemption was applied, ``False`` if no suitable
            green phase was found.
        """
        phase_idx = self._find_green_phase_for_edge(tl_id, edge_id)
        if phase_idx is None:
            return False

        # Save the current phase only if this is a new preemption
        if tl_id not in self._saved_phases:
            self._saved_phases[tl_id] = traci.trafficlight.getPhase(tl_id)

        traci.trafficlight.setPhase(tl_id, phase_idx)
        return True

    def restore(self, tl_id: str) -> None:
        """Restore the saved phase after the ambulance has cleared.

        If no saved phase exists this is a no-op.

        Parameters
        ----------
        tl_id : str
            Traffic light ID.
        """
        if tl_id in self._saved_phases:
            traci.trafficlight.setPhase(tl_id, self._saved_phases.pop(tl_id))

    def is_preempted(self, tl_id: str) -> bool:
        """Return whether the traffic light is currently preempted."""
        return tl_id in self._saved_phases

    # ------------------------------------------------------------------
    # Per-step update (main entry point)
    # ------------------------------------------------------------------

    def step(self) -> dict[str, list[dict[str, object]]]:
        """Run one simulation step of emergency preemption logic.

        For every monitored traffic light:

        1. Detect emergency vehicles on approach edges.
        2. If an EV is detected and the TL is *not* preempted → preempt.
        3. If the TL is preempted but no EVs remain → restore.

        Returns
        -------
        dict[str, list[dict[str, object]]]
            Mapping of traffic light IDs to lists of currently detected
            emergency vehicles (empty list if none).
        """
        all_detected: dict[str, list[dict[str, object]]] = {}

        for tl_id in self.tl_ids:
            detected = self.detect_emergency_vehicles(tl_id)
            all_detected[tl_id] = detected

            current_ev_ids = {d["vehicle_id"] for d in detected}

            if current_ev_ids:
                # Preempt for the closest ambulance
                closest = detected[0]
                self.preempt(tl_id, str(closest["edge_id"]))
                self._active_evs[tl_id] = current_ev_ids
            elif self.is_preempted(tl_id):
                # No more EVs — restore normal operation
                self.restore(tl_id)
                self._active_evs[tl_id] = set()

        return all_detected
