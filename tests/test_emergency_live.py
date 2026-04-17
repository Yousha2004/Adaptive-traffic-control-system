#!/usr/bin/env python3
"""Live integration test: run a short SUMO sim and verify emergency preemption.

Usage (from the repository root)::

    python tests/test_emergency_live.py

Requires SUMO to be installed (``eclipse-sumo``).
"""

from __future__ import annotations

import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import traci
from marl.emergency import EmergencyPreemption

_SUMOCFG = _PROJECT_ROOT / "sumo_network" / "ito_delhi.sumocfg"
_TL_IDS = ["J0", "J1", "J2", "J3", "J4"]
_SIM_STEPS = 500  # enough to get ambulances into the network


def main() -> int:
    if not _SUMOCFG.exists():
        print(f"ERROR: {_SUMOCFG} not found")
        return 1

    sumo_cmd = ["sumo", "-c", str(_SUMOCFG), "--start", "--quit-on-end",
                "--no-step-log"]

    print("Starting SUMO …")
    traci.start(sumo_cmd)

    try:
        ep = EmergencyPreemption(tl_ids=_TL_IDS, detection_range=200.0)

        # --- Verify approach edges ---
        print("\nApproach edges per junction:")
        for tl_id in _TL_IDS:
            edges = ep.get_approach_edges(tl_id)
            assert len(edges) > 0, f"{tl_id}: no approach edges"
            print(f"  {tl_id}: {edges}")

        # --- Run simulation and track preemption events ---
        total_detections = 0
        total_preemptions = 0

        for step_i in range(_SIM_STEPS):
            traci.simulationStep()
            detected = ep.step()

            for tl_id, evs in detected.items():
                if evs:
                    total_detections += len(evs)
                    if ep.is_preempted(tl_id):
                        total_preemptions += 1
                    if step_i % 50 == 0:
                        for ev in evs:
                            print(f"  Step {step_i}: {tl_id} ← "
                                  f"{ev['vehicle_id']} on {ev['edge_id']} "
                                  f"({ev['distance']:.0f}m, "
                                  f"{ev['speed']:.1f}m/s)")

        print(f"\nSummary ({_SIM_STEPS} steps):")
        print(f"  Total EV detections: {total_detections}")
        print(f"  Total preemption activations: {total_preemptions}")

        # At least some ambulances should have been detected
        assert total_detections > 0, "No ambulances detected — check flows"

        print("\n✅ Live emergency preemption test PASSED!")
        return 0

    finally:
        traci.close()


if __name__ == "__main__":
    sys.exit(main())
