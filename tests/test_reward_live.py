#!/usr/bin/env python3
"""Live integration test: run a short SUMO sim and verify reward parsing.

Usage (from the repository root)::

    python tests/test_reward_live.py

Requires SUMO to be installed (``eclipse-sumo``).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Ensure the project root is on sys.path.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import traci
from marl.reward import RewardCalculator

_SUMOCFG = _PROJECT_ROOT / "sumo_network" / "ito_delhi.sumocfg"
_TL_IDS = ["J0", "J1", "J2", "J3", "J4"]
_SIM_STEPS = 200  # enough to get vehicles and emissions


def main() -> int:
    if not _SUMOCFG.exists():
        print(f"ERROR: {_SUMOCFG} not found")
        return 1

    sumo_cmd = ["sumo", "-c", str(_SUMOCFG), "--start", "--quit-on-end",
                "--no-step-log"]

    print("Starting SUMO …")
    traci.start(sumo_cmd)

    try:
        calc = RewardCalculator(tl_ids=_TL_IDS)

        # Warm up the simulation so vehicles enter the network
        for _ in range(_SIM_STEPS):
            traci.simulationStep()

        # --- Verify controlled lanes ---
        for tl_id in _TL_IDS:
            lanes = calc.get_controlled_lanes(tl_id)
            assert len(lanes) > 0, f"{tl_id}: no controlled lanes"
            print(f"  {tl_id}: {len(lanes)} controlled lanes")

        # --- Verify junction metrics ---
        print("\nJunction metrics after warm-up:")
        for tl_id in _TL_IDS:
            m = calc.compute_junction_metrics(tl_id)
            assert "waiting_time" in m
            assert "CO2" in m
            assert "total_emissions" in m
            print(f"  {tl_id}: wait={m['waiting_time']:.1f}s  "
                  f"queue={m['queue_length']}  "
                  f"CO2={m['CO2']:.1f} mg/s  "
                  f"total_em={m['total_emissions']:.1f} mg/s")

        # --- Verify rewards ---
        rewards = calc.compute_all_rewards()
        assert len(rewards) == len(_TL_IDS)
        print("\nRewards:")
        for tl_id, r in rewards.items():
            assert isinstance(r, float)
            print(f"  {tl_id}: {r:.4f}")

        print("\n✅ Live integration test PASSED!")
        return 0

    finally:
        traci.close()


if __name__ == "__main__":
    sys.exit(main())
