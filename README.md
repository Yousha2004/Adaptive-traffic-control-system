# Delhi Eco-Friendly Emergency-Priority Traffic Control (ATCS)

Multi-Agent Reinforcement Learning system for the ITO Delhi road network
that reduces waiting time and queue length, gives ambulances absolute
priority, and uses AQI data to minimise pollution.

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Validate the SUMO network
python sumo_network/validate_network.py

# Run the quick demo (baseline + RL training + comparison)
python scripts/run_demo.py

# Run with more training episodes for better results
python scripts/run_demo.py --episodes 100 --steps 3600

# Run the simulation directly (headless)
sumo -c sumo_network/ito_delhi.sumocfg

# Run the simulation directly (GUI)
sumo-gui -c sumo_network/ito_delhi.sumocfg

# Run all tests
python -m unittest discover tests
```

## Project Structure

```
├── PROJECT_PLAN.md          # 6-milestone project plan
├── requirements.txt         # Python dependencies (SUMO, PyTorch, numpy)
├── docs/
│   ├── RESEARCH.md          # Research document / thesis chapter
│   └── TRAINING_REPORT.md   # Training results with convergence analysis
├── scripts/
│   ├── run_demo.py          # CLI demo: baseline + RL + comparison
│   └── training_report.py   # Generate full training report
├── sumo_network/            # SUMO simulation files
│   ├── ito_delhi.net.xml    # Road network (5 signalised intersections)
│   ├── ito_delhi.rou.xml    # Traffic demand (cars, rickshaws, ambulances)
│   ├── ito_delhi.sumocfg    # Simulation configuration
│   └── validate_network.py  # Network validation script
├── marl/                    # Multi-Agent RL package
│   ├── logger.py            # High-transparency training logger
│   ├── reward.py            # Multi-objective reward calculator
│   ├── emergency.py         # Emergency vehicle preemption (V2I)
│   ├── maddpg_agent.py      # MADDPG agent (actor + centralized critic)
│   ├── replay_buffer.py     # Multi-agent experience replay buffer
│   ├── agent.py             # Legacy IQL agent (kept for reference)
│   ├── trainer.py           # MADDPG training loop (CTDE)
│   ├── baseline.py          # Fixed-time baseline controller
│   └── benchmark.py         # MADDPG vs. baseline benchmarking harness
├── tests/                   # Test suite (95 unit tests)
│   ├── test_reward.py       # Reward unit tests (mocked TraCI)
│   ├── test_reward_live.py  # Reward integration test (live SUMO)
│   ├── test_emergency.py    # Emergency preemption unit tests
│   ├── test_emergency_live.py  # Emergency integration test (live SUMO)
│   ├── test_maddpg_agent.py # MADDPG agent unit tests
│   ├── test_agent.py        # IQL agent unit tests
│   ├── test_trainer.py      # MADDPG training loop unit tests
│   ├── test_baseline.py     # Fixed-time baseline unit tests
│   └── test_benchmark.py    # Benchmark harness unit tests
└── logs/                    # Training logs (checkpoints, metrics)
```

## Network Features

- **Location**: ITO Junction, Central Delhi (2 km × 2 km)
- **Intersections**: 5 signalised traffic lights (J0–J4)
- **Vehicle types**: Cars (70 %), auto-rickshaws (25 %), ambulances (5 %)
- **Simulation**: 3 600 s at 0.1 s step length, ~2 000 vehicles/hour

## Reward Function

The multi-objective reward function balances traffic efficiency and environmental impact:

```
R = -(w_wait × waiting_time + w_queue × queue_length + w_emission × emissions)
```

- **Traffic metrics**: Waiting time (s), queue length (halting vehicles)
- **Emissions**: CO2, CO, HC, NOx, PMx from SUMO HBEFA model
- **Default weights**: w_wait=0.4, w_queue=0.3, w_emission=0.3

## Emergency Preemption (V2I)

Ambulances (`vClass="emergency"`) receive absolute signal priority via
Vehicle-to-Infrastructure communication:

- **Detection**: scans approach edges within 200 m of each intersection
- **Preemption**: overrides the current phase to give green in the ambulance's direction
- **Restoration**: reverts to the saved phase once the ambulance clears

```python
from marl.emergency import EmergencyPreemption

ep = EmergencyPreemption(tl_ids=["J0", "J1", "J2", "J3", "J4"])
# Inside your simulation loop:
detected = ep.step()  # detect → preempt → restore automatically
```

## Training (MADDPG)

MADDPG (Multi-Agent Deep Deterministic Policy Gradient) agents with
**Centralized Training, Decentralized Execution (CTDE)** control each of
the 5 signalised intersections.  Each actor sees only its local state,
while each critic sees **all** agents' states and actions — enabling
globally coordinated traffic optimization:

```python
from marl.trainer import MARLTrainer

trainer = MARLTrainer(num_episodes=1000, run_name="experiment_1")
rewards = trainer.train()  # → list of per-episode total rewards
```

- **Algorithm**: MADDPG (Lowe et al., NeurIPS 2017)
- **Observation**: `[phase_norm, queue_norm, wait_norm, ev_flag]` — 4-dim continuous
- **Actions**: discrete green phases via Gumbel-Softmax
- **Actor**: 4 → 64 → 64 → act_dim (softmax) — decentralized
- **Critic**: (N×4 + N×act_dim) → 128 → 128 → 1 — centralized
- **Exploration**: Gumbel-Softmax temperature decay (1.0 → 0.1)
- **Replay buffer**: 100K transitions, batch size 64
- **Target networks**: soft-update with τ=0.01
- **Logging**: `logs/<run>/episode_metrics.csv`, network checkpoints,
  `events.jsonl`

## Baseline Comparison

The benchmarking harness runs both the fixed-time baseline and the
RL-trained agents on the same network and reports percentage changes:

```python
from marl.benchmark import Benchmark

bench = Benchmark(rl_episodes=500)
result = bench.run()
# result["pct_change"]["avg_waiting_time"]  → e.g. -30.0 (%)
Benchmark.save_report(result, Path("logs/benchmark.json"))
```

You can also run the fixed-time baseline independently:

```python
from marl.baseline import FixedTimeBaseline

bl = FixedTimeBaseline()
metrics = bl.run()
# → {"avg_waiting_time": …, "avg_queue_length": …, "total_co2": …, …}
```

**Acceptance criterion**: RL achieves > 25 % reduction in waiting time
vs. fixed-time baseline.

## Milestones

| # | Milestone | Status |
|---|-----------|--------|
| M1 | Environment Setup | ✅ Complete |
| M2 | Multi-Objective Rewards | ✅ Complete |
| M3 | Emergency Preemption | ✅ Complete |
| M4 | Training & Convergence | ✅ Complete |
| M5 | Baseline Comparison | ✅ Complete |
| M6 | Final Documentation | ✅ Complete |

See [PROJECT_PLAN.md](PROJECT_PLAN.md) for full milestone details and
[docs/RESEARCH.md](docs/RESEARCH.md) for the research document.
