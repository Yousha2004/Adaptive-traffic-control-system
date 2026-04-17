# Delhi Eco-Friendly Emergency-Priority Traffic Control

## Project Plan — 6 Milestones

### M1: Environment Setup — Delhi Sector Digital Twin

**Goal:** Build a SUMO-based simulation of the ITO, Delhi road network.

**Deliverables:**
- `sumo_network/ito_delhi.net.xml` — 2 km × 2 km road network with 5 signalized intersections.
- `sumo_network/ito_delhi.rou.xml` — Heterogeneous traffic demand (cars, auto-rickshaws, ambulances).
- `sumo_network/ito_delhi.sumocfg` — Simulation configuration (3 600 s, step = 0.1 s).

**Acceptance Criteria:**
`.net.xml` and `.rou.xml` load in `sumo-gui` without errors.

---

### M2: Multi-Objective Rewards — Defined Reward Script

**Goal:** Design a reward function that balances traffic efficiency and environmental impact.

**Deliverables:**
- Reward module that reads per-step waiting time, queue length, and HBEFA emission values from SUMO.

**Acceptance Criteria:**
The reward function successfully parses waiting time and HBEFA emissions per simulation step.

---

### M3: Emergency Preemption — EV Logic Integration

**Goal:** Give ambulances absolute signal priority via V2I communication.

**Deliverables:**
- Detection logic that identifies vehicles with `vClass="emergency"` on approach edges.
- Preemption action that overrides the current phase to clear the ambulance's path.

**Acceptance Criteria:**
Ambulances are identified by the agent and V2I communication is established.

---

### M4: Training & Convergence — Trained MARL Models

**Goal:** Train a multi-agent RL system across all 5 intersections.

**Approach — MADDPG (Centralized Training, Decentralized Execution):**

The system uses **MADDPG** (Lowe et al., NeurIPS 2017) where each
intersection has a decentralized actor (local observation only) and a
centralized critic (sees all agents' states and actions).  This enables
inter-agent coordination for globally optimized traffic flow.

**Deliverables:**
- MADDPG agents with actor-critic networks and target networks.
- Shared multi-agent replay buffer.
- Training loop with centralized critics and decentralized actors.
- High-transparency logging: network checkpoints, per-episode metrics written to `logs/`.

**Acceptance Criteria:**
Average reward curve shows a steady increase over 1 000 episodes.

---

### M5: Baseline Comparison — Performance Evaluation

**Goal:** Benchmark the RL policy against a fixed-time signal plan.

**Deliverables:**
- Fixed-time baseline controller.
- Comparison metrics: average waiting time, queue length, CO₂ emissions, ambulance delay.

**Acceptance Criteria:**
RL system achieves > 25 % reduction in waiting time vs. fixed-time baseline.

---

### M6: Final Documentation — Complete Project Package

**Goal:** Prepare the graduation defence package.

**Deliverables:**
- Complete, runnable codebase with `README.md`.
- Research document / thesis chapter.
- Demo video of the simulation.

**Acceptance Criteria:**
Fully working code, research document, and demo video prepared for defence.
