# SUMO Network - ITO Delhi

This directory contains a SUMO (Simulation of Urban MObility) network for the ITO (Income Tax Office) area in Delhi, India.

## Network Description

### Area Coverage
- **Location**: ITO Junction, Central Delhi
- **Coverage**: 2km × 2km sector
- **Major Roads**:
  - Mathura Road (North-South arterial)
  - Bahadur Shah Zafar Marg (East-West arterial)
  - Tilak Marg
  - Ring Road approaches

### Network Features
- **Junctions**: 13 total (5 signalized traffic light intersections)
- **Edges**: 24 road segments
- **Traffic Lights**: 5 signalized intersections with 4-phase control
- **Road Types**: 3-lane arterials (16.67 m/s max speed)

## Files

### Network Files
1. **ito_delhi.net.xml** - SUMO network file
   - Road network geometry
   - Junction definitions
   - Traffic light programs
   - Connection logic

2. **ito_delhi.rou.xml** - Traffic demand file
   - Vehicle type definitions
   - Route definitions
   - Traffic flow specifications

3. **ito_delhi.sumocfg** - SUMO configuration file
   - Simulation parameters
   - Input/output settings
   - Processing options

### Utility Scripts
4. **validate_network.py** - Network validation script
   - Validates XML syntax
   - Checks network structure
   - Reports statistics

## Vehicle Types

The simulation includes heterogeneous Indian traffic:

| Vehicle Type | Class | % of Traffic | Max Speed | Length | Features |
|-------------|-------|--------------|-----------|--------|----------|
| **Car** | passenger | ~70% | 22.22 m/s (80 km/h) | 4.5 m | Standard passenger vehicles |
| **Auto-Rickshaw** | passenger | ~25% | 13.89 m/s (50 km/h) | 2.5 m | 3-wheelers, erratic behavior (σ=0.8) |
| **Ambulance** | emergency | ~5% | 27.78 m/s (100 km/h) | 5.5 m | Emergency vehicles with bluelight device |

### Indian Traffic Parameters
- **Acceleration**: Varied by vehicle type (1.8-3.5 m/s²)
- **Deceleration**: Varied by vehicle type (3.5-5.0 m/s²)
- **Driver Imperfection (σ)**: 0.3-0.8 (higher for auto-rickshaws)
- **Emergency Priority**: Ambulances have vClass="emergency" with bluelight device

## Traffic Demand

- **Simulation Duration**: 3600 seconds (1 hour)
- **Total Flow**: ~2000 vehicles/hour
- **Flow Distribution**:
  - North-South corridor: Heavy (200 veh/h each direction)
  - East-West corridor: Heavy (200 veh/h each direction)
  - Turning movements: Medium (100 veh/h)
  - Diagonal routes: Light (30-40 veh/h)

## Usage

### Prerequisites
```bash
# Install SUMO tools
pip install eclipse-sumo sumolib traci
```

### Validation
```bash
# Validate the network files
python3 validate_network.py
```

### Running the Simulation

**GUI Mode** (recommended for visualization):
```bash
sumo-gui -c ito_delhi.sumocfg
```

**Command Line Mode** (faster):
```bash
sumo -c ito_delhi.sumocfg
```

**With TraCI (for RL integration)**:
```python
import traci

sumo_cmd = ["sumo", "-c", "ito_delhi.sumocfg"]
traci.start(sumo_cmd)

# Run simulation step by step
for step in range(3600):
    traci.simulationStep()
    # Your RL agent logic here

traci.close()
```

## Output Files

The simulation generates three output files:

1. **ito_delhi_summary.xml** - Aggregated statistics per time interval
2. **ito_delhi_tripinfo.xml** - Individual vehicle trip information
3. **ito_delhi_statistics.xml** - Overall simulation statistics

## Network Topology

```
        JN_boundary
              |
              | (Mathura Rd)
              |
         JNW  J1  JNE
              |    
    JW_boundary---J4---J0---J3---JE_boundary
              |        |    
         JSW  J2  JSE
              |    
              | (Mathura Rd)
              |
        JS_boundary
```

### Key Intersections

- **J0**: Main ITO junction (Center) - 4-way signalized
- **J1**: Mathura Road North - 3-way signalized
- **J2**: Mathura Road South - 3-way signalized
- **J3**: Bahadur Shah Zafar Marg East - 3-way signalized
- **J4**: Bahadur Shah Zafar Marg West - 3-way signalized

## Traffic Light Timing

All traffic lights use a 4-phase static program:
- **Phase 1**: 41s green (main direction)
- **Phase 2**: 4s yellow (transition)
- **Phase 3**: 41s green (cross direction)
- **Phase 4**: 4s yellow (transition)
- **Cycle**: 90 seconds total

## Integration with RL Environment

This network is designed to work with Multi-Agent Reinforcement Learning (MARL) for adaptive traffic signal control:

1. **State Space**: Traffic light states, queue lengths, waiting times
2. **Action Space**: Traffic light phase selection
3. **Reward**: Minimize waiting time, prioritize emergency vehicles
4. **Agents**: One per signalized junction (5 agents for J0-J4)

### Example TraCI Integration

```python
import traci

# Connect to SUMO
traci.start(["sumo", "-c", "ito_delhi.sumocfg"])

# Get traffic light IDs
tl_ids = traci.trafficlight.getIDList()
print(f"Traffic lights: {tl_ids}")

# Control traffic lights
for step in range(100):
    traci.simulationStep()
    
    for tl_id in tl_ids:
        # Get waiting vehicles on the approach edge
        waiting = traci.edge.getLastStepHaltingNumber("E_N_to_Center")
        
        # Change traffic light phase (RL action)
        if waiting > 10:
            traci.trafficlight.setPhase(tl_id, 0)

traci.close()
```

## Notes

- The network uses realistic Indian traffic parameters
- Emergency vehicles (ambulances) have priority and can trigger special routing
- All vehicles have rerouting devices enabled for dynamic traffic assignment
- The network is designed for testing adaptive traffic signal control algorithms

## References

- SUMO Documentation: https://sumo.dlr.de/docs/
- TraCI Documentation: https://sumo.dlr.de/docs/TraCI.html
- ITO Junction, Delhi: 28.628°N, 77.250°E
