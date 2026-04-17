#!/usr/bin/env python3
"""
TraCI Integration Example for ITO Delhi Network
Demonstrates basic traffic light control and monitoring using TraCI.
"""

import sys
import traci

def run_simulation():
    """Run a basic simulation with TraCI control."""
    
    # SUMO configuration
    sumo_cmd = ["sumo", "-c", "ito_delhi.sumocfg", "--start", "--quit-on-end"]
    
    print("=" * 70)
    print("TraCI Integration Example - ITO Delhi Network")
    print("=" * 70)
    
    try:
        # Start SUMO
        print("\n🚀 Starting SUMO simulation...")
        traci.start(sumo_cmd)
        
        # Get network information
        print("\n📊 Network Information:")
        tl_ids = traci.trafficlight.getIDList()
        print(f"   • Traffic Lights: {tl_ids}")
        print(f"   • Total TLs: {len(tl_ids)}")
        
        edge_ids = traci.edge.getIDList()
        regular_edges = [e for e in edge_ids if not e.startswith(':')]
        print(f"   • Road Segments: {len(regular_edges)}")
        
        # Get vehicle types
        vtypes = traci.vehicletype.getIDList()
        print(f"\n🚗 Vehicle Types in Simulation:")
        for vtype in vtypes:
            vclass = traci.vehicletype.getVehicleClass(vtype)
            max_speed = traci.vehicletype.getMaxSpeed(vtype)
            print(f"   • {vtype}: class={vclass}, max_speed={max_speed:.2f} m/s")
        
        print("\n▶️  Running simulation for 100 steps...")
        
        # Simulation statistics
        total_vehicles = 0
        max_vehicles = 0
        total_waiting = 0
        emergency_count = 0
        step_count = 0
        
        # Run simulation for 100 steps
        for step in range(100):
            traci.simulationStep()
            step_count += 1
            
            # Get current vehicle count
            vehicle_ids = traci.vehicle.getIDList()
            current_vehicles = len(vehicle_ids)
            total_vehicles += current_vehicles
            max_vehicles = max(max_vehicles, current_vehicles)
            
            # Count emergency vehicles
            for veh_id in vehicle_ids:
                vtype = traci.vehicle.getTypeID(veh_id)
                if vtype == 'ambulance':
                    emergency_count += 1
            
            # Get waiting vehicles at each traffic light
            step_waiting = 0
            for tl_id in tl_ids:
                controlled_lanes = traci.trafficlight.getControlledLanes(tl_id)
                for lane in set(controlled_lanes):  # Unique lanes
                    waiting = traci.lane.getLastStepHaltingNumber(lane)
                    step_waiting += waiting
            
            total_waiting += step_waiting
            
            # Print status every 20 steps
            if step % 20 == 0:
                print(f"   Step {step:3d}: {current_vehicles:3d} vehicles, "
                      f"{step_waiting:3d} waiting")
        
        # Final statistics
        print("\n" + "=" * 70)
        print("Simulation Statistics (100 steps)")
        print("=" * 70)
        print(f"   • Total steps: {step_count}")
        print(f"   • Average vehicles: {total_vehicles / step_count:.1f}")
        print(f"   • Max vehicles: {max_vehicles}")
        print(f"   • Emergency vehicles seen: {emergency_count}")
        print(f"   • Average waiting: {total_waiting / step_count:.1f}")
        
        # Traffic light states
        print(f"\n🚦 Traffic Light States (final):")
        for tl_id in tl_ids:
            phase = traci.trafficlight.getPhase(tl_id)
            program = traci.trafficlight.getProgram(tl_id)
            print(f"   • {tl_id}: Phase {phase}, Program '{program}'")
        
        print("\n✅ Simulation completed successfully!")
        
    except Exception as e:
        print(f"\n❌ Error during simulation: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    finally:
        # Close TraCI connection
        if traci.isLoaded():
            traci.close()
            print("\n🔌 TraCI connection closed")
    
    return 0

def main():
    """Main entry point."""
    return run_simulation()

if __name__ == "__main__":
    sys.exit(main())
