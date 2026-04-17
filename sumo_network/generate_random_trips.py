#!/usr/bin/env python3
"""
Random Trip Generator for ITO Delhi Network
Generates random traffic demand using SUMO's randomTrips.py functionality.
"""

import subprocess
import sys
from pathlib import Path
import argparse

def generate_random_trips(network_file, output_file, num_vehicles=1000, 
                         begin=0, end=3600, vehicle_types=None, seed=42):
    """
    Generate random trips using SUMO's randomTrips.py
    
    Args:
        network_file: Path to .net.xml file
        output_file: Path to output route file
        num_vehicles: Number of vehicles to generate
        begin: Start time
        end: End time
        vehicle_types: List of vehicle types with probabilities
        seed: Random seed for reproducibility
    """
    
    print(f"Generating {num_vehicles} random trips...")
    print(f"Time range: {begin} - {end} seconds")
    
    # Base command
    cmd = [
        'python3',
        '-c',
        'from sumolib import randomTrips; randomTrips.main()',
        '-n', str(network_file),
        '-o', str(output_file),
        '--begin', str(begin),
        '--end', str(end),
        '--period', str((end - begin) / num_vehicles),
        '--seed', str(seed),
        '--random',
        '--fringe-factor', '10',  # Prefer boundary edges
        '--validate'
    ]
    
    # Add vehicle types if specified
    if vehicle_types:
        vtype_dist = ','.join(vehicle_types)
        cmd.extend(['--vehicle-class', 'passenger,emergency'])
        cmd.extend(['--trip-attributes', f'type="{vtype_dist}"'])
    
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        
        if result.returncode == 0:
            print(f"✓ Successfully generated trips: {output_file}")
            return True
        else:
            print(f"❌ Failed to generate trips")
            if result.stderr:
                print(f"Error: {result.stderr}")
            return False
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

def main():
    parser = argparse.ArgumentParser(
        description='Generate random trips for ITO Delhi network'
    )
    parser.add_argument(
        '--vehicles', '-n',
        type=int,
        default=1000,
        help='Number of vehicles (default: 1000)'
    )
    parser.add_argument(
        '--begin', '-b',
        type=int,
        default=0,
        help='Start time in seconds (default: 0)'
    )
    parser.add_argument(
        '--end', '-e',
        type=int,
        default=3600,
        help='End time in seconds (default: 3600)'
    )
    parser.add_argument(
        '--output', '-o',
        type=str,
        default='random_trips.rou.xml',
        help='Output route file (default: random_trips.rou.xml)'
    )
    parser.add_argument(
        '--seed', '-s',
        type=int,
        default=42,
        help='Random seed (default: 42)'
    )
    
    args = parser.parse_args()
    
    # File paths
    script_dir = Path(__file__).parent
    network_file = script_dir / 'ito_delhi.net.xml'
    output_file = script_dir / args.output
    
    if not network_file.exists():
        print(f"❌ Network file not found: {network_file}")
        return 1
    
    # Generate trips
    success = generate_random_trips(
        network_file=network_file,
        output_file=output_file,
        num_vehicles=args.vehicles,
        begin=args.begin,
        end=args.end,
        seed=args.seed
    )
    
    if success:
        print(f"\n✅ Random trips generated successfully!")
        print(f"\nTo use these trips, update your .sumocfg file:")
        print(f"  <route-files value=\"{args.output}\"/>")
        print(f"\nOr run directly:")
        print(f"  sumo -n ito_delhi.net.xml -r {args.output}")
        return 0
    else:
        return 1

if __name__ == '__main__':
    sys.exit(main())
