#!/usr/bin/env python3
"""
Validation script for SUMO network files for ITO Delhi area.
Validates network (.net.xml) and route (.rou.xml) files.
"""

import xml.etree.ElementTree as ET
import sys
import os
from pathlib import Path

def validate_xml_file(filepath):
    """Validate if file is valid XML and can be parsed."""
    try:
        tree = ET.parse(filepath)
        return tree, None
    except ET.ParseError as e:
        return None, f"XML Parse Error: {e}"
    except FileNotFoundError:
        return None, f"File not found: {filepath}"
    except Exception as e:
        return None, f"Error reading file: {e}"

def validate_network_file(filepath):
    """Validate SUMO network file (.net.xml)."""
    print(f"\n{'='*70}")
    print(f"Validating Network File: {filepath}")
    print(f"{'='*70}")
    
    tree, error = validate_xml_file(filepath)
    if error:
        print(f"❌ FAILED: {error}")
        return False
    
    root = tree.getroot()
    
    # Check root element
    if root.tag != 'net':
        print(f"❌ FAILED: Root element should be 'net', found '{root.tag}'")
        return False
    
    print(f"✓ Valid XML structure")
    print(f"✓ Root element: {root.tag}")
    print(f"✓ Network version: {root.get('version', 'N/A')}")
    
    # Count elements
    edges = root.findall('.//edge')
    junctions = root.findall('.//junction')
    connections = root.findall('.//connection')
    tl_logics = root.findall('.//tlLogic')
    
    # Filter out internal edges
    regular_edges = [e for e in edges if not e.get('id', '').startswith(':')]
    internal_edges = [e for e in edges if e.get('id', '').startswith(':')]
    
    # Count traffic light junctions
    tl_junctions = [j for j in junctions if j.get('type') == 'traffic_light']
    
    print(f"\n📊 Network Statistics:")
    print(f"   • Total Edges: {len(edges)}")
    print(f"     - Regular Edges: {len(regular_edges)}")
    print(f"     - Internal Edges: {len(internal_edges)}")
    print(f"   • Total Junctions: {len(junctions)}")
    print(f"     - Traffic Light Junctions: {len(tl_junctions)}")
    print(f"   • Connections: {len(connections)}")
    print(f"   • Traffic Light Programs: {len(tl_logics)}")
    
    # Validate traffic lights
    print(f"\n🚦 Traffic Light Junctions:")
    for tl in tl_junctions:
        tl_id = tl.get('id')
        tl_programs = [t for t in tl_logics if t.get('id') == tl_id]
        print(f"   • {tl_id}: {len(tl_programs)} program(s)")
    
    # Check for required elements
    issues = []
    if len(regular_edges) < 10:
        issues.append("Warning: Very few edges in network")
    if len(tl_junctions) < 3:
        issues.append("Warning: Less than 3 traffic light junctions")
    
    if issues:
        print(f"\n⚠️  Warnings:")
        for issue in issues:
            print(f"   • {issue}")
    
    print(f"\n✓ Network file validation PASSED")
    return True

def validate_route_file(filepath):
    """Validate SUMO route file (.rou.xml)."""
    print(f"\n{'='*70}")
    print(f"Validating Route File: {filepath}")
    print(f"{'='*70}")
    
    tree, error = validate_xml_file(filepath)
    if error:
        print(f"❌ FAILED: {error}")
        return False
    
    root = tree.getroot()
    
    # Check root element
    if root.tag != 'routes':
        print(f"❌ FAILED: Root element should be 'routes', found '{root.tag}'")
        return False
    
    print(f"✓ Valid XML structure")
    print(f"✓ Root element: {root.tag}")
    
    # Count elements
    vtypes = root.findall('.//vType')
    routes = root.findall('.//route')
    flows = root.findall('.//flow')
    trips = root.findall('.//trip')
    vehicles = root.findall('.//vehicle')
    
    print(f"\n📊 Route File Statistics:")
    print(f"   • Vehicle Types: {len(vtypes)}")
    print(f"   • Routes: {len(routes)}")
    print(f"   • Flows: {len(flows)}")
    print(f"   • Trips: {len(trips)}")
    print(f"   • Individual Vehicles: {len(vehicles)}")
    
    # Analyze vehicle types
    print(f"\n🚗 Vehicle Types:")
    vtype_stats = {}
    for vtype in vtypes:
        vtype_id = vtype.get('id')
        vtype_class = vtype.get('vClass', 'passenger')
        max_speed = vtype.get('maxSpeed', 'N/A')
        length = vtype.get('length', 'N/A')
        
        print(f"   • {vtype_id}:")
        print(f"     - Class: {vtype_class}")
        print(f"     - Max Speed: {max_speed} m/s")
        print(f"     - Length: {length} m")
        
        vtype_stats[vtype_id] = {
            'flows': 0,
            'vehicles': 0
        }
    
    # Count flows per vehicle type
    for flow in flows:
        vtype = flow.get('type')
        if vtype in vtype_stats:
            vtype_stats[vtype]['flows'] += 1
    
    for vehicle in vehicles:
        vtype = vehicle.get('type')
        if vtype in vtype_stats:
            vtype_stats[vtype]['vehicles'] += 1
    
    print(f"\n📈 Traffic Distribution:")
    total_flows = sum(stats['flows'] for stats in vtype_stats.values())
    for vtype_id, stats in vtype_stats.items():
        if total_flows > 0:
            percentage = (stats['flows'] / total_flows) * 100
            print(f"   • {vtype_id}: {stats['flows']} flows ({percentage:.1f}%)")
    
    # Check for emergency vehicles
    emergency_vtypes = [v for v in vtypes if v.get('vClass') == 'emergency']
    if emergency_vtypes:
        print(f"\n🚑 Emergency Vehicles Configured:")
        for ev in emergency_vtypes:
            print(f"   • {ev.get('id')}")
    
    # Validate minimum requirements
    issues = []
    if len(vtypes) < 3:
        issues.append("Warning: Less than 3 vehicle types defined")
    if len(routes) + len(flows) + len(trips) == 0:
        issues.append("Error: No traffic demand defined (no routes, flows, or trips)")
    if not emergency_vtypes:
        issues.append("Warning: No emergency vehicles defined")
    
    if issues:
        print(f"\n⚠️  Issues:")
        for issue in issues:
            print(f"   • {issue}")
            if issue.startswith("Error"):
                return False
    
    print(f"\n✓ Route file validation PASSED")
    return True

def main():
    """Main validation function."""
    script_dir = Path(__file__).parent
    
    # File paths
    network_file = script_dir / "ito_delhi.net.xml"
    route_file = script_dir / "ito_delhi.rou.xml"
    config_file = script_dir / "ito_delhi.sumocfg"
    
    print("╔" + "═"*68 + "╗")
    print("║" + " "*15 + "SUMO Network Validation Tool" + " "*25 + "║")
    print("║" + " "*17 + "ITO Delhi Network" + " "*29 + "║")
    print("╚" + "═"*68 + "╝")
    
    results = []
    
    # Validate network file
    if network_file.exists():
        results.append(validate_network_file(network_file))
    else:
        print(f"\n❌ Network file not found: {network_file}")
        results.append(False)
    
    # Validate route file
    if route_file.exists():
        results.append(validate_route_file(route_file))
    else:
        print(f"\n❌ Route file not found: {route_file}")
        results.append(False)
    
    # Check config file exists
    print(f"\n{'='*70}")
    print(f"Checking Configuration File: {config_file}")
    print(f"{'='*70}")
    if config_file.exists():
        tree, error = validate_xml_file(config_file)
        if error:
            print(f"❌ FAILED: {error}")
            results.append(False)
        else:
            print(f"✓ Configuration file exists and is valid XML")
            results.append(True)
    else:
        print(f"❌ Configuration file not found: {config_file}")
        results.append(False)
    
    # Final summary
    print(f"\n{'='*70}")
    print(f"VALIDATION SUMMARY")
    print(f"{'='*70}")
    
    passed = sum(results)
    total = len(results)
    
    print(f"Tests Passed: {passed}/{total}")
    
    if all(results):
        print(f"\n✅ ALL VALIDATIONS PASSED!")
        print(f"\nThe SUMO network is ready for simulation.")
        print(f"\nTo run the simulation:")
        print(f"  sumo-gui -c {config_file.name}")
        print(f"  # or")
        print(f"  sumo -c {config_file.name}")
        return 0
    else:
        print(f"\n❌ VALIDATION FAILED")
        print(f"\nPlease fix the errors above before running the simulation.")
        return 1

if __name__ == "__main__":
    sys.exit(main())
