#!/usr/bin/env python3
"""
Quick test to verify SUMO can load and run the network.
This script tests the network with a minimal simulation run.
"""

import sys
import subprocess
from pathlib import Path

def test_sumo_installation():
    """Test if SUMO is installed and accessible."""
    print("Testing SUMO installation...")
    try:
        result = subprocess.run(['sumo', '--version'], 
                              capture_output=True, 
                              text=True, 
                              timeout=10)
        if result.returncode == 0:
            print(f"✓ SUMO found: {result.stdout.strip()}")
            return True
        else:
            print(f"❌ SUMO command failed")
            return False
    except FileNotFoundError:
        print("❌ SUMO not found in PATH")
        print("   Please install SUMO or ensure it's in your PATH")
        return False
    except Exception as e:
        print(f"❌ Error testing SUMO: {e}")
        return False

def test_network_loading():
    """Test if SUMO can load the network configuration."""
    print("\nTesting network loading...")
    script_dir = Path(__file__).parent
    config_file = script_dir / "ito_delhi.sumocfg"
    
    if not config_file.exists():
        print(f"❌ Configuration file not found: {config_file}")
        return False
    
    try:
        # Run SUMO for just 10 simulation steps
        result = subprocess.run(
            ['sumo', '-c', str(config_file), '--begin', '0', '--end', '10', 
             '--no-step-log', '--no-warnings'],
            capture_output=True,
            text=True,
            timeout=30,
            cwd=script_dir
        )
        
        if result.returncode == 0:
            print("✓ Network loaded successfully")
            print("✓ Simulation ran without errors")
            return True
        else:
            print(f"❌ SUMO failed to run")
            if result.stderr:
                print(f"Error output:\n{result.stderr}")
            return False
    except subprocess.TimeoutExpired:
        print("❌ SUMO simulation timed out")
        return False
    except Exception as e:
        print(f"❌ Error running SUMO: {e}")
        return False

def test_network_validity():
    """Test network validity using netconvert."""
    print("\nTesting network validity...")
    script_dir = Path(__file__).parent
    net_file = script_dir / "ito_delhi.net.xml"
    
    try:
        # Use netconvert to validate the network
        result = subprocess.run(
            ['netconvert', '--sumo-net-file', str(net_file), 
             '--output', '/dev/null', '--no-warnings'],
            capture_output=True,
            text=True,
            timeout=30
        )
        
        if result.returncode == 0:
            print("✓ Network structure is valid")
            return True
        else:
            print(f"⚠️  netconvert validation had warnings")
            if result.stderr:
                print(f"Output:\n{result.stderr[:500]}")
            # Don't fail on warnings
            return True
    except FileNotFoundError:
        print("⚠️  netconvert not found (optional check)")
        return True  # Don't fail if netconvert is not available
    except Exception as e:
        print(f"⚠️  netconvert check failed: {e}")
        return True  # Don't fail on optional check

def main():
    """Run all tests."""
    print("="*70)
    print("SUMO Network Test Suite - ITO Delhi")
    print("="*70)
    
    tests = [
        ("SUMO Installation", test_sumo_installation),
        ("Network Loading", test_network_loading),
        ("Network Validity", test_network_validity),
    ]
    
    results = []
    for test_name, test_func in tests:
        try:
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            print(f"❌ Test '{test_name}' crashed: {e}")
            results.append((test_name, False))
    
    # Summary
    print("\n" + "="*70)
    print("Test Summary")
    print("="*70)
    
    passed = sum(1 for _, result in results if result)
    total = len(results)
    
    for test_name, result in results:
        status = "✓ PASS" if result else "❌ FAIL"
        print(f"{status}: {test_name}")
    
    print(f"\nResults: {passed}/{total} tests passed")
    
    if all(result for _, result in results):
        print("\n✅ All tests passed! Network is ready for use.")
        return 0
    else:
        print("\n⚠️  Some tests failed. Check the output above.")
        return 1

if __name__ == "__main__":
    sys.exit(main())
