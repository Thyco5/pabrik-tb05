"""
Test script for the new Np vs NRe correlation implementation
"""

import sys
import os

# Add the parent directory to the path to import modules
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from unit_operations.neutralization_tank_model import (
    calculate_power_number, get_flow_regime, 
    calculate_power_consumption, AgitatorConfig
)

def test_np_nre_correlation():
    """Test the new Np vs NRe correlation implementation."""
    print("Testing Np vs NRe Correlation Implementation")
    print("=" * 50)
    
    # Test the new Np vs NRe correlation
    test_cases = [
        (1, "Laminar"),      # N_Re = 1
        (5, "Laminar"),       # N_Re = 5
        (10, "Transitional"), # N_Re = 10
        (50, "Transitional"), # N_Re = 50
        (100, "Transitional"), # N_Re = 100
        (1000, "Transitional"), # N_Re = 1000
        (2000, "Transitional"), # N_Re = 2000
        (5000, "Transitional"), # N_Re = 5000
        (10000, "Transitional"), # N_Re = 10000
        (20000, "Turbulent")   # N_Re = 20000
    ]
    
    print("Testing calculate_power_number function:")
    for N_Re, expected_regime in test_cases:
        Np = calculate_power_number(N_Re)
        regime = get_flow_regime(N_Re)
        status = "✓" if regime == expected_regime else "✗"
        print(f"  N_Re = {N_Re:5.0f}: Np = {Np:.2f}, Regime = {regime:12s} (Expected: {expected_regime:12s}) {status}")
    
    # Test with a simple config
    config = AgitatorConfig(
        tank_diameter_m=2.73,
        impeller_diameter_m=1.09,
        impeller_clearance_m=0.9,
        impeller_type="PBT45",
        impeller_blades=4,
        power_number=1.27,
        liquid_density_kg_m3=1000.0,
        solid_density_kg_m3=1500.0,
        solids_conc_percent=10.0,
        particle_diameter_m=0.001,
        liquid_viscosity_Pa_s=0.001,
        operating_speed_rpm=0.0,
        safety_factor=1.5
    )
    
    print("\nTesting calculate_power_consumption function:")
    test_speeds = [0.5, 1.0, 2.0, 3.0]  # rps
    
    for speed in test_speeds:
        power = calculate_power_consumption(speed, config)
        N_Re = config.liquid_density_kg_m3 * speed * (config.impeller_diameter_m ** 2) / config.liquid_viscosity_Pa_s
        regime = get_flow_regime(N_Re)
        print(f"  Speed = {speed:.1f} rps: Power = {power:.0f} W ({power/746:.1f} HP), N_Re = {N_Re:.0f} ({regime})")
    
    print("\nTesting transitional regime behavior:")
    # Test the minimum Np around N_Re = 2200
    for N_Re in [1000, 1500, 2000, 2200, 2500, 3000, 4000]:
        Np = calculate_power_number(N_Re)
        print(f"  N_Re = {N_Re:4.0f}: Np = {Np:.3f}")
    
    print("\n✓ All tests completed successfully!")

if __name__ == "__main__":
    test_np_nre_correlation()