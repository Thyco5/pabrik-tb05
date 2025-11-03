"""
Debug tests for the Multi-Effect Evaporator Model
"""

# Copy the imports
import pytest
import numpy as np
import warnings

# Import the evaporator model
try:
    from unit_operations.evaporator_model import (
        SugarSolutionStream, 
        EvaporatorConfig,
        design_multi_effect_evaporator,
        calculate_sugar_solution_properties,
        calculate_boiling_heat_transfer_coefficient,
        mass_energy_balance_residuals,
        validate_config
    )
except ImportError:
    import sys
    import os
    sys.path.append(os.path.join(os.path.dirname(__file__), 'unit_operations'))
    from evaporator_model import (
        SugarSolutionStream, 
        EvaporatorConfig,
        design_multi_effect_evaporator,
        calculate_sugar_solution_properties,
        calculate_boiling_heat_transfer_coefficient,
        mass_energy_balance_residuals,
        validate_config
    )

def run_debug_tests():
    """Run debug tests to identify issues."""
    print("=" * 60)
    print("RUNNING DEBUG TESTS")
    print("=" * 60)
    
    # Test 1: HTC calculation
    print("\n1. Testing HTC calculation with different concentrations:")
    for conc in [5.0, 10.0, 20.0, 30.0]:
        U, _ = calculate_boiling_heat_transfer_coefficient(373.15, 363.15, 101325, conc)
        print(f"  Concentration {conc}%: HTC = {U:.2f} W/m²·K")
    
    # Test 2: Temperature profile
    print("\n2. Testing temperature profile:")
    feed = SugarSolutionStream(
        stream_id="test",
        location="test",
        mass_flow_kg_s=5.0,
        temperature_K=298.15,
        pressure_Pa=101325,
        composition={},
        concentration_wt_percent=15.0
    )
    
    config = EvaporatorConfig(
        num_effects=4,
        steam_temp_K=423.15,
        condenser_temp_K=323.15,
        target_concentration_wt_percent=70.0
    )
    
    result = design_multi_effect_evaporator(feed, config)
    
    print("  Temperature profile (°C):")
    for i, cond in enumerate(result['operating_conditions']):
        print(f"    Effect {i+1}: {cond['temperature_C']:.2f} (boiling: {cond['boiling_temperature_C']:.2f})")
    
    print("  Pressure profile (kPa):")
    for i, cond in enumerate(result['operating_conditions']):
        print(f"    Effect {i+1}: {cond['pressure_kPa']:.2f}")
    
    # Test 3: Check for convergence issues
    print("\n3. Testing convergence with different number of effects:")
    for num_effects in [2, 3, 4, 5]:
        config_test = EvaporatorConfig(
            num_effects=num_effects,
            steam_temp_K=423.15,
            condenser_temp_K=323.15,
            target_concentration_wt_percent=70.0
        )
        
        try:
            result_test = design_multi_effect_evaporator(feed, config_test)
            print(f"  {num_effects} effects: Converged = {result_test['converged']}, Iterations = {result_test['iterations']}")
        except Exception as e:
            print(f"  {num_effects} effects: Failed with error: {e}")

if __name__ == "__main__":
    run_debug_tests()