"""
Debug version of the Multi-Effect Evaporator Model with additional logging
"""

# Copy all the imports from your evaporator_model.py
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any
import numpy as np
import warnings

# Try to import CoolProp, fallback to existing functions if not available
try:
    import CoolProp.CoolProp as CP
    COOLPROP_AVAILABLE = True
except ImportError:
    COOLPROP_AVAILABLE = False
    warnings.warn("CoolProp not available. Using fallback steam property functions.")

# Import scipy for numerical solving
try:
    from scipy.optimize import fsolve
    Fsolve_AVAILABLE = True
except ImportError:
    Fsolve_AVAILABLE = False
    warnings.warn("scipy.optimize.fsolve not available. Using fallback solver.")

# Copy ALL the classes and functions from your evaporator_model.py
# (SugarSolutionStream, EvaporatorConfig, get_steam_properties, etc.)
# ... [paste all the code from evaporator_model.py here] ...

def debug_evaporator_model(feed_stream, config=None):
    """
    Debug version of the evaporator model with detailed logging.
    """
    if config is None:
        config = EvaporatorConfig()
    
    print("=" * 60)
    print("DEBUG: EVAPORATOR MODEL")
    print("=" * 60)
    print(f"Number of effects: {config.num_effects}")
    print(f"Steam temp: {config.steam_temp_K - 273.15:.1f}°C")
    print(f"Condenser temp: {config.condenser_temp_K - 273.15:.1f}°C")
    print(f"Target concentration: {config.target_concentration_wt_percent}%")
    print(f"Feed concentration: {feed_stream.concentration_wt_percent}%")
    print(f"Feed flow: {feed_stream.mass_flow_kg_s} kg/s")
    
    # Check if CoolProp is available
    print(f"CoolProp available: {COOLPROP_AVAILABLE}")
    
    # Initialize temperature distribution
    if config.temp_distribution_method == "equal_dt":
        total_delta_T = config.steam_temp_K - config.condenser_temp_K
        delta_T_per_effect = total_delta_T / config.num_effects
        temperatures = [config.steam_temp_K - i * delta_T_per_effect 
                       for i in range(config.num_effects)]
    else:  # equal_area
        total_delta_T = config.steam_temp_K - config.condenser_temp_K
        inv_U_sum = sum(1/U for U in config.overall_heat_transfer_coeffs[:config.num_effects])
        delta_Ts = [total_delta_T * (1/config.overall_heat_transfer_coeffs[i]) / inv_U_sum 
                   for i in range(config.num_effects)]
        
        temperatures = [config.steam_temp_K]
        for i in range(1, config.num_effects):
            temperatures.append(temperatures[i-1] - delta_Ts[i])
    
    print(f"\nInitial temperature distribution (°C): {[t - 273.15 for t in temperatures]}")
    
    # Iterative solution with detailed logging
    for iteration in range(config.max_iterations):
        print(f"\n--- Iteration {iteration+1} ---")
        
        # Solve mass and energy balances
        flow_data = solve_mass_energy_balances(config, feed_stream, temperatures)
        
        print(f"Liquid flows (kg/s): {flow_data['L']}")
        print(f"Vapor flows (kg/s): {flow_data['V']}")
        print(f"Concentrations (%): {flow_data['x']}")
        
        # Calculate required areas
        areas, U_values = calculate_required_areas(config, temperatures, flow_data)
        
        print(f"Areas (m²): {areas}")
        print(f"U values (W/m²·K): {U_values}")
        
        # Check for convergence
        if check_convergence(areas, config.area_tolerance):
            print(f"Converged after {iteration+1} iterations.")
            break
        
        # Adjust temperatures
        new_temperatures = adjust_temperatures(config, temperatures, areas, U_values)
        print(f"New temperature distribution (°C): {[t - 273.15 for t in new_temperatures]}")
        
        # Check if temperatures are physically realistic
        temp_diffs = [new_temperatures[i] - new_temperatures[i+1] for i in range(len(new_temperatures)-1)]
        print(f"Temperature differences between effects (K): {temp_diffs}")
        
        temperatures = new_temperatures
    
    return design_multi_effect_evaporator(feed_stream, config)

# Test the HTC calculation specifically
def debug_htc_calculation():
    """
    Debug the HTC calculation to understand why it's not changing with concentration.
    """
    print("=" * 60)
    print("DEBUG: HTC CALCULATION")
    print("=" * 60)
    
    T_steam = 373.15  # 100°C
    T_boiling = 363.15  # 90°C
    pressure_Pa = 101325
    
    for conc in [5.0, 30.0]:
        print(f"\nTesting concentration: {conc}%")
        
        # Get solution properties
        solution_props = calculate_sugar_solution_properties(conc, T_boiling)
        print(f"Solution properties:")
        print(f"  Density: {solution_props['density']} kg/m³")
        print(f"  Viscosity: {solution_props['viscosity']} Pa·s")
        print(f"  Specific heat: {solution_props['cp']} J/kg·K")
        print(f"  Thermal conductivity: {solution_props['thermal_conductivity']} W/m·K")
        
        # Calculate HTC
        U, T_wall = calculate_boiling_heat_transfer_coefficient(
            T_steam, T_boiling, pressure_Pa, conc
        )
        
        print(f"Overall HTC: {U} W/m²·K")
        print(f"Wall temperature: {T_wall - 273.15:.1f}°C")

# Run the debug functions
if __name__ == "__main__":
    # Debug HTC calculation
    debug_htc_calculation()
    
    # Debug the main model
    feed = SugarSolutionStream(
        stream_id="d-allulose_feed",
        location="evaporator_inlet",
        mass_flow_kg_s=5.0,
        temperature_K=298.15,
        pressure_Pa=101325,
        composition={
            "d-allulose": 0.15,
            "water": 0.85
        },
        phase="liquid",
        concentration_wt_percent=15.0
    )
    
    config = EvaporatorConfig(
        num_effects=4,
        steam_temp_K=423.15,
        condenser_temp_K=323.15,
        target_concentration_wt_percent=70.0,
        temp_distribution_method="equal_area"
    )
    
    debug_evaporator_model(feed, config)