# vessel_jacket_model.py

"""
Vessel Jacket Model for D-Allulose Plant Simulation

This module implements heat transfer calculations for an agitated vessel with a jacket,
including process-side and utility-side heat transfer coefficients, overall heat transfer
coefficient, and iterative design to achieve target utility velocity.

References:
- Al-Bayati, Agitated Vessel Heat Transfer Lecture Notes
- Dostal et al., "Measurement of heat transfer coefficients in an agitated vessel with tube baffles"
- Carpenter, K.J., "Agitated Vessel Heat Transfer"
"""

from dataclasses import dataclass
from typing import Dict, Any, Optional
import math
import warnings
from process_blocks.stream import Stream
from physical_properties.physical_properties import (
    get_corn_stover_cp, get_corn_stover_k, get_corn_stover_bulk_density,
    get_air_cp, get_air_k, get_air_mu, get_air_density, get_air_pr,
    get_water_cp, get_slurry_cp
)

# Try to import CoolProp for steam properties
try:
    import CoolProp.CoolProp as CP
    COOLPROP_AVAILABLE = True
except ImportError:
    COOLPROP_AVAILABLE = False
    warnings.warn("CoolProp not available. Using simplified steam properties.")


@dataclass
class VesselJacketConfig:
    """Configuration parameters for vessel jacket design."""
    vessel_diameter_m: float  # Vessel diameter
    vessel_height_m: float  # Vessel height
    impeller_diameter_m: float  # Impeller diameter
    impeller_speed_rpm: float  # Impeller speed in RPM
    jacket_type: str  # 'conventional', 'half_pipe', 'internal_coil', 'dimpled'
    utility_pressure_barg: float  # Utility pressure in barg
    target_utility_velocity_min: float = 1.0  # Target minimum utility velocity in m/s
    target_utility_velocity_max: float = 1.5  # Target maximum utility velocity in m/s
    jacket_width_m: float = 0.05  # Jacket width for conventional jacket
    number_of_baffles: int = 4  # Number of baffles in the vessel
    baffle_width_m: float = 0.0  # Width of baffles (0 for default)


def get_steam_properties(pressure_barg: float) -> Dict[str, float]:
    """
    Get steam properties at specified pressure.
    
    Args:
        pressure_barg: Steam pressure in barg
        
    Returns:
        Dictionary with steam properties:
        - temperature_K: Saturation temperature in K
        - density_kg_m3: Density in kg/m³
        - viscosity_Pa_s: Dynamic viscosity in Pa·s
        - thermal_conductivity_W_mK: Thermal conductivity in W/(m·K)
        - cp_J_kgK: Specific heat capacity in J/(kg·K)
        - prandtl: Prandtl number (dimensionless)
    """
    if COOLPROP_AVAILABLE:
        try:
            # Convert to absolute pressure in Pa
            pressure_Pa = (pressure_barg + 1.01325) * 1e5
            
            # Get saturation temperature
            temperature_K = CP.PropsSI('T', 'P', pressure_Pa, 'Q', 0, 'Water')
            
            # Get properties at saturation
            density_kg_m3 = CP.PropsSI('D', 'P', pressure_Pa, 'Q', 0, 'Water')
            viscosity_Pa_s = CP.PropsSI('V', 'P', pressure_Pa, 'Q', 0, 'Water')
            thermal_conductivity_W_mK = CP.PropsSI('L', 'P', pressure_Pa, 'Q', 0, 'Water')
            cp_J_kgK = CP.PropsSI('C', 'P', pressure_Pa, 'Q', 0, 'Water')
            prandtl = cp_J_kgK * viscosity_Pa_s / thermal_conductivity_W_mK
            
            return {
                'temperature_K': temperature_K,
                'density_kg_m3': density_kg_m3,
                'viscosity_Pa_s': viscosity_Pa_s,
                'thermal_conductivity_W_mK': thermal_conductivity_W_mK,
                'cp_J_kgK': cp_J_kgK,
                'prandtl': prandtl
            }
        except Exception as e:
            warnings.warn(f"Error getting steam properties from CoolProp: {e}. Using simplified properties.")
    
    # Fallback to simplified properties using dictionary lookup for common pressures
    steam_properties_table = {
        1.0: {  # 1 barg
            'temperature_K': 393.15,  # 120°C
            'density_kg_m3': 1.12,
            'viscosity_Pa_s': 1.3e-5,
            'thermal_conductivity_W_mK': 0.025,
            'cp_J_kgK': 2100.0,
            'prandtl': 1.09
        },
        3.0: {  # 3 barg
            'temperature_K': 416.0,  # 143°C
            'density_kg_m3': 2.0,
            'viscosity_Pa_s': 1.4e-5,
            'thermal_conductivity_W_mK': 0.028,
            'cp_J_kgK': 2200.0,
            'prandtl': 1.10
        },
        5.0: {  # 5 barg
            'temperature_K': 432.0,  # 159°C
            'density_kg_m3': 2.6,
            'viscosity_Pa_s': 1.5e-5,
            'thermal_conductivity_W_mK': 0.030,
            'cp_J_kgK': 2250.0,
            'prandtl': 1.12
        }
    }
    
    # Find the closest pressure in the table
    closest_pressure = min(steam_properties_table.keys(), 
                          key=lambda x: abs(x - pressure_barg))
    
    # If the requested pressure is far from table values, interpolate
    if abs(pressure_barg - closest_pressure) > 1.0:
        warnings.warn(f"Steam properties for {pressure_barg} barg not in table. Using {closest_pressure} barg values.")
    
    return steam_properties_table.get(closest_pressure, steam_properties_table[3.0])


def calculate_process_side_htc(stream: Stream, config: VesselJacketConfig, 
                              wall_temperature_K: Optional[float] = None) -> float:
    """
    Calculate the process-side heat transfer coefficient using Nusselt number correlation.
    
    Args:
        stream: Process stream
        config: Vessel jacket configuration
        wall_temperature_K: Wall temperature in K (for viscosity correction)
        
    Returns:
        Process-side heat transfer coefficient in W/(m²·K)
    """
    # Get process fluid properties
    # For slurry, use weighted properties based on solids content
    solids_fraction = stream.composition.get('solids', 0.1)  # Default to 10% solids
    cp_slurry_J_kgK = get_slurry_cp(solids_fraction)
    
    # Use water properties for other properties as approximation
    # In a real implementation, these would be more sophisticated
    k_process_W_mK = 0.6  # Approximate for water-based slurry
    # Improved slurry viscosity approximation (higher than water)
    mu_process_Pa_s = 0.01 + 0.05 * solids_fraction  # Range from 0.01 to 0.06 Pa·s
    rho_process_kg_m3 = stream.bulk_density_kg_m3
    
    # Calculate viscosity correction factor
    if wall_temperature_K is not None:
        # Simplified viscosity correction - in reality would calculate viscosity at wall temp
        mu_wall_Pa_s = mu_process_Pa_s * 0.8  # Approximate reduction at higher temp
        viscosity_correction = (mu_process_Pa_s / mu_wall_Pa_s) ** 0.14
    else:
        viscosity_correction = 1.0
    
    # Calculate Reynolds number
    impeller_diameter_m = config.impeller_diameter_m
    impeller_speed_rps = config.impeller_speed_rpm / 60.0
    Re = rho_process_kg_m3 * impeller_diameter_m**2 * impeller_speed_rps / mu_process_Pa_s
    
    # Calculate Prandtl number
    Pr = cp_slurry_J_kgK * mu_process_Pa_s / k_process_W_mK
    
    # Calculate Nusselt number using the validated correlation
    # N_Nu = 0.56 * (N_Re)^0.67 * (N_Pr)^(1/3) * (μ/μ_w)^0.14
    Nu = 0.56 * (Re ** 0.67) * (Pr ** (1/3)) * viscosity_correction
    
    # Calculate heat transfer coefficient using vessel diameter as characteristic length
    h_process_W_m2K = Nu * k_process_W_mK / config.vessel_diameter_m
    
    return h_process_W_m2K


def calculate_utility_side_htc(utility_velocity_m_s: float, config: VesselJacketConfig, 
                              utility_properties: Dict[str, float]) -> float:
    """
    Calculate the utility-side heat transfer coefficient.
    
    Args:
        utility_velocity_m_s: Utility fluid velocity in m/s
        config: Vessel jacket configuration
        utility_properties: Dictionary with utility fluid properties
        
    Returns:
        Utility-side heat transfer coefficient in W/(m²·K)
    """
    # Get utility properties
    k_utility_W_mK = utility_properties['thermal_conductivity_W_mK']
    mu_utility_Pa_s = utility_properties['viscosity_Pa_s']
    rho_utility_kg_m3 = utility_properties['density_kg_m3']
    cp_utility_J_kgK = utility_properties['cp_J_kgK']
    Pr_utility = utility_properties['prandtl']
    
    # Calculate hydraulic diameter for the jacket
    if config.jacket_type == 'conventional':
        # For a conventional jacket, use the equivalent diameter
        vessel_diameter_m = config.vessel_diameter_m
        jacket_width_m = config.jacket_width_m
        outer_diameter_m = vessel_diameter_m + 2 * jacket_width_m
        
        # Hydraulic diameter for annular space
        D_h = outer_diameter_m - vessel_diameter_m
    else:
        # For other jacket types, use simplified approach
        D_h = 0.05  # Approximate hydraulic diameter in meters
    
    # Calculate Reynolds number
    Re_utility = rho_utility_kg_m3 * utility_velocity_m_s * D_h / mu_utility_Pa_s
    
    # Calculate Nusselt number using Dittus-Boelter equation for turbulent flow
    if Re_utility > 10000:  # Turbulent flow
        Nu_utility = 0.023 * (Re_utility ** 0.8) * (Pr_utility ** 0.4)
    else:  # Laminar flow
        Nu_utility = 3.66  # Constant for laminar flow in annulus
    
    # Calculate heat transfer coefficient
    h_utility_W_m2K = Nu_utility * k_utility_W_mK / D_h
    
    return h_utility_W_m2K


def calculate_overall_htc(h_process_W_m2K: float, h_utility_W_m2K: float, 
                         fouling_factor_process: float = 0.0002,
                         fouling_factor_utility: float = 0.0001,
                         wall_thickness_m: float = 0.005,
                         wall_thermal_conductivity_W_mK: float = 16.0) -> float:
    """
    Calculate the overall heat transfer coefficient.
    
    Args:
        h_process_W_m2K: Process-side heat transfer coefficient in W/(m²·K)
        h_utility_W_m2K: Utility-side heat transfer coefficient in W/(m²·K)
        fouling_factor_process: Process-side fouling factor in m²·K/W
        fouling_factor_utility: Utility-side fouling factor in m²·K/W
        wall_thickness_m: Wall thickness in meters
        wall_thermal_conductivity_W_mK: Wall thermal conductivity in W/(m·K)
        
    Returns:
        Overall heat transfer coefficient in W/(m²·K)
    """
    # Calculate thermal resistances
    R_process = 1.0 / h_process_W_m2K + fouling_factor_process
    R_wall = wall_thickness_m / wall_thermal_conductivity_W_mK
    R_utility = 1.0 / h_utility_W_m2K + fouling_factor_utility
    
    # Calculate overall heat transfer coefficient
    U_W_m2K = 1.0 / (R_process + R_wall + R_utility)
    
    return U_W_m2K


def calculate_heat_transfer_area(config: VesselJacketConfig) -> float:
    """
    Calculate the heat transfer area for the vessel.
    
    Args:
        config: Vessel jacket configuration
        
    Returns:
        Heat transfer area in m²
    """
    vessel_diameter_m = config.vessel_diameter_m
    vessel_height_m = config.vessel_height_m
    
    # Calculate cylindrical surface area
    cylindrical_area = math.pi * vessel_diameter_m * vessel_height_m
    
    # Add bottom area (assuming flat bottom)
    bottom_area = math.pi * (vessel_diameter_m / 2) ** 2
    
    # Total heat transfer area
    total_area = cylindrical_area + bottom_area
    
    return total_area


def calculate_lmtd(T_hot_in_K: float, T_hot_out_K: float, 
                  T_cold_in_K: float, T_cold_out_K: float) -> float:
    """
    Calculate the log mean temperature difference.
    
    Args:
        T_hot_in_K: Hot fluid inlet temperature in K
        T_hot_out_K: Hot fluid outlet temperature in K
        T_cold_in_K: Cold fluid inlet temperature in K
        T_cold_out_K: Cold fluid outlet temperature in K
        
    Returns:
        Log mean temperature difference in K
    """
    # Calculate temperature differences at each end
    delta_T1 = T_hot_in_K - T_cold_out_K
    delta_T2 = T_hot_out_K - T_cold_in_K
    
    # Handle special cases
    if abs(delta_T1 - delta_T2) < 1e-6:  # Nearly equal temperature differences
        return delta_T1
    
    if delta_T1 <= 0 or delta_T2 <= 0:  # Temperature cross or invalid configuration
        warnings.warn("Temperature cross detected or invalid temperature configuration.")
        return max(delta_T1, delta_T2)  # Return the larger difference as fallback
    
    # Calculate LMTD
    lmtd = (delta_T1 - delta_T2) / math.log(delta_T1 / delta_T2)
    
    return lmtd


def design_vessel_jacket(stream: Stream, config: VesselJacketConfig, 
                        heat_duty_W: float, target_temperature_K: float) -> Dict[str, Any]:
    """
    Design a vessel jacket to meet the specified heat duty.
    
    Args:
        stream: Process stream
        config: Vessel jacket configuration
        heat_duty_W: Required heat duty in W
        target_temperature_K: Target process temperature in K
        
    Returns:
        Dictionary with design results
    """
    # Initialize warnings list
    warnings_list = []
    
    try:
        # Get utility properties
        utility_properties = get_steam_properties(config.utility_pressure_barg)
        utility_temperature_K = utility_properties['temperature_K']
        
        # Calculate heat transfer area
        heat_transfer_area = calculate_heat_transfer_area(config)
        
        # Initial guess for utility velocity
        utility_velocity_m_s = (config.target_utility_velocity_min + 
                               config.target_utility_velocity_max) / 2.0
        
        # Iterative design to find appropriate utility flow rate using bisection method
        min_velocity = config.target_utility_velocity_min
        max_velocity = config.target_utility_velocity_max * 2.0  # Allow some flexibility
        max_iterations = 20
        tolerance = 0.01  # 1% tolerance
        converged = False
        
        for iteration in range(max_iterations):
            # Calculate utility-side HTC
            h_utility_W_m2K = calculate_utility_side_htc(
                utility_velocity_m_s, config, utility_properties
            )
            
            # Calculate process-side HTC
            h_process_W_m2K = calculate_process_side_htc(
                stream, config, utility_temperature_K
            )
            
            # Calculate overall HTC
            U_W_m2K = calculate_overall_htc(h_process_W_m2K, h_utility_W_m2K)
            
            # Calculate LMTD
            # For condensing steam, inlet and outlet temperatures are the same
            lmtd_K = calculate_lmtd(
                utility_temperature_K, utility_temperature_K,
                stream.temperature_K, target_temperature_K
            )
            
            # Calculate actual heat transfer
            actual_heat_duty_W = U_W_m2K * heat_transfer_area * lmtd_K
            
            # Check if heat duty is met
            error = abs(actual_heat_duty_W - heat_duty_W) / heat_duty_W
            
            if error < tolerance:
                converged = True
                break
            
            # Adjust utility velocity using bisection method
            if actual_heat_duty_W < heat_duty_W:
                # Need more heat transfer, increase velocity
                min_velocity = utility_velocity_m_s
                utility_velocity_m_s = (utility_velocity_m_s + max_velocity) / 2.0
            else:
                # Too much heat transfer, decrease velocity
                max_velocity = utility_velocity_m_s
                utility_velocity_m_s = (utility_velocity_m_s + min_velocity) / 2.0
        
        if not converged:
            warnings_list.append(f"Design did not converge after {max_iterations} iterations.")
        
        # Check if utility velocity is within target range
        if (utility_velocity_m_s < config.target_utility_velocity_min or 
            utility_velocity_m_s > config.target_utility_velocity_max):
            warnings_list.append(
                f"Utility velocity {utility_velocity_m_s:.2f} m/s is outside target range "
                f"({config.target_utility_velocity_min}-{config.target_utility_velocity_max} m/s)"
            )
        
        # Calculate utility mass flow rate
        utility_density_kg_m3 = utility_properties['density_kg_m3']
        jacket_area_m2 = math.pi * ((config.vessel_diameter_m + 2 * config.jacket_width_m) ** 2 - 
                                   config.vessel_diameter_m ** 2) / 4.0
        utility_mass_flow_kg_s = utility_velocity_m_s * utility_density_kg_m3 * jacket_area_m2
        
        # Prepare equipment specifications
        equipment_specs = {
            'vessel_diameter_m': config.vessel_diameter_m,
            'vessel_height_m': config.vessel_height_m,
            'impeller_diameter_m': config.impeller_diameter_m,
            'impeller_speed_rpm': config.impeller_speed_rpm,
            'jacket_type': config.jacket_type,
            'utility_pressure_barg': config.utility_pressure_barg,
            'utility_temperature_K': utility_temperature_K,
            'utility_velocity_m_s': utility_velocity_m_s,
            'utility_mass_flow_kg_s': utility_mass_flow_kg_s,
            'heat_transfer_area_m2': heat_transfer_area,
            'process_htc_W_m2K': h_process_W_m2K,
            'utility_htc_W_m2K': h_utility_W_m2K,
            'overall_htc_W_m2K': U_W_m2K,
            'lmtd_K': lmtd_K,
            'actual_heat_duty_W': actual_heat_duty_W,
            'required_heat_duty_W': heat_duty_W
        }
        
        # Prepare performance metrics
        performance_metrics = {
            'converged': converged,
            'iterations': iteration + 1,
            'heat_duty_error_percent': error * 100,
            'velocity_in_range': (
                config.target_utility_velocity_min <= utility_velocity_m_s <= 
                config.target_utility_velocity_max
            )
        }
        
        # Create output stream (heated to target temperature)
        output_stream = Stream(
            stream_id="jacket_output",
            location="after_jacket",
            mass_flow_kg_s=stream.mass_flow_kg_s,
            temperature_K=target_temperature_K,
            pressure_Pa=stream.pressure_Pa,
            composition=stream.composition,
            phase=stream.phase,
            bulk_density_kg_m3=stream.bulk_density_kg_m3,
            particle_size_p80_um=stream.particle_size_p80_um
        )
        
        return {
            'output_stream': output_stream,
            'equipment_specs': equipment_specs,
            'performance_metrics': performance_metrics,
            'warnings': warnings_list
        }
        
    except Exception as e:
        # Handle numerical errors
        warnings.warn(f"Vessel jacket design failed: {e}. Using fallback model.")
        
        # Fallback to simple model
        output_stream = Stream(
            stream_id="jacket_output",
            location="after_jacket",
            mass_flow_kg_s=stream.mass_flow_kg_s,
            temperature_K=target_temperature_K,
            pressure_Pa=stream.pressure_Pa,
            composition=stream.composition,
            phase=stream.phase,
            bulk_density_kg_m3=stream.bulk_density_kg_m3,
            particle_size_p80_um=stream.particle_size_p80_um
        )
        
        equipment_specs = {
            'vessel_diameter_m': config.vessel_diameter_m,
            'vessel_height_m': config.vessel_height_m,
            'impeller_diameter_m': config.impeller_diameter_m,
            'impeller_speed_rpm': config.impeller_speed_rpm,
            'jacket_type': config.jacket_type,
            'utility_pressure_barg': config.utility_pressure_barg,
            'utility_temperature_K': 416.0,  # Default for 3 barg steam
            'utility_velocity_m_s': 1.25,  # Midpoint of target range
            'utility_mass_flow_kg_s': 0.5,  # Default value
            'heat_transfer_area_m2': calculate_heat_transfer_area(config),
            'process_htc_W_m2K': 1000.0,  # Default value
            'utility_htc_W_m2K': 5000.0,  # Default value
            'overall_htc_W_m2K': 800.0,  # Default value
            'lmtd_K': 50.0,  # Default value
            'actual_heat_duty_W': heat_duty_W,
            'required_heat_duty_W': heat_duty_W
        }
        
        performance_metrics = {
            'converged': False,
            'iterations': 0,
            'heat_duty_error_percent': 0.0,
            'velocity_in_range': True,
            'error': str(e)
        }
        
        return {
            'output_stream': output_stream,
            'equipment_specs': equipment_specs,
            'performance_metrics': performance_metrics,
            'warnings': warnings_list + [f"Design failed: {e}"]
        }


def simulate_vessel_jacket(stream: Stream, config: VesselJacketConfig, 
                          residence_time_s: float) -> Dict[str, Any]:
    """
    Simulate a vessel jacket operation for a specified residence time.
    
    Args:
        stream: Input stream
        config: Vessel jacket configuration
        residence_time_s: Residence time in seconds
        
    Returns:
        Dictionary with simulation results
    """
    # Calculate heat duty based on temperature change
    # For a simple model, assume we want to heat to 45°C (318.15 K)
    target_temperature_K = 318.15
    
    # Calculate required heat duty
    solids_fraction = stream.composition.get('solids', 0.1)
    cp_slurry_J_kgK = get_slurry_cp(solids_fraction)
    heat_duty_W = stream.mass_flow_kg_s * cp_slurry_J_kgK * (target_temperature_K - stream.temperature_K)
    
    # Design the jacket
    return design_vessel_jacket(stream, config, heat_duty_W, target_temperature_K)


if __name__ == "__main__":
    # Test case
    test_stream = Stream(
        stream_id="test_input",
        location="test",
        mass_flow_kg_s=1.0,
        temperature_K=298.15,
        pressure_Pa=101325.0,
        composition={'solids': 0.1, 'water': 0.9},
        phase="mixed",
        bulk_density_kg_m3=1050.0,
        particle_size_p80_um=500.0
    )
    
    test_config = VesselJacketConfig(
        vessel_diameter_m=2.0,
        vessel_height_m=3.0,
        impeller_diameter_m=0.8,
        impeller_speed_rpm=100.0,
        jacket_type="conventional",
        utility_pressure_barg=3.0
    )
    
    result = simulate_vessel_jacket(test_stream, test_config, 3600.0)
    
    print("Vessel Jacket Simulation Results:")
    print(f"Output temperature: {result['output_stream'].temperature_K} K")
    print(f"Utility velocity: {result['equipment_specs']['utility_velocity_m_s']} m/s")
    print(f"Overall HTC: {result['equipment_specs']['overall_htc_W_m2K']} W/(m²·K)")
    print(f"Converged: {result['performance_metrics']['converged']}")
    print(f"Iterations: {result['performance_metrics']['iterations']}")
    print(f"Warnings: {result['warnings']}")