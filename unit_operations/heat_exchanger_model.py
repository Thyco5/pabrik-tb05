# unit_operations/heat_exchanger_model.py

from dataclasses import dataclass
from typing import Dict, Any, List, Tuple, Optional, Callable
import warnings
import numpy as np
import math
from scipy.interpolate import interp1d
from scipy.optimize import fsolve
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Import the reusable Stream class and physical properties
from process_blocks.stream import Stream
from physical_properties.physical_properties import (
    get_water_cp, get_water_k, get_water_density, get_water_viscosity,
    get_water_pr, get_steam_cp, get_steam_k, get_steam_density, 
    get_steam_viscosity, get_steam_pr, get_corn_stover_cp, 
    get_corn_stover_k, get_corn_stover_density, get_corn_stover_viscosity
)

@dataclass
class HeatExchangerConfig:
    """Configuration parameters for heat exchanger design and simulation."""
    # Design Parameters
    exchanger_type: str = "auto"  # "shell_and_tube", "plate_and_frame", or "auto"
    max_pressure_drop_hot: float = 50000.0  # Pa
    max_pressure_drop_cold: float = 50000.0  # Pa
    design_pressure: float = 150000.0  # Pa
    corrosion_allowance: float = 3.0  # mm
    joint_efficiency: float = 0.85  # Welded construction
    
    # Design Targets
    cold_outlet_temp_K: Optional[float] = None  # Target cold outlet temperature
    hot_outlet_temp_K: Optional[float] = None   # Target hot outlet temperature
    # One of the above must be specified
    
    # Shell & Tube Specific Parameters
    tube_od_mm: float = 19.05  # 3/4 inch standard
    tube_id_mm: float = 15.75  # Based on BWG 16
    tube_length_m: float = 4.88  # 16 ft standard
    tube_pitch_mm: float = 23.8  # 1.25 * tube_od
    tube_layout: str = "triangular"  # "triangular" or "square"
    baffle_cut_percent: float = 25.0  # Standard
    passes: int = 2  # Number of tube passes
    
    # Plate & Frame Specific Parameters
    plate_gap_mm: float = 3.0  # Standard
    plate_width_m: float = 0.5  # Standard
    plate_length_m: float = 1.0  # Standard
    plate_area_m2: float = 0.4  # Effective area
    port_diameter_mm: float = 100.0  # Standard
    
    # Fouling Factors (m²·K/W)
    fouling_factor_hot: float = 0.0004  # For biomass slurry
    fouling_factor_cold: float = 0.0001  # For low pressure steam
    
    # Material Properties
    thermal_conductivity_plate_W_mK: float = 16.0  # Stainless steel
    thermal_conductivity_tube_W_mK: float = 16.0  # Stainless steel

# TEMA Tube Count Correlation Data
# Source: Sinnott, R. K. (2005). Coulson & Richardson's Chemical Engineering: 
# Chemical Engineering Design, Volume 6. Butterworth-Heinemann. Table 12.4.
TEMA_CONSTANTS = {
    "triangular": {
        1: {"K": 0.319, "n": 2.142},
        2: {"K": 0.249, "n": 2.207},
        4: {"K": 0.175, "n": 2.285},
        6: {"K": 0.0743, "n": 2.499},
        8: {"K": 0.0365, "n": 2.675}
    },
    "square": {
        1: {"K": 0.215, "n": 2.207},
        2: {"K": 0.156, "n": 2.291},
        4: {"K": 0.158, "n": 2.263},
        6: {"K": 0.0402, "n": 2.617},
        8: {"K": 0.0331, "n": 2.643}
    }
}

def get_fluid_property(fluid: Stream, property_name: str, temp_K: float) -> float:
    """
    Get a physical property for a fluid based on its composition.
    
    This function determines the fluid type from the composition and returns
    the appropriate physical property value.
    
    NOTE: For slurry fluids, this implementation assumes Newtonian behavior.
    In reality, biomass slurries often exhibit non-Newtonian behavior with
    viscosity dependent on shear rate. This simplification is acceptable for
    preliminary design but should be noted in detailed engineering analysis.
    
    Args:
        fluid: Stream object representing the fluid
        property_name: Name of the property ('cp', 'k', 'density', 'viscosity', 'pr')
        temp_K: Temperature in Kelvin
        
    Returns:
        float: The property value
        
    References:
    1. Seider, W. D., et al. (2016). Product and Process Design Principles.
    2. Towler, G., & Sinnott, R. (2008). Chemical Engineering Design.
    """
    # Determine the primary fluid component
    if "water" in fluid.composition and fluid.composition["water"] > 0.9:
        # Mostly water
        if property_name == "cp":
            return get_water_cp(temp_K)
        elif property_name == "k":
            return get_water_k(temp_K)
        elif property_name == "density":
            return get_water_density(temp_K)
        elif property_name == "viscosity":
            return get_water_viscosity(temp_K)
        elif property_name == "pr":
            return get_water_pr(temp_K)
    elif "steam" in fluid.composition and fluid.composition["steam"] > 0.9:
        # Mostly steam
        if property_name == "cp":
            return get_steam_cp(temp_K)
        elif property_name == "k":
            return get_steam_k(temp_K)
        elif property_name == "density":
            return get_steam_density(temp_K)
        elif property_name == "viscosity":
            return get_steam_viscosity(temp_K)
        elif property_name == "pr":
            return get_steam_pr(temp_K)
    elif "corn_stover" in fluid.composition:
        # Corn stover slurry
        solids_fraction = fluid.composition.get("corn_stover", 0.1)
        if property_name == "cp":
            return get_corn_stover_cp(temp_K)
        elif property_name == "k":
            return get_corn_stover_k(temp_K)
        elif property_name == "density":
            return get_corn_stover_density(temp_K)
        elif property_name == "viscosity":
            # NOTE: This assumes Newtonian behavior. Real biomass slurries often
            # exhibit non-Newtonian behavior with shear-rate dependent viscosity.
            return get_corn_stover_viscosity(temp_K)
        elif property_name == "pr":
            cp = get_corn_stover_cp(temp_K)
            k = get_corn_stover_k(temp_K)
            mu = get_corn_stover_viscosity(temp_K)
            return cp * mu / k
    
    # Default to water if unknown
    if property_name == "cp":
        return get_water_cp(temp_K)
    elif property_name == "k":
        return get_water_k(temp_K)
    elif property_name == "density":
        return get_water_density(temp_K)
    elif property_name == "viscosity":
        return get_water_viscosity(temp_K)
    elif property_name == "pr":
        return get_water_pr(temp_K)

def calculate_energy_balance(hot_stream: Stream, cold_stream: Stream, 
                           config: HeatExchangerConfig) -> Tuple[float, float, float]:
    """
    Calculate the heat duty and outlet temperatures based on the design target.
    
    This function performs a proper energy balance calculation to determine the
    heat duty and the resulting outlet temperatures.
    
    Args:
        hot_stream: Stream object representing the hot fluid
        cold_stream: Stream object representing the cold fluid
        config: HeatExchangerConfig object with design parameters
        
    Returns:
        Tuple containing:
        - Heat duty Q in Watts
        - Hot stream outlet temperature in Kelvin
        - Cold stream outlet temperature in Kelvin
        
    References:
    1. Seider, W. D., et al. (2016). Product and Process Design Principles.
    2. Kern, D. Q. (2019). Process Heat Transfer. CRC Press.
    """
    # Validate that at least one outlet temperature is specified
    if config.cold_outlet_temp_K is None and config.hot_outlet_temp_K is None:
        raise ValueError("Either cold_outlet_temp_K or hot_outlet_temp_K must be specified in config.")
    
    # Get fluid properties
    cp_hot = get_fluid_property(hot_stream, "cp", hot_stream.temperature_K)
    cp_cold = get_fluid_property(cold_stream, "cp", cold_stream.temperature_K)
    
    # Calculate heat duty based on the specified outlet temperature
    if config.cold_outlet_temp_K is not None:
        # Cold outlet temperature is the design target
        T_cold_out = config.cold_outlet_temp_K
        Q = cold_stream.mass_flow_kg_s * cp_cold * (T_cold_out - cold_stream.temperature_K)
        
        # Calculate hot stream outlet temperature from energy balance
        delta_T_hot = Q / (hot_stream.mass_flow_kg_s * cp_hot)
        T_hot_out = hot_stream.temperature_K - delta_T_hot
    else:
        # Hot outlet temperature is the design target
        T_hot_out = config.hot_outlet_temp_K
        Q = hot_stream.mass_flow_kg_s * cp_hot * (hot_stream.temperature_K - T_hot_out)
        
        # Calculate cold stream outlet temperature from energy balance
        delta_T_cold = Q / (cold_stream.mass_flow_kg_s * cp_cold)
        T_cold_out = cold_stream.temperature_K + delta_T_cold
    
    return Q, T_hot_out, T_cold_out

def calculate_LMTD(T_hot_in: float, T_hot_out: float, 
                  T_cold_in: float, T_cold_out: float) -> float:
    """
    Calculate the Log Mean Temperature Difference (LMTD).
    
    Args:
        T_hot_in: Hot fluid inlet temperature in Kelvin
        T_hot_out: Hot fluid outlet temperature in Kelvin
        T_cold_in: Cold fluid inlet temperature in Kelvin
        T_cold_out: Cold fluid outlet temperature in Kelvin
        
    Returns:
        float: LMTD in Kelvin
        
    References:
    1. Kern, D. Q. (2019). Process Heat Transfer. CRC Press.
    2. Incropera, F. P., & DeWitt, D. P. (2007). Fundamentals of Heat and Mass Transfer.
    """
    delta_T1 = T_hot_in - T_cold_out
    delta_T2 = T_hot_out - T_cold_in
    
    # Handle the case where delta_T1 and delta_T2 are equal
    if abs(delta_T1 - delta_T2) < 1e-6:
        return delta_T1
    
    # Handle the case where temperature differences have different signs
    # (temperature cross-over)
    if delta_T1 * delta_T2 < 0:
        warnings.warn("Temperature cross-over detected. Using arithmetic mean temperature difference.")
        return (abs(delta_T1) + abs(delta_T2)) / 2
    
    # Calculate LMTD
    try:
        LMTD = (delta_T1 - delta_T2) / math.log(delta_T1 / delta_T2)
        return LMTD
    except ValueError:
        # Handle any other numerical issues
        warnings.warn("Error calculating LMTD. Using arithmetic mean temperature difference.")
        return (abs(delta_T1) + abs(delta_T2)) / 2

def get_temp_correction_factor_F(hot_in: float, hot_out: float, 
                                cold_in: float, cold_out: float,
                                flow_type: str = "counter_current") -> float:
    """
    Get the temperature correction factor F for the given flow arrangement.
    
    Args:
        hot_in: Hot fluid inlet temperature in Kelvin
        hot_out: Hot fluid outlet temperature in Kelvin
        cold_in: Cold fluid inlet temperature in Kelvin
        cold_out: Cold fluid outlet temperature in Kelvin
        flow_type: Type of flow arrangement ("counter_current", "parallel_flow", 
                   "cross_flow", "shell_and_tube")
        
    Returns:
        float: Temperature correction factor F
        
    References:
    1. Bowman, R. A., Mueller, A. C., & Nagle, W. M. (1940). 
       Mean temperature difference in design. Transactions of the ASME, 62(4), 283-294.
    2. Kern, D. Q. (2019). Process Heat Transfer. CRC Press.
    """
    # For counter-current flow, F is typically close to 1.0
    if flow_type == "counter_current":
        return 0.95  # Slightly less than 1.0 to account for non-idealities
    
    # For parallel flow, F is typically lower
    elif flow_type == "parallel_flow":
        return 0.8
    
    # For shell and tube with multiple passes, F depends on the temperature ratios
    elif flow_type == "shell_and_tube":
        # Calculate temperature ratios
        P = (cold_out - cold_in) / (hot_in - cold_in)
        R = (hot_in - hot_out) / (cold_out - cold_in)
        
        # Use a simplified correlation for F
        # This is a simplified version of the full Bowman equation
        if abs(1 - R) < 1e-6:
            return 0.9
        
        F = (math.sqrt(R**2 + 1) / (R - 1)) * \
            math.log((1 - P) / (1 - P * R)) / \
            math.log((2 / P - 1 - R + math.sqrt(R**2 + 1)) / 
                    (2 / P - 1 - R - math.sqrt(R**2 + 1)))
        
        return min(F, 0.99)  # Cap at 0.99 to avoid numerical issues
    
    # Default case
    return 0.9

def solve_wall_temperature(hot_stream: Stream, cold_stream: Stream, 
                          h_hot_func: Callable[[float], float], 
                          h_cold_func: Callable[[float], float]) -> float:
    """
    Solve for the true wall temperature that balances heat fluxes.
    
    This function uses fsolve to find the wall temperature where the heat flux
    from the hot fluid to the wall equals the heat flux from the wall to the cold fluid.
    
    Args:
        hot_stream: Stream object representing the hot fluid
        cold_stream: Stream object representing the cold fluid
        h_hot_func: Function to calculate hot-side heat transfer coefficient given wall temperature
        h_cold_func: Function to calculate cold-side heat transfer coefficient given wall temperature
        
    Returns:
        float: Converged wall temperature in Kelvin
        
    References:
    1. Incropera, F. P., & DeWitt, D. P. (2007). Fundamentals of Heat and Mass Transfer.
    2. Seider, W. D., et al. (2016). Product and Process Design Principles.
    """
    def wall_temp_equations(T_wall_guess):
        # This is the function we want to drive to zero
        h_hot = h_hot_func(T_wall_guess)
        h_cold = h_cold_func(T_wall_guess)
        
        # Heat flux from hot fluid to wall must equal heat flux from wall to cold fluid
        q_hot_to_wall = h_hot * (hot_stream.temperature_K - T_wall_guess)
        q_wall_to_cold = h_cold * (T_wall_guess - cold_stream.temperature_K)
        
        return q_hot_to_wall - q_wall_to_cold
    
    # Initial guess for the wall temperature
    initial_T_wall_guess = (hot_stream.temperature_K + cold_stream.temperature_K) / 2
    
    # Solve for the true wall temperature
    try:
        converged_T_wall = fsolve(wall_temp_equations, initial_T_wall_guess)[0]
        return converged_T_wall
    except Exception as e:
        warnings.warn(f"Failed to converge on wall temperature: {e}. Using average temperature.")
        return initial_T_wall_guess

def calculate_h_plate(fluid: Stream, plate_gap_m: float, 
                      velocity_m_s: float, T_wall_K: float = None) -> float:
    """
    Calculates the heat transfer coefficient for one side of a plate heat exchanger.
    
    This function implements the correlation for plate heat exchangers:
    Nu = 0.26 * Re^0.65 * Pr^0.4 * (μ/μ_w)^0.14
    
    Args:
        fluid: Stream object representing the fluid
        plate_gap_m: The gap between two plates in meters
        velocity_m_s: Fluid velocity in the channel in m/s
        T_wall_K: Wall temperature in Kelvin (if None, will use fluid temperature)
        
    Returns:
        float: The calculated heat transfer coefficient (h) in W/m².K
        
    References:
    1. Towler, G., & Sinnott, R. (2008). Chemical Engineering Design: Principles, 
       Practice and Economics of Plant and Process Design. Elsevier.
    2. Sinnott, R. K. (2005). Coulson & Richardson's Chemical Engineering: 
       Chemical Engineering Design, Volume 6. Butterworth-Heinemann.
    """
    # Get fluid properties at bulk temperature
    T_bulk_K = fluid.temperature_K
    rho = get_fluid_property(fluid, "density", T_bulk_K)
    mu_bulk = get_fluid_property(fluid, "viscosity", T_bulk_K)
    k = get_fluid_property(fluid, "k", T_bulk_K)
    cp = get_fluid_property(fluid, "cp", T_bulk_K)
    
    # If wall temperature is not provided, use bulk temperature
    if T_wall_K is None:
        T_wall_K = T_bulk_K
    
    # Get fluid viscosity at wall temperature for the correction factor
    mu_wall = get_fluid_property(fluid, "viscosity", T_wall_K)
    
    # Calculate the equivalent diameter [cite: Towler_2008_ChemicalEngineeringDesign]
    d_e = 2 * plate_gap_m
    
    # Calculate dimensionless numbers
    Re = (rho * velocity_m_s * d_e) / mu_bulk
    Pr = (cp * mu_bulk) / k
    
    # Check if flow is turbulent (Re > 400 is a safe assumption for PHEs)
    # [cite: Towler_2008_ChemicalEngineeringDesign]
    if Re < 400:
        warnings.warn(f"Reynolds number ({Re:.2f}) is in the transition region. "
                     "Turbulent correlation is being used.")
    
    # Calculate Nusselt number using the correlation
    # Nu = 0.26 * Re^0.65 * Pr^0.4 * (μ/μ_w)^0.14
    # [cite: Towler_2008_ChemicalEngineeringDesign, Sinnott_2005]
    viscosity_correction = (mu_bulk / mu_wall)**0.14
    Nu = 0.26 * (Re**0.65) * (Pr**0.4) * viscosity_correction
    
    # Calculate and return the heat transfer coefficient
    h = (Nu * k) / d_e
    return h

def calculate_h_tube(fluid: Stream, tube_id_m: float, 
                     velocity_m_s: float, T_wall_K: float = None) -> float:
    """
    Calculates the tube-side heat transfer coefficient using the Sieder-Tate equation.
    
    This function implements the Sieder-Tate correlation for turbulent flow in tubes:
    Nu = 0.027 * Re^0.8 * Pr^(1/3) * (μ_mb/μ_w)^0.14
    
    Args:
        fluid: Stream object representing the fluid
        tube_id_m: Tube inside diameter in meters
        velocity_m_s: Fluid velocity in the tube in m/s
        T_wall_K: Wall temperature in Kelvin (if None, will use fluid temperature)
        
    Returns:
        float: The calculated heat transfer coefficient (h) in W/m².K
        
    References:
    1. Seider, W. D., et al. (2016). Product and Process Design Principles.
    2. Incropera, F. P., & DeWitt, D. P. (2007). Fundamentals of Heat and Mass Transfer.
    """
    # Get fluid properties at bulk temperature
    T_bulk_K = fluid.temperature_K
    rho = get_fluid_property(fluid, "density", T_bulk_K)
    mu_bulk = get_fluid_property(fluid, "viscosity", T_bulk_K)
    k = get_fluid_property(fluid, "k", T_bulk_K)
    cp = get_fluid_property(fluid, "cp", T_bulk_K)
    
    # If wall temperature is not provided, use bulk temperature
    if T_wall_K is None:
        T_wall_K = T_bulk_K
    
    # Get fluid viscosity at wall temperature for the correction factor
    mu_wall = get_fluid_property(fluid, "viscosity", T_wall_K)
    
    # Calculate dimensionless numbers
    Re = (rho * velocity_m_s * tube_id_m) / mu_bulk
    Pr = (cp * mu_bulk) / k
    
    # Check for turbulent flow (Re > 10,000 for tubes)
    # [cite: Kern_2019_ProcessHeatTransfer]
    if Re < 10000:
        warnings.warn(f"Reynolds number ({Re:.2f}) is not fully turbulent. "
                     "Sieder-Tate may be less accurate.")
    
    # Calculate Nusselt number using Sieder-Tate equation
    # Nu = 0.027 * Re^0.8 * Pr^(1/3) * (μ_mb/μ_w)^0.14
    # [cite: Incropera_2007_FundamentalsOfHeatAndMassTransfer]
    viscosity_correction = (mu_bulk / mu_wall)**0.14
    Nu = 0.027 * (Re**0.8) * (Pr**(1/3)) * viscosity_correction
    
    # Calculate and return the heat transfer coefficient
    h = (Nu * k) / tube_id_m
    return h

def calculate_delta_p_plate(fluid: Stream, plate_geom: Dict[str, float], 
                           flow_rate_kg_s: float) -> float:
    """
    Calculates the total pressure drop for one stream in a Plate & Frame exchanger.
    
    This function implements the two-part additive model for pressure drop:
    ΔP_Total = ΔP_Plates + ΔP_Ports
    
    Args:
        fluid: Stream object representing the fluid
        plate_geom: Dictionary with plate geometry details
        flow_rate_kg_s: Total mass flow rate of the stream in kg/s
        
    Returns:
        float: Total pressure drop in Pascals
        
    References:
    1. Towler, G., & Sinnott, R. (2008). Chemical Engineering Design: Principles, 
       Practice and Economics of Plant and Process Design. Elsevier.
    2. Sinnott, R. K. (2005). Coulson & Richardson's Chemical Engineering: 
       Chemical Engineering Design, Volume 6. Butterworth-Heinemann.
    """
    # Get fluid properties
    rho = get_fluid_property(fluid, "density", fluid.temperature_K)
    mu = get_fluid_property(fluid, "viscosity", fluid.temperature_K)
    
    # Calculate channel geometry and velocity
    num_channels_total = plate_geom['num_plates'] - 1
    num_channels_per_pass = num_channels_total / plate_geom['num_passes']
    channel_area = plate_geom['plate_width'] * plate_geom['plate_gap']
    mass_flow_per_channel = flow_rate_kg_s / num_channels_per_pass
    u_p = mass_flow_per_channel / (channel_area * rho)  # Channel velocity
    
    # Calculate port velocity
    port_area = math.pi * (plate_geom['port_diameter']**2) / 4
    u_pt = flow_rate_kg_s / (port_area * rho)  # Port velocity
    
    # Calculate dimensionless numbers for the channel
    d_e = 2 * plate_geom['plate_gap']  # Hydraulic diameter
    Re = (rho * u_p * d_e) / mu
    
    # Calculate friction factor
    # j_f = 0.6 * Re^(-0.3) for turbulent flow
    # [cite: Sinnott_2005]
    if Re > 400:  # Turbulent flow
        j_f = 0.6 * (Re**-0.3)
    else:  # Laminar/Transition
        warnings.warn(f"Flow is not fully turbulent (Re={Re:.2f}), "
                     "pressure drop calculation may be less accurate.")
        j_f = 0.6 * (Re**-0.3)  # Using turbulent for now as a placeholder
    
    # Calculate pressure drop components
    L_p = plate_geom['plate_length'] * plate_geom['num_passes']  # Total path length
    velocity_head_channel = (rho * u_p**2) / 2
    delta_p_plates = 8 * j_f * (L_p / d_e) * velocity_head_channel
    
    velocity_head_port = (rho * u_pt**2) / 2
    N_p = plate_geom['num_passes']
    delta_p_ports = 1.3 * velocity_head_port * N_p
    
    # Return total pressure drop
    total_delta_p = delta_p_plates + delta_p_ports
    return total_delta_p

def calculate_delta_p_tube(fluid: Stream, tube_geom: Dict[str, float], 
                          flow_rate_kg_s: float, T_wall_K: float = None) -> float:
    """
    Calculates the total tube-side pressure drop in an S&T exchanger.
    
    This function implements the combined equation from Sinnott:
    ΔP_t = N_p * [ 8*j_f*(L/d_i)*(μ/μ_w)^(-m) + 2.5 ] * (ρ*u_t^2 / 2)
    
    Args:
        fluid: Stream object representing the fluid
        tube_geom: Dictionary with tube geometry details
        flow_rate_kg_s: Total mass flow rate in kg/s
        T_wall_K: Wall temperature in Kelvin (if None, will use fluid temperature)
        
    Returns:
        float: Total pressure drop in Pascals
        
    References:
    1. Sinnott, R. K. (2005). Coulson & Richardson's Chemical Engineering: 
       Chemical Engineering Design, Volume 6. Butterworth-Heinemann.
    2. Kern, D. Q. (2019). Process Heat Transfer. CRC Press.
    """
    # Get fluid properties
    rho = get_fluid_property(fluid, "density", fluid.temperature_K)
    mu_bulk = get_fluid_property(fluid, "viscosity", fluid.temperature_K)
    
    # If wall temperature is not provided, use bulk temperature
    if T_wall_K is None:
        T_wall_K = fluid.temperature_K
    
    mu_wall = get_fluid_property(fluid, "viscosity", T_wall_K)
    
    # Calculate velocity in tubes
    num_tubes_per_pass = tube_geom['num_tubes'] / tube_geom['num_passes']
    tube_area = math.pi * (tube_geom['tube_id']**2) / 4
    total_flow_area_per_pass = num_tubes_per_pass * tube_area
    u_t = flow_rate_kg_s / (total_flow_area_per_pass * rho)  # Tube velocity
    
    # Calculate Reynolds number
    Re = (rho * u_t * tube_geom['tube_id']) / mu_bulk
    
    # Calculate Fanning friction factor (j_f)
    if Re < 2100:  # Laminar
        j_f = 16 / Re
        m = 0.25  # Viscosity correction exponent for laminar
    else:  # Turbulent
        # Using the explicit Colebrook approximation for Darcy factor
        # f_D = (1.82*log10(Re) - 1.64)^(-2)
        # [cite: Incropera_2007_FundamentalsOfHeatAndMassTransfer]
        f_D = (1.82 * math.log10(Re) - 1.64)**-2
        j_f = f_D / 4  # Convert Darcy to Fanning
        m = 0.14  # Viscosity correction exponent for turbulent
    
    # Calculate pressure drop using the combined Sinnott equation
    L = tube_geom['tube_length']
    d_i = tube_geom['tube_id']
    N_p = tube_geom['num_passes']
    
    # Non-isothermal correction for friction term
    visc_correction_friction = (mu_bulk / mu_wall)**(-m)
    
    velocity_head = (rho * u_t**2) / 2
    
    # Loss per pass = (friction loss) + (return loss)
    friction_loss_term = 8 * j_f * (L / d_i) * visc_correction_friction
    return_loss_term = 2.5  # Velocity heads lost per pass
    
    total_delta_p = N_p * (friction_loss_term + return_loss_term) * velocity_head
    
    return total_delta_p

class BellDelawareCalculator:
    """
    Implements the Bell-Delaware method for shell-side heat transfer and pressure drop.
    
    This class provides methods to calculate the shell-side heat transfer coefficient
    and pressure drop using the Bell-Delaware method, which accounts for various
    non-ideal flow patterns in shell-and-tube heat exchangers.
    
    NOTE: This implementation includes several simplifications for manageability:
    - Sealing strips are not considered
    - Window-zone pressure drop is estimated as a fraction of cross-flow drop
    - Some geometric calculations use simplified correlations
    
    References:
    1. Bell, K. J. (1960). Final Report of the Cooperative Research Program on 
       Shell-and-Tube Heat Exchangers. University of Delaware.
    2. Taborek, J. (1998). Shell-and-tube heat exchangers: Single-phase flow. 
       In Heat Exchanger Design Handbook (Vol. 2). Begell House.
    """
    
    def __init__(self, geometry: Dict[str, Any], shell_fluid: Stream, 
                 tube_fluid: Stream, shell_T_bulk_K: float, tube_T_bulk_K: float):
        """
        Initializes the calculator with all necessary geometric and fluid data.
        
        Args:
            geometry: Dictionary with shell and tube geometry parameters
            shell_fluid: Stream object for shell-side fluid
            tube_fluid: Stream object for tube-side fluid
            shell_T_bulk_K: Bulk temperature of shell-side fluid in Kelvin
            tube_T_bulk_K: Bulk temperature of tube-side fluid in Kelvin
        """
        self.geo = geometry
        self.shell_fluid = shell_fluid
        self.tube_fluid = tube_fluid
        self.shell_T_bulk_K = shell_T_bulk_K
        self.tube_T_bulk_K = tube_T_bulk_K
        
        # Initialize chart data
        self._initialize_chart_data()
        
        # Calculate geometric areas
        self._calculate_geometric_areas()
    
    def _initialize_chart_data(self):
        """Initialize the chart data for Bell-Delaware correction factors."""
        # Heat transfer factor j_h chart data (Figure 12.33)
        self.j_h_re_points = np.array([10, 100, 1000, 10000, 100000, 1000000])
        self.j_h_square_values = np.array([2.5, 0.7, 0.15, 0.04, 0.009, 0.002])
        self.j_h_triangular_values = np.array([4.0, 1.2, 0.35, 0.09, 0.02, 0.005])
        
        # Window correction factor F_w chart data (Figure 12.35)
        self.F_w_Rw_points = np.array([0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 
                                      0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8])
        self.F_w_values = np.array([1.0, 1.10, 1.15, 1.14, 1.12, 1.09, 1.07, 1.03, 1.0,
                                   0.97, 0.95, 0.92, 0.90, 0.86, 0.82, 0.76, 0.70])
        
        # Tube row correction factor F_n chart data (Figure 12.34)
        self.F_n_Nev_points = np.array([5, 10, 15, 20, 25, 30, 35])
        self.F_n_values = np.array([0.95, 1.0, 1.02, 1.03, 1.04, 1.05, 1.05])
        
        # Bypass correction factor F_b chart data (Figure 12.36)
        self.F_b_Ab_As_points = np.array([0, 0.1, 0.2, 0.3, 0.4])
        self.F_b_Re_gt_100_values = np.array([1.0, 0.9, 0.8, 0.7, 0.6])
        self.F_b_Re_lt_100_values = np.array([1.0, 0.875, 0.75, 0.625, 0.5])
        
        # Leakage correction factor beta_L chart data (Figure 12.37)
        self.beta_L_AL_As_points = np.array([0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.75])
        self.beta_L_values = np.array([0, 0.12, 0.2, 0.25, 0.29, 0.33, 0.37, 0.41, 0.43])
        
        # Friction factor j_f chart data (Figure 12.38)
        self.j_f_re_points = np.array([10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 
                                      20000, 50000, 100000, 200000, 500000, 1000000])
        self.j_f_square_values = np.array([2.5, 2.0, 1.2, 0.6, 0.4, 0.2, 0.07, 0.06, 0.05, 0.05,
                                         0.045, 0.04, 0.04, 0.035, 0.03, 0.025])
        self.j_f_triangle_values = np.array([4.0, 3.0, 2.0, 0.8, 0.6, 0.3, 0.1, 0.09, 0.08, 0.07,
                                           0.06, 0.055, 0.05, 0.045, 0.04, 0.03])
        
        # Bypass correction factor for pressure drop F_b' chart data
        self.F_b_prime_Ab_As_points = np.array([0, 0.1, 0.2, 0.3, 0.4])
        self.F_b_prime_Re_gt_100_values = np.array([1.0, 0.7, 0.5, 0.3, 0.2])
        self.F_b_prime_Re_lt_100_values = np.array([1.0, 0.6, 0.3, 0.2, 0.2])
        
        # Leakage correction factor for pressure drop beta_L' chart data (Figure 12.40)
        self.beta_L_prime_AL_As_points = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
        self.beta_L_prime_values = np.array([0.0, 0.3, 0.38, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7])
    
    def _calculate_geometric_areas(self):
        """
        Calculate the geometric areas for the Bell-Delaware method.
        
        This method implements the detailed geometric calculations for various
        flow areas in a shell-and-tube heat exchanger.
        
        NOTE: Some simplifications are made for manageability:
        - Sealing strips are not considered (N_s = 0)
        - Clearances are based on typical values rather than detailed calculations
        
        References:
        1. Bell, K. J. (1960). Final Report of the Cooperative Research Program on 
           Shell-and-Tube Heat Exchangers. University of Delaware.
        2. Taborek, J. (1998). Shell-and-tube heat exchangers: Single-phase flow. 
           In Heat Exchanger Design Handbook (Vol. 2). Begell House.
        3. Kern, D. Q. (2019). Process Heat Transfer. CRC Press.
        """
        # Calculate shell-side equivalent diameter
        if self.geo['tube_layout'] == 'square':
            self.d_e = (1.27 / self.geo['tube_od']) * (self.geo['tube_pitch']**2 - 0.785 * self.geo['tube_od']**2)
        else:  # triangular
            self.d_e = (1.10 / self.geo['tube_od']) * (self.geo['tube_pitch']**2 - 0.917 * self.geo['tube_od']**2)
        
        # Calculate cross-flow area at shell equator (A_s)
        # A_s = D_s * B * (1 - d_o / p_t) * (1 - 2 * N_s / N_t)
        # Where N_s is the number of sealing strips (assumed 0 for simplicity)
        self.A_s = self.geo['shell_id'] * self.geo['baffle_spacing'] * \
              (1 - (self.geo['tube_od'] / self.geo['tube_pitch']))
        
        # Calculate window area (A_w)
        # A_w = (π/4) * D_s² * (1 - cos(θ)) - (N_t * d_o² / 4) * (θ - sin(θ) * cos(θ))
        # Where θ is the baffle cut angle in radians
        baffle_cut_ratio = self.geo['baffle_cut']  # Fraction of shell diameter
        theta = 2 * math.acos(1 - 2 * baffle_cut_ratio)
        self.A_w = (math.pi / 4) * self.geo['shell_id']**2 * (1 - math.cos(theta)) - \
                  (self.geo['num_tubes'] * self.geo['tube_od']**2 / 4) * (theta - math.sin(theta) * math.cos(theta))
        
        # Calculate bypass area (A_b)
        # A_b = B * (D_s - D_b)
        # Where D_b is the bundle diameter
        # Bundle diameter can be estimated from tube count and layout
        if self.geo['tube_layout'] == 'square':
            # D_b ≈ d_o * (N_t / k)^0.5, where k = 0.158 for square layout
            k = 0.158
        else:  # triangular
            # D_b ≈ d_o * (N_t / k)^0.5, where k = 0.207 for triangular layout
            k = 0.207
        
        D_b = self.geo['tube_od'] * (self.geo['num_tubes'] / k)**0.5
        self.A_b = self.geo['baffle_spacing'] * (self.geo['shell_id'] - D_b)
        
        # Calculate tube-to-baffle leakage area (A_tb)
        # A_tb = N_t * π * d_o * δ_tb
        # Where δ_tb is the tube-to-baffle clearance (assumed 0.4 mm)
        delta_tb = 0.0004  # 0.4 mm in meters
        self.A_tb = self.geo['num_tubes'] * math.pi * self.geo['tube_od'] * delta_tb
        
        # Calculate shell-to-baffle leakage area (A_sb)
        # A_sb = π * D_s * δ_sb
        # Where δ_sb is the shell-to-baffle clearance (assumed 2.5 mm)
        delta_sb = 0.0025  # 2.5 mm in meters
        self.A_sb = math.pi * self.geo['shell_id'] * delta_sb
        
        # Calculate total leakage area (A_L)
        self.A_L = self.A_tb + self.A_sb
        
        # Calculate number of tube rows in cross-flow (N_cv)
        # N_cv = B / p_t
        self.N_cv = self.geo['baffle_spacing'] / self.geo['tube_pitch']
        
        # Calculate number of effective tube rows in window section (N_wv)
        # N_wv ≈ 0.5 * N_cv
        self.N_wv = 0.5 * self.N_cv
    
    def _get_jh_from_chart(self, Re: float) -> float:
        """
        Get the heat transfer factor j_h from the chart data.
        
        Args:
            Re: Reynolds number
            
        Returns:
            float: Heat transfer factor j_h
        """
        if self.geo['tube_layout'] == 'square':
            # Interpolate from square pitch data
            log_jh = np.interp(np.log10(Re), np.log10(self.j_h_re_points), 
                              np.log10(self.j_h_square_values))
            return 10**log_jh
        else:  # triangular
            # Interpolate from triangular pitch data
            log_jh = np.interp(np.log10(Re), np.log10(self.j_h_re_points), 
                              np.log10(self.j_h_triangular_values))
            return 10**log_jh
    
    def _get_jf_from_chart(self, Re: float) -> float:
        """
        Get the friction factor j_f from the chart data.
        
        Args:
            Re: Reynolds number
            
        Returns:
            float: Friction factor j_f
        """
        if self.geo['tube_layout'] == 'square':
            # Interpolate from square pitch data
            log_jf = np.interp(np.log10(Re), np.log10(self.j_f_re_points), 
                              np.log10(self.j_f_square_values))
            return 10**log_jf
        else:  # triangular
            # Interpolate from triangular pitch data
            log_jf = np.interp(np.log10(Re), np.log10(self.j_f_re_points), 
                              np.log10(self.j_f_triangle_values))
            return 10**log_jf
    
    def _get_Fw_from_chart(self, Rw: float) -> float:
        """
        Get the window correction factor F_w from the chart data.
        
        Args:
            Rw: Window area ratio
            
        Returns:
            float: Window correction factor F_w
        """
        # Create interpolation function
        Fw_interp = interp1d(self.F_w_Rw_points, self.F_w_values, kind='cubic', 
                            fill_value="extrapolate")
        return float(Fw_interp(Rw))
    
    def _get_Fn_from_chart(self, Nev: float) -> float:
        """
        Get the tube row correction factor F_n from the chart data.
        
        Args:
            Nev: Number of effective tube rows in cross-flow
            
        Returns:
            float: Tube row correction factor F_n
        """
        # Create interpolation function
        Fn_interp = interp1d(self.F_n_Nev_points, self.F_n_values, kind='cubic', 
                            fill_value="extrapolate")
        return float(Fn_interp(Nev))
    
    def _get_Fb_from_chart(self, Ab_As: float, Re: float) -> float:
        """
        Get the bypass correction factor F_b from the chart data.
        
        Args:
            Ab_As: Bypass area ratio
            Re: Reynolds number
            
        Returns:
            float: Bypass correction factor F_b
        """
        if Re > 100:
            # Interpolate from Re > 100 data
            Fb_interp = interp1d(self.F_b_Ab_As_points, self.F_b_Re_gt_100_values, 
                                kind='linear', fill_value="extrapolate")
        else:
            # Interpolate from Re < 100 data
            Fb_interp = interp1d(self.F_b_Ab_As_points, self.F_b_Re_lt_100_values, 
                                kind='linear', fill_value="extrapolate")
        return float(Fb_interp(Ab_As))
    
    def _get_beta_L_from_chart(self, AL_As: float) -> float:
        """
        Get the leakage correction factor coefficient beta_L from the chart data.
        
        Args:
            AL_As: Leakage area ratio
            
        Returns:
            float: Leakage correction factor coefficient beta_L
        """
        # Create interpolation function
        beta_L_interp = interp1d(self.beta_L_AL_As_points, self.beta_L_values, 
                                kind='cubic', fill_value="extrapolate")
        return float(beta_L_interp(AL_As))
    
    def _get_Fb_prime_from_chart(self, Ab_As: float, Re: float) -> float:
        """
        Get the bypass correction factor for pressure drop F_b' from the chart data.
        
        Args:
            Ab_As: Bypass area ratio
            Re: Reynolds number
            
        Returns:
            float: Bypass correction factor for pressure drop F_b'
        """
        if Re > 100:
            # Interpolate from Re > 100 data
            Fb_interp = interp1d(self.F_b_prime_Ab_As_points, self.F_b_prime_Re_gt_100_values, 
                                kind='linear', fill_value="extrapolate")
        else:
            # Interpolate from Re < 100 data
            Fb_interp = interp1d(self.F_b_prime_Ab_As_points, self.F_b_prime_Re_lt_100_values, 
                                kind='linear', fill_value="extrapolate")
        return float(Fb_interp(Ab_As))
    
    def _get_beta_L_prime_from_chart(self, AL_As: float) -> float:
        """
        Get the leakage correction factor coefficient for pressure drop beta_L' from the chart data.
        
        Args:
            AL_As: Leakage area ratio
            
        Returns:
            float: Leakage correction factor coefficient for pressure drop beta_L'
        """
        # Create interpolation function
        beta_L_interp = interp1d(self.beta_L_prime_AL_As_points, self.beta_L_prime_values, 
                                kind='linear', fill_value="extrapolate")
        return float(beta_L_interp(AL_As))
    
    def calculate_h_shell(self) -> float:
        """
        Calculate the shell-side heat transfer coefficient using the Bell-Delaware method.
        
        Returns:
            float: Shell-side heat transfer coefficient in W/m².K
            
        References:
        1. Bell, K. J. (1960). Final Report of the Cooperative Research Program on 
           Shell-and-Tube Heat Exchangers. University of Delaware.
        2. Taborek, J. (1998). Shell-and-tube heat exchangers: Single-phase flow. 
           In Heat Exchanger Design Handbook (Vol. 2). Begell House.
        """
        # Calculate shell-side mass velocity
        G_s = self.shell_fluid.mass_flow_kg_s / self.A_s
        
        # Calculate shell-side Reynolds number
        mu = get_fluid_property(self.shell_fluid, "viscosity", self.shell_T_bulk_K)
        Re = G_s * self.d_e / mu
        
        # Calculate ideal cross-flow coefficient, h_oc
        # Get heat transfer factor from chart
        j_h = self._get_jh_from_chart(Re)
        
        # Get fluid properties
        k = get_fluid_property(self.shell_fluid, "k", self.shell_T_bulk_K)
        cp = get_fluid_property(self.shell_fluid, "cp", self.shell_T_bulk_K)
        Pr = cp * mu / k
        
        # Get wall viscosity for correction factor
        T_wall_K = (self.shell_T_bulk_K + self.tube_T_bulk_K) / 2  # Estimate
        mu_w = get_fluid_property(self.shell_fluid, "viscosity", T_wall_K)
        
        # Calculate ideal cross-flow coefficient
        h_oc = j_h * (k / self.geo['tube_od']) * Re * (Pr**(1/3)) * ((mu / mu_w)**0.14)
        
        # Calculate all five correction factors
        # Calculate tube row correction factor F_n
        F_n = self._get_Fn_from_chart(self.N_cv)
        
        # Calculate window effect correction factor F_w
        R_w = self.A_w / self.A_s
        F_w = self._get_Fw_from_chart(R_w)
        
        # Calculate bypass correction factor F_b
        Ab_As = self.A_b / self.A_s
        F_b = self._get_Fb_from_chart(Ab_As, Re)
        
        # Calculate leakage correction factor F_L
        AL_As = self.A_L / self.A_s
        beta_L = self._get_beta_L_from_chart(AL_As)
        F_L = 1 - beta_L * ((self.A_tb + 2 * self.A_sb) / self.A_L)
        
        # Final calculation
        h_s = h_oc * F_n * F_w * F_b * F_L
        return h_s
    
    def calculate_delta_p_shell(self) -> float:
        """
        Calculate the shell-side pressure drop using the Bell-Delaware method.
        
        NOTE: This implementation uses a simplified approach for window-zone pressure drop,
        estimating it as 0.5 times the cross-flow pressure drop.
        
        Returns:
            float: Shell-side pressure drop in Pascals
            
        References:
        1. Bell, K. J. (1960). Final Report of the Cooperative Research Program on 
           Shell-and-Tube Heat Exchangers. University of Delaware.
        2. Taborek, J. (1998). Shell-and-tube heat exchangers: Single-phase flow. 
           In Heat Exchanger Design Handbook (Vol. 2). Begell House.
        """
        # Calculate shell-side mass velocity
        G_s = self.shell_fluid.mass_flow_kg_s / self.A_s
        
        # Calculate shell-side Reynolds number
        mu = get_fluid_property(self.shell_fluid, "viscosity", self.shell_T_bulk_K)
        Re = G_s * self.d_e / mu
        
        # Calculate ideal cross-flow pressure drop
        # Get friction factor from chart
        j_f = self._get_jf_from_chart(Re)
        
        # Calculate shell-side velocity
        rho = get_fluid_property(self.shell_fluid, "density", self.shell_T_bulk_K)
        u_s = G_s / rho
        
        # Get wall viscosity for correction factor
        T_wall_K = (self.shell_T_bulk_K + self.tube_T_bulk_K) / 2  # Estimate
        mu_w = get_fluid_property(self.shell_fluid, "viscosity", T_wall_K)
        
        # Calculate ideal cross-flow pressure drop
        delta_p_i = 8 * j_f * self.N_cv * (rho * u_s**2 / 2) * ((mu / mu_w)**(-0.14))
        
        # Calculate corrected cross-flow pressure drop
        # Calculate bypass correction factor for pressure drop
        Ab_As = self.A_b / self.A_s
        F_b_prime = self._get_Fb_prime_from_chart(Ab_As, Re)
        
        # Calculate leakage correction factor for pressure drop
        AL_As = self.A_L / self.A_s
        beta_L_prime = self._get_beta_L_prime_from_chart(AL_As)
        F_L_prime = 1 - beta_L_prime * ((self.A_tb + 2 * self.A_sb) / self.A_L)
        
        # Calculate corrected cross-flow pressure drop
        delta_p_c = delta_p_i * F_b_prime * F_L_prime
        
        # Calculate window-zone pressure drop
        # SIMPLIFICATION: Estimated as 0.5 times the cross-flow pressure drop
        delta_p_w = 0.5 * delta_p_c
        
        # Calculate end zone pressure drop
        delta_p_e = delta_p_i * ((self.N_wv + self.N_cv) / self.N_cv) * F_b_prime
        
        # Calculate total shell-side pressure drop
        # Calculate number of baffles
        N_b = (self.geo['tube_length'] / self.geo['baffle_spacing']) - 1
        
        # Calculate total pressure drop
        delta_p_s = 2 * delta_p_e + delta_p_c * (N_b - 1) + N_b * delta_p_w
        
        return delta_p_s

def select_exchanger_type(hot_stream: Stream, cold_stream: Stream) -> str:
    """
    Selects the best heat exchanger type based on process conditions and heuristics.
    
    This function implements the selection logic based on the comparison of
    Shell & Tube and Plate & Frame heat exchangers provided in the research.
    
    Args:
        hot_stream: Stream representing the hot fluid
        cold_stream: Stream representing the cold fluid
        
    Returns:
        str: The recommended exchanger type ('Plate & Frame' or 'Shell & Tube')
        
    References:
    1. Towler, G., & Sinnott, R. (2008). Chemical Engineering Design: Principles, 
       Practice and Economics of Plant and Process Design. Elsevier.
    2. Seider, W. D., Seader, J. D., Lewin, D. R., & Widagdo, S. (2016). 
       Product and Process Design Principles: Synthesis, Analysis, and Evaluation. Wiley.
    """
    # Define the operational limits for a Plate & Frame Exchanger
    P_MAX_PF = 30 * 1e5  # 30 bar in Pa [cite: Towler_2008_ChemicalEngineeringDesign]
    T_MAX_PF = 250 + 273.15  # 250°C in K [cite: Towler_2008_ChemicalEngineeringDesign]
    
    # Get the maximum pressure and temperature from both streams
    max_pressure = max(hot_stream.pressure_Pa, cold_stream.pressure_Pa)
    max_temperature = max(hot_stream.temperature_K, cold_stream.temperature_K)
    
    # Heuristic 1: Check if operating conditions are beyond P&F limits
    if max_pressure > P_MAX_PF or max_temperature > T_MAX_PF:
        print("Selection Logic: High pressure or temperature detected. Defaulting to Shell & Tube.")
        return "Shell & Tube"
    
    # Heuristic 2: Check for fluid properties that strongly favor P&F
    # Check if either stream contains solids or is highly viscous
    hot_contains_solids = hot_stream.phase == "mixed" or "solids" in hot_stream.composition
    cold_contains_solids = cold_stream.phase == "mixed" or "solids" in cold_stream.composition
    
    # For viscosity, we'll use a threshold of 10 cP (0.01 Pa·s) as "viscous"
    hot_viscosity = get_fluid_property(hot_stream, "viscosity", hot_stream.temperature_K)
    cold_viscosity = get_fluid_property(cold_stream, "viscosity", cold_stream.temperature_K)
    
    hot_is_viscous = hot_viscosity > 0.01
    cold_is_viscous = cold_viscosity > 0.01
    
    if hot_contains_solids or cold_contains_solids or hot_is_viscous or cold_is_viscous:
        print("Selection Logic: Slurry/Fouling/Viscous fluid within P&F operational limits. Selecting Plate & Frame.")
        return "Plate & Frame"
    
    # Default Case: For clean, low-viscosity fluids within P&F limits, P&F is still often more efficient.
    print("Selection Logic: Defaulting to Plate & Frame for general service.")
    return "Plate & Frame"

def design_plate_exchanger(hot_stream: Stream, cold_stream: Stream, 
                          config: HeatExchangerConfig) -> Dict[str, Any]:
    """
    Performs a full mechanical design of a Plate & Frame heat exchanger.
    
    This function implements the iterative design procedure for Plate & Frame heat exchangers,
    including thermal design, sizing, and pressure drop calculations.
    
    Args:
        hot_stream: Stream object representing the hot fluid
        cold_stream: Stream object representing the cold fluid
        config: HeatExchangerConfig object with design parameters
        
    Returns:
        Dictionary containing the design results and specifications
        
    References:
    1. Towler, G., & Sinnott, R. (2008). Chemical Engineering Design: Principles, 
       Practice and Economics of Plant and Process Design. Elsevier.
    2. Sinnott, R. K. (2005). Coulson & Richardson's Chemical Engineering: 
       Chemical Engineering Design, Volume 6. Butterworth-Heinemann.
    """
    warning_messages = []
    
    # Input validation
    if hot_stream.mass_flow_kg_s <= 0 or cold_stream.mass_flow_kg_s <= 0:
        raise ValueError("Mass flow rates must be positive.")
    
    if hot_stream.temperature_K <= cold_stream.temperature_K:
        raise ValueError("Hot stream temperature must be greater than cold stream temperature.")
    
    try:
        # === PHASE I: Initial Estimation ===
        # Calculate heat duty and outlet temperatures
        Q, T_hot_out, T_cold_out = calculate_energy_balance(hot_stream, cold_stream, config)
        
        # Calculate LMTD and correction factor
        LMTD = calculate_LMTD(hot_stream.temperature_K, T_hot_out, 
                             cold_stream.temperature_K, T_cold_out)
        F_t = get_temp_correction_factor_F(hot_stream.temperature_K, T_hot_out,
                                          cold_stream.temperature_K, T_cold_out,
                                          "counter_current")
        delta_T_m = F_t * LMTD
        
        # Estimate initial U based on fluid types
        U_assumed = 2000.0  # W/m².K, typical for plate heat exchangers
        
        # Calculate required area
        A_required = Q / (U_assumed * delta_T_m)
        
        # === PHASE II: Select Standard Geometry ===
        # Use the provided plate geometry
        plate_geom = {
            'plate_area': config.plate_area_m2,
            'plate_width': config.plate_width_m,
            'plate_length': config.plate_length_m,
            'plate_gap': config.plate_gap_mm / 1000,  # Convert to meters
            'port_diameter': config.port_diameter_mm / 1000,  # Convert to meters
            'num_plates': 0,  # To be calculated
            'num_passes': 1  # Initial assumption
        }
        
        # Calculate number of thermal plates
        N_thermal = math.ceil(A_required / plate_geom['plate_area'])
        N_total = N_thermal + 2  # Add two end plates
        plate_geom['num_plates'] = N_total
        
        # === PHASE III: Iterative Design Loop ===
        # Start with a reasonable number of passes
        num_passes = 1
        max_passes = N_thermal / 2  # A practical limit
        
        design_found = False
        final_design = None
        
        while num_passes <= max_passes:
            plate_geom['num_passes'] = num_passes
            
            # --- RATING THE CURRENT GEOMETRY ---
            # Calculate velocities for BOTH streams
            # Hot stream
            hot_channels = N_thermal / 2  # Half the channels for hot stream
            hot_channel_area = plate_geom['plate_width'] * plate_geom['plate_gap']
            hot_velocity = hot_stream.mass_flow_kg_s / (hot_channels * hot_channel_area * hot_stream.bulk_density_kg_m3)
            
            # Cold stream
            cold_channels = N_thermal / 2  # Half the channels for cold stream
            cold_channel_area = plate_geom['plate_width'] * plate_geom['plate_gap']
            cold_velocity = cold_stream.mass_flow_kg_s / (cold_channels * cold_channel_area * cold_stream.bulk_density_kg_m3)
            
            # Define functions to calculate heat transfer coefficients given wall temperature
            def h_hot_func(T_wall):
                return calculate_h_plate(hot_stream, plate_geom['plate_gap'], hot_velocity, T_wall)
            
            def h_cold_func(T_wall):
                return calculate_h_plate(cold_stream, plate_geom['plate_gap'], cold_velocity, T_wall)
            
            # Solve for the true wall temperature
            converged_T_wall = solve_wall_temperature(hot_stream, cold_stream, h_hot_func, h_cold_func)
            
            # Calculate heat transfer coefficients with converged wall temperature
            h_hot = h_hot_func(converged_T_wall)
            h_cold = h_cold_func(converged_T_wall)
            
            # Calculate overall heat transfer coefficient
            # 1/U = 1/h_hot + R_fouling_hot + t_plate/k_plate + R_fouling_cold + 1/h_cold
            t_plate = 0.0005  # 0.5 mm plate thickness
            U_calculated = 1 / (1/h_hot + config.fouling_factor_hot + 
                               t_plate/config.thermal_conductivity_plate_W_mK + 
                               config.fouling_factor_cold + 1/h_cold)
            
            # Calculate pressure drops
            delta_p_hot = calculate_delta_p_plate(hot_stream, plate_geom, hot_stream.mass_flow_kg_s)
            delta_p_cold = calculate_delta_p_plate(cold_stream, plate_geom, cold_stream.mass_flow_kg_s)
            
            # --- CHECKING THE DESIGN ---
            # Thermal Check: Is the provided area sufficient with the calculated U?
            A_provided = N_thermal * plate_geom['plate_area']
            Q_calculated = U_calculated * A_provided * delta_T_m
            
            # Check if heat duty is met
            if abs(Q_calculated - Q) / Q < 0.05:  # Within 5%
                # Hydraulic Check: Are pressure drops acceptable?
                if (delta_p_hot < config.max_pressure_drop_hot and 
                    delta_p_cold < config.max_pressure_drop_cold):
                    design_found = True
                    final_design = {
                        'plate_geom': plate_geom,
                        'U_calculated': U_calculated,
                        'delta_p_hot': delta_p_hot,
                        'delta_p_cold': delta_p_cold,
                        'A_provided': A_provided,
                        'Q_calculated': Q_calculated,
                        'h_hot': h_hot,
                        'h_cold': h_cold,
                        'num_passes': num_passes,
                        'T_wall_K': converged_T_wall
                    }
                    break
            
            # If pressure drop is too high, try more passes
            if delta_p_hot > config.max_pressure_drop_hot or delta_p_cold > config.max_pressure_drop_cold:
                num_passes += 1
                continue
            
            # If heat duty is not met, adjust U and recalculate
            U_assumed = U_calculated
            A_required = Q / (U_assumed * delta_T_m)
            N_thermal = math.ceil(A_required / plate_geom['plate_area'])
            N_total = N_thermal + 2
            plate_geom['num_plates'] = N_total
            max_passes = N_thermal / 2
        
        if not design_found:
            raise RuntimeError("Could not find a valid design within constraints.")
        
        # Prepare the final design specification
        equipment_specs = {
            'equipment_type': 'Plate & Frame Heat Exchanger',
            'design_basis': {
                'hot_flow_rate_kg_s': hot_stream.mass_flow_kg_s,
                'cold_flow_rate_kg_s': cold_stream.mass_flow_kg_s,
                'hot_inlet_temp_K': hot_stream.temperature_K,
                'hot_outlet_temp_K': T_hot_out,
                'cold_inlet_temp_K': cold_stream.temperature_K,
                'cold_outlet_temp_K': T_cold_out,
                'heat_duty_W': Q,
                'LMTD_K': LMTD,
                'temp_correction_factor': F_t,
                'corrected_delta_T_m_K': delta_T_m
            },
            'thermal_design': {
                'U_assumed_W_m2K': U_assumed,
                'U_calculated_W_m2K': final_design['U_calculated'],
                'A_required_m2': A_required,
                'A_provided_m2': final_design['A_provided'],
                'overdesign_percent': ((final_design['A_provided'] - A_required) / A_required) * 100,
                'h_hot_W_m2K': final_design['h_hot'],
                'h_cold_W_m2K': final_design['h_cold'],
                'wall_temp_K': final_design['T_wall_K'],
                'fouling_factor_hot_m2K_W': config.fouling_factor_hot,
                'fouling_factor_cold_m2K_W': config.fouling_factor_cold
            },
            'mechanical_design': {
                'num_plates': final_design['plate_geom']['num_plates'],
                'num_thermal_plates': N_thermal,
                'num_passes': final_design['num_passes'],
                'plate_area_m2': final_design['plate_geom']['plate_area'],
                'plate_width_m': final_design['plate_geom']['plate_width'],
                'plate_length_m': final_design['plate_geom']['plate_length'],
                'plate_gap_mm': final_design['plate_geom']['plate_gap'] * 1000,
                'port_diameter_mm': final_design['plate_geom']['port_diameter'] * 1000,
                'plate_material': 'Stainless Steel 316L',
                'gasket_material': 'Nitrile (NBR)',
                'shell_material': 'Stainless Steel 316L',  # Add this line
                'design_pressure_Pa': config.design_pressure,
                'corrosion_allowance_mm': config.corrosion_allowance
            },
            'hydraulic_design': {
                'hot_delta_p_Pa': final_design['delta_p_hot'],
                'cold_delta_p_Pa': final_design['delta_p_cold'],
                'hot_velocity_m_s': hot_velocity,
                'cold_velocity_m_s': cold_velocity,
                'max_pressure_drop_hot_Pa': config.max_pressure_drop_hot,
                'max_pressure_drop_cold_Pa': config.max_pressure_drop_cold
            }
        }
        
        # Create output streams
        hot_outlet = Stream(
            stream_id=f"{hot_stream.stream_id}_out",
            location=f"{hot_stream.location}_out",
            mass_flow_kg_s=hot_stream.mass_flow_kg_s,
            temperature_K=T_hot_out,
            pressure_Pa=hot_stream.pressure_Pa - final_design['delta_p_hot'],
            composition=hot_stream.composition.copy(),
            phase=hot_stream.phase,
            bulk_density_kg_m3=hot_stream.bulk_density_kg_m3
        )
        
        cold_outlet = Stream(
            stream_id=f"{cold_stream.stream_id}_out",
            location=f"{cold_stream.location}_out",
            mass_flow_kg_s=cold_stream.mass_flow_kg_s,
            temperature_K=T_cold_out,
            pressure_Pa=cold_stream.pressure_Pa - final_design['delta_p_cold'],
            composition=cold_stream.composition.copy(),
            phase=cold_stream.phase,
            bulk_density_kg_m3=cold_stream.bulk_density_kg_m3
        )
        
        return {
            'output_stream_hot': hot_outlet,
            'output_stream_cold': cold_outlet,
            'equipment_specs': equipment_specs,
            'warnings': warning_messages
        }
        
    except Exception as e:
        error_msg = f"Plate heat exchanger design failed: {e}."
        warnings.warn(error_msg)
        return {
            'equipment_specs': {'error': str(e)},
            'warnings': [error_msg]
        }

def design_shell_and_tube(hot_stream: Stream, cold_stream: Stream, 
                         config: HeatExchangerConfig) -> Dict[str, Any]:
    """
    Performs a full mechanical design of a Shell & Tube heat exchanger.
    
    This function implements the iterative design procedure for Shell & Tube heat exchangers,
    including thermal design, sizing, and pressure drop calculations using the Bell-Delaware method.
    
    Args:
        hot_stream: Stream object representing the hot fluid
        cold_stream: Stream object representing the cold fluid
        config: HeatExchangerConfig object with design parameters
        
    Returns:
        Dictionary containing the design results and specifications
        
    References:
    1. Kern, D. Q. (2019). Process Heat Transfer. CRC Press.
    2. Sinnott, R. K. (2005). Coulson & Richardson's Chemical Engineering: 
       Chemical Engineering Design, Volume 6. Butterworth-Heinemann.
    3. Bell, K. J. (1960). Final Report of the Cooperative Research Program on 
       Shell-and-Tube Heat Exchangers. University of Delaware.
    """
    warning_messages = []
    
    # Input validation
    if hot_stream.mass_flow_kg_s <= 0 or cold_stream.mass_flow_kg_s <= 0:
        raise ValueError("Mass flow rates must be positive.")
    
    if hot_stream.temperature_K <= cold_stream.temperature_K:
        raise ValueError("Hot stream temperature must be greater than cold stream temperature.")
    
    try:
        # === PHASE I: Initial Estimation ===
        # Calculate heat duty and outlet temperatures
        Q, T_hot_out, T_cold_out = calculate_energy_balance(hot_stream, cold_stream, config)
        
        # Calculate LMTD and correction factor
        LMTD = calculate_LMTD(hot_stream.temperature_K, T_hot_out, 
                             cold_stream.temperature_K, T_cold_out)
        F_t = get_temp_correction_factor_F(hot_stream.temperature_K, T_hot_out,
                                          cold_stream.temperature_K, T_cold_out,
                                          "shell_and_tube")
        delta_T_m = F_t * LMTD
        
        # Estimate initial U based on fluid types
        U_assumed = 1000.0  # W/m².K, typical for shell and tube heat exchangers
        
        # Calculate required area
        A_required = Q / (U_assumed * delta_T_m)
        
        # === ITERATIVE DESIGN LOOP ===
        MAX_ITERATIONS = 10
        design_found = False
        final_design = None
        
        for i in range(MAX_ITERATIONS):
            # --- PHASE II: Trial Geometry Specification ---
            # Select tube dimensions
            tube_od = config.tube_od_mm / 1000  # Convert to meters
            tube_id = config.tube_id_mm / 1000  # Convert to meters
            tube_length = config.tube_length_m
            tube_pitch = config.tube_pitch_mm / 1000  # Convert to meters
            
            # Calculate number of tubes
            N_t = math.ceil(A_required / (math.pi * tube_od * tube_length))
            
            # Estimate shell diameter from tube count using TEMA correlation
            # Source: Sinnott, R. K. (2005). Coulson & Richardson's Chemical Engineering: 
            # Chemical Engineering Design, Volume 6. Butterworth-Heinemann. Table 12.4.
            # D_s = d_o * (N_t / (K * N_p))^n
            # Where K and n are constants depending on tube layout and number of passes
            
            # Get TEMA constants for the current configuration
            if config.passes in TEMA_CONSTANTS[config.tube_layout]:
                tema_consts = TEMA_CONSTANTS[config.tube_layout][config.passes]
                K = tema_consts["K"]
                n = tema_consts["n"]
            else:
                # Use default values if the exact configuration is not in the table
                if config.tube_layout == "triangular":
                    K = 0.249  # Default for 2-pass triangular
                    n = 2.207
                else:  # square
                    K = 0.156  # Default for 2-pass square
                    n = 2.291
            
            D_s = tube_od * (N_t / (K * config.passes))**n
            
            # Select baffle spacing
            baffle_spacing = min(max(0.2 * D_s, 0.05), D_s)  # Between 0.2*D_s and D_s, min 0.05m
            
            # Create geometry dictionary
            geometry = {
                'tube_od': tube_od,
                'tube_id': tube_id,
                'tube_length': tube_length,
                'tube_pitch': tube_pitch,
                'tube_layout': config.tube_layout,
                'num_tubes': N_t,
                'num_passes': config.passes,
                'shell_id': D_s,
                'baffle_spacing': baffle_spacing,
                'baffle_cut': config.baffle_cut_percent / 100
            }
            
            # --- PHASE III: Rating and Checking ---
            # Instantiate Bell-Delaware calculator
            s_t_rater = BellDelawareCalculator(geometry, hot_stream, cold_stream, 
                                             hot_stream.temperature_K, cold_stream.temperature_K)
            
            # Calculate tube-side velocity
            tube_area = math.pi * (tube_id**2) / 4
            tubes_per_pass = N_t / config.passes
            total_tube_area_per_pass = tubes_per_pass * tube_area
            tube_velocity = cold_stream.mass_flow_kg_s / (total_tube_area_per_pass * cold_stream.bulk_density_kg_m3)
            
            # Define functions to calculate heat transfer coefficients given wall temperature
            def h_shell_func(T_wall):
                # For shell-side, we need to update the calculator with the new wall temperature
                return s_t_rater.calculate_h_shell()
            
            def h_tube_func(T_wall):
                return calculate_h_tube(cold_stream, tube_id, tube_velocity, T_wall)
            
            # Solve for the true wall temperature
            converged_T_wall = solve_wall_temperature(hot_stream, cold_stream, h_shell_func, h_tube_func)
            
            # Calculate heat transfer coefficients with converged wall temperature
            h_shell = h_shell_func(converged_T_wall)
            h_tube = h_tube_func(converged_T_wall)
            
            # Calculate overall heat transfer coefficient
            # 1/U = 1/h_shell + R_fouling_shell + t_wall/k_wall + R_fouling_tube + 1/h_tube
            t_wall = (tube_od - tube_id) / 2
            U_calculated = 1 / (1/h_shell + config.fouling_factor_hot + 
                               t_wall/config.thermal_conductivity_tube_W_mK + 
                               config.fouling_factor_cold + 1/h_tube)
            
            # Calculate pressure drops
            delta_p_shell = s_t_rater.calculate_delta_p_shell()
            delta_p_tube = calculate_delta_p_tube(cold_stream, geometry, 
                                                cold_stream.mass_flow_kg_s, converged_T_wall)
            
            # --- DECISION LOGIC ---
            # 1. Hydraulic Check
            if (delta_p_shell > config.max_pressure_drop_hot or 
                delta_p_tube > config.max_pressure_drop_cold):
                print(f"Iteration {i+1}: Pressure drop too high. Re-specifying geometry.")
                continue
            
            # 2. Thermal Check
            percent_diff_U = abs(U_calculated - U_assumed) / U_assumed
            
            if percent_diff_U < 0.10:  # Convergence criteria (10%)
                # And if pressure drops are okay...
                if (delta_p_shell < config.max_pressure_drop_hot and 
                    delta_p_tube < config.max_pressure_drop_cold):
                    design_found = True
                    final_design = {
                        'geometry': geometry,
                        'U_calculated': U_calculated,
                        'delta_p_shell': delta_p_shell,
                        'delta_p_tube': delta_p_tube,
                        'h_shell': h_shell,
                        'h_tube': h_tube,
                        'tube_velocity': tube_velocity,
                        'T_wall_K': converged_T_wall
                    }
                    break
            
            # 3. If not converged, update for next iteration
            U_assumed = U_calculated
            A_required = Q / (U_assumed * delta_T_m)
        
        if not design_found:
            raise RuntimeError("Could not find a valid design within constraints.")
        
        # Prepare the final design specification
        equipment_specs = {
            'equipment_type': 'Shell & Tube Heat Exchanger',
            'design_basis': {
                'hot_flow_rate_kg_s': hot_stream.mass_flow_kg_s,
                'cold_flow_rate_kg_s': cold_stream.mass_flow_kg_s,
                'hot_inlet_temp_K': hot_stream.temperature_K,
                'hot_outlet_temp_K': T_hot_out,
                'cold_inlet_temp_K': cold_stream.temperature_K,
                'cold_outlet_temp_K': T_cold_out,
                'heat_duty_W': Q,
                'LMTD_K': LMTD,
                'temp_correction_factor': F_t,
                'corrected_delta_T_m_K': delta_T_m
            },
            'thermal_design': {
                'U_assumed_W_m2K': U_assumed,
                'U_calculated_W_m2K': final_design['U_calculated'],
                'A_required_m2': A_required,
                'A_provided_m2': N_t * math.pi * tube_od * tube_length,
                'overdesign_percent': ((N_t * math.pi * tube_od * tube_length - A_required) / A_required) * 100,
                'h_shell_W_m2K': final_design['h_shell'],
                'h_tube_W_m2K': final_design['h_tube'],
                'wall_temp_K': final_design['T_wall_K'],
                'fouling_factor_hot_m2K_W': config.fouling_factor_hot,
                'fouling_factor_cold_m2K_W': config.fouling_factor_cold
            },
            'mechanical_design': {
                'shell_id_m': final_design['geometry']['shell_id'],
                'tube_od_mm': final_design['geometry']['tube_od'] * 1000,
                'tube_id_mm': final_design['geometry']['tube_id'] * 1000,
                'tube_length_m': final_design['geometry']['tube_length'],
                'tube_pitch_mm': final_design['geometry']['tube_pitch'] * 1000,
                'tube_layout': final_design['geometry']['tube_layout'],
                'num_tubes': final_design['geometry']['num_tubes'],
                'num_passes': final_design['geometry']['num_passes'],
                'baffle_spacing_m': final_design['geometry']['baffle_spacing'],
                'baffle_cut_percent': final_design['geometry']['baffle_cut'] * 100,
                'shell_material': 'Stainless Steel 316L',
                'tube_material': 'Stainless Steel 316L',
                'design_pressure_Pa': config.design_pressure,
                'corrosion_allowance_mm': config.corrosion_allowance
            },
            'hydraulic_design': {
                'shell_delta_p_Pa': final_design['delta_p_shell'],
                'tube_delta_p_Pa': final_design['delta_p_tube'],
                'tube_velocity_m_s': final_design['tube_velocity'],
                'max_pressure_drop_hot_Pa': config.max_pressure_drop_hot,
                'max_pressure_drop_cold_Pa': config.max_pressure_drop_cold
            }
        }
        
        # Create output streams
        hot_outlet = Stream(
            stream_id=f"{hot_stream.stream_id}_out",
            location=f"{hot_stream.location}_out",
            mass_flow_kg_s=hot_stream.mass_flow_kg_s,
            temperature_K=T_hot_out,
            pressure_Pa=hot_stream.pressure_Pa - final_design['delta_p_shell'],
            composition=hot_stream.composition.copy(),
            phase=hot_stream.phase,
            bulk_density_kg_m3=hot_stream.bulk_density_kg_m3
        )
        
        cold_outlet = Stream(
            stream_id=f"{cold_stream.stream_id}_out",
            location=f"{cold_stream.location}_out",
            mass_flow_kg_s=cold_stream.mass_flow_kg_s,
            temperature_K=T_cold_out,
            pressure_Pa=cold_stream.pressure_Pa - final_design['delta_p_tube'],
            composition=cold_stream.composition.copy(),
            phase=cold_stream.phase,
            bulk_density_kg_m3=cold_stream.bulk_density_kg_m3
        )
        
        return {
            'output_stream_hot': hot_outlet,
            'output_stream_cold': cold_outlet,
            'equipment_specs': equipment_specs,
            'warnings': warning_messages
        }
        
    except Exception as e:
        error_msg = f"Shell and tube heat exchanger design failed: {e}."
        warnings.warn(error_msg)
        return {
            'equipment_specs': {'error': str(e)},
            'warnings': [error_msg]
        }

def design_heat_exchanger(hot_stream: Stream, cold_stream: Stream, 
                         config: HeatExchangerConfig) -> Dict[str, Any]:
    """
    Designs a heat exchanger based on the process conditions and configuration.
    
    This function first selects the appropriate heat exchanger type (Shell & Tube or
    Plate & Frame) based on the process conditions, then performs the detailed design
    using the appropriate method.
    
    Args:
        hot_stream: Stream object representing the hot fluid
        cold_stream: Stream object representing the cold fluid
        config: HeatExchangerConfig object with design parameters
        
    Returns:
        Dictionary containing the design results and specifications
        
    References:
    1. Towler, G., & Sinnott, R. (2008). Chemical Engineering Design: Principles, 
       Practice and Economics of Plant and Process Design. Elsevier.
    2. Seider, W. D., et al. (2016). Product and Process Design Principles.
    """
    # Select the appropriate heat exchanger type
    if config.exchanger_type == "auto":
        exchanger_type = select_exchanger_type(hot_stream, cold_stream)
    else:
        exchanger_type = config.exchanger_type
    
    # Design the heat exchanger based on the selected type
    if exchanger_type == "Plate & Frame":
        return design_plate_exchanger(hot_stream, cold_stream, config)
    else:  # Shell & Tube
        return design_shell_and_tube(hot_stream, cold_stream, config)

# Test case
if __name__ == "__main__":
    # Create test streams
    hot_stream = Stream(
        stream_id="hot_water_01",
        location="he_inlet",
        mass_flow_kg_s=5.0,  # 5 kg/s of hot water
        temperature_K=363.15,  # 90°C
        pressure_Pa=200000,  # 2 bar
        composition={"water": 1.0},
        phase="liquid",
        bulk_density_kg_m3=get_water_density(363.15)
    )
    
    cold_stream = Stream(
        stream_id="cold_water_01",
        location="he_inlet",
        mass_flow_kg_s=5.0,  # 5 kg/s of cold water
        temperature_K=298.15,  # 25°C
        pressure_Pa=200000,  # 2 bar
        composition={"water": 1.0},
        phase="liquid",
        bulk_density_kg_m3=get_water_density(298.15)
    )
    
    # Create a test configuration with a design target
    test_config = HeatExchangerConfig()
    test_config.cold_outlet_temp_K = 333.15  # Target cold outlet temperature of 60°C
    
    # Test design
    print("Heat Exchanger Design Results:")
    print("=" * 50)
    design_result = design_heat_exchanger(hot_stream, cold_stream, test_config)
    
    specs = design_result['equipment_specs']
    print(f"Equipment Type: {specs['equipment_type']}")
    print(f"Heat Duty: {specs['design_basis']['heat_duty_W']:.2f} W")
    print(f"Overall U: {specs['thermal_design']['U_calculated_W_m2K']:.2f} W/m².K")
    print(f"Area: {specs['thermal_design']['A_provided_m2']:.2f} m²")
    print(f"Wall Temperature: {specs['thermal_design']['wall_temp_K']:.2f} K ({specs['thermal_design']['wall_temp_K']-273.15:.2f}°C)")
    
    if 'mechanical_design' in specs:
        if specs['equipment_type'] == 'Plate & Frame Heat Exchanger':
            print(f"Number of Plates: {specs['mechanical_design']['num_plates']}")
            print(f"Number of Passes: {specs['mechanical_design']['num_passes']}")
        else:  # Shell & Tube
            print(f"Shell Diameter: {specs['mechanical_design']['shell_id_m']:.2f} m")
            print(f"Number of Tubes: {specs['mechanical_design']['num_tubes']}")
            print(f"Number of Passes: {specs['mechanical_design']['num_passes']}")
    
    if 'hydraulic_design' in specs:
        print(f"Hot Side ΔP: {specs['hydraulic_design']['hot_delta_p_Pa']:.2f} Pa")
        print(f"Cold Side ΔP: {specs['hydraulic_design']['cold_delta_p_Pa']:.2f} Pa")
    
    if design_result['warnings']:
        print("\nDesign Warnings:")
        for warning in design_result['warnings']:
            print(f"  - {warning}")