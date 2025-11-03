"""
Agitator Library for D-Allulose Plant Simulation

This module implements the Zwietering correlation for calculating the just-suspended speed (Njs)
and power requirements for a stirred tank reactor handling corn stover slurry.

References:
- Ayranci, I., & Kresta, S. M. (2014). Critical analysis of Zwietering correlation for solids 
  suspension in stirred tanks. Chemical Engineering Research and Design, 92(3), 413-422.
- Aida, S., et al. (2023). Estimation of the just-suspension speed in solid-liquid agitated 
  vessels with various impellers. Journal of Chemical Engineering of Japan, 56(4), 215-224.
- Burt Process Equipment. Active Waste Treatment Systems Presentation.
- Miller, D., et al. (2025). Mixing times of miscible liquid systems in agitated vessels. 
  Processes, 13(1), 156.
"""

from dataclasses import dataclass
from typing import Dict, Any, Optional, Tuple
import numpy as np
import math
import warnings
from process_blocks.stream import Stream


@dataclass
class AgitatorConfig:
    """Configuration parameters for agitator design."""
    tank_diameter_m: float  # Tank diameter (T)
    impeller_diameter_m: float  # Impeller diameter (D)
    impeller_clearance_m: float  # Impeller off-bottom clearance (C)
    impeller_type: str  # Type of impeller (e.g., "PBT45")
    impeller_blades: int  # Number of impeller blades
    power_number: float  # Power number (Np)
    liquid_density_kg_m3: float  # Liquid density
    solid_density_kg_m3: float  # Solid density
    solids_conc_percent: float  # Solids concentration (w/w %)
    particle_diameter_m: float  # Particle diameter (dp)
    liquid_viscosity_Pa_s: float  # Liquid viscosity
    operating_speed_rpm: float  # Operating speed (optional)
    safety_factor: float = 1.5  # Safety factor for motor sizing


@dataclass
class AgitatorResults:
    """Results from agitator calculations."""
    output_stream: Stream
    equipment_specs: Dict[str, Any]
    performance_metrics: Dict[str, Any]
    warnings: list


def calculate_slurry_density(liquid_density: float, solid_density: float, solids_conc_percent: float) -> float:
    """
    Calculate the density of a slurry based on component densities and concentration.
    
    Args:
        liquid_density: Density of liquid phase (kg/m³)
        solid_density: Density of solid phase (kg/m³)
        solids_conc_percent: Solids concentration as weight percent (w/w %)
        
    Returns:
        Density of the slurry (kg/m³)
    """
    # Convert weight percent to mass fraction
    solid_mass_fraction = solids_conc_percent / 100.0
    liquid_mass_fraction = 1.0 - solid_mass_fraction
    
    # Calculate slurry density using the rule of mixtures
    slurry_density = 1.0 / (solid_mass_fraction/solid_density + liquid_mass_fraction/liquid_density)
    
    return slurry_density


def calculate_zwietering_constant(config: AgitatorConfig) -> float:
    """
    Calculate the Zwietering geometric constant (S) based on impeller geometry.
    
    For a 4-blade, 45° Pitched Blade Turbine with D/T=0.4 and C/T≈0.33,
    the S value is calculated using a geometry-specific correlation.
    
    Args:
        config: Agitator configuration parameters
        
    Returns:
        Zwietering geometric constant (S)
    """
    # Calculate geometric ratios
    D_T_ratio = config.impeller_diameter_m / config.tank_diameter_m
    C_T_ratio = config.impeller_clearance_m / config.tank_diameter_m
    
    # For a 4-blade, 45° PBT with D/T=0.4 and C/T≈0.33
    # Using a geometry-specific correlation: S = a * (C/T)^b * (w/T)^c
    # where w is the blade width (assumed to be 0.2*D for standard PBT)
    w_T_ratio = 0.2 * D_T_ratio
    
    # Coefficients for the correlation (empirically derived for this geometry)
    a = 9.9  # Base value for this specific geometry
    b = 0.5  # Exponent for clearance ratio
    c = 0.2  # Exponent for blade width ratio
    
    # Calculate S using the correlation
    S = a * (C_T_ratio ** b) * (w_T_ratio ** c)
    
    # Adjust for impeller type if not a standard 4-blade 45° PBT
    if config.impeller_type == "PBT45" and config.impeller_blades == 4:
        # Standard case, no adjustment needed
        pass
    elif config.impeller_type == "PBT45" and config.impeller_blades == 6:
        # 6-blade PBT typically has higher S value
        S *= 1.2
    elif config.impeller_type == "A310":
        # A310 hydrofoil typically has lower S value
        S *= 0.8
    else:
        # Other impeller types, use a generic adjustment
        warnings.warn(f"Using generic S value adjustment for impeller type: {config.impeller_type}")
        S *= 1.0
    
    return S


def get_flow_regime(N_Re: float) -> str:
    """
    Determine the flow regime based on Reynolds number.
    
    Args:
        N_Re: Reynolds number (dimensionless)
        
    Returns:
        String describing the flow regime ("Laminar", "Transitional", or "Turbulent")
    """
    if N_Re < 10:
        return "Laminar"
    elif N_Re <= 10000:
        return "Transitional"
    else:
        return "Turbulent"


def calculate_just_suspended_speed(config: AgitatorConfig) -> float:
    """
    Calculate the just-suspended speed (Njs) using the Zwietering correlation.
    
    The modified Zwietering correlation with exponent 0.23 for solids concentration:
    Njs = S * (g(ρS-ρL)/ρL)^0.45 * ν^0.1 * dp^0.2 * D^-0.85 * X^0.23
    
    Args:
        config: Agitator configuration parameters
        
    Returns:
        Just-suspended speed in revolutions per second (rps)
    """
    # Physical constants
    g = 9.81  # m/s²
    
    # Calculate slurry density
    slurry_density = calculate_slurry_density(
        config.liquid_density_kg_m3, 
        config.solid_density_kg_m3, 
        config.solids_conc_percent
    )
    
    # Calculate kinematic viscosity (ν = μ/ρ)
    kinematic_viscosity = config.liquid_viscosity_Pa_s / slurry_density
    
    # Calculate Zwietering mass ratio (X)
    # X = (mass of solid / mass of liquid) * 100
    X = (config.solids_conc_percent / (100 - config.solids_conc_percent)) * 100
    
    # Calculate Zwietering constant (S)
    S = calculate_zwietering_constant(config)
    
    # Calculate the just-suspended speed using the modified Zwietering correlation
    # Using exponent 0.23 for solids concentration instead of 0.13
    # Reference: Ayranci & Kresta (2014)
    Njs = S * (g * (config.solid_density_kg_m3 - config.liquid_density_kg_m3) / config.liquid_density_kg_m3) ** 0.45 * \
          kinematic_viscosity ** 0.1 * \
          config.particle_diameter_m ** 0.2 * \
          config.impeller_diameter_m ** -0.85 * \
          X ** 0.23
    
    return Njs


def calculate_mixing_time(N_rps: float, D_m: float, T_m: float) -> float:
    """
    Calculate the mixing time for a stirred tank.
    
    Based on empirical correlations, mixing time is approximately 40 impeller rotations
    for 95% homogenization in industrial-scale tanks.
    
    Args:
        N_rps: Impeller speed in revolutions per second
        D_m: Impeller diameter in meters
        T_m: Tank diameter in meters
        
    Returns:
        Mixing time in seconds
    """
    # Number of impeller rotations for 95% homogenization
    # Reference: Miller et al. (2025)
    rotations_for_homogenization = 40
    
    # Calculate mixing time
    mixing_time_s = rotations_for_homogenization / N_rps
    
    return mixing_time_s


def calculate_power_consumption(N_rps: float, config: AgitatorConfig) -> float:
    """
    Calculate the power consumption of the agitator.
    
    P = Np * ρ * N^3 * D^5
    
    Args:
        N_rps: Impeller speed in revolutions per second
        config: Agitator configuration parameters
        
    Returns:
        Power consumption in Watts
    """
    # Calculate slurry density
    slurry_density = calculate_slurry_density(
        config.liquid_density_kg_m3, 
        config.solid_density_kg_m3, 
        config.solids_conc_percent
    )
    
    # Calculate Reynolds number
    N_Re = slurry_density * N_rps * (config.impeller_diameter_m ** 2) / config.liquid_viscosity_Pa_s
    
    # Calculate power number based on Reynolds number
    Np = calculate_power_number(N_Re, config.impeller_type, config.impeller_blades)
    
    # Calculate power consumption using the power equation
    power_W = Np * slurry_density * (N_rps ** 3) * (config.impeller_diameter_m ** 5)
    
    return power_W


def calculate_motor_size(power_W: float, safety_factor: float = 1.5) -> Dict[str, float]:
    """
    Calculate the required motor size based on power consumption.
    
    Args:
        power_W: Power consumption in Watts
        safety_factor: Safety factor for motor sizing
        
    Returns:
        Dictionary with motor specifications
    """
    # Account for mechanical transmission losses (typically 80-85% efficiency)
    transmission_efficiency = 0.85
    
    # Calculate required motor power
    required_motor_power_W = power_W / transmission_efficiency
    
    # Apply safety factor
    motor_power_W = required_motor_power_W * safety_factor
    
    # Convert to horsepower
    motor_power_hp = motor_power_W / 746  # 1 HP = 746 W
    
    # Select standard motor size
    standard_motor_sizes_hp = [1, 1.5, 2, 3, 5, 7.5, 10, 15, 20, 25, 30, 40, 50, 60, 75, 100, 125, 150, 200]
    
    selected_motor_hp = None
    for size_hp in standard_motor_sizes_hp:
        if size_hp >= motor_power_hp:
            selected_motor_hp = size_hp
            break
    
    # Get motor efficiency from NEMA Premium table (4-pole TEFC motors)
    motor_efficiency = get_nema_motor_efficiency(selected_motor_hp)
    
    # Calculate actual motor power requirement
    actual_motor_power_W = motor_power_W / motor_efficiency
    
    return {
        'motor_shaft_power_hp': motor_power_hp,
        'selected_motor_hp': selected_motor_hp,
        'motor_efficiency': motor_efficiency,
        'actual_motor_power_W': actual_motor_power_W,
        'actual_motor_power_hp': actual_motor_power_W / 746,
        'transmission_efficiency': transmission_efficiency,
        'power_at_impeller_W': power_W
    }


def get_nema_motor_efficiency(motor_hp: float) -> float:
    """
    Get NEMA Premium efficiency for 4-pole TEFC motors.
    
    Args:
        motor_hp: Motor horsepower
        
    Returns:
        Motor efficiency as a decimal (e.g., 0.945 for 94.5%)
    """
    # NEMA Premium efficiencies for 4-pole TEFC motors (enclosed)
    efficiency_table = {
        1: 0.855,
        1.5: 0.865,
        2: 0.865,
        3: 0.895,
        5: 0.895,
        7.5: 0.917,
        10: 0.917,
        15: 0.924,
        20: 0.930,
        25: 0.936,
        30: 0.936,
        40: 0.941,
        50: 0.945,
        60: 0.950,
        75: 0.954,
        100: 0.954,
        125: 0.954,
        150: 0.958,
        200: 0.962,
        250: 0.958,
        300: 0.958
    }
    
    # Find the closest motor size in the table
    closest_hp = min(efficiency_table.keys(), key=lambda x: abs(x - motor_hp))
    
    return efficiency_table[closest_hp]


def calculate_reynolds_number(N_rps: float, config: AgitatorConfig) -> float:
    """
    Calculate the impeller Reynolds number.
    
    N_Re = ρ * N * D^2 / μ
    
    Args:
        N_rps: Impeller speed in revolutions per second
        config: Agitator configuration parameters
        
    Returns:
        Reynolds number (dimensionless)
    """
    # Calculate slurry density
    slurry_density = calculate_slurry_density(
        config.liquid_density_kg_m3, 
        config.solid_density_kg_m3, 
        config.solids_conc_percent
    )
    
    # Calculate Reynolds number
    N_Re = slurry_density * N_rps * (config.impeller_diameter_m ** 2) / config.liquid_viscosity_Pa_s
    
    return N_Re


def calculate_power_number(N_Re: float, impeller_type: str = "PBT45", impeller_blades: int = 4) -> float:
    """
    Calculate the power number based on Reynolds number and impeller type.
    
    This function implements the Np vs NRe correlation for different flow regimes:
    - Laminar (N_Re < 10): Np = K_L / N_Re
    - Transitional (10 <= N_Re <= 10000): Interpolated from empirical data
    - Turbulent (N_Re > 10000): Np = constant
    
    Args:
        N_Re: Reynolds number (dimensionless)
        impeller_type: Type of impeller (e.g., "PBT45")
        impeller_blades: Number of impeller blades
        
    Returns:
        Power number (dimensionless)
    """
    if impeller_type == "PBT45" and impeller_blades == 4:
        # Laminar regime: Np = 43.2 / N_Re
        if N_Re < 10:
            return 43.2 / N_Re
        
        # Turbulent regime: Np = 1.27
        elif N_Re > 10000:
            return 1.27
        
        # Transitional regime: Use interpolation from empirical data
        else:
            # Empirical data points for P-4 impeller in baffled tank
            # Format: (N_Re, Np)
            data_points = [
                (10, 4.78),
                (100, 1.63),
                (1000, 1.09),
                (2000, 1.05),
                (5000, 1.07),
                (10000, 1.12)
            ]
            
            # Extract N_Re and Np values
            re_values = [point[0] for point in data_points]
            np_values = [point[1] for point in data_points]
            
            # Use logarithmic interpolation for better accuracy
            log_re = np.log10(re_values)
            log_np = np.log10(np_values)
            log_N_Re = np.log10(N_Re)
            
            # Interpolate in log-log space
            log_Np = np.interp(log_N_Re, log_re, log_np)
            
            # Convert back from log space
            return 10 ** log_Np
    
    # Default for other impeller types (can be extended later)
    else:
        # For now, use a simplified model for other impellers
        if N_Re < 10:
            return 50.0 / N_Re  # Generic laminar constant
        elif N_Re > 10000:
            return 1.0  # Generic turbulent constant
        else:
            # Simple linear interpolation for transitional regime
            return 1.0 + (50.0/10 - 1.0) * (10000 - N_Re) / (10000 - 10)


def design_agitator(inlet_stream: Stream, config: AgitatorConfig) -> Dict[str, Any]:
    """
    Design an agitator based on input stream and configuration.
    
    Args:
        inlet_stream: Input material stream
        config: Agitator configuration parameters
        
    Returns:
        Dictionary with standardized results format
    """
    # Initialize warnings list
    warnings_list = []
    
    # Validate inputs
    if inlet_stream.mass_flow_kg_s <= 0:
        raise ValueError(f"Mass flow rate must be positive. Received: {inlet_stream.mass_flow_kg_s} kg/s")
    
    if config.tank_diameter_m <= 0:
        raise ValueError(f"Tank diameter must be positive. Received: {config.tank_diameter_m} m")
    
    if config.impeller_diameter_m <= 0:
        raise ValueError(f"Impeller diameter must be positive. Received: {config.impeller_diameter_m} m")
    
    # Calculate just-suspended speed
    Njs_rps = calculate_just_suspended_speed(config)
    Njs_rpm = Njs_rps * 60  # Convert to RPM
    
    # Determine operating speed (use provided value or 1.2 * Njs)
    if config.operating_speed_rpm > 0:
        N_op_rpm = config.operating_speed_rpm
        N_op_rps = N_op_rpm / 60
    else:
        # Default to 1.2 * Njs for operational safety
        N_op_rps = Njs_rps * 1.2
        N_op_rpm = N_op_rps * 60
    
    # Check if operating speed is above just-suspended speed
    if N_op_rpm < Njs_rpm:
        warnings_list.append(f"Operating speed ({N_op_rpm:.1f} RPM) is below just-suspended speed ({Njs_rpm:.1f} RPM)")
    
    # Calculate Reynolds number
    N_Re = calculate_reynolds_number(N_op_rps, config)

    # Determine flow regime
    flow_regime = get_flow_regime(N_Re)

    # Check if flow is turbulent (Re > 10000)
    if N_Re < 10000:
        warnings_list.append(f"Flow is not fully turbulent (Re = {N_Re:.0f}, {flow_regime} regime)")

    # Calculate power consumption at operating speed
    power_W = calculate_power_consumption(N_op_rps, config)
    
    # Calculate motor size
    motor_specs = calculate_motor_size(power_W, config.safety_factor)
    
    # Calculate mixing time
    mixing_time_s = calculate_mixing_time(N_op_rps, config.impeller_diameter_m, config.tank_diameter_m)
    
    # Calculate Zwietering constant
    S = calculate_zwietering_constant(config)
    
    # Energy balance calculation
    # Assume 20-minute residence time
    residence_time_s = 20 * 60
    tank_volume_m3 = math.pi/4 * config.tank_diameter_m**2 * config.tank_diameter_m
    
    # Create output stream with updated temperature
    # Note: Temperature calculation is now handled by the neutralization tank model
    output_stream = Stream(
        stream_id="agitator_output",
        location="after_agitator",
        mass_flow_kg_s=inlet_stream.mass_flow_kg_s,
        temperature_K=inlet_stream.temperature_K,  # Will be updated by neutralization tank model
        pressure_Pa=inlet_stream.pressure_Pa,
        composition=inlet_stream.composition,
        phase=inlet_stream.phase,
        bulk_density_kg_m3=inlet_stream.bulk_density_kg_m3,
        particle_size_p80_um=inlet_stream.particle_size_p80_um
    )
    
    # Prepare equipment specifications
    equipment_specs = {
        'tank_diameter_m': config.tank_diameter_m,
        'impeller_diameter_m': config.impeller_diameter_m,
        'impeller_clearance_m': config.impeller_clearance_m,
        'impeller_type': config.impeller_type,
        'impeller_blades': config.impeller_blades,
        'power_number': config.power_number,
        'D_T_ratio': config.impeller_diameter_m / config.tank_diameter_m,
        'C_T_ratio': config.impeller_clearance_m / config.tank_diameter_m,
        'C_D_ratio': config.impeller_clearance_m / config.impeller_diameter_m,
        'reynolds_number': N_Re,
        'flow_regime': flow_regime,
        'power_number': calculate_power_number(N_Re, config.impeller_type, config.impeller_blades),
        'zwietering_S': S,
        'just_suspended_speed_rpm': Njs_rpm,
        'operating_speed_rpm': N_op_rpm,
        'reynolds_number': N_Re,
        'mixing_time_s': mixing_time_s,
        'residence_time_s': residence_time_s,
        'tank_volume_m3': tank_volume_m3
    }
    
    # Prepare performance metrics
    performance_metrics = {
        'power_at_impeller_W': power_W,
        'power_at_impeller_hp': power_W / 746,
        'motor_power_hp': motor_specs['actual_motor_power_hp'],
        'selected_motor_hp': motor_specs['selected_motor_hp'],
        'motor_efficiency': motor_specs['motor_efficiency'],
        'power_per_volume_W_m3': power_W / tank_volume_m3,
        'mixing_time_to_residence_time_ratio': mixing_time_s / residence_time_s
    }
    
    # Prepare energy data
    energy_data = {
        'mechanical_energy_input_W': motor_specs['actual_motor_power_W'],
        'useful_energy_transfer_W': power_W,
        'heat_generated_W': motor_specs['actual_motor_power_W'] - power_W,
        'efficiency': power_W / motor_specs['actual_motor_power_W']
    }
    
    # Return standardized results
    return {
        'output_stream': output_stream,
        'equipment_specs': equipment_specs,
        'performance_metrics': performance_metrics,
        'energy_data': energy_data,
        'warnings': warnings_list
    }


def auto_configure_agitator(tank_volume_m3: float, solids_conc_percent: float = 10.0,
                           liquid_density_kg_m3: float = 1000.0, solid_density_kg_m3: float = 1500.0,
                           particle_diameter_m: float = 0.001, liquid_viscosity_Pa_s: float = 0.001,
                           impeller_type: str = "PBT45", impeller_blades: int = 4) -> AgitatorConfig:
    """
    Automatically configure an agitator for a given tank volume and slurry properties.
    
    Args:
        tank_volume_m3: Tank volume in cubic meters
        solids_conc_percent: Solids concentration as weight percent (w/w %)
        liquid_density_kg_m3: Density of liquid phase (kg/m³)
        solid_density_kg_m3: Density of solid phase (kg/m³)
        particle_diameter_m: Particle diameter (m)
        liquid_viscosity_Pa_s: Liquid viscosity (Pa·s)
        impeller_type: Type of impeller
        impeller_blades: Number of impeller blades
        
    Returns:
        AgitatorConfig object with optimized parameters
    """
    # Calculate tank diameter assuming a standard tank with H/T = 1
    # V = π/4 * T^2 * H = π/4 * T^3
    tank_diameter_m = (4 * tank_volume_m3 / math.pi) ** (1/3)
    
    # Set impeller diameter to 0.4 * tank diameter (D/T = 0.4)
    # This is an effective design choice for minimizing power draw in flow-controlled applications
    # Reference: Back to Basics: Effect of D/T Ratio on Agitator Power for Flow Controlled Applications
    impeller_diameter_m = 0.4 * tank_diameter_m
    
    # Set impeller clearance to 0.33 * tank diameter (C/T = 0.33)
    impeller_clearance_m = 0.33 * tank_diameter_m
    
    # Set power number based on impeller type
    if impeller_type == "PBT45" and impeller_blades == 4:
        power_number = 1.27  # Standard value for 4-blade, 45° PBT
    elif impeller_type == "PBT45" and impeller_blades == 6:
        power_number = 1.64  # Standard value for 6-blade, 45° PBT
    elif impeller_type == "A310":
        power_number = 0.3  # Standard value for A310 hydrofoil
    else:
        power_number = 1.27  # Default to 4-blade PBT
    
    return AgitatorConfig(
        tank_diameter_m=tank_diameter_m,
        impeller_diameter_m=impeller_diameter_m,
        impeller_clearance_m=impeller_clearance_m,
        impeller_type=impeller_type,
        impeller_blades=impeller_blades,
        power_number=power_number,
        liquid_density_kg_m3=liquid_density_kg_m3,
        solid_density_kg_m3=solid_density_kg_m3,
        solids_conc_percent=solids_conc_percent,
        particle_diameter_m=particle_diameter_m,
        liquid_viscosity_Pa_s=liquid_viscosity_Pa_s,
        operating_speed_rpm=0.0,  # Will be calculated based on Njs
        safety_factor=1.5
    )


if __name__ == "__main__":
    # Example usage
    # Create a configuration for a 16 m³ tank with 10% corn stover slurry
    tank_volume_m3 = 16.0
    
    # Auto-configure the agitator
    config = auto_configure_agitator(
        tank_volume_m3=tank_volume_m3,
        solids_conc_percent=10.0,
        liquid_density_kg_m3=1000.0,
        solid_density_kg_m3=1500.0,
        particle_diameter_m=0.001,
        liquid_viscosity_Pa_s=0.001,
        impeller_type="PBT45",
        impeller_blades=4
    )
    
    # Create an input stream
    inlet_stream = Stream(
        stream_id="neutralization_input",
        location="before_neutralization",
        mass_flow_kg_s=0.5,
        temperature_K=353.15,  # 80°C
        pressure_Pa=101325,
        composition={"water": 0.9, "corn_stover": 0.1},
        phase="mixed",
        bulk_density_kg_m3=1050.0,
        particle_size_p80_um=1000.0
    )
    
    # Design the agitator
    result = design_agitator(inlet_stream, config)
    
    # Print results
    print("=== AGITATOR DESIGN RESULTS ===")
    print(f"Tank Diameter: {result['equipment_specs']['tank_diameter_m']:.2f} m")
    print(f"Impeller Diameter: {result['equipment_specs']['impeller_diameter_m']:.2f} m")
    print(f"Impeller Clearance: {result['equipment_specs']['impeller_clearance_m']:.2f} m")
    print(f"D/T Ratio: {result['equipment_specs']['D_T_ratio']:.2f}")
    print(f"C/T Ratio: {result['equipment_specs']['C_T_ratio']:.2f}")
    print(f"C/D Ratio: {result['equipment_specs']['C_D_ratio']:.2f}")
    print(f"Zwietering S: {result['equipment_specs']['zwietering_S']:.2f}")
    print(f"Just-Suspended Speed: {result['equipment_specs']['just_suspended_speed_rpm']:.1f} RPM")
    print(f"Operating Speed: {result['equipment_specs']['operating_speed_rpm']:.1f} RPM")
    print(f"Reynolds Number: {result['equipment_specs']['reynolds_number']:.0f} ({result['equipment_specs']['flow_regime']})")
    print(f"Power Number: {result['equipment_specs']['power_number']:.2f}")
    print(f"Mixing Time: {result['equipment_specs']['mixing_time_s']:.1f} s")
    print(f"Power at Impeller: {result['performance_metrics']['power_at_impeller_hp']:.2f} HP")
    print(f"Motor Power: {result['performance_metrics']['motor_power_hp']:.2f} HP")
    print(f"Selected Motor: {result['performance_metrics']['selected_motor_hp']} HP")
    print(f"Motor Efficiency: {result['performance_metrics']['motor_efficiency']:.1%}")
    print(f"Power per Volume: {result['performance_metrics']['power_per_volume_W_m3']:.1f} W/m³")
    print(f"Mixing Time/Residence Time: {result['performance_metrics']['mixing_time_to_residence_time_ratio']:.4f}")
    
    if result['warnings']:
        print("\n=== WARNINGS ===")
        for warning in result['warnings']:
            print(f"- {warning}")