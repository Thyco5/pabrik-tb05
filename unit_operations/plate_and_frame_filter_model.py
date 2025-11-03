# unit_operations/plate_and_frame_filter_model.py
"""
Plate and Frame Filter Press Model for D-Allulose Plant Simulation

This module implements a model for a plate and frame filter press used for dewatering
hydrolyzed lignocellulosic biomass slurries in the D-Allulose production process.

References:
1. Kinnarinen, T. (2014). "Pressure filtration characteristics of enzymatically hydrolyzed biomass suspensions"
2. Couper, J.R., et al. (2012). "Chemical Process Equipment: Selection and Design"
3. Peters, M.S., et al. "Plant Design and Economics for Chemical Engineers"
4. Telis, V.R.N., et al. (2007). "Viscosity of aqueous sugar solutions"
5. Sinnott, R.K. "Chemical Engineering Design"
6. Walas, S.M. "Chemical Process Equipment: Selection and Design"
"""

from dataclasses import dataclass
from typing import Dict, Any, Optional, Tuple
import math
import warnings
import numpy as np
from scipy.interpolate import interp2d

try:
    from process_blocks.stream import Stream
except ImportError:
    @dataclass
    class Stream:
        stream_id: str
        location: str
        mass_flow_kg_s: float
        temperature_K: float
        pressure_Pa: float
        composition: Dict[str, float]
        phase: str = "mixed"
        bulk_density_kg_m3: float = 0.0
        particle_size_p80_um: float = 0.0

@dataclass
class FilterPressConfig:
    """Configuration parameters for plate and frame filter press design."""
    
    # Operating parameters
    operating_pressure_bar: float = 15.0  # Operating pressure (bar)
    target_cake_solids_percent: float = 35.0  # Target dry solids in cake (%)
    solids_capture_efficiency: float = 0.995  # Solids capture efficiency
    
    # Cake properties
    alpha_0: float = 1e12  # Intrinsic specific cake resistance at unit pressure (m/kg)
    compressibility_coeff: float = 0.8  # Cake compressibility coefficient (s)
    filter_medium_resistance: float = 1e10  # Filter medium resistance (1/m)
    
    # Washing parameters
    wash_ratio: float = 1.5  # Volume of wash liquid per volume of cake void space
    
    # Air blow parameters
    air_blow_pressure_bar: float = 2.8  # Air blow pressure (bar)
    air_blow_time_min: float = 5.0  # Air blow duration (minutes)
    
    # Mechanical parameters
    plate_size_m: float = 1.2  # Square plate side length (m)
    cake_thickness_m: float = 0.032  # Cake thickness (m)
    hydraulic_pressure_bar: float = 250.0  # Hydraulic system pressure (bar)
    safety_factor: float = 1.15  # Safety factor for clamping force
    
    # Cycle time parameters
    mechanical_time_min: float = 45.0  # Non-filtration time for small presses (minutes)
    plate_shifting_speed_plates_per_min: float = 7.0  # Plate shifting speed

def calculate_filtrate_viscosity(temperature_c: float, total_sugar_conc_percent: float) -> float:
    """
    Calculate the dynamic viscosity of sugar solution using interpolation of experimental data.
    
    This function uses 2D interpolation of experimental data from Telis et al. (2007)
    for glucose solutions as a proxy for mixed sugar solutions.
    
    Args:
        temperature_c: Temperature in Celsius
        total_sugar_conc_percent: Total sugar concentration in % w/w
        
    Returns:
        Dynamic viscosity in Pa·s
        
    References:
        1. Telis, V.R.N., et al. (2007). "Viscosity of aqueous sugar solutions"
    """
    # Experimental data from Telis et al. (2007) for glucose solutions
    # Temperature (°C) vs. Concentration (% w/w) matrix
    temperatures = np.array([0, 10, 20, 30, 40, 50, 60, 70, 80])
    concentrations = np.array([10, 20, 30, 40, 50, 60])
    
    # Viscosity values in mPa·s (cP)
    # Rows: temperatures, Columns: concentrations
    viscosity_data = np.array([
        [3.0, 5.0, 8.0, 13.0, 22.0, 40.0],  # 0°C
        [2.0, 3.0, 5.0, 8.0, 13.0, 22.0],   # 10°C
        [1.5, 2.0, 3.0, 5.0, 8.0, 13.0],    # 20°C
        [1.2, 1.5, 2.0, 3.0, 5.0, 8.0],     # 30°C
        [1.0, 1.2, 1.5, 2.0, 3.0, 5.0],     # 40°C
        [0.9, 1.0, 1.2, 1.5, 2.0, 3.0],     # 50°C
        [0.8, 0.9, 1.0, 1.2, 1.5, 2.0],     # 60°C
        [0.7, 0.8, 0.9, 1.0, 1.2, 1.5],     # 70°C
        [0.6, 0.7, 0.8, 0.9, 1.0, 1.2]      # 80°C
    ])
    
    # Create interpolation function
    try:
        f = interp2d(concentrations, temperatures, viscosity_data, kind='linear')
        
        # Ensure inputs are within bounds
        temp = max(min(temperature_c, 80), 0)
        conc = max(min(total_sugar_conc_percent, 60), 10)
        
        # Interpolate viscosity
        viscosity_mPa_s = float(f(conc, temp))
        
        # Convert from mPa·s to Pa·s
        viscosity_Pa_s = viscosity_mPa_s * 0.001
        
        return viscosity_Pa_s
    except:
        # Fallback to simplified model if interpolation fails
        # Using Arrhenius-like equation with typical values
        R = 8.314  # J/mol·K
        T_K = temperature_c + 273.15
        
        # Base viscosity at 20°C for 20% sugar solution
        mu_ref = 0.002  # Pa·s
        E_a = 20000 + 500 * total_sugar_conc_percent  # J/mol, increases with concentration
        
        # Calculate viscosity using Arrhenius equation
        viscosity = mu_ref * math.exp(E_a/R * (1/T_K - 1/293.15))
        
        return viscosity

def calculate_filtrate_density(temperature_c: float, total_sugar_conc_percent: float) -> float:
    """
    Calculate the density of sugar solution using polynomial model.
    
    This function uses a second-order polynomial model with temperature correction
    based on data for sugar solutions.
    
    Args:
        temperature_c: Temperature in Celsius
        total_sugar_conc_percent: Total sugar concentration in % w/w
        
    Returns:
        Density in kg/m³
        
    References:
        1. Sugar Solution Density - Chemistry LibreTexts
    """
    # Polynomial coefficients for glucose solution at 20°C
    # ρ = a1 + a2*C + a3*C²
    a1 = 998.2  # kg/m³, density of water at 20°C
    a2 = 3.9    # kg/m³ per % w/w
    a3 = 0.017  # kg/m³ per % w/w squared
    
    # Calculate density at 20°C
    density_20C = a1 + a2 * total_sugar_conc_percent + a3 * total_sugar_conc_percent**2
    
    # Apply temperature correction (linear approximation)
    # Density decreases with temperature, approximately -0.5 kg/m³ per °C
    temp_correction = -0.5 * (temperature_c - 20)
    
    # Final density
    density = density_20C + temp_correction
    
    return density

def calculate_specific_cake_resistance(pressure_pa: float, alpha_0: float, compressibility_coeff: float) -> float:
    """
    Calculate the specific cake resistance using the power-law relationship.
    
    This function implements the empirical power-law relationship for compressible cakes.
    
    Args:
        pressure_pa: Applied pressure in Pa
        alpha_0: Intrinsic specific cake resistance at unit pressure (m/kg)
        compressibility_coeff: Cake compressibility coefficient (s)
        
    Returns:
        Specific cake resistance in m/kg
        
    References:
        1. Peters, M.S., et al. "Plant Design and Economics for Chemical Engineers"
        2. BIT-Mesra_PCMO_Module-IV-Filtration-Solid-Liquid-Separation.pdf
    """
    # α = α₀ * Δp^s
    # FIX: The pressure should be in Pa, not bar, and the exponent should be applied correctly
    alpha = alpha_0 * (pressure_pa / 1e5) ** compressibility_coeff  # Convert to bar for calculation
    return alpha

def calculate_filtration_time(volume_m3: float, area_m2: float, pressure_pa: float, 
                             viscosity_pa_s: float, alpha: float, c: float, 
                             filter_medium_resistance: float) -> float:
    """
    Calculate filtration time using the integrated equation for constant pressure filtration.
    
    This function implements the linearized form of the integrated equation:
    t/V = (μ·α·c/(2·A²·ΔP))·V + (μ·R_m/(A·ΔP))
    
    Args:
        volume_m3: Volume of filtrate (m³)
        area_m2: Filtration area (m²)
        pressure_pa: Applied pressure (Pa)
        viscosity_pa_s: Filtrate viscosity (Pa·s)
        alpha: Specific cake resistance (m/kg)
        c: Mass of particles per unit volume of filtrate (kg/m³)
        filter_medium_resistance: Filter medium resistance (1/m)
        
    Returns:
        Filtration time in seconds
        
    References:
        1. Couper, J.R., et al. (2012). "Chemical Process Equipment: Selection and Design"
        2. Peters, M.S., et al. "Plant Design and Economics for Chemical Engineers"
    """
    # Calculate slope (M) and intercept (C) of the linearized equation
    M = (viscosity_pa_s * alpha * c) / (2 * area_m2**2 * pressure_pa)
    C = (viscosity_pa_s * filter_medium_resistance) / (area_m2 * pressure_pa)
    
    # Calculate time using t/V = M·V + C
    time_s = M * volume_m3**2 + C * volume_m3
    
    return time_s

def calculate_washing_time(cake_volume_m3: float, wash_ratio: float, area_m2: float, 
                          pressure_pa: float, viscosity_pa_s: float, 
                          filter_medium_resistance: float) -> float:
    """
    Calculate cake washing time based on wash ratio and cake properties.
    
    Args:
        cake_volume_m3: Volume of filter cake (m³)
        wash_ratio: Volume of wash liquid per volume of cake void space
        area_m2: Filtration area (m²)
        pressure_pa: Applied pressure (Pa)
        viscosity_pa_s: Wash liquid viscosity (Pa·s)
        filter_medium_resistance: Filter medium resistance (1/m)
        
    Returns:
        Washing time in seconds
        
    References:
        1. BIT-Mesra_PCMO_Module-IV-Filtration-Solid-Liquid-Separation.pdf
        2. Sinnott, R.K. "Chemical Engineering Design"
    """
    # Calculate wash volume (assuming wash liquid has similar properties to filtrate)
    wash_volume_m3 = cake_volume_m3 * wash_ratio
    
    # For washing, we use a simplified model based on the filtration equation
    # t_wash = (μ·R_m/(A·ΔP))·V_wash
    C = (viscosity_pa_s * filter_medium_resistance) / (area_m2 * pressure_pa)
    wash_time_s = C * wash_volume_m3
    
    # Add empirical factor for washing efficiency
    wash_time_s *= 1.5
    
    return wash_time_s

def calculate_clamping_force(pressure_pa: float, plate_area_m2: float, num_plates: int, 
                           safety_factor: float) -> float:
    """
    Calculate the required clamping force for the filter press.
    
    Args:
        pressure_pa: Maximum internal filtration pressure (Pa)
        plate_area_m2: Area of each filter plate (m²)
        num_plates: Number of plates
        safety_factor: Engineering safety factor
        
    Returns:
        Required clamping force in N
        
    References:
        1. Couper, J.R., et al. (2012). "Chemical Process Equipment: Selection and Design"
        2. Chemical Process Equipment Selection and Design Third Edition
    """
    # Calculate projected area (total area perpendicular to clamping force)
    # For a plate and frame filter, this is approximately (num_plates - 1) * plate_area
    projected_area_m2 = (num_plates - 1) * plate_area_m2
    
    # Calculate clamping force: F_clamp = ΔP * A_projected * F.S.
    clamping_force_N = pressure_pa * projected_area_m2 * safety_factor
    
    return clamping_force_N

def calculate_hydraulic_ram_diameter(clamping_force_N: float, hydraulic_pressure_pa: float) -> float:
    """
    Calculate the required hydraulic ram diameter.
    
    Args:
        clamping_force_N: Required clamping force (N)
        hydraulic_pressure_pa: Hydraulic system pressure (Pa)
        
    Returns:
        Required hydraulic ram diameter in meters
        
    References:
        1. Couper, J.R., et al. (2012). "Chemical Process Equipment: Selection and Design"
        2. Chemical Process Equipment Selection and Design Third Edition
    """
    # Calculate ram diameter: D_ram = sqrt(4 * F_clamp / (π * P_Hyd))
    ram_diameter_m = math.sqrt(4 * clamping_force_N / (math.pi * hydraulic_pressure_pa))
    
    return ram_diameter_m

def optimize_filter_press(inlet_stream: Stream, config: FilterPressConfig) -> Dict[str, Any]:
    """
    Optimize the filter press design to maximize daily throughput.
    
    This function iterates through different numbers of plates to find the optimal
    configuration that maximizes daily throughput.
    
    Args:
        inlet_stream: Input slurry stream
        config: Filter press configuration
        
    Returns:
        Dictionary with optimal design parameters and performance metrics
    """
    # Extract stream properties
    mass_flow_kg_s = inlet_stream.mass_flow_kg_s
    temperature_K = inlet_stream.temperature_K
    temperature_c = temperature_K - 273.15
    
    # Calculate slurry properties
    solids_fraction = sum(inlet_stream.composition.get(comp, 0) 
                         for comp in ['cellulose', 'other_solids'])
    liquid_fraction = 1 - solids_fraction
    
    # Calculate total sugar concentration (glucose + cellobiose + xylose)
    total_sugar_fraction = sum(inlet_stream.composition.get(comp, 0) 
                              for comp in ['glucose', 'cellobiose', 'xylose'])
    total_sugar_conc_percent = total_sugar_fraction * 100
    
    # Calculate filtrate properties
    filtrate_viscosity = calculate_filtrate_viscosity(temperature_c, total_sugar_conc_percent)
    filtrate_density = calculate_filtrate_density(temperature_c, total_sugar_conc_percent)
    
    # Calculate specific cake resistance at operating pressure
    operating_pressure_pa = config.operating_pressure_bar * 1e5
    alpha = calculate_specific_cake_resistance(
        operating_pressure_pa, config.alpha_0, config.compressibility_coeff)
    
    # Calculate mass of solids per unit volume of filtrate
    # c = (mass of solids in feed) / (volume of filtrate produced)
    # For a given cycle, the mass of solids in the cake is:
    # m_solids = mass_flow_kg_s * solids_fraction * t_cycle
    # The volume of filtrate is:
    # V_filtrate = mass_flow_kg_s * liquid_fraction * t_cycle / filtrate_density
    # So c = (solids_fraction * filtrate_density) / liquid_fraction
    c = (solids_fraction * filtrate_density) / liquid_fraction
    
    # Calculate plate area
    plate_area_m2 = config.plate_size_m ** 2
    
    # Initialize variables for optimization
    best_throughput = 0
    best_num_plates = 0
    best_results = {}
    
    # Iterate through different numbers of plates (typically 5 to 50)
    for num_plates in range(5, 51):
        # Calculate total filtration area (CORRECTED: both sides of each chamber)
        total_area_m2 = (num_plates - 1) * plate_area_m2 * 2
        
        # Calculate the total volume of the press chambers for this iteration
        num_chambers = num_plates - 1  # Correct number of chambers
        total_press_volume_m3 = num_chambers * plate_area_m2 * config.cake_thickness_m
        
        # Calculate the mass of the wet cake that fills the press
        # Assume cake density is a mix of solid and liquid densities
        solid_density = 1500.0  # kg/m3, typical for cellulose/lignin
        cake_density_kg_m3 = 1 / ( (config.target_cake_solids_percent/100 / solid_density) + 
                                  ((1 - config.target_cake_solids_percent/100) / filtrate_density) )
        wet_cake_mass_kg = total_press_volume_m3 * cake_density_kg_m3
        
        # Calculate the mass of dry solids in that cake (this is the solids processed per cycle)
        solids_in_cake_kg = wet_cake_mass_kg * (config.target_cake_solids_percent / 100.0)
        
        # Calculate the mass of slurry needed to produce this cake
        # Mass of slurry needed = solids_in_cake_kg / (solids_fraction * capture_efficiency)
        slurry_mass_needed_kg = solids_in_cake_kg / (solids_fraction * config.solids_capture_efficiency)
        
        # Calculate the cycle time based on the slurry processing rate
        # We need to process this amount of slurry in one cycle
        cycle_time_s = slurry_mass_needed_kg / mass_flow_kg_s
        
        # Calculate the volume of filtrate produced
        # Mass of liquid in slurry = slurry_mass_needed_kg * liquid_fraction
        liquid_in_slurry_kg = slurry_mass_needed_kg * liquid_fraction
        # Mass of liquid remaining in the cake = wet_cake_mass_kg - solids_in_cake_kg
        liquid_in_cake_kg = wet_cake_mass_kg - solids_in_cake_kg
        # Mass of filtrate produced = liquid in slurry - liquid in cake
        filtrate_mass_kg = liquid_in_slurry_kg - liquid_in_cake_kg
        # Volume of filtrate produced = mass of filtrate / density of filtrate
        filtrate_volume_m3 = filtrate_mass_kg / filtrate_density
        
        # Calculate filtration time
        filtration_time_s = calculate_filtration_time(
            filtrate_volume_m3, total_area_m2, operating_pressure_pa,
            filtrate_viscosity, alpha, c, config.filter_medium_resistance)
        
        # Calculate washing time
        cake_volume_m3 = total_press_volume_m3
        washing_time_s = calculate_washing_time(
            cake_volume_m3, config.wash_ratio, total_area_m2,
            operating_pressure_pa, filtrate_viscosity, config.filter_medium_resistance)
        
        # Calculate air blow time
        air_blow_time_s = config.air_blow_time_min * 60
        
        # Calculate plate shifting time
        plate_shifting_time_s = num_plates / config.plate_shifting_speed_plates_per_min * 60
        
        # Calculate total cycle time
        total_cycle_time_s = (filtration_time_s + washing_time_s + air_blow_time_s + 
                             plate_shifting_time_s + config.mechanical_time_min * 60)
        
        # The actual cycle time is the maximum of the calculated cycle time and the time needed to process the slurry
        actual_cycle_time_s = max(total_cycle_time_s, cycle_time_s)
        
        # Calculate daily throughput (kg of solids per day)
        cycles_per_day = 86400 / actual_cycle_time_s
        daily_throughput_kg_day = cycles_per_day * solids_in_cake_kg
        
        # Update best configuration
        if daily_throughput_kg_day > best_throughput:
            best_throughput = daily_throughput_kg_day
            best_num_plates = num_plates
            
            # Calculate clamping force and hydraulic ram diameter
            clamping_force_N = calculate_clamping_force(
                operating_pressure_pa, plate_area_m2, num_plates, config.safety_factor)
            
            hydraulic_pressure_pa = config.hydraulic_pressure_bar * 1e5
            ram_diameter_m = calculate_hydraulic_ram_diameter(clamping_force_N, hydraulic_pressure_pa)
            
            # Store results
            best_results = {
                'num_plates': num_plates,
                'total_area_m2': total_area_m2,
                'chamber_volume_m3': total_press_volume_m3,
                'filtration_time_s': filtration_time_s,
                'washing_time_s': washing_time_s,
                'air_blow_time_s': air_blow_time_s,
                'plate_shifting_time_s': plate_shifting_time_s,
                'total_cycle_time_s': actual_cycle_time_s,
                'cycles_per_day': cycles_per_day,
                'daily_throughput_kg_day': daily_throughput_kg_day,
                'clamping_force_N': clamping_force_N,
                'clamping_force_tons': clamping_force_N / 9806.65,  # Convert to metric tons
                'ram_diameter_m': ram_diameter_m,
                'ram_diameter_cm': ram_diameter_m * 100,
                'solids_in_cake_kg': solids_in_cake_kg,
                'filtrate_volume_m3': filtrate_volume_m3,
                'wet_cake_mass_kg': wet_cake_mass_kg,
                'cake_density_kg_m3': cake_density_kg_m3,
                'filtrate_mass_kg': filtrate_mass_kg
            }
    
    return best_results

def design_plate_and_frame_filter(inlet_stream: Stream, config: FilterPressConfig = None) -> Dict[str, Any]:
    """
    Design a plate and frame filter press for dewatering hydrolyzed lignocellulosic biomass.
    
    This function calculates the optimal design parameters and performance characteristics
    of a plate and frame filter press for the given inlet stream.
    
    Args:
        inlet_stream: Input slurry stream
        config: Optional filter press configuration
        
    Returns:
        Dictionary containing:
        - output_stream: Stream leaving the filter press
        - equipment_specs: Dictionary with equipment design parameters
        - performance_metrics: Dictionary with performance indicators
        
    References:
        1. Kinnarinen, T. (2014). "Pressure filtration characteristics of enzymatically hydrolyzed biomass suspensions"
        2. Couper, J.R., et al. (2012). "Chemical Process Equipment: Selection and Design"
        3. Peters, M.S., et al. "Plant Design and Economics for Chemical Engineers"
    """
    # Initialize warnings list
    warnings_list = []
    
    # Use default config if not provided
    if config is None:
        config = FilterPressConfig()
    
    # Validate inputs
    if inlet_stream.mass_flow_kg_s <= 0:
        raise ValueError(f"Mass flow rate must be positive. Received: {inlet_stream.mass_flow_kg_s} kg/s")
    
    if inlet_stream.temperature_K <= 273.15:
        raise ValueError(f"Temperature must be above 0°C. Received: {inlet_stream.temperature_K - 273.15}°C")
    
    # Extract stream properties
    temperature_K = inlet_stream.temperature_K
    temperature_c = temperature_K - 273.15
    
    # Calculate slurry properties
    solids_fraction = sum(inlet_stream.composition.get(comp, 0) 
                         for comp in ['cellulose', 'other_solids'])
    liquid_fraction = 1 - solids_fraction
    
    # Calculate total sugar concentration (glucose + cellobiose + xylose)
    total_sugar_fraction = sum(inlet_stream.composition.get(comp, 0) 
                              for comp in ['glucose', 'cellobiose', 'xylose'])
    total_sugar_conc_percent = total_sugar_fraction * 100
    
    # Calculate filtrate properties
    filtrate_viscosity = calculate_filtrate_viscosity(temperature_c, total_sugar_conc_percent)
    filtrate_density = calculate_filtrate_density(temperature_c, total_sugar_conc_percent)
    
    # Optimize filter press design
    optimization_results = optimize_filter_press(inlet_stream, config)
    
    # Get the results from the optimized batch cycle
    optimal_results = optimization_results
    filtrate_mass_per_cycle_kg = optimal_results['filtrate_mass_kg']
    solids_in_cake_per_cycle_kg = optimal_results['solids_in_cake_kg']
    wet_cake_mass_per_cycle_kg = optimal_results['wet_cake_mass_kg']
    cycle_time_s = optimal_results['total_cycle_time_s']
    
    # Calculate the mass flow rates based on the cycle time
    # The mass flow rate is the mass processed per cycle divided by the cycle time
    solids_in_cake_flow_kg_s = solids_in_cake_per_cycle_kg / cycle_time_s
    wet_cake_flow_kg_s = wet_cake_mass_per_cycle_kg / cycle_time_s
    filtrate_flow_kg_s = filtrate_mass_per_cycle_kg / cycle_time_s
    
    # Calculate the mass of un-captured solids that exit with the filtrate
    # Total solids fed per cycle = solids captured in cake / capture efficiency
    total_solids_fed_per_cycle_kg = solids_in_cake_per_cycle_kg / config.solids_capture_efficiency
    solids_in_filtrate_per_cycle_kg = total_solids_fed_per_cycle_kg * (1 - config.solids_capture_efficiency)
    
    # Now, calculate the composition of this output filtrate stream
    output_composition = {}
    
    # First, calculate the mass flow rates of each component in the input stream
    input_mass_flows = {}
    for comp, frac in inlet_stream.composition.items():
        input_mass_flows[comp] = inlet_stream.mass_flow_kg_s * frac
    
    # Calculate the mass flow rates of each component in the filtrate stream
    # All soluble components (sugars) go to the filtrate
    for comp in ['glucose', 'cellobiose', 'xylose']:
        output_composition[comp] = input_mass_flows.get(comp, 0) / inlet_stream.mass_flow_kg_s
    
    # Calculate the mass flow rate of water in the filtrate
    # Total water in input = input_mass_flows['water']
    # Water in cake = wet_cake_mass_kg_per_cycle - solids_in_cake_kg_per_cycle
    water_in_cake_per_cycle_kg = wet_cake_mass_per_cycle_kg - solids_in_cake_per_cycle_kg
    water_in_filtrate_per_cycle_kg = input_mass_flows['water'] * cycle_time_s - water_in_cake_per_cycle_kg
    output_composition['water'] = water_in_filtrate_per_cycle_kg / (cycle_time_s * inlet_stream.mass_flow_kg_s)
    
    # Add the small amount of un-captured solids
    if solids_fraction > 0:
        for comp in ['cellulose', 'other_solids']:
            solids_in_filtrate_for_comp = input_mass_flows.get(comp, 0) * (1 - config.solids_capture_efficiency)
            output_composition[comp] = solids_in_filtrate_for_comp / inlet_stream.mass_flow_kg_s
    
    # Renormalize to ensure it sums to 1
    total_frac = sum(output_composition.values())
    if total_frac > 0:
        for comp in output_composition:
            output_composition[comp] = output_composition[comp] / total_frac
    
    # Create the final, correct output stream
    output_stream = Stream(
        stream_id=f"{inlet_stream.stream_id}_filtrate",
        location="after_filter_press",
        mass_flow_kg_s=inlet_stream.mass_flow_kg_s - wet_cake_flow_kg_s,
        temperature_K=temperature_K,  # Assume no temperature change
        pressure_Pa=inlet_stream.pressure_Pa,  # Assume no pressure change
        composition=output_composition,
        phase="liquid",
        bulk_density_kg_m3=filtrate_density,
        particle_size_p80_um=0.0  # Assume no particles in filtrate
    )
    
    # Prepare equipment specifications
    equipment_specs = {
        'type': 'Plate and Frame Filter Press',
        'num_plates': optimization_results['num_plates'],
        'plate_size_m': config.plate_size_m,
        'total_area_m2': optimization_results['total_area_m2'],
        'chamber_volume_m3': optimization_results['chamber_volume_m3'],
        'cake_thickness_m': config.cake_thickness_m,
        'operating_pressure_bar': config.operating_pressure_bar,
        'target_cake_solids_percent': config.target_cake_solids_percent,
        'solids_capture_efficiency': config.solids_capture_efficiency,
        'wash_ratio': config.wash_ratio,
        'air_blow_pressure_bar': config.air_blow_pressure_bar,
        'air_blow_time_min': config.air_blow_time_min,
        'clamping_force_kN': optimization_results['clamping_force_N'] / 1000,
        'clamping_force_tons': optimization_results['clamping_force_tons'],
        'hydraulic_pressure_bar': config.hydraulic_pressure_bar,
        'ram_diameter_cm': optimization_results['ram_diameter_cm'],
        'materials_of_construction': {
            'frame': 'Carbon Steel',
            'plates': 'Polypropylene',
            'filter_cloth': 'Polypropylene'
        }
    }
    
    # Prepare performance metrics
    performance_metrics = {
        'filtration_time_min': optimization_results['filtration_time_s'] / 60,
        'washing_time_min': optimization_results['washing_time_s'] / 60,
        'air_blow_time_min': optimization_results['air_blow_time_s'] / 60,
        'plate_shifting_time_min': optimization_results['plate_shifting_time_s'] / 60,
        'total_cycle_time_min': optimization_results['total_cycle_time_s'] / 60,
        'cycles_per_day': optimization_results['cycles_per_day'],
        'daily_throughput_kg_day': optimization_results['daily_throughput_kg_day'],
        'solids_in_cake_kg_per_cycle': optimization_results['solids_in_cake_kg'],
        'filtrate_volume_m3_per_cycle': optimization_results['filtrate_volume_m3'],
        'wet_cake_mass_kg_per_cycle': optimization_results['wet_cake_mass_kg'],
        'cake_density_kg_m3': optimization_results['cake_density_kg_m3'],
        'filtrate_viscosity_Pa_s': filtrate_viscosity,
        'filtrate_density_kg_m3': filtrate_density,
        'specific_cake_resistance_m_kg': calculate_specific_cake_resistance(
            config.operating_pressure_bar * 1e5, config.alpha_0, config.compressibility_coeff),
        'compressibility_coeff': config.compressibility_coeff
    }
    
    # Calculate energy consumption
    # Hydraulic system energy (for clamping and opening)
    hydraulic_power_W = (config.hydraulic_pressure_bar * 1e5 * 
                        math.pi * (optimization_results['ram_diameter_m']/2)**2 * 
                        0.001)  # Assuming 1mm/s ram speed
    hydraulic_energy_kWh_per_cycle = hydraulic_power_W * optimization_results['total_cycle_time_s'] / 3600000
    hydraulic_energy_kWh_per_day = hydraulic_energy_kWh_per_cycle * optimization_results['cycles_per_day']
    
    # Air blow energy
    air_flow_m3_s = 0.1  # Assumed air flow rate
    air_power_W = config.air_blow_pressure_bar * 1e5 * air_flow_m3_s
    air_energy_kWh_per_cycle = air_power_W * config.air_blow_time_min * 60 / 3600000
    air_energy_kWh_per_day = air_energy_kWh_per_cycle * optimization_results['cycles_per_day']
    
    # Total energy consumption
    total_energy_kWh_per_day = hydraulic_energy_kWh_per_day + air_energy_kWh_per_day
    
    # Add energy data to performance metrics
    performance_metrics['hydraulic_energy_kWh_per_day'] = hydraulic_energy_kWh_per_day
    performance_metrics['air_energy_kWh_per_day'] = air_energy_kWh_per_day
    performance_metrics['total_energy_kWh_per_day'] = total_energy_kWh_per_day
    
    # Return results
    return {
        'output_stream': output_stream,
        'equipment_specs': equipment_specs,
        'performance_metrics': performance_metrics,
        'warnings': warnings_list
    }

# Test case
if __name__ == "__main__":
    # Create a test stream based on the hydrolysis output
    test_stream = Stream(
        stream_id="hydrolysis_output",
        location="before_filter_press",
        mass_flow_kg_s=12941.06 / 3600,  # Convert kg/hr to kg/s
        temperature_K=45.0 + 273.15,  # Convert °C to K
        pressure_Pa=114.6 * 1000,  # Convert kPa to Pa
        composition={
            "cellulose": 0.008889,  # 0.8889%
            "other_solids": 0.005926,  # 0.5926%
            "cellobiose": 0.021240,  # 2.1240%
            "glucose": 0.022388,  # 2.2388%
            "xylose": 0.020000,  # 2.0000%
            "water": 0.921557  # 92.1557%
        },
        phase="slurry",
        bulk_density_kg_m3=1050.0,
        particle_size_p80_um=100.0  # Assumed value
    )
    
    # Create filter press configuration
    filter_config = FilterPressConfig(
        operating_pressure_bar=15.0,
        target_cake_solids_percent=35.0,
        solids_capture_efficiency=0.995,
        alpha_0=1e12,
        compressibility_coeff=0.8,
        filter_medium_resistance=1e10,
        wash_ratio=1.5,
        air_blow_pressure_bar=2.8,
        air_blow_time_min=5.0,
        plate_size_m=1.2,
        cake_thickness_m=0.032,
        hydraulic_pressure_bar=250.0,
        safety_factor=1.15,
        mechanical_time_min=45.0,
        plate_shifting_speed_plates_per_min=7.0
    )
    
    # Test filter press design
    print("Plate and Frame Filter Press Design Results:")
    print("=" * 50)
    
    result = design_plate_and_frame_filter(test_stream, filter_config)
    
    # Print equipment specifications
    print("\nEquipment Specifications:")
    specs = result['equipment_specs']
    print(f"  Type: {specs['type']}")
    print(f"  Number of Plates: {specs['num_plates']}")
    print(f"  Plate Size: {specs['plate_size_m']} m x {specs['plate_size_m']} m")
    print(f"  Total Filtration Area: {specs['total_area_m2']:.2f} m²")
    print(f"  Chamber Volume: {specs['chamber_volume_m3']:.3f} m³")
    print(f"  Cake Thickness: {specs['cake_thickness_m']*1000:.1f} mm")
    print(f"  Operating Pressure: {specs['operating_pressure_bar']:.1f} bar")
    print(f"  Target Cake Solids: {specs['target_cake_solids_percent']:.1f}%")
    print(f"  Solids Capture Efficiency: {specs['solids_capture_efficiency']*100:.1f}%")
    print(f"  Wash Ratio: {specs['wash_ratio']:.1f}")
    print(f"  Air Blow Pressure: {specs['air_blow_pressure_bar']:.1f} bar")
    print(f"  Air Blow Time: {specs['air_blow_time_min']:.1f} min")
    print(f"  Clamping Force: {specs['clamping_force_kN']:.1f} kN ({specs['clamping_force_tons']:.1f} tons)")
    print(f"  Hydraulic Pressure: {specs['hydraulic_pressure_bar']:.0f} bar")
    print(f"  Ram Diameter: {specs['ram_diameter_cm']:.1f} cm")
    print(f"  Frame Material: {specs['materials_of_construction']['frame']}")
    print(f"  Plate Material: {specs['materials_of_construction']['plates']}")
    print(f"  Filter Cloth: {specs['materials_of_construction']['filter_cloth']}")
    
    # Print performance metrics
    print("\nPerformance Metrics:")
    metrics = result['performance_metrics']
    print(f"  Filtration Time: {metrics['filtration_time_min']:.2f} min")
    print(f"  Washing Time: {metrics['washing_time_min']:.2f} min")
    print(f"  Air Blow Time: {metrics['air_blow_time_min']:.2f} min")
    print(f"  Plate Shifting Time: {metrics['plate_shifting_time_min']:.2f} min")
    print(f"  Total Cycle Time: {metrics['total_cycle_time_min']:.2f} min")
    print(f"  Cycles per Day: {metrics['cycles_per_day']:.1f}")
    print(f"  Daily Throughput: {metrics['daily_throughput_kg_day']:.1f} kg/day")
    print(f"  Solids in Cake per Cycle: {metrics['solids_in_cake_kg_per_cycle']:.2f} kg")
    print(f"  Wet Cake Mass per Cycle: {metrics['wet_cake_mass_kg_per_cycle']:.2f} kg")
    print(f"  Cake Density: {metrics['cake_density_kg_m3']:.1f} kg/m³")
    print(f"  Filtrate Volume per Cycle: {metrics['filtrate_volume_m3_per_cycle']:.3f} m³")
    print(f"  Filtrate Viscosity: {metrics['filtrate_viscosity_Pa_s']*1000:.3f} mPa·s")
    print(f"  Filtrate Density: {metrics['filtrate_density_kg_m3']:.1f} kg/m³")
    print(f"  Specific Cake Resistance: {metrics['specific_cake_resistance_m_kg']:.2e} m/kg")
    print(f"  Compressibility Coefficient: {metrics['compressibility_coeff']:.2f}")
    print(f"  Hydraulic Energy: {metrics['hydraulic_energy_kWh_per_day']:.2f} kWh/day")
    print(f"  Air Energy: {metrics['air_energy_kWh_per_day']:.2f} kWh/day")
    print(f"  Total Energy: {metrics['total_energy_kWh_per_day']:.2f} kWh/day")
    
    # Print output stream properties
    print("\nOutput Stream Properties:")
    output = result['output_stream']
    print(f"  Mass Flow: {output.mass_flow_kg_s*3600:.2f} kg/hr")
    print(f"  Temperature: {output.temperature_K-273.15:.1f}°C")
    print(f"  Pressure: {output.pressure_Pa/1000:.1f} kPa")
    print(f"  Density: {output.bulk_density_kg_m3:.1f} kg/m³")
    print(f"  Phase: {output.phase}")
    print("  Composition:")
    for comp, frac in output.composition.items():
        print(f"    {comp}: {frac*100:.2f}%")
    
    # Print warnings
    if result['warnings']:
        print("\nWarnings:")
        for warning in result['warnings']:
            print(f"  - {warning}")
    else:
        print("\nNo warnings generated.")