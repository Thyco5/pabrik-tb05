"""
Neutralization Tank Model for D-Allulose Plant Simulation

This module implements the neutralization chemistry and energy balance for a stirred tank
reactor handling corn stover slurry with lime neutralization.

References:
- Chen, X., et al. (2013). Understanding of alkaline pretreatment parameters for corn stover 
  enzymatic saccharification. Bioresource Technology, 140, 409-415.
- Gioelli, F., et al. (2022). Bio-acidification of cattle slurry with whey reduces gaseous 
  emission during storage with positive effects on biogas production. Sustainability, 14(3), 1438.
- Heinonen, J., et al. (2018). Chromatographic recovery of monosaccharides and lignin from 
  lignocellulosic hydrolysates on laboratory and pilot scales. Chemical Engineering & Technology, 
  41(11), 2269-2278.
- Palmqvist, E., et al. (1998). Titration curves of lignocellulosic hydrolysates.
- Swiatek, M., et al. (2020). Acid hydrolysis of lignocellulosic biomass: sugars and furfurals 
  formation. Catalysts, 10(11), 1286.
"""

from typing import Dict, Any
import numpy as np
import math
from scipy.interpolate import interp1d
from process_blocks.stream import Stream
from unit_operations.agitator_library import AgitatorConfig, design_agitator, auto_configure_agitator


def calculate_acid_for_buffering(start_ph: float, target_ph: float, 
                                mmol_naoh_per_liter: np.ndarray, 
                                ph_values: np.ndarray) -> float:
    """
    Calculate the acid required to overcome buffering capacity.
    
    This function uses digitized titration data to estimate the acid needed
    to adjust pH from start_ph to target_ph, accounting for buffering effects.
    
    Args:
        start_ph: Starting pH after initial neutralization of strong base
        target_ph: Target pH for the process
        mmol_naoh_per_liter: Array of NaOH concentrations from titration data
        ph_values: Array of pH values corresponding to NaOH concentrations
        
    Returns:
        Acid equivalents required in mmol/L
    """
    # Create interpolation function
    # We need to invert the relationship to get acid equivalents as a function of pH
    # Using linear interpolation to avoid issues with cubic interpolation
    f = interp1d(ph_values, mmol_naoh_per_liter, kind='linear', fill_value='extrapolate')
    
    # Calculate acid equivalents needed
    # When reading the titration curve in reverse, the "mmol NaOH" represents
    # the acid equivalents needed to reach that pH
    acid_at_start = f(start_ph)
    acid_at_target = f(target_ph)
    
    # The difference gives the acid needed to overcome buffering
    acid_needed_mmol_per_L = acid_at_start - acid_at_target
    
    return acid_needed_mmol_per_L


def calculate_total_acid_requirement(config: AgitatorConfig, tank_volume_m3: float,
                                    start_ph: float = 8.0, target_ph: float = 4.8,
                                    acid_conc_percent: float = 98.0,
                                    acid_density_kg_m3: float = 1840.0) -> Dict[str, float]:
    """
    Calculate the total acid requirement for neutralization, including buffering effects.
    
    Args:
        config: Agitator configuration parameters
        tank_volume_m3: Tank volume in cubic meters
        start_ph: Starting pH after initial neutralization of strong base
        target_ph: Target pH for the process
        acid_conc_percent: Concentration of acid (w/w %)
        acid_density_kg_m3: Density of acid (kg/m³)
        
    Returns:
        Dictionary with acid requirement details
    """
    # Digitized titration data from Palmqvist et al. (1998) for spruce hydrolysate
    # Using the 222°C curve as a representative example
    mmol_naoh_per_liter = np.array([
        0, 10, 20, 30, 40, 50, 60, 70, 80, 90,
        100, 110, 120, 130, 140, 150, 160, 170, 180, 190,
        200, 210, 220, 230, 240, 250, 260, 270, 280, 290, 300
    ])
    
    ph = np.array([
        1.77, 1.80, 2.03, 2.50, 2.70, 3.22, 3.45, 3.60, 3.90, 4.17,
        4.30, 4.50, 4.75, 5.00, 5.25, 5.75, 7.00, 9.00, 10.00, 10.60,
        10.80, 11.10, 11.25, 11.40, 11.50, 11.55, 11.60, 11.70, 11.75, 11.83, 11.90
    ])
    
    # Calculate acid needed for buffering
    acid_needed_mmol_per_L = calculate_acid_for_buffering(
        start_ph, target_ph, mmol_naoh_per_liter, ph
    )
    
    # Convert to moles for the entire tank
    tank_volume_L = tank_volume_m3 * 1000
    acid_needed_mol = acid_needed_mmol_per_L * tank_volume_L / 1000
    
    # Calculate mass of H2SO4 needed (molecular weight = 98.08 g/mol)
    h2so4_mw = 98.08  # g/mol
    acid_mass_kg = acid_needed_mol * h2so4_mw / 1000
    
    # Calculate volume of acid solution needed
    acid_volume_m3 = acid_mass_kg / (acid_density_kg_m3 * acid_conc_percent / 100)
    
    return {
        'acid_needed_mmol_per_L': acid_needed_mmol_per_L,
        'acid_needed_mol': acid_needed_mol,
        'acid_mass_kg': acid_mass_kg,
        'acid_volume_m3': acid_volume_m3,
        'acid_volume_L': acid_volume_m3 * 1000
    }


def calculate_mixture_cp(composition: Dict[str, float]) -> float:
    """
    Calculate the specific heat capacity of a mixture based on composition.
    
    Args:
        composition: Dictionary of component mass fractions
        
    Returns:
        Specific heat capacity of the mixture (J/kg·K)
    """
    from physical_properties import get_water_cp, get_calcite_cp
    
    # Initialize with water contribution
    cp_mixture = 0.0
    
    # Add contribution from each component
    for component, fraction in composition.items():
        if component == "water":
            cp_mixture += fraction * get_water_cp()
        else:  # Assume all other components have similar Cp to calcite
            cp_mixture += fraction * get_calcite_cp()
    
    return cp_mixture


def calculate_final_temperature(
    m_cake: float, 
    cp_cake: float, 
    T_cake: float,
    m_water: float, 
    cp_water: float, 
    T_water: float,
    m_acid: float, 
    cp_acid: float, 
    T_acid: float,
    m_caoh2: float,
    cp_slurry: float
) -> float:
    """
    Calculate the final temperature after adiabatic mixing and neutralization.
    
    Args:
        m_cake: Mass of filter cake (kg)
        cp_cake: Specific heat of cake (J/kg·K)
        T_cake: Temperature of cake (K)
        m_water: Mass of dilution water (kg)
        cp_water: Specific heat of water (J/kg·K)
        T_water: Temperature of water (K)
        m_acid: Mass of acid solution (kg)
        cp_acid: Specific heat of acid (J/kg·K)
        T_acid: Temperature of acid (K)
        m_caoh2: Mass of Ca(OH)2 being neutralized (kg)
        cp_slurry: Specific heat of final slurry (J/kg·K)
        
    Returns:
        Final temperature of the mixture (K)
    """
    from physical_properties import get_heat_of_neutralization
    
    # Calculate heat of reaction
    # Ca(OH)2 + H2SO4 -> CaSO4 + 2H2O
    # Molar mass of Ca(OH)2 = 74.09 g/mol
    molar_mass_caoh2 = 74.09  # g/mol
    moles_caoh2 = (m_caoh2 * 1000) / molar_mass_caoh2  # Convert kg to g, then to moles
    
    # Heat released by reaction (negative value means heat is released)
    Q_reaction = moles_caoh2 * get_heat_of_neutralization()  # J
    
    # Calculate energy balance
    # Q_total = m1*cp1*T1 + m2*cp2*T2 + m3*cp3*T3 + Q_reaction
    Q_total = (m_cake * cp_cake * T_cake) + \
              (m_water * cp_water * T_water) + \
              (m_acid * cp_acid * T_acid) + \
              Q_reaction
    
    # Calculate final temperature
    # T_final = Q_total / (m_total * cp_final)
    m_total = m_cake + m_water + m_acid
    T_final = Q_total / (m_total * cp_slurry)
    
    return T_final


def design_neutralization_tank(inlet_stream: Stream, config: AgitatorConfig, 
                              residence_time_s: int = 1200, 
                              start_ph: float = 8.0, 
                              target_ph: float = 4.8) -> Dict[str, Any]:
    """
    Design a neutralization tank with agitator based on input stream and configuration.
    
    Args:
        inlet_stream: Input material stream
        config: Agitator configuration parameters
        residence_time_s: Residence time in seconds (default: 20 minutes)
        start_ph: Starting pH after initial neutralization of strong base
        target_ph: Target pH for the process
        
    Returns:
        Dictionary with standardized results format
    """
    # Design the agitator
    agitator_result = design_agitator(inlet_stream, config)
    
    # Calculate tank volume from residence time
    tank_volume_m3 = agitator_result['equipment_specs']['tank_volume_m3']
    
    # Calculate acid requirement
    acid_req = calculate_total_acid_requirement(config, tank_volume_m3, start_ph, target_ph)
    
    # Energy balance calculation
    # Calculate masses in the tank
    m_slurry = inlet_stream.mass_flow_kg_s * residence_time_s
    m_acid = acid_req['acid_mass_kg']
    
    # Calculate specific heat capacities
    from physical_properties import get_water_cp, get_slurry_cp
    cp_slurry = get_slurry_cp(config.solids_conc_percent / 100.0)
    cp_water = get_water_cp()
    
    # Assume acid has same Cp as water (dilute solution)
    cp_acid = cp_water
    
    # Calculate Cp of the cake (using composition)
    cp_cake = calculate_mixture_cp(inlet_stream.composition)
    
    # Estimate mass of Ca(OH)2 in the slurry
    # This is a simplification - in a real model, you'd calculate this from the chemistry
    m_caoh2 = m_slurry * 0.05  # Assuming 5% of slurry is Ca(OH)2
    
    # Calculate final temperature using energy balance
    # Using recommended temperatures: T_cake=80°C, T_water=60°C, T_acid=25°C
    T_cake_K = 80 + 273.15
    T_water_K = 60 + 273.15
    T_acid_K = 25 + 273.15
    
    # For simplicity, assume the entire slurry is at the cake temperature initially
    # In a more detailed model, you'd separate the components
    T_final_K = calculate_final_temperature(
        m_slurry, cp_cake, T_cake_K,
        0, cp_water, T_water_K,  # Assuming water is already in the slurry
        m_acid, cp_acid, T_acid_K,
        m_caoh2, cp_slurry
    )
    
    # Update the output stream with the calculated temperature
    agitator_result['output_stream'].temperature_K = T_final_K
    
    # Update performance metrics with temperature and acid information
    agitator_result['performance_metrics'].update({
        'temperature_rise_K': T_final_K - inlet_stream.temperature_K,
        'final_temperature_K': T_final_K,
        'final_temperature_C': T_final_K - 273.15,
        'acid_mass_kg': acid_req['acid_mass_kg'],
        'acid_volume_L': acid_req['acid_volume_L']
    })
    
    # Update energy data with heat of reaction
    agitator_result['energy_data'].update({
        'heat_of_reaction_J': m_caoh2 * 1000 / 74.09 * 113000,  # J
    })
    
    # Add acid requirement to the result
    agitator_result['acid_requirement'] = acid_req
    
    return agitator_result


def auto_configure_neutralization_tank(tank_volume_m3: float, solids_conc_percent: float = 10.0,
                                      liquid_density_kg_m3: float = 1000.0, solid_density_kg_m3: float = 1500.0,
                                      particle_diameter_m: float = 0.001, liquid_viscosity_Pa_s: float = 0.001,
                                      impeller_type: str = "PBT45", impeller_blades: int = 4) -> AgitatorConfig:
    """
    Automatically configure a neutralization tank with agitator for a given tank volume and slurry properties.
    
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
    return auto_configure_agitator(
        tank_volume_m3=tank_volume_m3,
        solids_conc_percent=solids_conc_percent,
        liquid_density_kg_m3=liquid_density_kg_m3,
        solid_density_kg_m3=solid_density_kg_m3,
        particle_diameter_m=particle_diameter_m,
        liquid_viscosity_Pa_s=liquid_viscosity_Pa_s,
        impeller_type=impeller_type,
        impeller_blades=impeller_blades
    )


if __name__ == "__main__":
    # Example usage
    # Create a configuration for a 16 m³ tank with 10% corn stover slurry
    tank_volume_m3 = 16.0
    
    # Auto-configure the neutralization tank
    config = auto_configure_neutralization_tank(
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
    
    # Design the neutralization tank
    result = design_neutralization_tank(inlet_stream, config)
    
    # Print results
    print("=== NEUTRALIZATION TANK DESIGN RESULTS ===")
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
    
    print("\n=== ENERGY BALANCE RESULTS ===")
    print(f"Initial Temperature: {inlet_stream.temperature_K - 273.15:.1f}°C")
    print(f"Final Temperature: {result['performance_metrics']['final_temperature_C']:.1f}°C")
    print(f"Temperature Rise: {result['performance_metrics']['temperature_rise_K']:.1f} K")
    print(f"Heat of Reaction: {result['energy_data']['heat_of_reaction_J']/1000:.1f} kJ")
    
    print("\n=== ACID REQUIREMENT RESULTS ===")
    print(f"Acid Needed for Buffering: {result['acid_requirement']['acid_needed_mmol_per_L']:.1f} mmol/L")
    print(f"Total Acid Needed: {result['acid_requirement']['acid_mass_kg']:.2f} kg")
    print(f"Acid Volume: {result['acid_requirement']['acid_volume_L']:.2f} L")
    
    if result['warnings']:
        print("\n=== WARNINGS ===")
        for warning in result['warnings']:
            print(f"- {warning}")