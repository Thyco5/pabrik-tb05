# hydrolysis_tank_model.py

"""
Hydrolysis Tank Model for D-Allulose Plant Simulation

This module implements the kinetic model for enzymatic hydrolysis of lignocellulosic biomass,
including cellulose breakdown to cellobiose and glucose, cellobiose hydrolysis to glucose,
enzyme adsorption, and product inhibition.

References:
- Kadam et al., "Development and Validation of a Kinetic Model for Enzymatic Saccharification of Lignocellulosic Biomass"
- Tewari et al., "Thermodynamics of hydrolysis of disaccharides: Cellobiose, gentiobiose, isomaltose and maltose"
- Ioelovich, "Thermodynamics of enzymatic hydrolysis of cellulose"
- Philippidis et al., "Enzymatic Hydrolysis of Cellulose for Production of Fuel Ethanol by the Simultaneous Saccharification and Fermentation Process"
- Abu-Reesh et al., "Optimum design of N-continuous stirred tank bioreactors in series for fermentation processes based on simultaneous substrate and product inhibition"
"""

from dataclasses import dataclass
from typing import Dict, Any, List, Callable, Tuple
import numpy as np
import math
import warnings
from scipy.integrate import solve_ivp
from process_blocks.stream import Stream
from physical_properties.physical_properties import (
    get_corn_stover_cp, get_corn_stover_k, get_corn_stover_bulk_density,
    get_water_cp, get_slurry_cp, get_heat_of_neutralization
)


@dataclass
class HydrolysisTankConfig:
    """Configuration parameters for hydrolysis tank design."""
    number_of_tanks: int  # Number of CSTRs in series
    total_residence_time_hr: float  # Total residence time in hours
    operating_temperature_K: float  # Operating temperature in K
    cellulase_loading_mg_g: float  # Cellulase loading in mg/g cellulose
    beta_glucosidase_loading_mg_g: float  # Beta-glucosidase loading in mg/g cellulose
    initial_solids_loading_g_kg: float  # Initial solids loading in g/kg
    initial_cellobiose_g_kg: float  # Initial cellobiose concentration in g/kg
    initial_glucose_g_kg: float  # Initial glucose concentration in g/kg
    initial_xylose_g_kg: float  # Initial xylose concentration in g/kg
    cellulose_fraction: float  # Fraction of cellulose in solids (0-1)
    reference_temperature_K: float = 318.15  # Reference temperature for kinetics (45°C)
    activation_energy_J_mol: float = 5540.0 * 4.184  # Activation energy in J/mol


def calculate_enzyme_adsorption(total_enzyme_g_kg: float, substrate_g_kg: float, 
                               E_max_g_g: float, K_ad_g_g: float) -> float:
    """
    Calculate enzyme adsorption using Langmuir isotherm.
    
    Args:
        total_enzyme_g_kg: Total enzyme concentration in g/kg
        substrate_g_kg: Substrate concentration in g/kg
        E_max_g_g: Maximum enzyme that can adsorb per unit substrate in g/g
        K_ad_g_g: Dissociation constant in g/g
        
    Returns:
        Bound enzyme concentration in g/kg
    """
    # Langmuir isotherm: E_bound = (E_max * K_ad * E_free * S) / (1 + K_ad * E_free)
    # Rearranging to solve for E_bound:
    # E_bound = E_total * K_ad * S / (1 + K_ad * S)
    
    bound_enzyme_g_kg = total_enzyme_g_kg * K_ad_g_g * substrate_g_kg / (1 + K_ad_g_g * substrate_g_kg)
    
    # Ensure we don't exceed maximum adsorption
    max_bound = E_max_g_g * substrate_g_kg
    bound_enzyme_g_kg = min(bound_enzyme_g_kg, max_bound)
    
    return bound_enzyme_g_kg


def calculate_substrate_reactivity(substrate_g_kg: float, initial_substrate_g_kg: float) -> float:
    """
    Calculate substrate reactivity factor.
    
    Args:
        substrate_g_kg: Current substrate concentration in g/kg
        initial_substrate_g_kg: Initial substrate concentration in g/kg
        
    Returns:
        Substrate reactivity factor (dimensionless)
    """
    # RS = S/S0 (simplified from the paper)
    if initial_substrate_g_kg <= 0:
        return 0.0
    
    return substrate_g_kg / initial_substrate_g_kg


def calculate_temperature_factor(temperature_K: float, reference_temperature_K: float, 
                               activation_energy_J_mol: float) -> float:
    """
    Calculate temperature correction factor using Arrhenius equation.
    
    Args:
        temperature_K: Operating temperature in K
        reference_temperature_K: Reference temperature in K
        activation_energy_J_mol: Activation energy in J/mol
        
    Returns:
        Temperature correction factor (dimensionless)
    """
    R_J_molK = 8.314  # Universal gas constant in J/(mol·K)
    
    # Arrhenius equation: k(T2) = k(T1) * exp(-Ea/R * (1/T2 - 1/T1))
    return math.exp(-activation_energy_J_mol / R_J_molK * (1/temperature_K - 1/reference_temperature_K))


def hydrolysis_kinetics(t: float, y: np.ndarray, config: HydrolysisTankConfig) -> np.ndarray:
    """
    Define the ODE system for enzymatic hydrolysis.
    
    Args:
        t: Time in hours
        y: State vector [S, G2, G, X] in g/kg
        config: Hydrolysis tank configuration
        
    Returns:
        Derivatives [dS/dt, dG2/dt, dG/dt, dX/dt] in g/(kg·h)
    """
    # Unpack state variables
    S, G2, G, X = y
    
    # Constants from the paper
    # Enzyme adsorption parameters
    E1_max_g_g = 0.06  # Maximum CBH/EG that can adsorb per unit substrate
    K1_ad_g_g = 0.4  # Dissociation constant for CBH/EG
    
    E2_max_g_g = 0.01  # Maximum beta-glucosidase that can adsorb per unit substrate
    K2_ad_g_g = 0.1  # Dissociation constant for beta-glucosidase
    
    # Reaction rate constants at reference temperature
    k1r_ref = 22.3  # Cellulose to cellobiose rate constant in g/(mg·h)
    k2r_ref = 7.18  # Cellulose to glucose rate constant in g/(mg·h)
    k3r_ref = 0.04  # Cellobiose to glucose rate constant in 1/h
    
    # Inhibition constants in g/kg
    K1_IG2 = 0.015  # Cellobiose inhibition for cellulose to cellobiose
    K1_IG = 0.1  # Glucose inhibition for cellulose to cellobiose
    K1_IX = 0.1  # Xylose inhibition for cellulose to cellobiose
    
    K2_IG2 = 132.0  # Cellobiose inhibition for cellulose to glucose
    K2_IG = 0.04  # Glucose inhibition for cellulose to glucose
    K2_IX = 0.2  # Xylose inhibition for cellulose to glucose
    
    K3_M = 285.5  # Michaelis constant for cellobiose to glucose
    K3_IG = 24.3  # Glucose inhibition for cellobiose to glucose
    K3_IX = 3.9  # Xylose inhibition for cellobiose to glucose
    
    # Calculate temperature correction factor
    temp_factor = calculate_temperature_factor(
        config.operating_temperature_K, 
        config.reference_temperature_K,
        config.activation_energy_J_mol
    )
    
    # Apply temperature correction to rate constants
    k1r = k1r_ref * temp_factor
    k2r = k2r_ref * temp_factor
    k3r = k3r_ref * temp_factor
    
    # Calculate enzyme concentrations
    # Convert from mg/g to g/kg
    # CORRECTED: Multiply by cellulose_fraction to get enzyme per kg of total slurry correctly
    cellulose_content_g_kg = config.initial_solids_loading_g_kg * config.cellulose_fraction
    cellulase_g_kg = config.cellulase_loading_mg_g / 1000.0 * cellulose_content_g_kg
    beta_glucosidase_g_kg = config.beta_glucosidase_loading_mg_g / 1000.0 * cellulose_content_g_kg
    
    # Calculate bound enzyme concentrations
    E1B_g_kg = calculate_enzyme_adsorption(cellulase_g_kg, S, E1_max_g_g, K1_ad_g_g)
    E2B_g_kg = calculate_enzyme_adsorption(beta_glucosidase_g_kg, S, E2_max_g_g, K2_ad_g_g)
    
    # Calculate free enzyme concentrations
    E1F_g_kg = cellulase_g_kg - E1B_g_kg
    E2F_g_kg = beta_glucosidase_g_kg - E2B_g_kg
    
    # Calculate substrate reactivity
    RS = calculate_substrate_reactivity(S, config.initial_solids_loading_g_kg * config.cellulose_fraction)
    
    # Calculate reaction rates
    # Cellulose to cellobiose
    r1 = k1r * E1B_g_kg * RS * S / (1 + G2/K1_IG2 + G/K1_IG + X/K1_IX)
    
    # Cellulose to glucose
    r2 = k2r * (E1B_g_kg + E2B_g_kg) * RS * S / (1 + G2/K2_IG2 + G/K2_IG + X/K2_IX)
    
    # Cellobiose to glucose
    r3 = k3r * E2F_g_kg * G2 / (K3_M * (1 + G/K3_IG + X/K3_IX) + G2)
    
    # Calculate derivatives
    dS_dt = -(r1 + r2)  # Cellulose consumption
    dG2_dt = 1.056 * r1 - r3  # Cellobiose production and consumption
    dG_dt = 1.111 * r2 + 1.053 * r3  # Glucose production
    dX_dt = 0  # Xylose is not produced or consumed in this model
    
    return np.array([dS_dt, dG2_dt, dG_dt, dX_dt])


def simulate_single_cstr(initial_concentrations: np.ndarray, residence_time_hr: float, 
                        config: HydrolysisTankConfig) -> np.ndarray:
    """
    Simulate a single CSTR for the hydrolysis reaction.
    
    Args:
        initial_concentrations: Initial concentrations [S, G2, G, X] in g/kg
        residence_time_hr: Residence time in hours
        config: Hydrolysis tank configuration
        
    Returns:
        Final concentrations [S, G2, G, X] in g/kg
    """
    # For a CSTR, we need to find the steady-state solution
    # This is done by solving the ODEs for a time equal to the residence time
    
    # Solve the ODE system
    solution = solve_ivp(
        lambda t, y: hydrolysis_kinetics(t, y, config),
        [0, residence_time_hr],
        initial_concentrations,
        method='RK45',
        dense_output=True
    )
    
    # Return the final concentrations
    return solution.y[:, -1]


def simulate_hydrolysis_tank(stream: Stream, config: HydrolysisTankConfig) -> Dict[str, Any]:
    """
    Simulate a series of CSTRs for enzymatic hydrolysis.
    
    Args:
        stream: Input stream
        config: Hydrolysis tank configuration
        
    Returns:
        Dictionary with simulation results
    """
    # Initialize warnings list
    warnings_list = []
    
    try:
        # Calculate initial concentrations
        total_mass_kg = stream.mass_flow_kg_s * config.total_residence_time_hr * 3600.0
        solids_mass_kg = total_mass_kg * config.initial_solids_loading_g_kg / 1000.0
        cellulose_mass_kg = solids_mass_kg * config.cellulose_fraction
        
        # Initial concentrations in g/kg of total mass
        S0 = config.initial_solids_loading_g_kg * config.cellulose_fraction  # Cellulose
        G2_0 = config.initial_cellobiose_g_kg  # Cellobiose
        G_0 = config.initial_glucose_g_kg  # Glucose
        X_0 = config.initial_xylose_g_kg  # Xylose
        
        # Initial state vector
        y0 = np.array([S0, G2_0, G_0, X_0])
        
        # Calculate residence time per tank
        residence_time_per_tank_hr = config.total_residence_time_hr / config.number_of_tanks
        
        # Simulate each tank in series
        concentrations = [y0]
        current_concentrations = y0.copy()
        
        for i in range(config.number_of_tanks):
            # Simulate the current tank
            final_concentrations = simulate_single_cstr(
                current_concentrations, residence_time_per_tank_hr, config
            )
            
            # Store the results
            concentrations.append(final_concentrations)
            
            # Update for next tank
            current_concentrations = final_concentrations.copy()
        
        # Calculate conversions
        final_S = current_concentrations[0]
        final_G2 = current_concentrations[1]
        final_G = current_concentrations[2]
        final_X = current_concentrations[3]
        
        cellulose_conversion = (S0 - final_S) / S0 if S0 > 0 else 0.0
        cellobiose_yield = final_G2 / S0 if S0 > 0 else 0.0
        glucose_yield = final_G / S0 if S0 > 0 else 0.0
        
        # Calculate heat of reaction
        # Using the enthalpy of reaction from the paper
        # For cellobiose hydrolysis: -2.43 kJ/mol
        # For cellulose hydrolysis: approximately -6.04 kJ/mol for amorphous cellulose

        # Calculate moles of reactions
        MW_cellobiose = 342.3  # g/mol
        MW_glucose = 180.16  # g/mol

        # Moles of cellobiose hydrolyzed (absolute value to ensure positive for heat generation)
        cellobiose_hydrolyzed_mol = abs(G2_0 - final_G2) / MW_cellobiose

        # Moles of glucose produced from cellulose (absolute value to ensure positive for heat generation)
        glucose_from_cellulose_mol = abs(final_G - G_0 + 2 * (G2_0 - final_G2)) / MW_glucose

        # Heat of reaction (positive for exothermic reactions)
        heat_cellobiose_hydrolysis_J = cellobiose_hydrolyzed_mol * 2430.0  # J/mol (positive)
        heat_cellulose_hydrolysis_J = glucose_from_cellulose_mol * 6040.0  # J/mol (positive)

        total_heat_J = heat_cellobiose_hydrolysis_J + heat_cellulose_hydrolysis_J
        total_heat_W = total_heat_J / (config.total_residence_time_hr * 3600.0)
        
        # Prepare equipment specifications
        equipment_specs = {
            'number_of_tanks': config.number_of_tanks,
            'total_residence_time_hr': config.total_residence_time_hr,
            'residence_time_per_tank_hr': residence_time_per_tank_hr,
            'operating_temperature_K': config.operating_temperature_K,
            'cellulase_loading_mg_g': config.cellulase_loading_mg_g,
            'beta_glucosidase_loading_mg_g': config.beta_glucosidase_loading_mg_g,
            'initial_solids_loading_g_kg': config.initial_solids_loading_g_kg,
            'cellulose_fraction': config.cellulose_fraction,
            'heat_of_reaction_W': total_heat_W
        }
        
        # Prepare performance metrics
        performance_metrics = {
            'cellulose_conversion': cellulose_conversion,
            'cellobiose_yield': cellobiose_yield,
            'glucose_yield': glucose_yield,
            'final_cellulose_g_kg': final_S,
            'final_cellobiose_g_kg': final_G2,
            'final_glucose_g_kg': final_G,
            'final_xylose_g_kg': final_X,
            'heat_generated_W': total_heat_W
        }
        
        # Prepare concentration profiles
        concentration_profiles = {
            'time_points': [i * residence_time_per_tank_hr for i in range(config.number_of_tanks + 1)],
            'cellulose': [c[0] for c in concentrations],
            'cellobiose': [c[1] for c in concentrations],
            'glucose': [c[2] for c in concentrations],
            'xylose': [c[3] for c in concentrations]
        }
        
        # Create output stream
        # Update composition based on final concentrations
        total_sugar_g_kg = final_G2 + final_G + final_X
        solids_fraction = final_S / 1000.0  # Convert from g/kg to kg/kg
        
        new_composition = {
            'cellulose': solids_fraction * config.cellulose_fraction,
            'other_solids': solids_fraction * (1 - config.cellulose_fraction),
            'cellobiose': final_G2 / 1000.0,
            'glucose': final_G / 1000.0,
            'xylose': final_X / 1000.0,
            'water': 1.0 - solids_fraction - total_sugar_g_kg / 1000.0
        }
        
        output_stream = Stream(
            stream_id="hydrolysis_output",
            location="after_hydrolysis",
            mass_flow_kg_s=stream.mass_flow_kg_s,
            temperature_K=config.operating_temperature_K,
            pressure_Pa=stream.pressure_Pa,
            composition=new_composition,
            phase="mixed",
            bulk_density_kg_m3=stream.bulk_density_kg_m3,
            particle_size_p80_um=stream.particle_size_p80_um
        )
        
        return {
            'output_stream': output_stream,
            'equipment_specs': equipment_specs,
            'performance_metrics': performance_metrics,
            'concentration_profiles': concentration_profiles,
            'warnings': warnings_list
        }
        
    except Exception as e:
        # Handle numerical errors
        warnings.warn(f"Hydrolysis tank simulation failed: {e}. Using fallback model.")
        
        # Fallback to simple model
        output_stream = Stream(
            stream_id="hydrolysis_output",
            location="after_hydrolysis",
            mass_flow_kg_s=stream.mass_flow_kg_s,
            temperature_K=config.operating_temperature_K,
            pressure_Pa=stream.pressure_Pa,
            composition=stream.composition,
            phase=stream.phase,
            bulk_density_kg_m3=stream.bulk_density_kg_m3,
            particle_size_p80_um=stream.particle_size_p80_um
        )
        
        equipment_specs = {
            'number_of_tanks': config.number_of_tanks,
            'total_residence_time_hr': config.total_residence_time_hr,
            'residence_time_per_tank_hr': config.total_residence_time_hr / config.number_of_tanks,
            'operating_temperature_K': config.operating_temperature_K,
            'cellulase_loading_mg_g': config.cellulase_loading_mg_g,
            'beta_glucosidase_loading_mg_g': config.beta_glucosidase_loading_mg_g,
            'initial_solids_loading_g_kg': config.initial_solids_loading_g_kg,
            'cellulose_fraction': config.cellulose_fraction,
            'heat_of_reaction_W': 0.0
        }
        
        performance_metrics = {
            'cellulose_conversion': 0.5,  # Default 50% conversion
            'cellobiose_yield': 0.1,
            'glucose_yield': 0.4,
            'final_cellulose_g_kg': config.initial_solids_loading_g_kg * config.cellulose_fraction * 0.5,
            'final_cellobiose_g_kg': config.initial_cellobiose_g_kg + 10.0,
            'final_glucose_g_kg': config.initial_glucose_g_kg + 40.0,
            'final_xylose_g_kg': config.initial_xylose_g_kg,
            'heat_generated_W': 0.0,
            'error': str(e)
        }
        
        concentration_profiles = {
            'time_points': [0, config.total_residence_time_hr],
            'cellulose': [config.initial_solids_loading_g_kg * config.cellulose_fraction, 
                         config.initial_solids_loading_g_kg * config.cellulose_fraction * 0.5],
            'cellobiose': [config.initial_cellobiose_g_kg, config.initial_cellobiose_g_kg + 10.0],
            'glucose': [config.initial_glucose_g_kg, config.initial_glucose_g_kg + 40.0],
            'xylose': [config.initial_xylose_g_kg, config.initial_xylose_g_kg]
        }
        
        return {
            'output_stream': output_stream,
            'equipment_specs': equipment_specs,
            'performance_metrics': performance_metrics,
            'concentration_profiles': concentration_profiles,
            'warnings': warnings_list + [f"Simulation failed: {e}"]
        }


if __name__ == "__main__":
    # Test case
    test_stream = Stream(
        stream_id="test_input",
        location="test",
        mass_flow_kg_s=1.0,
        temperature_K=298.15,
        pressure_Pa=101325.0,
        composition={'cellulose': 0.06, 'other_solids': 0.04, 'water': 0.9},
        phase="mixed",
        bulk_density_kg_m3=1050.0,
        particle_size_p80_um=500.0
    )
    
    test_config = HydrolysisTankConfig(
        number_of_tanks=3,
        total_residence_time_hr=72.0,
        operating_temperature_K=318.15,
        cellulase_loading_mg_g=15.0,
        beta_glucosidase_loading_mg_g=5.0,
        initial_solids_loading_g_kg=100.0,
        initial_cellobiose_g_kg=0.0,
        initial_glucose_g_kg=0.0,
        initial_xylose_g_kg=20.0,
        cellulose_fraction=0.6
    )
    
    result = simulate_hydrolysis_tank(test_stream, test_config)
    
    print("Hydrolysis Tank Simulation Results:")
    print(f"Cellulose conversion: {result['performance_metrics']['cellulose_conversion']:.2%}")
    print(f"Glucose yield: {result['performance_metrics']['glucose_yield']:.2%}")
    print(f"Final glucose concentration: {result['performance_metrics']['final_glucose_g_kg']:.2f} g/kg")
    print(f"Heat generated: {result['performance_metrics']['heat_generated_W']:.2f} W")
    print(f"Warnings: {result['warnings']}")