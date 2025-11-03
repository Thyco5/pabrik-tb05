# unit_operations/ion_exchange_model.py

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np
import warnings
from math import pi, sqrt
import sys
import os

# Add parent directory to path to import from other modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from process_blocks.stream import Stream
from physical_properties.physical_properties import (
    get_water_density, get_water_viscosity, get_water_k
)
# Removed the import of calculate_pressure_drop from mechanical_design since we implement our own

@dataclass
class IonComposition:
    """Data class to represent ion composition in a stream."""
    # Cations (mg/L)
    ca_mg_L: float = 0.0  # Calcium
    mg_mg_L: float = 0.0  # Magnesium
    na_mg_L: float = 0.0  # Sodium
    k_mg_L: float = 0.0   # Potassium
    
    # Anions (mg/L)
    so4_mg_L: float = 0.0  # Sulfate
    cl_mg_L: float = 0.0   # Chloride
    oh_mg_L: float = 0.0   # Hydroxide (from NaOH addition)

@dataclass
class IonExchangeConfig:
    """Configuration parameters for ion exchange column design."""
    # Resin properties
    resin_type: str = "cation"  # "cation" or "anion"
    resin_capacity_eq_L: float = 2.0  # eq/L (2.0 for C100, 1.3 for A100SPlus)
    resin_bulk_density_kg_L: float = 0.82  # kg/L (0.82 for C100, 0.67 for A100SPlus)
    resin_particle_size_m: float = 750e-6  # m (average of 300-1200 µm for C100, 425-1200 µm for A100SPlus)
    resin_swelling_factor: float = 0.09  # 9% for C100, 22% for A100SPlus
    
    # Design parameters
    service_flow_rate_BV_h: float = 3.0  # BV/h (validated range 2.0-4.0 BV/h for sugar solutions)
    min_bed_depth_m: float = 1.2  # m (≥ 1.0 m recommended)
    operating_cycle_h: float = 24.0  # h (design choice)
    safety_factor: float = 1.2  # 20% safety factor
    
    # Regeneration parameters
    regenerant_type: str = "H2SO4"  # "H2SO4" for cation, "NaOH" for anion
    regenerant_dosage_kg_L: float = 0.1  # kg/L (0.080-0.128 kg/L for H2SO4, 0.064-0.096 kg/L for NaOH)
    regenerant_concentration_percent: float = 4.0  # % (2-6% for H2SO4, 4% for NaOH)
    regenerant_temperature_K: float = 322.0  # K (49°C for NaOH)

def calculate_ionic_load(stream: Stream, ion_comp: IonComposition) -> Tuple[float, float]:
    """
    Calculate the ionic load in equivalents per hour for cations and anions.
    
    Args:
        stream: Stream object with flow rate and properties
        ion_comp: IonComposition object with ion concentrations in mg/L
        
    Returns:
        Tuple of (total_cation_load_eq_h, total_anion_load_eq_h)
    """
    # Calculate volumetric flow rate in L/h
    if stream.density_kg_m3 is None:
        density = get_water_density(stream.temperature_K)
    else:
        density = stream.density_kg_m3
    
    # Convert mass flow (kg/s) to volumetric flow (L/h)
    # (kg/s * 3600 s/h) / (kg/m³) = m³/h, then * 1000 = L/h
    volumetric_flow_L_h = ((stream.mass_flow_kg_s * 3600) / density) * 1000
    
    # Molar masses (g/mol)
    molar_masses = {
        'ca': 40.08,  # g/mol
        'mg': 24.31,  # g/mol
        'na': 22.99,  # g/mol
        'k': 39.10,   # g/mol
        'so4': 96.06, # g/mol
        'cl': 35.45,  # g/mol
        'oh': 17.01   # g/mol
    }
    
    # Ionic charges
    ionic_charges = {
        'ca': 2,   # Ca²⁺
        'mg': 2,   # Mg²⁺
        'na': 1,   # Na⁺
        'k': 1,    # K⁺
        'so4': 2,  # SO₄²⁻
        'cl': 1,   # Cl⁻
        'oh': 1    # OH⁻
    }
    
    # Calculate cation load (eq/h)
    # (mg/L * L/h / 1000) = g/h, then / (g/mol / eq/mol) = eq/h
    ca_eq_h = (ion_comp.ca_mg_L * volumetric_flow_L_h / 1000) / (molar_masses['ca'] / ionic_charges['ca'])
    mg_eq_h = (ion_comp.mg_mg_L * volumetric_flow_L_h / 1000) / (molar_masses['mg'] / ionic_charges['mg'])
    na_eq_h = (ion_comp.na_mg_L * volumetric_flow_L_h / 1000) / (molar_masses['na'] / ionic_charges['na'])
    k_eq_h = (ion_comp.k_mg_L * volumetric_flow_L_h / 1000) / (molar_masses['k'] / ionic_charges['k'])
    
    total_cation_load_eq_h = ca_eq_h + mg_eq_h + na_eq_h + k_eq_h
    
    # Calculate anion load (eq/h)
    so4_eq_h = (ion_comp.so4_mg_L * volumetric_flow_L_h / 1000) / (molar_masses['so4'] / ionic_charges['so4'])
    cl_eq_h = (ion_comp.cl_mg_L * volumetric_flow_L_h / 1000) / (molar_masses['cl'] / ionic_charges['cl'])
    oh_eq_h = (ion_comp.oh_mg_L * volumetric_flow_L_h / 1000) / (molar_masses['oh'] / ionic_charges['oh'])
    
    total_anion_load_eq_h = so4_eq_h + cl_eq_h + oh_eq_h
    
    return total_cation_load_eq_h, total_anion_load_eq_h

def calculate_resin_volume(ionic_load_eq_h: float, config: IonExchangeConfig) -> float:
    """
    Calculate the required resin volume based on ionic load and operating cycle.
    
    Args:
        ionic_load_eq_h: Ionic load in equivalents per hour
        config: IonExchangeConfig object with design parameters
        
    Returns:
        Required resin volume in liters
    """
    # Total equivalents per cycle
    total_eq_per_cycle = ionic_load_eq_h * config.operating_cycle_h
    
    # Required resin volume (L)
    resin_volume_L = total_eq_per_cycle / config.resin_capacity_eq_L
    
    # Apply safety factor
    resin_volume_L *= config.safety_factor
    
    # Note: Resin swelling factor is not applied here as it affects vessel volume, not resin volume
    # The swelling factor will be accounted for in the vessel height calculation
    
    return resin_volume_L

def calculate_column_dimensions(resin_volume_L: float, config: IonExchangeConfig, 
                              flow_rate_m3_h: float) -> Tuple[float, float, float]:
    """
    Calculate column dimensions based on resin volume and flow rate.
    
    Args:
        resin_volume_L: Required resin volume in liters
        config: IonExchangeConfig object with design parameters
        flow_rate_m3_h: Volumetric flow rate in m³/h
        
    Returns:
        Tuple of (diameter_m, bed_depth_m, linear_velocity_m_h)
    """
    # Convert resin volume to m³
    resin_volume_m3 = resin_volume_L / 1000
    
    # Calculate cross-sectional area based on bed depth
    bed_depth_m = config.min_bed_depth_m
    cross_sectional_area_m2 = resin_volume_m3 / bed_depth_m
    
    # Calculate diameter
    diameter_m = sqrt(4 * cross_sectional_area_m2 / pi)
    
    # Calculate linear velocity (m/h)
    linear_velocity_m_h = flow_rate_m3_h / cross_sectional_area_m2
    
    # Check if linear velocity is within acceptable range (≤ 50 m/h)
    max_linear_velocity_m_h = 50.0  # m/h [cite: Windsor_Purolite_Ion-Exchange-Design-Hand-calculation.pdf]
    
    if linear_velocity_m_h > max_linear_velocity_m_h:
        # Increase diameter to reduce linear velocity
        required_area_m2 = flow_rate_m3_h / max_linear_velocity_m_h
        diameter_m = sqrt(4 * required_area_m2 / pi)
        
        # Recalculate bed depth with new diameter
        cross_sectional_area_m2 = pi * (diameter_m / 2) ** 2
        bed_depth_m = resin_volume_m3 / cross_sectional_area_m2
        
        # Recalculate linear velocity
        linear_velocity_m_h = flow_rate_m3_h / cross_sectional_area_m2
    
    return diameter_m, bed_depth_m, linear_velocity_m_h

def calculate_pressure_drop_ergun(flow_rate_m3_h: float, diameter_m: float, 
                                bed_depth_m: float, config: IonExchangeConfig,
                                stream: Stream) -> float:
    """
    Calculate pressure drop across the ion exchange column using the Ergun equation.
    
    Args:
        flow_rate_m3_h: Volumetric flow rate in m³/h
        diameter_m: Column diameter in meters
        bed_depth_m: Bed depth in meters
        config: IonExchangeConfig object with resin properties
        stream: Stream object with fluid properties
        
    Returns:
        Pressure drop in Pascals
    """
    # Convert flow rate to m³/s
    flow_rate_m3_s = flow_rate_m3_h / 3600
    
    # Calculate superficial velocity (m/s)
    cross_sectional_area_m2 = pi * (diameter_m / 2) ** 2
    superficial_velocity_m_s = flow_rate_m3_s / cross_sectional_area_m2
    
    # Get fluid properties
    if stream.density_kg_m3 is None:
        density = get_water_density(stream.temperature_K)
    else:
        density = stream.density_kg_m3
    
    if stream.viscosity_Pa_s is None:
        viscosity = get_water_viscosity(stream.temperature_K)
    else:
        viscosity = stream.viscosity_Pa_s
    
    # Resin properties
    particle_diameter_m = config.resin_particle_size_m
    bed_porosity = 0.4  # Assumed value for packed beds
    
    # Ergun equation parameters
    # ΔP/L = (150 * (1-ε)² * μ * u) / (ε³ * dp²) + (1.75 * (1-ε) * ρ * u²) / (ε³ * dp)
    term1 = (150 * (1 - bed_porosity)**2 * viscosity * superficial_velocity_m_s) / \
            (bed_porosity**3 * particle_diameter_m**2)
    term2 = (1.75 * (1 - bed_porosity) * density * superficial_velocity_m_s**2) / \
            (bed_porosity**3 * particle_diameter_m)
    
    # Calculate pressure drop (Pa)
    pressure_drop_Pa = (term1 + term2) * bed_depth_m
    
    return pressure_drop_Pa

def calculate_regeneration_requirements(resin_volume_L: float, config: IonExchangeConfig) -> Dict:
    """
    Calculate regeneration requirements for the ion exchange column.
    
    Args:
        resin_volume_L: Resin volume in liters
        config: IonExchangeConfig object with regeneration parameters
        
    Returns:
        Dictionary with regeneration requirements
    """
    # Calculate regenerant amount (kg)
    regenerant_amount_kg = resin_volume_L * config.regenerant_dosage_kg_L
    
    # Calculate regenerant solution volume (L)
    regenerant_solution_volume_L = regenerant_amount_kg / (config.regenerant_concentration_percent / 100)
    
    # Calculate regenerant flow rate (L/h) - assuming 1 hour for regeneration
    regenerant_flow_rate_L_h = regenerant_solution_volume_L
    
    # Calculate water requirements for rinsing (typically 3-4 BV)
    rinse_water_volume_L = resin_volume_L * 4  # Using 4 BV for conservative design
    
    return {
        'regenerant_type': config.regenerant_type,
        'regenerant_amount_kg': regenerant_amount_kg,
        'regenerant_concentration_percent': config.regenerant_concentration_percent,
        'regenerant_solution_volume_L': regenerant_solution_volume_L,
        'regenerant_flow_rate_L_h': regenerant_flow_rate_L_h,
        'regenerant_temperature_K': config.regenerant_temperature_K,
        'rinse_water_volume_L': rinse_water_volume_L
    }

def model_ion_exchange_column(inlet_stream: Stream, ion_comp: IonComposition, 
                            config: IonExchangeConfig) -> Dict:
    """
    Model an ion exchange column for demineralization.
    
    This function calculates the design parameters for an ion exchange column,
    including resin volume, column dimensions, pressure drop, and regeneration
    requirements based on the inlet stream composition and operating conditions.
    
    Assumptions:
    - Complete ion removal until breakthrough (100% capture)
    - Constant operating conditions during the cycle
    - Ideal ion exchange behavior
    - Uniform flow distribution in the column
    
    Args:
        inlet_stream: Stream object representing the inlet to the ion exchange column
        ion_comp: IonComposition object with ion concentrations in mg/L
        config: IonExchangeConfig object with design parameters
        
    Returns:
        Dictionary containing:
        - output_stream: Stream leaving the ion exchange column
        - equipment_specs: Dictionary with equipment design parameters
        
    References:
    1. Purolite. (n.d.). C100: Polystyrenic Gel, Strong Acid Cation Resin, Sodium form.
       Retrieved from https://www.purolite.com/product/c100
    2. Purolite. (n.d.). A100SPlus: Polystyrenic Macroporous, Weak Base Anion Resin, 
       Free Base form, Sugar Grade. Retrieved from https://www.purolite.com/product/a100splus
    3. Demineralization Handbook Chapter. (n.d.).
    4. Windsor, Purolite. (n.d.). Ion Exchange Design Hand calculation.
    5. McGarvey, Sybron. (n.d.). Introduction to industrial ion exchange.
    6. Dow Chemical. (n.d.). Resin Primers: Fundamentals of ion exchange.
    7. DuPont. (2020). TechFact: Recommended operating conditions for separate beds in water treatment.
    8. ChemTreat, Inc. (n.d.). A Guide for Troubleshooting and Treating Demineralizers.
    9. Purolite. (n.d.). Application Guide: Cane sugar refining with Purolite resins.
    """
    # Input validation
    if inlet_stream.mass_flow_kg_s <= 0:
        raise ValueError(f"Invalid mass flow rate: {inlet_stream.mass_flow_kg_s} kg/s")
    if inlet_stream.temperature_K < 273.15:
        raise ValueError(f"Temperature too low: {inlet_stream.temperature_K} K")
    if config.resin_capacity_eq_L <= 0:
        raise ValueError(f"Invalid resin capacity: {config.resin_capacity_eq_L} eq/L")
    if config.service_flow_rate_BV_h <= 0:
        raise ValueError(f"Invalid service flow rate: {config.service_flow_rate_BV_h} BV/h")
    if config.operating_cycle_h <= 0:
        raise ValueError(f"Invalid operating cycle: {config.operating_cycle_h} h")
    
    try:
        # Calculate ionic load
        if config.resin_type == "cation":
            ionic_load_eq_h, _ = calculate_ionic_load(inlet_stream, ion_comp)
        else:  # anion
            _, ionic_load_eq_h = calculate_ionic_load(inlet_stream, ion_comp)
        
        # Calculate volumetric flow rate in m³/h
        if inlet_stream.density_kg_m3 is None:
            density = get_water_density(inlet_stream.temperature_K)
        else:
            density = inlet_stream.density_kg_m3
        
        volumetric_flow_m3_h = (inlet_stream.mass_flow_kg_s * 3600) / density  # kg/s to m³/h
        
        # Calculate required resin volume
        resin_volume_L = calculate_resin_volume(ionic_load_eq_h, config)
        
        # Calculate column dimensions
        diameter_m, bed_depth_m, linear_velocity_m_h = calculate_column_dimensions(
            resin_volume_L, config, volumetric_flow_m3_h
        )
        
        # Calculate pressure drop
        pressure_drop_Pa = calculate_pressure_drop_ergun(
            volumetric_flow_m3_h, diameter_m, bed_depth_m, config, inlet_stream
        )
        
        # Calculate regeneration requirements
        regeneration_req = calculate_regeneration_requirements(resin_volume_L, config)
        
        # Calculate outlet pressure
        outlet_pressure_Pa = inlet_stream.pressure_Pa - pressure_drop_Pa
        
        # Create output stream (same composition but with ions removed)
        output_composition = inlet_stream.composition.copy()
        
        # Update ion composition based on column type
        if config.resin_type == "cation":
            # Remove cations from composition
            if 'NaOH_added' in output_composition:
                output_composition['NaOH_added'] = 0.0
        else:  # anion
            # Remove anions from composition
            if 'NaOH_added' in output_composition:
                output_composition['NaOH_added'] = 0.0
        
        # Create output stream
        output_stream = Stream(
            stream_id=f"{inlet_stream.stream_id}_after_{config.resin_type}_iex",
            location=f"After {config.resin_type} ion exchange",
            mass_flow_kg_s=inlet_stream.mass_flow_kg_s,
            temperature_K=inlet_stream.temperature_K,
            pressure_Pa=outlet_pressure_Pa,
            composition=output_composition,
            phase=inlet_stream.phase,
            bulk_density_kg_m3=inlet_stream.bulk_density_kg_m3,
            particle_size_p80_um=inlet_stream.particle_size_p80_um,
            viscosity_Pa_s=inlet_stream.viscosity_Pa_s,
            flow_behavior_index=inlet_stream.flow_behavior_index,
            consistency_index=inlet_stream.consistency_index,
            yield_stress_Pa=inlet_stream.yield_stress_Pa,
            thermal_conductivity_W_mK=inlet_stream.thermal_conductivity_W_mK,
            specific_heat_capacity_J_kgK=inlet_stream.specific_heat_capacity_J_kgK,
            vapor_pressure_Pa=inlet_stream.vapor_pressure_Pa,
            density_kg_m3=inlet_stream.density_kg_m3
        )
        
        # Calculate vessel height including freeboard and swelling factor
        # Freeboard is typically 50-60% of bed height for co-flow backwash
        freeboard_fraction = 0.5  # 50% freeboard
        vessel_height_m = bed_depth_m * (1 + freeboard_fraction)
        
        # Account for resin swelling in vessel height
        vessel_height_m *= (1 + config.resin_swelling_factor)
        
        # Prepare equipment specifications
        equipment_specs = {
            'type': f"{config.resin_type.capitalize()} Ion Exchange Column",
            'resin_type': config.resin_type,
            'resin_volume_L': resin_volume_L,
            'resin_mass_kg': resin_volume_L * config.resin_bulk_density_kg_L,
            'column_diameter_m': diameter_m,
            'column_bed_depth_m': bed_depth_m,
            'column_height_m': vessel_height_m,
            'linear_velocity_m_h': linear_velocity_m_h,
            'service_flow_rate_BV_h': config.service_flow_rate_BV_h,
            'operating_cycle_h': config.operating_cycle_h,
            'ionic_load_eq_h': ionic_load_eq_h,
            'pressure_drop_Pa': pressure_drop_Pa,
            'pressure_drop_bar': pressure_drop_Pa / 1e5,
            'regeneration': regeneration_req,
            'resin_capacity_eq_L': config.resin_capacity_eq_L,
            'resin_bulk_density_kg_L': config.resin_bulk_density_kg_L,
            'resin_particle_size_m': config.resin_particle_size_m,
            'resin_swelling_factor': config.resin_swelling_factor,
            'freeboard_fraction': freeboard_fraction
        }
        
        return {
            'output_stream': output_stream,
            'equipment_specs': equipment_specs
        }
        
    except Exception as e:
        # Handle numerical errors
        warnings.warn(f"Calculation failed: {e}. Using simplified model.")
        
        # Implement fallback solution
        output_stream = Stream(
            stream_id=f"{inlet_stream.stream_id}_after_{config.resin_type}_iex_fallback",
            location=f"After {config.resin_type} ion exchange (fallback)",
            mass_flow_kg_s=inlet_stream.mass_flow_kg_s,
            temperature_K=inlet_stream.temperature_K,
            pressure_Pa=inlet_stream.pressure_Pa * 0.95,  # Assume 5% pressure drop
            composition=inlet_stream.composition,
            phase=inlet_stream.phase,
            bulk_density_kg_m3=inlet_stream.bulk_density_kg_m3,
            particle_size_p80_um=inlet_stream.particle_size_p80_um,
            viscosity_Pa_s=inlet_stream.viscosity_Pa_s,
            flow_behavior_index=inlet_stream.flow_behavior_index,
            consistency_index=inlet_stream.consistency_index,
            yield_stress_Pa=inlet_stream.yield_stress_Pa,
            thermal_conductivity_W_mK=inlet_stream.thermal_conductivity_W_mK,
            specific_heat_capacity_J_kgK=inlet_stream.specific_heat_capacity_J_kgK,
            vapor_pressure_Pa=inlet_stream.vapor_pressure_Pa,
            density_kg_m3=inlet_stream.density_kg_m3
        )
        
        equipment_specs = {
            'type': f"{config.resin_type.capitalize()} Ion Exchange Column (Fallback)",
            'resin_volume_L': 1000.0,  # Default value
            'column_diameter_m': 1.0,  # Default value
            'column_bed_depth_m': 1.0,  # Default value
            'column_height_m': 1.5,  # Default value
            'pressure_drop_Pa': inlet_stream.pressure_Pa * 0.05,
            'error': str(e)
        }
        
        return {
            'output_stream': output_stream,
            'equipment_specs': equipment_specs
        }

def model_cation_column(inlet_stream: Stream, ion_comp: IonComposition) -> Dict:
    """
    Model a cation ion exchange column using Purolite C100 resin.
    
    Args:
        inlet_stream: Stream object representing the inlet to the cation column
        ion_comp: IonComposition object with ion concentrations in mg/L
        
    Returns:
        Dictionary containing output stream and equipment specifications
    """
    config = IonExchangeConfig(
        resin_type="cation",
        resin_capacity_eq_L=2.0,  # eq/L for C100 [cite: Purolite C100 spec sheet]
        resin_bulk_density_kg_L=0.82,  # kg/L (800-840 g/L) [cite: Purolite C100 spec sheet]
        resin_particle_size_m=750e-6,  # m (300-1200 µm) [cite: Purolite C100 spec sheet]
        resin_swelling_factor=0.09,  # 9% (Na+ → H+) [cite: Purolite C100 spec sheet]
        service_flow_rate_BV_h=3.0,  # BV/h (2.0-4.0 BV/h for sugar solutions) [cite: Purolite sugar refining guide]
        min_bed_depth_m=1.2,  # m (≥ 1.0 m recommended) [cite: Windsor_Purolite_Ion-Exchange-Design-Hand-calculation.pdf]
        operating_cycle_h=24.0,  # h (design choice)
        safety_factor=1.2,  # 20% safety factor
        regenerant_type="H2SO4",  # Sulfuric acid [cite: Demineralization_Handbook_Chapter.pdf]
        regenerant_dosage_kg_L=0.1,  # kg/L (0.080-0.128 kg/L) [cite: Demineralization_Handbook_Chapter.pdf]
        regenerant_concentration_percent=4.0,  # % (2-6% for H2SO4) [cite: Demineralization_Handbook_Chapter.pdf]
        regenerant_temperature_K=298.0  # K (ambient temperature)
    )
    
    return model_ion_exchange_column(inlet_stream, ion_comp, config)

def model_anion_column(inlet_stream: Stream, ion_comp: IonComposition) -> Dict:
    """
    Model an anion ion exchange column using Purolite A100SPlus resin.
    
    Args:
        inlet_stream: Stream object representing the inlet to the anion column
        ion_comp: IonComposition object with ion concentrations in mg/L
        
    Returns:
        Dictionary containing output stream and equipment specifications
    """
    config = IonExchangeConfig(
        resin_type="anion",
        resin_capacity_eq_L=1.3,  # eq/L for A100SPlus [cite: Purolite A100SPlus spec sheet]
        resin_bulk_density_kg_L=0.67,  # kg/L (655-685 g/L) [cite: Purolite A100SPlus spec sheet]
        resin_particle_size_m=812e-6,  # m (425-1200 µm) [cite: Purolite A100SPlus spec sheet]
        resin_swelling_factor=0.22,  # 22% (FB → Cl-) [cite: Purolite A100SPlus spec sheet]
        service_flow_rate_BV_h=3.0,  # BV/h (2.0-4.0 BV/h for sugar solutions) [cite: Purolite sugar refining guide]
        min_bed_depth_m=1.2,  # m (≥ 1.0 m recommended) [cite: Windsor_Purolite_Ion-Exchange-Design-Hand-calculation.pdf]
        operating_cycle_h=24.0,  # h (design choice)
        safety_factor=1.2,  # 20% safety factor
        regenerant_type="NaOH",  # Sodium hydroxide [cite: Demineralization_Handbook_Chapter.pdf]
        regenerant_dosage_kg_L=0.08,  # kg/L (0.064-0.096 kg/L) [cite: Demineralization_Handbook_Chapter.pdf]
        regenerant_concentration_percent=4.0,  # % (4% for NaOH) [cite: Demineralization_Handbook_Chapter.pdf]
        regenerant_temperature_K=322.0  # K (49°C for NaOH) [cite: Demineralization_Handbook_Chapter.pdf]
    )
    
    return model_ion_exchange_column(inlet_stream, ion_comp, config)

# Test case
if __name__ == "__main__":
    # Create test inlet stream
    inlet_stream = Stream(
        stream_id="test_iex_inlet",
        location="Before ion exchange",
        mass_flow_kg_s=12644.90 / 3600,  # kg/s (from your example)
        temperature_K=62.0 + 273.15,  # K
        pressure_Pa=135.7e3,  # Pa
        composition={
            'water': 0.923964,
            'glucose': 0.016884,
            'xylose': 0.020551,
            'cellobiose': 0.020736,
            'NaOH_added': 0.000940,
            'fructose': 0.011806,
            'allulose': 0.005077
        },
        phase="liquid",
        density_kg_m3=1012.2,  # kg/m³
        viscosity_Pa_s=1.8e-3  # Pa·s
    )
    
    # Create ion composition (example values)
    ion_comp = IonComposition(
        na_mg_L=540.87,  # mg/L (from your example: 0.054087%)
        oh_mg_L=400.19   # mg/L (from your example: 0.040019%)
    )
    
    # Test cation column
    cation_result = model_cation_column(inlet_stream, ion_comp)
    cation_specs = cation_result['equipment_specs']
    
    print("CATION COLUMN DESIGN RESULTS:")
    print(f"Resin Volume: {cation_specs['resin_volume_L']:.2f} L")
    print(f"Column Diameter: {cation_specs['column_diameter_m']:.2f} m")
    print(f"Bed Depth: {cation_specs['column_bed_depth_m']:.2f} m")
    print(f"Vessel Height: {cation_specs['column_height_m']:.2f} m")
    print(f"Pressure Drop: {cation_specs['pressure_drop_bar']:.2f} bar")
    print(f"H2SO4 Required per Regeneration: {cation_specs['regeneration']['regenerant_amount_kg']:.2f} kg")
    print()
    
    # Test anion column
    anion_result = model_anion_column(cation_result['output_stream'], ion_comp)
    anion_specs = anion_result['equipment_specs']
    
    print("ANION COLUMN DESIGN RESULTS:")
    print(f"Resin Volume: {anion_specs['resin_volume_L']:.2f} L")
    print(f"Column Diameter: {anion_specs['column_diameter_m']:.2f} m")
    print(f"Bed Depth: {anion_specs['column_bed_depth_m']:.2f} m")
    print(f"Vessel Height: {anion_specs['column_height_m']:.2f} m")
    print(f"Pressure Drop: {anion_specs['pressure_drop_bar']:.2f} bar")
    print(f"NaOH Required per Regeneration: {anion_specs['regeneration']['regenerant_amount_kg']:.2f} kg")