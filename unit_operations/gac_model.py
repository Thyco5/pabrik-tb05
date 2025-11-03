"""
Granular Activated Carbon (GAC) Column Model for D-Allulose Production

This module implements a model for a packed bed adsorber using GAC to remove color compounds
(melanoidins, HMF, furfural) from a liquid stream in the D-Allulose production process.

References:
1. Simaratanamongkol, T. (2010). "Decolorization of melanoidin by activated carbon 
   obtained from bagasse bottom ash." Journal of Food Engineering, 99(2), 198-204.
2. AlHelal, A. (2010). "Diffusion kinetics of furfural adsorption onto activated carbon." 
   Iraqi Journal of Chemical and Petroleum Engineering, 11(2), 23-30.
3. Hu, X. (2021). "Adsorption of 5-hydroxymethylfurfural, levulinic acid, formic acid, 
   and glucose using polymeric resins modified with different functional groups." 
   ACS Omega, 6(23), 15088-15098.
4. Armenante, P.M. (n.d.). "Adsorption with granular activated carbon (GAC)." 
   NJIT Lecture Notes.
5. Gabelman, A. (2017). "Adsorption basics: Part 1." Chemical Engineering Progress, 113(5), 38-43.
6. EPA. (2000). "Wastewater Technology Fact Sheet: Granular Activated Carbon Adsorption 
   and Regeneration." EPA 832-F-00-017.
"""

from dataclasses import dataclass
from typing import Dict, Any, Optional
import warnings
import math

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

@dataclass
class GACConfig:
    """Configuration parameters for GAC column."""
    
    # Design parameters
    cycle_time_h: float = 24.0  # hours [Ref: EPA (2000)]
    target_removal_efficiency: float = 0.95  # 95% removal [Ref: Armenante]
    ld_ratio: float = 3.5  # L/D ratio [Ref: EPA (2000)]
    
    # GAC properties
    particle_diameter_m: float = 0.001  # m [Ref: Gabelman (2017)]
    bulk_density_kg_m3: float = 500.0  # kg/m³ [Ref: Gabelman (2017)]
    bed_porosity: float = 0.45  # dimensionless [Ref: Gabelman (2017)]
    
    # Operating parameters
    superficial_velocity_m_s: float = 0.002  # m/s (~3 gpm/ft²) [Ref: Gabelman (2017)]
    
    # Adsorption parameters
    # Using HMF as limiting component [Ref: Hu (2021)]
    q_max_mg_g: float = 47.0  # mg/g (maximum adsorption capacity for HMF)
    # Using melanoidin kinetic constant as proxy [Ref: Simaratanamongkol (2010)]
    k_r_L_mg_h: float = 7.32  # L/(mg·h) (adsorption rate constant)
    
    # Safety factors
    design_margin: float = 1.2  # 20% margin

def calculate_adsorption_capacity(config: GACConfig, inlet_stream: Stream) -> Dict[str, float]:
    """
    Calculate the adsorption capacity of GAC for color compounds.
    
    Args:
        config: GAC configuration
        inlet_stream: Inlet stream properties
        
    Returns:
        Dictionary with adsorption capacity calculations
        
    References:
    1. Simaratanamongkol, T. (2010). "Decolorization of melanoidin by activated carbon 
       obtained from bagasse bottom ash." Journal of Food Engineering, 99(2), 198-204.
    2. Hu, X. (2021). "Adsorption of 5-hydroxymethylfurfural, levulinic acid, formic acid, 
       and glucose using polymeric resins modified with different functional groups." 
       ACS Omega, 6(23), 15088-15098.
    """
    try:
        # Identify color components in the stream
        color_components = []
        total_color_mass_flow = 0.0
        
        # Look for common color component identifiers
        color_identifiers = [
            'melanoidin', 'hmf', 'furfural', 'color', 'pigment', 'caramel'
        ]
        
        for component, fraction in inlet_stream.composition.items():
            if any(color_id in component.lower() for color_id in color_identifiers):
                color_components.append(component)
                total_color_mass_flow += inlet_stream.mass_flow_kg_s * fraction
        
        if not color_components:
            warnings.warn("No color components detected in stream. Using default values.")
            # Default to 5% of stream as color compounds
            total_color_mass_flow = inlet_stream.mass_flow_kg_s * 0.05
        
        # Calculate adsorption capacity (using HMF as limiting component)
        # Convert q_max from mg/g to kg/kg (1 mg/g = 1 g/kg = 0.001 kg/kg)
        q_max_kg_kg = config.q_max_mg_g / 1000.0  # Corrected unit conversion
        
        # Calculate total color to be removed per cycle
        color_to_remove_kg = total_color_mass_flow * config.cycle_time_h * 3600 * config.target_removal_efficiency
        
        # Calculate required GAC mass
        gac_mass_kg = color_to_remove_kg / q_max_kg_kg
        
        # Apply design margin
        gac_mass_kg *= config.design_margin
        
        return {
            'color_components': color_components,
            'total_color_mass_flow_kg_s': total_color_mass_flow,
            'color_to_remove_kg_per_cycle': color_to_remove_kg,
            'q_max_kg_kg': q_max_kg_kg,
            'gac_mass_kg': gac_mass_kg
        }
        
    except Exception as e:
        error_msg = f"Adsorption capacity calculation failed: {e}. Using simplified model."
        warnings.warn(error_msg)
        
        # Fallback solution
        q_max_kg_kg = config.q_max_mg_g / 1000.0  # Corrected unit conversion
        return {
            'color_components': ['melanoidin', 'hmf', 'furfural'],
            'total_color_mass_flow_kg_s': inlet_stream.mass_flow_kg_s * 0.05,
            'color_to_remove_kg_per_cycle': inlet_stream.mass_flow_kg_s * 0.05 * config.cycle_time_h * 3600 * config.target_removal_efficiency,
            'q_max_kg_kg': q_max_kg_kg,
            'gac_mass_kg': inlet_stream.mass_flow_kg_s * config.cycle_time_h * 3600 * 0.05 * config.target_removal_efficiency / q_max_kg_kg * config.design_margin
        }

def calculate_bed_height_from_bdst(config: GACConfig, inlet_stream: Stream) -> Dict[str, float]:
    """
    Calculates the required bed height (L) using the Bohart-Adams (BDST) model.
    
    Args:
        config: GAC configuration
        inlet_stream: Inlet stream properties
        
    Returns:
        Dictionary with BDST calculation results
        
    References:
    1. Armenante, P.M. (n.d.). "Adsorption with granular activated carbon (GAC)." 
       NJIT Lecture Notes.
    """
    try:
        # --- 1. Prepare variables and ensure consistent units ---
        t_B_h = config.cycle_time_h  # Service time in hours
        
        # Adsorption capacity (N0 or q_s0) in kg/kg
        N0_kg_kg = config.q_max_mg_g / 1000.0  # Corrected unit conversion
        
        # Inlet concentration of limiting component (HMF) in kg/m³
        # Assuming water-like density for conversion from mass fraction
        hmf_fraction = inlet_stream.composition.get('hmf', 0.01)  # Default to 1% if not present
        C0_kg_m3 = hmf_fraction * (inlet_stream.bulk_density_kg_m3 or 1000.0)

        # Convert C0 to mg/L for compatibility with k_r units (1 kg/m³ = 1000 mg/L)
        C0_mg_L = C0_kg_m3 * 1000.0

        # Breakpoint concentration (C_B) is 5% of C0
        CB_mg_L = C0_mg_L * (1 - config.target_removal_efficiency)

        u_S_m_h = config.superficial_velocity_m_s * 3600.0  # m/s to m/h

        k_r_L_mg_h = config.k_r_L_mg_h  # L/(mg·h)

        # --- 2. Calculate the two terms of the BDST equation ---
        # Intercept term (related to kinetic resistance)
        # t_intercept = (1 / (k_r * C0)) * ln((C0 / C_B) - 1)
        ln_term = math.log((C0_mg_L / CB_mg_L) - 1)
        t_intercept_h = (1 / (k_r_L_mg_h * C0_mg_L)) * ln_term
        
        # --- 3. Rearrange BDST to solve for Bed Height (L) ---
        # L = (u_S * C0 / (rho_bulk * N0)) * (t_B + t_intercept)
        # Converting time to seconds for consistency with velocity in m/s
        bed_height_m = (config.superficial_velocity_m_s * C0_kg_m3 / (config.bulk_density_kg_m3 * N0_kg_kg)) * \
                      ((t_B_h * 3600) + (t_intercept_h * 3600))
        
        return {
            'bdst_bed_height_m': bed_height_m,
            't_intercept_h': t_intercept_h,
            'C0_mg_L': C0_mg_L,
            'CB_mg_L': CB_mg_L
        }
        
    except Exception as e:
        error_msg = f"BDST calculation failed: {e}. Using simplified model."
        warnings.warn(error_msg)
        
        # Fallback solution - use simple bed height calculation
        hmf_fraction = inlet_stream.composition.get('hmf', 0.01)
        C0_kg_m3 = hmf_fraction * (inlet_stream.bulk_density_kg_m3 or 1000.0)
        N0_kg_kg = config.q_max_mg_g / 1000.0
        
        # Simple bed height calculation: L = (u_S * C0 * t_B) / (rho_bulk * N0)
        bed_height_m = (config.superficial_velocity_m_s * C0_kg_m3 * config.cycle_time_h * 3600) / \
                       (config.bulk_density_kg_m3 * N0_kg_kg)
        
        return {
            'bdst_bed_height_m': bed_height_m,
            't_intercept_h': 0.0,
            'C0_mg_L': C0_kg_m3 * 1000.0,
            'CB_mg_L': C0_kg_m3 * 1000.0 * (1 - config.target_removal_efficiency)
        }

def calculate_bed_dimensions(config: GACConfig, adsorption_calc: Dict[str, float], 
                            inlet_stream: Stream) -> Dict[str, float]:
    """
    Calculate the dimensions of the GAC bed.
    The diameter is determined by hydraulics (flow rate and velocity).
    The height is determined by the required bed volume to fit in that diameter.
    The L/D ratio is a resulting check.
    
    Args:
        config: GAC configuration
        adsorption_calc: Results from adsorption capacity calculation
        inlet_stream: Inlet stream properties
        
    Returns:
        Dictionary with bed dimension calculations
        
    References:
    1. Armenante, P.M. (n.d.). "Adsorption with granular activated carbon (GAC)." 
       NJIT Lecture Notes.
    2. Gabelman, A. (2017). "Adsorption basics: Part 1." Chemical Engineering Progress, 113(5), 38-43.
    """
    try:
        # --- Step 1: Calculate Volumetric Flow Rate ---
        liquid_density_kg_m3 = inlet_stream.bulk_density_kg_m3
        if liquid_density_kg_m3 <= 0:
            liquid_density_kg_m3 = 1000.0  # Default to water density
        volumetric_flow_m3_s = inlet_stream.mass_flow_kg_s / liquid_density_kg_m3
        
        # --- Step 2: Calculate Column Diameter from Hydraulics ---
        column_area_m2 = volumetric_flow_m3_s / config.superficial_velocity_m_s
        column_diameter_m = math.sqrt(4 * column_area_m2 / math.pi)
        
        # --- Step 3: Calculate Required Bed Height using BDST Model ---
        bdst_calc = calculate_bed_height_from_bdst(config, inlet_stream)
        bed_height_m = bdst_calc['bdst_bed_height_m']
        
        # --- Step 4: Calculate Bed Volume from Height and Diameter ---
        bed_volume_m3 = column_area_m2 * bed_height_m
        
        # --- Step 5: Calculate GAC Mass from Volume and Bulk Density ---
        gac_mass_kg = bed_volume_m3 * config.bulk_density_kg_m3
        
        # --- Step 6: Check the L/D Ratio (and warn if outside range) ---
        actual_ld_ratio = bed_height_m / column_diameter_m
        if not (2.0 < actual_ld_ratio < 5.0):  # A typical acceptable range
            warnings.warn(
                f"Resulting L/D ratio ({actual_ld_ratio:.2f}) is outside the "
                f"typical range of 2.0-5.0. Consider adjusting superficial velocity "
                f"or using multiple columns in parallel."
            )
            
        # --- Step 7: Calculate Empty Bed Contact Time (EBCT) ---
        # EBCT is simply the time the liquid would take to fill the empty bed volume.
        ebct_s = bed_volume_m3 / volumetric_flow_m3_s
        
        return {
            'bed_volume_m3': bed_volume_m3,
            'column_diameter_m': column_diameter_m,
            'bed_height_m': bed_height_m,
            'actual_ld_ratio': actual_ld_ratio,
            'ebct_s': ebct_s,
            'ebct_min': ebct_s / 60,
            'volumetric_flow_m3_s': volumetric_flow_m3_s,
            'column_area_m2': column_area_m2,
            'gac_mass_kg': gac_mass_kg,
            'bdst_calc': bdst_calc
        }
        
    except Exception as e:
        error_msg = f"Bed dimension calculation failed: {e}. Using simplified model."
        warnings.warn(error_msg)
        
        # Fallback solution
        liquid_density_kg_m3 = inlet_stream.bulk_density_kg_m3
        if liquid_density_kg_m3 <= 0:
            liquid_density_kg_m3 = 1000.0
        volumetric_flow_m3_s = inlet_stream.mass_flow_kg_s / liquid_density_kg_m3
        
        column_area_m2 = volumetric_flow_m3_s / config.superficial_velocity_m_s
        column_diameter_m = math.sqrt(4 * column_area_m2 / math.pi)
        bed_height_m = 7.0  # Default 7m height
        bed_volume_m3 = column_area_m2 * bed_height_m
        gac_mass_kg = bed_volume_m3 * config.bulk_density_kg_m3
        
        return {
            'bed_volume_m3': bed_volume_m3,
            'column_diameter_m': column_diameter_m,
            'bed_height_m': bed_height_m,
            'actual_ld_ratio': bed_height_m / column_diameter_m,
            'ebct_s': 300.0,  # Default 5 minutes
            'ebct_min': 5.0,
            'volumetric_flow_m3_s': volumetric_flow_m3_s,
            'column_area_m2': column_area_m2,
            'gac_mass_kg': gac_mass_kg,
            'bdst_calc': {
                'bdst_bed_height_m': bed_height_m,
                't_intercept_h': 0.0,
                'C0_mg_L': 10.0,
                'CB_mg_L': 0.5
            }
        }

def calculate_pressure_drop(config: GACConfig, bed_calc: Dict[str, float], 
                          inlet_stream: Stream) -> Dict[str, float]:
    """
    Calculate the pressure drop across the GAC bed using the Ergun equation.
    
    Args:
        config: GAC configuration
        bed_calc: Results from bed dimension calculation
        inlet_stream: Inlet stream properties
        
    Returns:
        Dictionary with pressure drop calculations
        
    References:
    1. Ergun, S. (1952). "Fluid flow through packed columns." 
       Chemical Engineering Progress, 48(2), 89-94.
    2. Gabelman, A. (2017). "Adsorption basics: Part 1." Chemical Engineering Progress, 113(5), 38-43.
    """
    try:
        # Get fluid properties
        liquid_density_kg_m3 = inlet_stream.bulk_density_kg_m3
        if liquid_density_kg_m3 <= 0:
            liquid_density_kg_m3 = 1000.0  # Default to water density
            
        # Get viscosity (assuming water-like properties)
        # This is a simplification; in a real model, you would use the physical_properties module
        temp_C = inlet_stream.temperature_K - 273.15
        if temp_C < 0:
            temp_C = 20.0  # Default to 20°C if below freezing
            
        # Simplified water viscosity calculation (in Pa·s)
        # In a real implementation, use get_water_viscosity from physical_properties
        viscosity_Pa_s = 0.001 * math.exp(-0.024 * temp_C)
        
        # Calculate Reynolds number
        Re = (liquid_density_kg_m3 * config.superficial_velocity_m_s * config.particle_diameter_m) / viscosity_Pa_s
        
        # Ergun equation: ΔP/L = (150 * (1-ε)²/ε³) * (μ * v/dp²) + (1.75 * (1-ε)/ε³) * (ρ * v²/dp)
        epsilon = config.bed_porosity
        dp = config.particle_diameter_m
        v = config.superficial_velocity_m_s
        mu = viscosity_Pa_s
        rho = liquid_density_kg_m3
        L = bed_calc['bed_height_m']
        
        # Calculate pressure drop
        pressure_drop_Pa = L * (
            (150 * (1 - epsilon)**2 / epsilon**3) * (mu * v / dp**2) +
            (1.75 * (1 - epsilon) / epsilon**3) * (rho * v**2 / dp)
        )
        
        # Convert to head (m of liquid)
        pressure_drop_head_m = pressure_drop_Pa / (rho * 9.81)
        
        # Calculate friction factor
        if Re < 10:
            friction_factor = 150 / Re  # Laminar flow
        else:
            friction_factor = 1.75  # Turbulent flow
        
        return {
            'pressure_drop_Pa': pressure_drop_Pa,
            'pressure_drop_kPa': pressure_drop_Pa / 1000,
            'pressure_drop_bar': pressure_drop_Pa / 1e5,
            'pressure_drop_head_m': pressure_drop_head_m,
            'reynolds_number': Re,
            'friction_factor': friction_factor,
            'viscosity_Pa_s': viscosity_Pa_s
        }
        
    except Exception as e:
        error_msg = f"Pressure drop calculation failed: {e}. Using simplified model."
        warnings.warn(error_msg)
        
        # Fallback solution
        return {
            'pressure_drop_Pa': 50000.0,  # Default 50 kPa
            'pressure_drop_kPa': 50.0,
            'pressure_drop_bar': 0.5,
            'pressure_drop_head_m': 5.0,
            'reynolds_number': 1000.0,
            'friction_factor': 1.75,
            'viscosity_Pa_s': 0.001
        }

def calculate_mass_balance(inlet_stream: Stream, config: GACConfig) -> Dict[str, Any]:
    """
    Calculate the mass balance for the GAC column.
    
    Args:
        inlet_stream: Inlet stream properties
        config: GAC configuration
        
    Returns:
        Dictionary with mass balance results
        
    References:
    1. Armenante, P.M. (n.d.). "Adsorption with granular activated carbon (GAC)." 
       NJIT Lecture Notes.
    """
    try:
        # Identify color components
        color_identifiers = [
            'melanoidin', 'hmf', 'furfural', 'color', 'pigment', 'caramel'
        ]
        
        # Create output stream with reduced color components
        output_composition = {}
        waste_composition = {}
        total_waste_mass_flow = 0.0
        
        for component, fraction in inlet_stream.composition.items():
            if any(color_id in component.lower() for color_id in color_identifiers):
                # Remove target percentage of color components
                removed_fraction = fraction * config.target_removal_efficiency
                output_composition[component] = fraction - removed_fraction
                waste_composition[component] = removed_fraction
                total_waste_mass_flow += inlet_stream.mass_flow_kg_s * removed_fraction
            else:
                # Non-color components pass through unchanged
                output_composition[component] = fraction
        
        # Create output stream (liquid phase)
        output_stream = Stream(
            stream_id=f"{inlet_stream.stream_id}_out",
            location=f"{inlet_stream.location}_gac_out",
            mass_flow_kg_s=inlet_stream.mass_flow_kg_s,
            temperature_K=inlet_stream.temperature_K,
            pressure_Pa=inlet_stream.pressure_Pa,
            composition=output_composition,
            phase=inlet_stream.phase,
            bulk_density_kg_m3=inlet_stream.bulk_density_kg_m3
        )
        
        # Create waste stream (solid phase - adsorbed on GAC)
        # The waste stream represents the mass of adsorbed compounds, not the total flow
        # Normalize the waste composition to sum to 1.0
        if waste_composition:
            waste_total = sum(waste_composition.values())
            if waste_total > 0:
                waste_composition = {comp: frac/waste_total for comp, frac in waste_composition.items()}
        
        waste_stream = Stream(
            stream_id=f"{inlet_stream.stream_id}_waste",
            location=f"{inlet_stream.location}_gac_waste",
            mass_flow_kg_s=total_waste_mass_flow,  # Only the mass of adsorbed compounds
            temperature_K=inlet_stream.temperature_K,
            pressure_Pa=inlet_stream.pressure_Pa,
            composition=waste_composition,
            phase="solid",
            bulk_density_kg_m3=500.0  # GAC bulk density
        )
        
        return {
            'output_stream': output_stream,
            'waste_stream': waste_stream
        }
        
    except Exception as e:
        error_msg = f"Mass balance calculation failed: {e}. Using simplified model."
        warnings.warn(error_msg)
        
        # Fallback solution - return inlet stream unchanged
        return {
            'output_stream': inlet_stream,
            'waste_stream': Stream(
                stream_id=f"{inlet_stream.stream_id}_waste",
                location=f"{inlet_stream.location}_gac_waste",
                mass_flow_kg_s=0.0,
                temperature_K=inlet_stream.temperature_K,
                pressure_Pa=inlet_stream.pressure_Pa,
                composition={},
                phase="solid",
                bulk_density_kg_m3=500.0
            )
        }

def design_gac_column(inlet_stream: Stream, config: Optional[GACConfig] = None) -> Dict[str, Any]:
    """
    Design a GAC column for color removal in D-Allulose production.
    
    This function performs a complete design of a GAC column, including mass balance,
    sizing calculations, and hydraulic performance.
    
    Assumptions:
    - HMF is the limiting component for adsorption capacity
    - Melanoidin kinetic constant is used as proxy for all components
    - Isothermal operation at inlet temperature
    - Constant fluid properties
    
    Args:
        inlet_stream: Stream representing the liquid entering the GAC column
        config: Optional GAC configuration
        
    Returns:
        Dictionary containing:
        - output_stream: Stream leaving the GAC column
        - waste_stream: Stream representing adsorbed components
        - equipment_specs: Dictionary with GAC column design parameters
        
    References:
    1. Simaratanamongkol, T. (2010). "Decolorization of melanoidin by activated carbon 
       obtained from bagasse bottom ash." Journal of Food Engineering, 99(2), 198-204.
    2. AlHelal, A. (2010). "Diffusion kinetics of furfural adsorption onto activated carbon." 
       Iraqi Journal of Chemical and Petroleum Engineering, 11(2), 23-30.
    3. Hu, X. (2021). "Adsorption of 5-hydroxymethylfurfural, levulinic acid, formic acid, 
       and glucose using polymeric resins modified with different functional groups." 
       ACS Omega, 6(23), 15088-15098.
    4. Armenante, P.M. (n.d.). "Adsorption with granular activated carbon (GAC)." 
       NJIT Lecture Notes.
    5. Gabelman, A. (2017). "Adsorption basics: Part 1." Chemical Engineering Progress, 113(5), 38-43.
    6. EPA. (2000). "Wastewater Technology Fact Sheet: Granular Activated Carbon Adsorption 
       and Regeneration." EPA 832-F-00-017.
    """
    warning_messages = []
    
    # Input validation
    if inlet_stream.mass_flow_kg_s <= 0:
        raise ValueError(f"Invalid mass flow rate: {inlet_stream.mass_flow_kg_s} kg/s")
    
    if inlet_stream.temperature_K < 273.15:
        raise ValueError(f"Temperature too low: {inlet_stream.temperature_K} K")
    
    # Use default config if not provided
    if config is None:
        config = GACConfig()
    
    try:
        # --- 1. Calculate Mass Balance ---
        mass_balance = calculate_mass_balance(inlet_stream, config)
        
        # --- 2. Calculate Bed Dimensions using BDST Model ---
        bed_calc = calculate_bed_dimensions(config, {}, inlet_stream)
        
        # --- 3. Calculate Pressure Drop ---
        pressure_calc = calculate_pressure_drop(config, bed_calc, inlet_stream)
        
        # --- 4. Calculate Adsorption Capacity (for reporting) ---
        adsorption_calc = calculate_adsorption_capacity(config, inlet_stream)
        
        # --- 5. Prepare Equipment Specifications ---
        equipment_specs = {
            'type': 'Granular Activated Carbon (GAC) Column',
            'function': 'Color Removal',
            'cycle_time_h': config.cycle_time_h,
            'target_removal_efficiency': config.target_removal_efficiency,
            
            # GAC properties
            'gac_mass_kg': bed_calc['gac_mass_kg'],
            'particle_diameter_m': config.particle_diameter_m,
            'bulk_density_kg_m3': config.bulk_density_kg_m3,
            'bed_porosity': config.bed_porosity,
            
            # Column dimensions
            'column_diameter_m': bed_calc['column_diameter_m'],
            'bed_height_m': bed_calc['bed_height_m'],
            'bed_volume_m3': bed_calc['bed_volume_m3'],
            'actual_ld_ratio': bed_calc['actual_ld_ratio'],
            
            # Operating parameters
            'superficial_velocity_m_s': config.superficial_velocity_m_s,
            'ebct_min': bed_calc['ebct_min'],
            'volumetric_flow_m3_s': bed_calc['volumetric_flow_m3_s'],
            
            # Performance
            'pressure_drop_kPa': pressure_calc['pressure_drop_kPa'],
            'reynolds_number': pressure_calc['reynolds_number'],
            
            # Adsorption parameters
            'q_max_mg_g': config.q_max_mg_g,
            'k_r_L_mg_h': config.k_r_L_mg_h,
            
            # BDST parameters
            'bdst_bed_height_m': bed_calc['bdst_calc']['bdst_bed_height_m'],
            't_intercept_h': bed_calc['bdst_calc']['t_intercept_h'],
            'C0_mg_L': bed_calc['bdst_calc']['C0_mg_L'],
            'CB_mg_L': bed_calc['bdst_calc']['CB_mg_L'],
            
            # Mass balance
            'color_components': adsorption_calc['color_components'],
            'total_color_mass_flow_kg_s': adsorption_calc['total_color_mass_flow_kg_s'],
            'color_to_remove_kg_per_cycle': adsorption_calc['color_to_remove_kg_per_cycle']
        }
        
        # --- 6. Add Design Rationale ---
        equipment_specs['design_rationale'] = {
            'limiting_component': 'HMF (lowest adsorption capacity)',
            'kinetic_constant_source': 'Melanoidin data used as proxy',
            'sizing_model': 'Bed Depth Service Time (BDST) model',
            'hydraulic_model': 'Ergun equation for pressure drop',
            'design_approach': 'Diameter set by hydraulics, height set by BDST model'
        }
        
        return {
            'output_stream': mass_balance['output_stream'],
            'waste_stream': mass_balance['waste_stream'],
            'equipment_specs': equipment_specs,
            'warnings': warning_messages
        }
        
    except Exception as e:
        # Handle numerical errors
        error_msg = f"GAC column design failed: {e}. Using simplified model."
        warnings.warn(error_msg)
        warning_messages.append(error_msg)
        
        # Fallback solution
        output_stream = Stream(
            stream_id=f"{inlet_stream.stream_id}_out",
            location=f"{inlet_stream.location}_gac_out",
            mass_flow_kg_s=inlet_stream.mass_flow_kg_s,
            temperature_K=inlet_stream.temperature_K,
            pressure_Pa=inlet_stream.pressure_Pa,
            composition=inlet_stream.composition,
            phase=inlet_stream.phase,
            bulk_density_kg_m3=inlet_stream.bulk_density_kg_m3
        )
        
        waste_stream = Stream(
            stream_id=f"{inlet_stream.stream_id}_waste",
            location=f"{inlet_stream.location}_gac_waste",
            mass_flow_kg_s=0.0,
            temperature_K=inlet_stream.temperature_K,
            pressure_Pa=inlet_stream.pressure_Pa,
            composition={},
            phase="solid",
            bulk_density_kg_m3=500.0
        )
        
        equipment_specs = {
            'type': 'Granular Activated Carbon (GAC) Column',
            'function': 'Color Removal',
            'cycle_time_h': config.cycle_time_h,
            'target_removal_efficiency': config.target_removal_efficiency,
            'gac_mass_kg': 1000.0,
            'column_diameter_m': 2.0,
            'bed_height_m': 7.0,
            'bed_volume_m3': 22.0,
            'pressure_drop_kPa': 50.0,
            'design_rationale': {
                'limiting_component': 'HMF (lowest adsorption capacity)',
                'kinetic_constant_source': 'Melanoidin data used as proxy',
                'sizing_model': 'Bed Depth Service Time (BDST) model',
                'hydraulic_model': 'Ergun equation for pressure drop',
                'design_approach': 'Diameter set by hydraulics, height set by BDST model'
            }
        }
        
        return {
            'output_stream': output_stream,
            'waste_stream': waste_stream,
            'equipment_specs': equipment_specs,
            'warnings': warning_messages
        }

# Test case
if __name__ == "__main__":
    # Create a test stream with color components
    test_stream = Stream(
        stream_id="d_allulose_feed",
        location="pretreatment_outlet",
        mass_flow_kg_s=10.0,  # kg/s
        temperature_K=333.15,  # 60°C
        pressure_Pa=101325,
        composition={
            "d_allulose": 0.50,  # 50% D-Allulose
            "water": 0.45,       # 45% water
            "melanoidin": 0.03,  # 3% melanoidin (color)
            "hmf": 0.01,         # 1% HMF (color)
            "furfural": 0.01     # 1% furfural (color)
        },
        phase="liquid",
        bulk_density_kg_m3=1050.0  # kg/m³
    )
    
    # Create GAC configuration
    gac_config = GACConfig(
        cycle_time_h=24.0,  # 24 hours
        target_removal_efficiency=0.95,  # 95% removal
        ld_ratio=3.5
    )
    
    # Test GAC column design
    print("GAC Column Design Results:")
    print("=" * 50)
    
    result = design_gac_column(test_stream, gac_config)
    
    # Print equipment specifications
    print("\nEquipment Specifications:")
    specs = result['equipment_specs']
    print(f"  Type: {specs['type']}")
    print(f"  Function: {specs['function']}")
    print(f"  Cycle Time: {specs['cycle_time_h']} hours")
    print(f"  Target Removal Efficiency: {specs['target_removal_efficiency']*100:.1f}%")
    print(f"  GAC Mass: {specs['gac_mass_kg']:.2f} kg")
    print(f"  Column Diameter: {specs['column_diameter_m']:.2f} m")
    print(f"  Bed Height: {specs['bed_height_m']:.2f} m")
    print(f"  Bed Volume: {specs['bed_volume_m3']:.2f} m³")
    print(f"  L/D Ratio: {specs['actual_ld_ratio']:.2f}")
    print(f"  Superficial Velocity: {specs['superficial_velocity_m_s']:.4f} m/s")
    print(f"  EBCT: {specs['ebct_min']:.2f} min")
    print(f"  Pressure Drop: {specs['pressure_drop_kPa']:.2f} kPa")
    
    # Print BDST parameters
    print("\nBDST Model Parameters:")
    print(f"  BDST Bed Height: {specs['bdst_bed_height_m']:.2f} m")
    print(f"  Intercept Time: {specs['t_intercept_h']:.4f} h")
    print(f"  Inlet Concentration (HMF): {specs['C0_mg_L']:.2f} mg/L")
    print(f"  Breakpoint Concentration: {specs['CB_mg_L']:.2f} mg/L")
    
    # Print design rationale
    print("\nDesign Rationale:")
    rationale = specs['design_rationale']
    print(f"  Limiting Component: {rationale['limiting_component']}")
    print(f"  Kinetic Constant Source: {rationale['kinetic_constant_source']}")
    print(f"  Sizing Model: {rationale['sizing_model']}")
    print(f"  Hydraulic Model: {rationale['hydraulic_model']}")
    print(f"  Design Approach: {rationale['design_approach']}")
    
    # Print mass balance
    print("\nMass Balance:")
    print(f"  Color Components: {', '.join(specs['color_components'])}")
    print(f"  Total Color Mass Flow: {specs['total_color_mass_flow_kg_s']:.4f} kg/s")
    print(f"  Color to Remove per Cycle: {specs['color_to_remove_kg_per_cycle']:.2f} kg")
    
    # Print warnings
    if result['warnings']:
        print("\nWarnings:")
        for warning in result['warnings']:
            print(f"  - {warning}")
    else:
        print("\nNo warnings generated.")