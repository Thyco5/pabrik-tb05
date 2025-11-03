# unit_operations/lime_reactor_model.py
"""
Lime Pretreatment Reactor Model for D-Allulose Production Plant

This module implements a comprehensive model for a batch lime pretreatment reactor
for corn stover, based on the validated parameters and equations from the research
brief. The model includes energy balance, mass balance, sizing, and mechanical design
calculations.

References:
1. Kim, S. (2004). "Lime Pretreatment and Enzymatic Hydrolysis of Corn Stover"
2. Li, Y., Chen, X., & Sievers, D.A. (2021). "Modelling a compressible packed bed 
   flow-through washing and deacetylation reactor for corn stover pretreatment"
3. Towler, G., & Sinnott, R. (2022). "Chemical Engineering Design"
4. Couper, J.R., et al. (2012). "Chemical Process Equipment"
5. Moss, D.R. (2004). "Pressure Vessel Design Manual"
6. Adapa, P. et al. (2011). "Specific heat capacity of corn stover"
"""

from dataclasses import dataclass
from typing import Dict, Any, Optional, List, Tuple
import warnings
import numpy as np
import math
from scipy.integrate import solve_ivp
from scipy.optimize import minimize_scalar

# Import stream and physical properties
try:
    from process_blocks.stream import Stream
    from physical_properties.physical_properties import (
        get_corn_stover_cp, get_water_cp, get_air_cp, get_air_density,
        get_air_viscosity, get_water_density, get_water_viscosity
    )
except ImportError:
    # Fallback for testing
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

    def get_corn_stover_cp(T_K): return 1700.0  # J/kg·K [Mani et al., 2004]
    def get_water_cp(T_K): return 4182.0  # J/kg·K [NIST WebBook]
    def get_air_cp(T_K): return 1007.0  # J/kg·K [Çengel & Ghajar]
    def get_air_density(T_K, P): return P * 0.029 / (8.314 * T_K)  # kg/m³
    def get_air_viscosity(T_K): return 1.8e-5  # Pa·s [Buist et al.]
    def get_water_density(T_K): return 1000.0  # kg/m³
    def get_water_viscosity(T_K): return 0.001  # Pa·s

@dataclass
class LimeReactorConfig:
    """Configuration parameters for lime pretreatment reactor."""
    
    # Batch sizing parameters
    batch_size_dry_stover_kg: float = 10000.0  # kg dry corn stover per batch
    
    # Reaction stoichiometry (from Kim, 2004)
    lime_to_stover_ratio: float = 0.5  # kg Ca(OH)2 / kg dry stover
    water_to_stover_ratio: float = 10.0  # kg H2O / kg dry stover
    
    # Operating conditions (from Kim, 2004)
    reaction_temperature_K: float = 328.15  # 55°C
    reaction_time_hours: float = 672.0  # 4 weeks
    aeration: bool = True  # Oxidative conditions
    
    # Design heuristics (validated)
    fill_percentage: float = 0.85  # 15% headspace
    H_D_ratio: float = 3.5  # Height-to-diameter ratio
    
    # Heat transfer parameters (validated)
    U_value_range: Tuple[float, float] = (200, 500)  # W/m²·K
    fouling_factor: float = 0.0009  # m²·K/W [Branan, Rules of Thumb]
    
    # Aeration parameters (validated)
    superficial_gas_velocity: float = 0.01  # m/s (1.0 cm/s)
    
    # Material properties (validated)
    material_allowable_stress: float = 115e6  # Pa (316L SS at 100°C)
    joint_efficiency: float = 0.85  # Spot radiographed welds
    corrosion_allowance: float = 0.003  # m (3 mm)
    
    # Mechanical design parameters
    cone_half_angle_deg: float = 30.0  # Standard for solids drainage
    
    # Kinetic parameters (from Kim, 2004)
    k_ref: float = 0.18 / 3600  # s⁻¹ at T_ref
    T_ref: float = 333.15  # K (60°C)
    E_bulk: float = 50.15 * 1000  # J/mol (bulk phase)
    E_residual: float = 54.21 * 1000  # J/mol (residual phase)
    Xe: float = 0.0  # Equilibrium moisture content
    
    # Slurry properties (from Kim, 2004)
    particle_size_p80_um: float = 5000.0  # μm (from Fig. 11)
    recirculation_velocity_m_s: float = 0.001  # m/s (gentle recirculation)
    fraction_solids_dissolved: float = 0.30  # 30% of solids dissolve
    
    # Numerical parameters
    n_grid_points: int = 1000  # For packed bed calculations

@dataclass
class ComponentProperties:
    """Physical properties of reactor components."""
    
    # Corn stover properties [Mani et al., 2004]
    cp_stover: float = 1700.0  # J/kg·K
    k_stover: float = 0.08  # W/m·K
    rho_stover_particle: float = 1250.0  # kg/m³ [Adapa et al., 2011]
    
    # Water properties [NIST WebBook]
    cp_water: float = 4182.0  # J/kg·K at 55°C
    k_water: float = 0.647  # W/m·K at 55°C
    
    # Lime properties [IET Journal, 2024]
    cp_lime: float = 1210.0  # J/kg·K
    k_lime: float = 0.7  # W/m·K
    
    # 316L SS properties [SteelPRO Group]
    k_wall: float = 16.2  # W/m·K
    density_wall: float = 7850  # kg/m³

def calculate_slurry_properties(config: LimeReactorConfig, 
                            component_props: ComponentProperties) -> Dict[str, float]:
    """
    Calculate slurry properties using rule of mixtures.
    
    Args:
        config: Reactor configuration
        component_props: Component properties
        
    Returns:
        Dictionary with slurry properties
        
    References:
    1. Rule of mixtures for thermophysical properties
    2. Adapa et al. (2011) for corn stover particle density
    """
    # Mass fractions
    m_stover = 1.0
    m_lime = config.lime_to_stover_ratio
    m_water = config.water_to_stover_ratio
    m_total = m_stover + m_lime + m_water
    
    w_stover = m_stover / m_total
    w_lime = m_lime / m_total
    w_water = m_water / m_total
    
    # Specific heat capacity (rule of mixtures)
    cp_slurry = (w_stover * component_props.cp_stover + 
                 w_lime * component_props.cp_lime + 
                 w_water * component_props.cp_water)
    
    # Density (inverse rule of mixtures for volumes)
    # Use true particle density for corn stover [Adapa et al., 2011]
    rho_lime = 2240.0  # kg/m³
    rho_water = get_water_density(config.reaction_temperature_K)
    
    v_slurry = w_stover/component_props.rho_stover_particle + w_lime/rho_lime + w_water/rho_water
    rho_slurry = 1.0 / v_slurry
    
    # Calculate volume fraction of solids for viscosity calculation
    v_stover = w_stover/component_props.rho_stover_particle
    v_lime = w_lime/rho_lime
    v_water = w_water/rho_water
    phi = (v_stover + v_lime) / (v_stover + v_lime + v_water)
    
    return {
        'cp_slurry': cp_slurry,
        'rho_slurry': rho_slurry,
        'w_stover': w_stover,
        'w_lime': w_lime,
        'w_water': w_water,
        'phi_solids': phi  # Volume fraction of solids
    }

def calculate_reactor_dimensions(config: LimeReactorConfig, 
                              slurry_props: Dict[str, float]) -> Dict[str, float]:
    """
    Calculate reactor dimensions based on batch size and H/D ratio.
    
    Args:
        config: Reactor configuration
        slurry_props: Slurry properties
        
    Returns:
        Dictionary with reactor dimensions
        
    References:
    1. Geometric relationships for cylindrical vessels
    2. Validated H/D ratio of 3.5
    """
    # Total slurry mass
    m_slurry_total = config.batch_size_dry_stover_kg * (1 + config.lime_to_stover_ratio + 
                                                      config.water_to_stover_ratio)
    
    # Total slurry volume
    V_slurry = m_slurry_total / slurry_props['rho_slurry']
    
    # Account for fill percentage (headspace)
    V_total = V_slurry / config.fill_percentage
    
    # Calculate dimensions from H/D ratio
    # V_total = π * (D/2)² * H = π * D³ * (H/D) / 4
    D = (4 * V_total / (math.pi * config.H_D_ratio))**(1/3)
    H = config.H_D_ratio * D
    
    # Surface areas
    A_lateral = math.pi * D * H
    A_top = math.pi * D**2 / 4
    
    # Corrected cone surface area formula
    # A_cone = π * r * s, where s is the slant height = r / sin(α)
    r = D / 2
    s = r / math.sin(math.radians(config.cone_half_angle_deg))
    A_cone = math.pi * r * s
    
    A_total = A_lateral + A_top + A_cone
    
    return {
        'diameter_m': D,
        'height_m': H,
        'volume_m3': V_total,
        'lateral_area_m2': A_lateral,
        'top_area_m2': A_top,
        'cone_area_m2': A_cone,
        'total_area_m2': A_total,
        'slurry_volume_m3': V_slurry,
        'slurry_mass_kg': m_slurry_total
    }

def calculate_wall_thickness(config: LimeReactorConfig, 
                           dimensions: Dict[str, float],
                           slurry_props: Dict[str, float]) -> Dict[str, float]:
    """
    Calculate wall thickness using ASME BPV Code formulas.
    
    Args:
        config: Reactor configuration
        dimensions: Reactor dimensions
        slurry_props: Slurry properties
        
    Returns:
        Dictionary with wall thicknesses
        
    References:
    1. ASME BPV Code, Section VIII, Division 1 [Moss]
    2. Towler & Sinnott, "Chemical Engineering Design"
    """
    # Design pressure (add 25 psi margin as per Branan)
    P_operating = dimensions['height_m'] * 9.81 * slurry_props['rho_slurry']  # Pa
    P_design = max(P_operating + 25 * 6894.76, 1.1 * P_operating)  # Pa
    
    # Cylindrical shell thickness [ASME Code, Moss]
    # t = P * r_i / (S * E - 0.6 * P) + C
    r_i = dimensions['diameter_m'] / 2
    t_cyl = (P_design * r_i / (config.material_allowable_stress * config.joint_efficiency - 
              0.6 * P_design)) + config.corrosion_allowance
    
    # Conical bottom thickness [ASME Code, Towler & Sinnott]
    # t = P * D / (2 * cos(α) * (S * E - 0.6 * P)) + C
    alpha_rad = math.radians(config.cone_half_angle_deg)
    t_cone = (P_design * dimensions['diameter_m'] / 
              (2 * math.cos(alpha_rad) * (config.material_allowable_stress * 
               config.joint_efficiency - 0.6 * P_design))) + config.corrosion_allowance
    
    # Top head thickness (torispherical) [ASME Code]
    # t = (P * R_c * W) / (2*S*E - 0.2*P) + C
    # For standard torispherical head, R_c = 0.9*D and W = 1.0
    R_c = 0.9 * dimensions['diameter_m']
    W = 1.0  # Stress intensification factor
    t_top = (P_design * R_c * W / (2 * config.material_allowable_stress * 
              config.joint_efficiency - 0.2 * P_design)) + config.corrosion_allowance
    
    return {
        'design_pressure_Pa': P_design,
        'cylindrical_thickness_m': t_cyl,
        'conical_thickness_m': t_cone,
        'top_head_thickness_m': t_top,
        'shell_thickness_m': t_cyl
    }

def calculate_heat_transfer_coefficient(config: LimeReactorConfig,
                                     dimensions: Dict[str, float],
                                     slurry_props: Dict[str, float],
                                     component_props: ComponentProperties) -> Dict[str, float]:
    """
    Calculate heat transfer coefficients using validated correlations.
    
    Args:
        config: Reactor configuration
        dimensions: Reactor dimensions
        slurry_props: Slurry properties
        component_props: Component properties
        
    Returns:
        Dictionary with heat transfer coefficients
        
    References:
    1. Wakao-Kagei correlation [ht.readthedocs.io]
    2. Resistance-in-series model [Incropera & DeWitt]
    3. Fouling factor [Branan, Rules of Thumb]
    """
    # Process side coefficient - Wakao-Kagei correlation [ht.readthedocs.io]
    # Nu = 2 + 1.1 * Re^0.6 * Pr^(1/3)
    T_film = config.reaction_temperature_K
    
    # Calculate slurry properties
    # Simplified viscosity model (Einstein eq.) as a first-order estimate
    phi = slurry_props['phi_solids']  # Use calculated volume fraction of solids
    mu_water = get_water_viscosity(T_film)
    mu_slurry = mu_water * (1 + 2.5 * phi) / (1 - phi)**2  # Einstein equation
    
    # Calculate slurry thermal conductivity using Maxwell model
    k_water = component_props.k_water
    k_stover = component_props.k_stover
    k_lime = component_props.k_lime
    
    # Simplified approach: use weighted average based on volume fractions
    v_stover = slurry_props['w_stover'] / component_props.rho_stover_particle
    v_lime = slurry_props['w_lime'] / 2240.0  # kg/m³
    v_water = slurry_props['w_water'] / get_water_density(T_film)
    v_total = v_stover + v_lime + v_water
    
    k_slurry = (v_stover * k_stover + v_lime * k_lime + v_water * k_water) / v_total
    
    Pr_slurry = mu_slurry * slurry_props['cp_slurry'] / k_slurry
    
    # Calculate Reynolds number
    d_p = config.particle_size_p80_um / 1e6  # Convert μm to m
    v_s = config.recirculation_velocity_m_s  # m/s
    
    Re_p = slurry_props['rho_slurry'] * v_s * d_p / mu_slurry
    Nu_p = 2.0 + 1.1 * Re_p**0.6 * Pr_slurry**(1/3)
    h_process = Nu_p * k_slurry / d_p
    
    # Overall U-value (resistance in series)
    # 1/U = 1/h_i + R_f + x/k + 1/h_j
    # Assume jacket side coefficient
    h_jacket = 1000.0  # W/m²·K (typical for water jacket)
    x_wall = dimensions['shell_thickness_m']
    
    R_total = (1/h_process + config.fouling_factor + 
               x_wall/component_props.k_wall + 1/h_jacket)
    U_overall = 1.0 / R_total
    
    # Validate against range
    if not (config.U_value_range[0] <= U_overall <= config.U_value_range[1]):
        warnings.warn(f"Calculated U-value {U_overall:.1f} W/m²·K is outside validated range "
                     f"{config.U_value_range}")
    
    return {
        'process_coefficient_W_m2K': h_process,
        'jacket_coefficient_W_m2K': h_jacket,
        'overall_U_value_W_m2K': U_overall,
        'resistance_m2K_W': R_total,
        'slurry_viscosity_Pa_s': mu_slurry,
        'slurry_thermal_conductivity_W_mK': k_slurry
    }

def calculate_heat_up_time(config: LimeReactorConfig,
                          dimensions: Dict[str, float],
                          slurry_props: Dict[str, float],
                          ht_coeffs: Dict[str, float]) -> Dict[str, float]:
    """
    Calculate heat-up time using unsteady-state energy balance.
    
    Args:
        config: Reactor configuration
        dimensions: Reactor dimensions
        slurry_props: Slurry properties
        ht_coeffs: Heat transfer coefficients
        
    Returns:
        Dictionary with heat-up parameters
        
    References:
    1. Unsteady-state energy balance [Towler & Sinnott]
    2. Heat transfer in jacketed vessels [Incropera & DeWitt]
    """
    # Initial and final temperatures
    T_initial = 298.15  # K (25°C)
    T_final = config.reaction_temperature_K
    T_utility = T_final + 20  # K (steam at 75°C)
    
    # Total mass and heat capacity
    M_total = dimensions['slurry_mass_kg']
    Cp_total = slurry_props['cp_slurry']
    
    # Heat-up time formula [Towler & Sinnott]
    # t = (M * Cp / U * A) * ln((T_utility - T_initial) / (T_utility - T_final))
    t_heat = (M_total * Cp_total / (ht_coeffs['overall_U_value_W_m2K'] * 
               dimensions['total_area_m2'])) * \
              math.log((T_utility - T_initial) / (T_utility - T_final))
    
    # Heat duty
    Q_heat_up = M_total * Cp_total * (T_final - T_initial) / t_heat
    
    return {
        'heat_up_time_hours': t_heat / 3600,
        'heat_up_duty_kW': Q_heat_up / 1000,
        'initial_temperature_K': T_initial,
        'final_temperature_K': T_final,
        'utility_temperature_K': T_utility
    }

def calculate_packed_bed_pressure_drop(config: LimeReactorConfig, 
                                     dimensions: Dict[str, float], 
                                     slurry_props: Dict[str, float],
                                     ht_coeffs: Dict[str, float]) -> Dict[str, float]:
    """
    Calculate pressure drop through the packed bed using Modified Kozeny-Carman model.
    
    For GAS (aeration) pressure drop, use AIR properties.
    For LIQUID (circulation) pressure drop, use SLURRY properties.
    
    Args:
        config: Reactor configuration
        dimensions: Reactor dimensions
        slurry_props: Slurry properties
        ht_coeffs: Heat transfer coefficients
        
    Returns:
        Dictionary with pressure drop calculations
    """
    try:
        # --- Li et al. (2021) Modified Kozeny-Carman Constants ---
        K_kozeny = 5.55
        epsilon_0 = 0.69
        alpha = 0.06 / 1000  # Convert from kPa⁻¹ to Pa⁻¹
        S0 = 7206  # m⁻¹
        beta = 0.01 / 1000   # Convert from kPa⁻¹ to Pa⁻¹
        
        # --- Calculate Average Solid Pressure ---
        g = 9.81  # m/s²
        rho_slurry = slurry_props['rho_slurry']
        H_bed = dimensions['height_m'] * config.fill_percentage
        P_solid_avg = rho_slurry * g * H_bed * 0.8  # Average pressure in bed
        
        # --- CRITICAL FIX: Add bounds checking for exponential calculation ---
        # Convert Pa to kPa for use with empirical constants (from Li et al.)
        P_solid_avg_kPa = P_solid_avg / 1000.0
        
        # Add bounds to prevent exponential blow-up
        P_solid_avg_kPa_bounded = max(0.001, min(P_solid_avg_kPa, 1000.0))  # 0.001 to 1000 kPa
        
        # --- Calculate Effective Porosity and Surface Area with bounds ---
        epsilon_e_unbounded = epsilon_0 * math.exp(-alpha * P_solid_avg_kPa_bounded)
        # Add bounds to prevent epsilon from becoming negative or too small
        epsilon_e = max(0.05, min(epsilon_e_unbounded, 0.95))  # 5% to 95% porosity
        
        ESSA_unbounded = S0 * math.exp(-beta * P_solid_avg_kPa_bounded)
        # Add bounds to prevent ESSA from becoming unrealistic
        ESSA = max(1000.0, min(ESSA_unbounded, 20000.0))  # 1000 to 20000 m⁻¹
        
        d_p_eff = 6.0 / ESSA  # Effective particle diameter
        
        # --- Use AIR properties for GAS pressure drop ---
        # Get air properties at operating temperature
        air_viscosity_Pa_s = get_air_viscosity(config.reaction_temperature_K)
        air_density_kg_m3 = get_air_density(config.reaction_temperature_K, 101325)  # Atmospheric pressure
        
        # Gas superficial velocity (from configuration)
        v_s_gas = config.superficial_gas_velocity
        
        # --- Calculate Pressure Drop Using Modified Kozeny-Carman ---
        # Add bounds checking to prevent division by zero or very small numbers
        if epsilon_e < 0.01:
            # Use simplified model if porosity is too low
            pressure_drop_Pa = min(50000.0, 1000.0 * H_bed)  # 1 kPa/m typical for packed beds
        else:
            # Calculate numerator and denominator separately with bounds checking
            numerator_term = K_kozeny * (1 - epsilon_e)**2 / epsilon_e**3
            denominator_term = d_p_eff**2
            
            # Add bounds to prevent extreme values
            numerator_bounded = max(0.001, min(numerator_term, 1e6))
            denominator_bounded = max(1e-12, min(denominator_term, 1.0))
            
            pressure_drop_Pa = (numerator_bounded * (air_viscosity_Pa_s * v_s_gas / denominator_bounded)) * H_bed
            # Final bound to prevent unrealistic pressure drops
            pressure_drop_Pa = min(pressure_drop_Pa, 1e8)  # Max 100 bar pressure drop
        
        return {
            'pressure_drop_Pa': pressure_drop_Pa,
            'effective_porosity': epsilon_e,
            'effective_surface_area_m2_m3': ESSA,
            'effective_particle_diameter_m': d_p_eff,
            'bed_height_m': H_bed,
            'average_solid_pressure_Pa': P_solid_avg,
            'gas_superficial_velocity_m_s': v_s_gas,
            'gas_viscosity_Pa_s': air_viscosity_Pa_s,
            'gas_density_kg_m3': air_density_kg_m3
        }
        
    except Exception as e:
        error_msg = f"Pressure drop calculation failed: {e}. Using simplified model."
        warnings.warn(error_msg)
        return {
            'pressure_drop_Pa': 50000.0,  # 50 kPa reasonable estimate for gas
            'effective_porosity': 0.6,
            'effective_surface_area_m2_m3': 5000.0,
            'effective_particle_diameter_m': 0.0012,
            'bed_height_m': dimensions['height_m'] * 0.8,
            'average_solid_pressure_Pa': 100000.0,
            'gas_superficial_velocity_m_s': config.superficial_gas_velocity,
            'gas_viscosity_Pa_s': 1.8e-5,
            'gas_density_kg_m3': 1.2
        }

def calculate_reaction_kinetics(config: LimeReactorConfig,
                               slurry_props: Dict[str, float]) -> Dict[str, float]:
    """
    Calculate reaction kinetics using three-phase model from Kim, 2004.
    
    The three-phase model: WL = a1*exp(-∞*t) + a2*exp(-k2*t) + a3*exp(-k3*t)
    Where WL = remaining lignin fraction after pretreatment
    
    Note: The a1 term represents lignin removed instantaneously, so it's not included
    in the calculation of remaining lignin.
    
    Args:
        config: Reactor configuration
        slurry_props: Slurry properties
        
    Returns:
        Dictionary with kinetic parameters
        
    References:
    1. Kim, S. (2004). "Lime Pretreatment and Enzymatic Hydrolysis of Corn Stover"
    """
    # --- ADD THIS LINE ---
    print("DEBUG: calculate_reaction_kinetics function called")
    # --- END OF ADDITION ---

    # Temperature-dependent rate constants using Arrhenius equation
    R = 8.314  # J/mol·K
    
    # Oxidative conditions parameters from Kim (2004)
    # Activation energies for oxidative conditions (more accurate)
    E_bulk = 50.15 * 1000      # J/mol (50.15 kJ/mol) - bulk phase
    E_residual = 54.21 * 1000  # J/mol (54.21 kJ/mol) - residual phase
    
    # Reference temperature and rate constants from Kim (2004) at 55°C (328.15K)
    T_ref = 328.15  # K (55°C)
    
    # Rate constants from Kim, 2004 at 55°C in min⁻¹
    k2_ref_min1 = 2.45e-4  # min⁻¹ (from Kim's paper)
    k3_ref_min1 = 1.09e-5  # min⁻¹ (from Kim's paper)
    
    # Convert from min⁻¹ to s⁻¹ for our time base
    k2_ref = k2_ref_min1 / 60.0  # s⁻¹
    k3_ref = k3_ref_min1 / 60.0  # s⁻¹
    
    # Calculate temperature-dependent rate constants using Arrhenius equation
    k2_T = k2_ref * math.exp(-E_bulk/R * (1/config.reaction_temperature_K - 1/T_ref))
    k3_T = k3_ref * math.exp(-E_residual/R * (1/config.reaction_temperature_K - 1/T_ref))
    
    # Time in seconds
    t_reaction = config.reaction_time_hours * 3600  # seconds
    
    # Three-phase kinetic model coefficients for oxidative conditions (Kim, 2004)
    a1_removed = 0.16  # Fraction removed instantaneously
    a2_bulk = 0.27     # Fraction of TOTAL lignin in the bulk phase
    a3_residual = 0.57 # Fraction of TOTAL lignin in the residual phase
    
    # Calculate remaining lignin fraction using three-phase model
    # The a1 term represents lignin removed instantaneously, so it's not included in the remaining fraction
    WL_remaining = a2_bulk * math.exp(-k2_T * t_reaction) + a3_residual * math.exp(-k3_T * t_reaction)
    
    # Delignification conversion = 1 - WL_remaining
    X_lignin = 1.0 - WL_remaining
    
    # For deacetylation (simpler kinetics - achieves high conversion quickly)
    k_deacetyl_ref_min1 = 1.0e-3  # min⁻¹ (estimated from literature for rapid deacetylation)
    k_deacetyl_ref = k_deacetyl_ref_min1 / 60.0  # s⁻¹
    
    E_deacetyl = 40.0 * 1000  # J/mol
    k_deacetyl_T = k_deacetyl_ref * math.exp(-E_deacetyl/R * (1/config.reaction_temperature_K - 1/T_ref))
    
    # Deacetylation reaches plateau in first week (from Kim, 2004: ≥96.1% achieved)
    t_deacetyl = min(t_reaction, 7*24*3600)  # Max 1 week for deacetylation
    X_deacetylation = 1 - math.exp(-k_deacetyl_T * t_deacetyl)
    X_deacetylation = min(X_deacetylation, 0.961)  # Max 96.1% deacetylation based on research
    
    # --- ADD THIS LINE BEFORE THE RETURN ---
    print(f"DEBUG: Calculated delignification: {X_lignin:.4f}")
    # --- END OF ADDITION ---

    return {
        'rate_constant_bulk_s1': k2_T,
        'rate_constant_residual_s1': k3_T,
        'rate_constant_deacetyl_s1': k_deacetyl_T,
        'delignification_conversion': X_lignin,
        'deacetylation_conversion': X_deacetylation,
        'activation_energy_bulk_Jmol': E_bulk,
        'activation_energy_residual_Jmol': E_residual,
        'initial_phase_fraction': a1_removed,
        'bulk_phase_fraction': a2_bulk,
        'residual_phase_fraction': a3_residual,
        'remaining_lignin_fraction': WL_remaining,
        'reference_temperature_K': T_ref
    }

def calculate_mass_balance(config: LimeReactorConfig,
                         dimensions: Dict[str, float],
                         slurry_props: Dict[str, float],
                         kinetics: Dict[str, float]) -> Dict[str, float]:
    """
    Calculate mass balance using actual kinetic conversions from research.
    
    Based on Kim, 2004: "Lime Pretreatment and Enzymatic Hydrolysis of Corn Stover"
    Uses detailed component analysis with actual conversion data.
    
    Args:
        config: Reactor configuration
        dimensions: Reactor dimensions
        slurry_props: Slurry properties
        kinetics: Reaction kinetics from calculate_reaction_kinetics
        
    Returns:
        Dictionary with mass balance results
        
    References:
    1. Kim, S. (2004). "Lime Pretreatment and Enzymatic Hydrolysis of Corn Stover"
    """
    # Initial component masses based on corn stover composition (Kim, 2004)
    m_stover_in = config.batch_size_dry_stover_kg
    m_lime_in = m_stover_in * config.lime_to_stover_ratio
    m_water_in = m_stover_in * config.water_to_stover_ratio
    
    # Initial composition of corn stover (from Kim, 2004 - Table or data)
    initial_composition = {
        'glucan': 0.375,      # 37.5% glucan (cellulose)
        'xylan': 0.208,       # 20.8% xylan (hemicellulose) 
        'lignin': 0.196,      # 19.6% Klason lignin
        'ash': 0.095,         # 9.5% ash
        'protein': 0.034,     # 3.4% crude proteins
        'acetyl': 0.022,      # 2.2% acetyl content
        'other': 0.070        # 7.0% other minor components
    }
    
    # Calculate initial component masses
    initial_masses = {comp: m_stover_in * frac for comp, frac in initial_composition.items()}
    
    # Get conversion from kinetics
    delignification = kinetics['delignification_conversion']
    deacetylation = kinetics['deacetylation_conversion']
    
    # Calculate final component masses after reaction
    final_masses = {}
    
    # Lignin: reduced by delignification conversion
    final_masses['lignin'] = initial_masses['lignin'] * (1 - delignification)
    
    # Acetyl: reduced by deacetylation conversion (96.1% as per research)
    final_masses['acetyl'] = initial_masses['acetyl'] * (1 - deacetylation)
    
    # Glucan: based on recovery data (97.8% recovery in solids from research)
    final_masses['glucan'] = initial_masses['glucan'] * 0.978
    
    # Xylan: based on recovery data (67.8% recovery in solids from research)
    final_masses['xylan'] = initial_masses['xylan'] * 0.678
    
    # Other components: assume minimal change in solid phase
    final_masses['ash'] = initial_masses['ash']
    final_masses['protein'] = initial_masses['protein']
    final_masses['other'] = initial_masses['other']
    
    # Calculate dissolved components (what was removed from solid phase)
    dissolved_masses = {}
    dissolved_masses['lignin_dissolved'] = initial_masses['lignin'] - final_masses['lignin']
    dissolved_masses['acetyl_dissolved'] = initial_masses['acetyl'] - final_masses['acetyl']
    dissolved_masses['xylan_dissolved'] = initial_masses['xylan'] - final_masses['xylan']
    dissolved_masses['glucan_dissolved'] = initial_masses['glucan'] - final_masses['glucan']
    
    # Total dissolved organics
    total_dissolved = sum(dissolved_masses.values())
    
    # Calculate final solid mass (remaining components in solid phase)
    m_solids_out = sum(final_masses.values())
    
    # Calculate liquid phase mass (initial water + dissolved components)
    m_liquid_out = m_water_in + total_dissolved
    
    # Total mass out
    m_total_out = m_solids_out + m_liquid_out
    
    # Calculate total mass in
    m_total_in = m_stover_in + m_lime_in + m_water_in
    
    # Check mass balance
    mass_balance_error = abs(m_total_in - m_total_out) / m_total_in * 100
    
    # Prepare detailed component results
    detailed_results = {
        'initial_masses': initial_masses,
        'final_solid_masses': final_masses,
        'dissolved_masses': dissolved_masses,
        'total_dissolved_kg': total_dissolved,
        'm_stover_in_kg': m_stover_in,
        'm_lime_in_kg': m_lime_in,
        'm_water_in_kg': m_water_in,
        'm_total_in_kg': m_total_in,
        'm_solids_out_kg': m_solids_out,
        'm_liquid_out_kg': m_liquid_out,
        'm_total_out_kg': m_total_out,
        'delignification_conversion': delignification,
        'deacetylation_conversion': deacetylation,
        'glucan_recovery': final_masses['glucan'] / initial_masses['glucan'],
        'xylan_recovery': final_masses['xylan'] / initial_masses['xylan'],
        'mass_balance_error_percent': mass_balance_error
    }
    
    return detailed_results

def design_lime_reactor(config: LimeReactorConfig) -> Dict[str, Any]:
    """
    Design a lime pretreatment reactor for corn stover.
    
    This function implements a comprehensive model for a batch lime pretreatment
    reactor, including sizing, energy balance, mass balance, and mechanical design.
    
    Assumptions:
    - Batch operation with 4-week residence time
    - Isothermal operation at 55°C
    - Perfect mixing in the reactor
    - Modified Kozeny-Carman model for pressure drop
    - Wakao-Kagei correlation for heat transfer
    
    Args:
        config: Reactor configuration parameters
        
    Returns:
        Dictionary containing:
        - output_stream: Stream leaving the reactor
        - equipment_specs: Reactor design specifications
        - performance_metrics: Performance indicators
        - warnings: List of warnings
        
    References:
    1. Kim, S. (2004). "Lime Pretreatment and Enzymatic Hydrolysis of Corn Stover"
    2. Li, Y., Chen, X., & Sievers, D.A. (2021). Chemical Engineering Journal, 415, 128918
    3. Towler, G., & Sinnott, R. (2022). "Chemical Engineering Design"
    4. Couper, J.R., et al. (2012). "Chemical Process Equipment"
    5. Moss, D.R. (2004). "Pressure Vessel Design Manual"
    """
    # Initialize warnings list
    warning_messages = []
    
    try:
        # --- 1. Calculate Slurry Properties ---
        component_props = ComponentProperties()
        slurry_props = calculate_slurry_properties(config, component_props)
        
        # --- 2. Calculate Reactor Dimensions ---
        dimensions = calculate_reactor_dimensions(config, slurry_props)
        
        # --- 3. Calculate Wall Thickness ---
        wall_thickness = calculate_wall_thickness(config, dimensions, slurry_props)
        dimensions['shell_thickness_m'] = wall_thickness['cylindrical_thickness_m']
        
        # --- 4. Calculate Heat Transfer Coefficients ---
        ht_coeffs = calculate_heat_transfer_coefficient(config, dimensions, slurry_props, component_props)
        
        # --- 5. Calculate Heat-Up Time ---
        heat_up = calculate_heat_up_time(config, dimensions, slurry_props, ht_coeffs)
        
        # --- 6. Calculate Packed Bed Pressure Drop ---
        pressure_drop = calculate_packed_bed_pressure_drop(config, dimensions, slurry_props, ht_coeffs)
        
        # --- 7. Calculate Reaction Kinetics ---
        kinetics = calculate_reaction_kinetics(config, slurry_props)

        # --- ADD THIS LINE ---
        print(f"DEBUG: Kinetics from calculate_reaction_kinetics: {kinetics['delignification_conversion']:.4f}")
        # --- END OF ADDITION ---
        
        # --- 8. Calculate Mass Balance ---
        mass_balance = calculate_mass_balance(config, dimensions, slurry_props, kinetics)
        
        # --- 9. Prepare Output Stream ---
        # Calculate actual outlet composition based on reaction conversions
        m_solids_remaining = mass_balance['m_solids_out_kg']
        m_water_in = mass_balance['m_water_in_kg']
        m_solids_dissolved = mass_balance['total_dissolved_kg']
        m_lime_in = mass_balance['m_lime_in_kg']

        # Calculate component masses in outlet stream
        outlet_masses = {
            'solid_corn_stover': m_solids_remaining,  # Remaining solid biomass after dissolution
            'water': m_water_in,  # All initial water
            'dissolved_organics': m_solids_dissolved,  # Dissolved solids from pretreatment
            'lime_caoh2': m_lime_in  # Suspended lime
        }

        total_outlet_mass = sum(outlet_masses.values())

        # Calculate mass fractions
        outlet_masses = {
            'solid_lignin': mass_balance['final_solid_masses']['lignin'],
            'solid_glucan': mass_balance['final_solid_masses']['glucan'], 
            'solid_xylan': mass_balance['final_solid_masses']['xylan'],
            'solid_ash': mass_balance['final_solid_masses']['ash'],
            'solid_protein': mass_balance['final_solid_masses']['protein'],
            'solid_acetyl': mass_balance['final_solid_masses']['acetyl'],
            'solid_other': mass_balance['final_solid_masses']['other'],
            'water': mass_balance['m_liquid_out_kg'] - mass_balance['total_dissolved_kg'],  # Pure water in liquid phase
            'dissolved_organics': mass_balance['total_dissolved_kg'],  # Dissolved lignin, acetyl, xylan, etc.
            'lime_caoh2': m_lime_in  # Suspended lime (assumed insoluble)
        }

        total_outlet_mass = mass_balance['m_total_out_kg']

        # Calculate mass fractions
        outlet_composition = {comp: mass/total_outlet_mass 
                            for comp, mass in outlet_masses.items()}

        # Calculate bulk density more accurately based on solid content
        rho_water = get_water_density(config.reaction_temperature_K)
        rho_solids = component_props.rho_stover_particle  # Use actual particle density
        mass_fraction_solids = sum(mass for comp, mass in outlet_masses.items() if comp.startswith('solid_')) / total_outlet_mass
        bulk_density = 1 / (mass_fraction_solids/rho_solids + (1-mass_fraction_solids)/rho_water)

        output_stream = Stream(
            stream_id="pretreated_slurry_outlet",
            location="lime_reactor_outlet",
            mass_flow_kg_s=total_outlet_mass / (config.reaction_time_hours * 3600),
            temperature_K=config.reaction_temperature_K,
            pressure_Pa=101325,  # Atmospheric pressure
            composition=outlet_composition,
            phase="slurry",
            bulk_density_kg_m3=bulk_density,
            particle_size_p80_um=config.particle_size_p80_um
        )
        
        # --- 10. Prepare Equipment Specifications ---
        equipment_specs = {
            'equipment_type': 'Lime Pretreatment Reactor',
            'batch_size_kg': config.batch_size_dry_stover_kg,
            'dimensions': {
                'diameter_m': dimensions['diameter_m'],
                'height_m': dimensions['height_m'],
                'H_D_ratio': config.H_D_ratio,
                'volume_m3': dimensions['volume_m3']
            },
            'wall_thickness': {
                'cylindrical_m': wall_thickness['cylindrical_thickness_m'],
                'conical_m': wall_thickness['conical_thickness_m'],
                'top_head_m': wall_thickness['top_head_thickness_m']
            },
            'heat_transfer': {
                'U_value_W_m2K': ht_coeffs['overall_U_value_W_m2K'],
                'heat_up_time_hours': heat_up['heat_up_time_hours'],
                'heat_up_duty_kW': heat_up['heat_up_duty_kW']
            },
            'reaction': {
                'temperature_K': config.reaction_temperature_K,
                'time_hours': config.reaction_time_hours,
                'delignification_conversion': kinetics['delignification_conversion'],
                'deacetylation_conversion': kinetics['deacetylation_conversion'],
                'rate_constant_bulk_s1': kinetics['rate_constant_bulk_s1'],
                'rate_constant_residual_s1': kinetics['rate_constant_residual_s1']
            },
            'pressure_drop': {
                'packed_bed_Pa': pressure_drop['pressure_drop_Pa'],
                'effective_porosity': pressure_drop['effective_porosity']
            },
            'material': {
                'type': '316L Stainless Steel',
                'allowable_stress_Pa': config.material_allowable_stress,
                'joint_efficiency': config.joint_efficiency
            },
            'design_pressure_Pa': wall_thickness['design_pressure_Pa']
        }
        
        # --- 11. Prepare Performance Metrics ---
        performance_metrics = {
            'slurry_density_kg_m3': slurry_props['rho_slurry'],
            'slurry_cp_JkgK': slurry_props['cp_slurry'],
            'total_heat_transfer_area_m2': dimensions['total_area_m2'],
            'design_pressure_Pa': wall_thickness['design_pressure_Pa'],
            'reaction_rate_bulk_s1': kinetics['rate_constant_bulk_s1'],
            'reaction_rate_residual_s1': kinetics['rate_constant_residual_s1'],
            'mass_balance_closure_percent': mass_balance['mass_balance_error_percent']
        }
        
        return {
            'output_stream': output_stream,
            'equipment_specs': equipment_specs,
            'performance_metrics': performance_metrics,
            'warnings': warning_messages
        }
        
    except Exception as e:
        # Handle numerical errors
        error_msg = f"Calculation failed: {e}. Using simplified model."
        warnings.warn("!!!!!!!!!! CRITICAL WARNING: THE REACTOR IS USING THE FALLBACK MODEL !!!!!!!!!!")
        warnings.warn(error_msg)
        warning_messages.append(error_msg)
        
        # Implement fallback solution
        try:
            # Simplified design based on heuristics
            D_simple = 4.0  # m
            H_simple = D_simple * config.H_D_ratio
            
            output_stream = Stream(
                stream_id="pretreated_batch_simple",
                location="reactor_outlet",
                mass_flow_kg_s=config.batch_size_dry_stover_kg * 1.5 / (config.reaction_time_hours * 3600) * 0.9,
                temperature_K=config.reaction_temperature_K,
                pressure_Pa=101325,
                composition={'solids': 0.45, 'water': 0.55},
                phase="slurry",
                bulk_density_kg_m3=500.0
            )
            
            equipment_specs = {
                'equipment_type': 'Lime Pretreatment Reactor (Simplified)',
                'dimensions': {
                    'diameter_m': D_simple,
                    'height_m': H_simple,
                    'H_D_ratio': config.H_D_ratio,
                    'volume_m3': math.pi * D_simple**2 * H_simple / 4
                },
                'wall_thickness': {
                    'cylindrical_m': 0.02,
                    'conical_m': 0.025,
                    'top_head_m': 0.02
                },
                'heat_transfer': {
                    'U_value_W_m2K': 300.0,
                    'heat_up_time_hours': 8.0,
                    'heat_up_duty_kW': 500.0
                },
                'reaction': {
                    'temperature_K': config.reaction_temperature_K,
                    'time_hours': config.reaction_time_hours,
                    'delignification_conversion': 0.8,
                    'deacetylation_conversion': 0.9,
                    'rate_constant_s1': 0.00001
                },
                'pressure_drop': {
                    'packed_bed_Pa': 10000.0,
                    'effective_porosity': 0.6
                },
                'material': {
                    'type': '316L Stainless Steel',
                    'allowable_stress_Pa': config.material_allowable_stress,  # Fixed typo
                    'joint_efficiency': config.joint_efficiency
                },
                'design_pressure_Pa': 200000.0
            }
            
            performance_metrics = {
                'slurry_density_kg_m3': 500.0,
                'slurry_cp_JkgK': 2000.0,
                'total_heat_transfer_area_m2': 100.0,
                'design_pressure_Pa': 200000.0,
                'reaction_rate_s1': 0.00001,
                'mass_balance_closure_percent': 0.95
            }
            
            return {
                'output_stream': output_stream,
                'equipment_specs': equipment_specs,
                'performance_metrics': performance_metrics,
                'warnings': warning_messages
            }
            
        except Exception as fallback_error:
            # If even the fallback fails
            error_msg = f"Fallback calculation also failed: {fallback_error}"
            warnings.warn(error_msg)
            warning_messages.append(error_msg)
            
            return {
                'output_stream': None,
                'equipment_specs': {'type': 'Lime Reactor (Error)', 'error': str(e)},
                'performance_metrics': {'error': str(e)},
                'warnings': warning_messages
            }

# Test case
if __name__ == "__main__":
    # Create a test configuration
    test_config = LimeReactorConfig(
        batch_size_dry_stover_kg=10000.0,
        reaction_temperature_K=328.15,  # 55°C
        reaction_time_hours=672.0,  # 4 weeks
        aeration=True,
        particle_size_p80_um=5000.0,  # From Kim dissertation Fig. 11
        recirculation_velocity_m_s=0.001,  # Gentle recirculation
        fraction_solids_dissolved=0.30  # 30% of solids dissolve
    )
    
    # Test reactor design
    print("Lime Pretreatment Reactor Design Results:")
    print("=" * 60)
    
    result = design_lime_reactor(test_config)
    
    # Print equipment specifications
    print("\nEquipment Specifications:")
    specs = result['equipment_specs']
    print(f"  Equipment Type: {specs['equipment_type']}")
    print(f"  Batch Size: {specs['batch_size_kg']:.0f} kg dry stover")
    print(f"  Dimensions:")
    print(f"    Diameter: {specs['dimensions']['diameter_m']:.2f} m")
    print(f"    Height: {specs['dimensions']['height_m']:.2f} m")
    print(f"    H/D Ratio: {specs['dimensions']['H_D_ratio']:.1f}")
    print(f"    Volume: {specs['dimensions']['volume_m3']:.1f} m³")
    print(f"  Wall Thickness:")
    print(f"    Cylindrical: {specs['wall_thickness']['cylindrical_m']:.3f} m")
    print(f"    Conical: {specs['wall_thickness']['conical_m']:.3f} m")
    print(f"    Top Head: {specs['wall_thickness']['top_head_m']:.3f} m")
    print(f"  Heat Transfer:")
    print(f"    U-Value: {specs['heat_transfer']['U_value_W_m2K']:.1f} W/m²·K")
    print(f"    Heat-Up Time: {specs['heat_transfer']['heat_up_time_hours']:.1f} hours")
    print(f"    Heat-Up Duty: {specs['heat_transfer']['heat_up_duty_kW']:.1f} kW")
    print(f"  Reaction:")
    print(f"    Temperature: {specs['reaction']['temperature_K']:.1f} K ({specs['reaction']['temperature_K']-273.15:.1f}°C)")
    print(f"    Time: {specs['reaction']['time_hours']:.0f} hours")
    print(f"    Delignification: {specs['reaction']['delignification_conversion']:.1%}")
    print(f"    Deacetylation: {specs['reaction']['deacetylation_conversion']:.1%}")
    #print(f"    Rate Constant: {specs['reaction']['rate_constant_s1']:.2e} s⁻¹")
    print(f"    Bulk Rate Constant: {specs['reaction']['rate_constant_bulk_s1']:.2e} s⁻¹")
    print(f"    Residual Rate Constant: {specs['reaction']['rate_constant_residual_s1']:.2e} s⁻¹")

    print(f"  Pressure Drop:")
    print(f"    Packed Bed: {specs['pressure_drop']['packed_bed_Pa']:.0f} Pa")
    print(f"    Effective Porosity: {specs['pressure_drop']['effective_porosity']:.3f}")
    print(f"  Material: {specs['material']['type']}")
    
    # Print performance metrics
    print("\nPerformance Metrics:")
    metrics = result['performance_metrics']
    print(f"  Slurry Density: {metrics['slurry_density_kg_m3']:.1f} kg/m³")
    print(f"  Slurry Cp: {metrics['slurry_cp_JkgK']:.0f} J/kg·K")
    print(f"  Heat Transfer Area: {metrics['total_heat_transfer_area_m2']:.1f} m²")
    print(f"  Design Pressure: {metrics['design_pressure_Pa']:.0f} Pa")
    # print(f"  Reaction Rate: {metrics['reaction_rate_s1']:.2e} s⁻¹")
    print(f"  Bulk Reaction Rate: {metrics['reaction_rate_bulk_s1']:.2e} s⁻¹")
    print(f"  Residual Reaction Rate: {metrics['reaction_rate_residual_s1']:.2e} s⁻¹")

    print(f"  Mass Balance Closure: {metrics['mass_balance_closure_percent']:.2f}%")
    
    # Print output stream
    print("\nOutput Stream:")
    stream = result['output_stream']
    print(f"  Stream ID: {stream.stream_id}")
    print(f"  Location: {stream.location}")
    print(f"  Mass Flow: {stream.mass_flow_kg_s:.3f} kg/s")
    print(f"  Temperature: {stream.temperature_K:.1f} K ({stream.temperature_K-273.15:.1f}°C)")
    print(f"  Phase: {stream.phase}")
    print(f"  Bulk Density: {stream.bulk_density_kg_m3:.1f} kg/m³")
    print(f"  Composition:")
    for component, fraction in stream.composition.items():
        print(f"    {component}: {fraction:.4f} ({fraction * stream.mass_flow_kg_s:.3f} kg/s)")
    
    # Print warnings
    if result['warnings']:
        print("\nWarnings:")
        for warning in result['warnings']:
            print(f"  - {warning}")
    else:
        print("\nNo warnings generated.")
    
    # Verify mass balance
    total_input = test_config.batch_size_dry_stover_kg * (1 + test_config.lime_to_stover_ratio + test_config.water_to_stover_ratio)
    total_output = stream.mass_flow_kg_s * test_config.reaction_time_hours * 3600
    mass_balance_error = abs(total_input - total_output) / total_input * 100
    
    print(f"\nMass Balance Check:")
    print(f"  Input Mass: {total_input:.0f} kg")
    print(f"  Output Mass: {total_output:.0f} kg")
    print(f"  Mass Balance Error: {mass_balance_error:.2f}%")
    
    if mass_balance_error < 1.0:
        print("  Mass balance is maintained.")
    else:
        print("  Warning: Mass balance error is significant.")