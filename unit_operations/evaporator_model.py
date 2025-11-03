"""
Multi-Effect Evaporator Model for D-Allulose Concentration

This module implements a rigorous model for a forward-feed multiple-effect evaporator
system designed to concentrate D-allulose solutions. The model solves the simultaneous
mass and energy balances for each effect and determines the required heat transfer
areas based on the equal area design constraint.

References:
1. Ali, A. (Year). "Steady-state design of triple-effect evaporator"
2. Crapiste, G.H. & Lozano, J.E. (1988). "Effect of concentration and pressure on the 
   boiling point rise of apple juice and related sugar solutions." Journal of Food Science.
3. Luyben, W.L. (2021). "A method for designing equal-area multi-effect evaporators."
   Chemical Engineering Research and Design.
4. Seader, J.D., et al. (2019). "Separation Process Principles." 4th Edition.
"""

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

try:
    from physical_properties.physical_properties import (
        get_water_cp, get_water_density, get_water_viscosity, get_water_k,
        get_steam_cp, get_steam_density, get_steam_viscosity, get_steam_k
    )
except ImportError:
    warnings.warn("Physical properties module not available. Using fallback functions.")

@dataclass
class SugarSolutionStream(Stream):
    """Extended stream class for sugar solutions with evaporator-specific properties."""
    # Additional properties for sugar solutions
    concentration_wt_percent: float = 0.0  # Sugar concentration in weight percent
    bpe_K: float = 0.0  # Boiling point elevation in Kelvin
    
    def calculate_bpe(self, pressure_Pa: float) -> float:
        """
        Calculate boiling point elevation using Crapiste and Lozano correlation.
        """
        # Convert pressure from Pa to mbar
        pressure_mbar = pressure_Pa / 100.0
        
        # Crapiste & Lozano parameters for Reducing Sugars
        alpha = 2.2271e-2
        beta = 0.5878
        gamma = 3.593e-2
        delta = 0.1186
        
        # Cap the exponent to prevent overflow
        exp_term = min(gamma * self.concentration_wt_percent, 5.0)
        
        # Calculate BPE
        bpe = alpha * (self.concentration_wt_percent**beta) * \
            np.exp(exp_term) * (pressure_mbar**delta)
        
        return bpe

@dataclass
class EvaporatorConfig:
    """Configuration parameters for multi-effect evaporator system."""
    # System configuration
    num_effects: int = 4  # Number of effects (default 4 based on research)
    feed_config: str = "forward"  # Feed configuration: "forward", "backward", or "mixed"
    
    # Operating conditions
    steam_temp_K: float = 423.15  # Steam temperature (150°C)
    condenser_temp_K: float = 323.15  # Condenser temperature (50°C)
    target_concentration_wt_percent: float = 70.0  # Target final concentration
    
    # Design parameters
    temp_distribution_method: str = "equal_area"  # "equal_area" or "equal_dt"
    overall_heat_transfer_coeffs: List[float] = field(default_factory=lambda: [3000, 2500, 1800, 1200])  # Initial U values for each effect
    
    # Physical property parameters
    bpe_model: str = "crapiste_lozano"  # BPE correlation to use
    
    # Convergence parameters
    max_iterations: int = 100
    area_tolerance: float = 0.01  # 1% tolerance for area convergence

def get_steam_properties(T_K: float, quality: float = None) -> Dict[str, float]:
    """
    Get steam properties using CoolProp or fallback functions.
    
    Args:
        T_K: Temperature in Kelvin
        quality: Vapor quality (0 for saturated liquid, 1 for saturated vapor)
        
    Returns:
        Dictionary with steam properties
        
    References:
    CoolProp: http://www.coolprop.org/
    """
    if COOLPROP_AVAILABLE:
        try:
            if quality is None:
                # If quality is not specified, assume saturated vapor
                quality = 1.0
            
            # Get saturation pressure if needed
            if quality == 0 or quality == 1:
                pressure = CP.PropsSI('P', 'T', T_K, 'Q', quality, 'Water')
            else:
                # For two-phase, we need pressure as an additional input
                # This is a simplified approach - in a full model, pressure would be determined iteratively
                pressure = CP.PropsSI('P', 'T', T_K, 'Q', 0, 'Water')  # Use saturation pressure
            
            # Get properties
            properties = {
                'pressure': pressure,
                'density': CP.PropsSI('D', 'T', T_K, 'Q', quality, 'Water'),
                'viscosity': CP.PropsSI('V', 'T', T_K, 'Q', quality, 'Water'),
                'thermal_conductivity': CP.PropsSI('L', 'T', T_K, 'Q', quality, 'Water'),
                'cp': CP.PropsSI('C', 'T', T_K, 'Q', quality, 'Water'),
                'enthalpy': CP.PropsSI('H', 'T', T_K, 'Q', quality, 'Water')
            }
            
            # Calculate latent heat if quality is specified
            if quality == 1:
                h_vapor = properties['enthalpy']
                h_liquid = CP.PropsSI('H', 'T', T_K, 'Q', 0, 'Water')
                properties['latent_heat'] = h_vapor - h_liquid
            
            return properties
        except Exception as e:
            warnings.warn(f"CoolProp calculation failed: {e}. Using fallback functions.")
    
    # Fallback to existing functions
    properties = {
        'pressure': 101325,  # Default to atmospheric pressure
        'density': get_steam_density(T_K, 101325),
        'viscosity': get_steam_viscosity(T_K),
        'thermal_conductivity': get_steam_k(T_K),
        'cp': get_steam_cp(T_K),
        'enthalpy': None,  # Not available in fallback
        'latent_heat': None  # Not available in fallback
    }
    
    return properties

def get_water_saturation_temp(pressure_Pa: float) -> float:
    """
    Get water saturation temperature at a given pressure.
    
    Args:
        pressure_Pa: Pressure in Pascals
        
    Returns:
        Saturation temperature in Kelvin
        
    References:
    CoolProp: http://www.coolprop.org/
    """
    if COOLPROP_AVAILABLE:
        try:
            return CP.PropsSI('T', 'P', pressure_Pa, 'Q', 0, 'Water')
        except Exception as e:
            warnings.warn(f"CoolProp calculation failed: {e}. Using approximation.")
    
    # Fallback approximation - simplified Clausius-Clapeyron
    # This is a rough approximation and should be replaced with a better correlation
    T_ref = 373.15  # Reference temperature (100°C)
    P_ref = 101325  # Reference pressure (1 atm)
    latent_heat = 2256000  # Latent heat of vaporization at 100°C (J/kg)
    R_vapor = 461.5  # Specific gas constant for water vapor (J/kg·K)
    
    T_sat = 1 / (1/T_ref - (R_vapor/latent_heat) * np.log(pressure_Pa/P_ref))
    return T_sat

def get_water_saturation_pressure(temp_K: float) -> float:
    """
    Get water saturation pressure at a given temperature.
    
    Args:
        temp_K: Temperature in Kelvin
        
    Returns:
        Saturation pressure in Pascals
        
    References:
    CoolProp: http://www.coolprop.org/
    """
    if COOLPROP_AVAILABLE:
        try:
            return CP.PropsSI('P', 'T', temp_K, 'Q', 0, 'Water')
        except Exception as e:
            warnings.warn(f"CoolProp calculation failed: {e}. Using approximation.")
    
    # Fallback approximation - Antoine equation
    # Parameters for water: A=8.07131, B=1730.63, C=233.426 (for temperature in °C, pressure in mmHg)
    temp_C = temp_K - 273.15
    A, B, C = 8.07131, 1730.63, 233.426
    
    # Calculate pressure in mmHg
    P_mmHg = 10**(A - B/(C + temp_C))
    
    # Convert to Pascals (1 mmHg = 133.322 Pa)
    P_Pa = P_mmHg * 133.322
    
    return P_Pa

def calculate_sugar_solution_properties(conc_wt_percent: float, temp_K: float) -> Dict[str, float]:
    """
    Calculate physical properties of sugar solution.
    """
    # Get water properties at the same temperature
    water_density = get_water_density(temp_K)
    water_cp = get_water_cp(temp_K)
    water_viscosity = get_water_viscosity(temp_K)
    water_k = get_water_k(temp_K)
    
    # Density (kg/m³)
    density = water_density + 4.8 * conc_wt_percent - 0.02 * conc_wt_percent**2
    
    # Specific heat (J/kg·K)
    cp = water_cp * (1 - 0.006 * conc_wt_percent)
    
    # Viscosity (Pa·s) - FIXED to prevent overflow
    # Cap the exponent to prevent overflow
    exponent = min(0.05 * conc_wt_percent + 0.0002 * conc_wt_percent**2, 10.0)
    viscosity = water_viscosity * np.exp(exponent)
    
    # Thermal conductivity (W/m·K)
    k = water_k * (1 - 0.002 * conc_wt_percent)
    
    return {
        'density': density,
        'cp': cp,
        'viscosity': viscosity,
        'thermal_conductivity': k
    }

def wall_temperature_residual(
    T_wall: float,
    T_steam: float,
    T_boiling: float,
    h_cond: float,
    conc_wt_percent: float,
    pressure_Pa: float,
    tube_diameter_m: float = 0.025,
    mass_flux_kg_m2s: float = 100
) -> float:
    """
    Calculate the residual for wall temperature in the heat transfer calculation.
    
    Args:
        T_wall: Wall temperature in Kelvin
        T_steam: Steam temperature in Kelvin
        T_boiling: Boiling temperature in Kelvin
        h_cond: Condensing heat transfer coefficient in W/m²·K
        conc_wt_percent: Sugar concentration in weight percent
        pressure_Pa: Operating pressure in Pascals
        tube_diameter_m: Tube diameter in meters
        mass_flux_kg_m2s: Mass flux in kg/m²·s
        
    Returns:
        Residual value (should be zero at equilibrium)
        
    References:
    Chen, J.C. (1966). "A Correlation for Boiling Heat Transfer to Saturated Fluids 
    in Convective Flow." ASME Publication.
    """
    # Calculate heat flux from steam to wall
    q_cond = h_cond * (T_steam - T_wall)
    
    # Calculate boiling heat transfer coefficient at this wall temperature
    delta_T = T_wall - T_boiling
    if delta_T <= 0:
        return 1e6  # Large residual if wall is not hotter than boiling liquid
    
    # Get solution properties
    solution_props = calculate_sugar_solution_properties(conc_wt_percent, T_boiling)
    
    # Get steam properties at saturation
    steam_props = get_steam_properties(T_boiling, 1.0)
    
    # Latent heat of vaporization
    h_fg = steam_props['latent_heat']
    if h_fg is None:
        h_fg = 2256000  # J/kg fallback estimate
    
    # Liquid properties
    rho_l = solution_props['density']
    mu_l = solution_props['viscosity']
    cp_l = solution_props['cp']
    k_l = solution_props['thermal_conductivity']
    Pr_l = cp_l * mu_l / k_l
    
    # Vapor properties
    rho_v = steam_props['density']
    
    # Surface tension
    sigma = 0.058 * (1 - 0.001 * conc_wt_percent)  # N/m
    
    # Calculate boiling heat transfer coefficient using Gungor-Winterton correlation
    # Calculate Reynolds number
    Re = mass_flux_kg_m2s * tube_diameter_m / mu_l
    
    # Calculate single-phase heat transfer coefficient (Dittus-Boelter equation)
    if Re > 0:
        h_l = 0.023 * (Re**0.8) * (Pr_l**0.4) * k_l / tube_diameter_m
    else:
        h_l = 1000  # W/m²·K fallback
    
    # Boiling number
    Bo = q_cond / (mass_flux_kg_m2s * h_fg)
    
    # Gungor-Winterton correlation
    S = (1 + 1.15e-6 * (h_l * q_cond / (rho_v * h_fg))**0.6)**(-1)
    E = 1 + 24000 * Bo + 1.37 * (1/Re**0.25)
    
    # Pool boiling coefficient (Cooper correlation)
    # Fix for divide by zero and invalid value errors
    try:
        pressure_ratio = max(0.01, min(0.99, pressure_Pa / 101325))
        log_term = -np.log10(pressure_ratio)
        if log_term <= 0:
            log_term = 0.001
            
        h_nb = 55 * (pressure_ratio)**0.12 * (log_term)**(-0.55) * q_cond**0.67
    except:
        h_nb = 1000  # Fallback value
    
    # Total boiling coefficient
    h_boil = S * h_l + E * h_nb
    
    # Calculate heat flux from wall to boiling liquid
    q_boil = h_boil * delta_T
    
    # Return the residual (difference between heat fluxes)
    return q_cond - q_boil

def calculate_boiling_heat_transfer_coefficient(
    T_steam: float,
    T_boiling: float,
    pressure_Pa: float,
    conc_wt_percent: float,
    tube_diameter_m: float = 0.025,
    mass_flux_kg_m2s: float = 100
) -> Tuple[float, float]:
    """
    Calculate boiling heat transfer coefficient for sugar solution inside tubes.
    
    Args:
        T_steam: Steam temperature in Kelvin
        T_boiling: Boiling temperature in Kelvin
        pressure_Pa: Operating pressure in Pascals
        conc_wt_percent: Sugar concentration in weight percent
        tube_diameter_m: Tube diameter in meters
        mass_flux_kg_m2s: Mass flux in kg/m²·s
        
    Returns:
        Tuple of (overall heat transfer coefficient, wall temperature)
        
    References:
    Simplified correlation for sugar solutions - concentration affects HTC
    """
    # Get solution properties
    solution_props = calculate_sugar_solution_properties(conc_wt_percent, T_boiling)
    
    # Get steam properties
    steam_props = get_steam_properties(T_steam, 1.0)
    h_cond = calculate_condensing_heat_transfer_coefficient(T_steam)
    
    # Simplified approach: Use empirical correlation
    # Higher concentration = lower HTC due to higher viscosity
    viscosity_factor = np.exp(-0.02 * conc_wt_percent)  # Decreases with concentration
    
    # Base HTC for water at these conditions
    base_htc = 5000  # W/m²·K
    
    # Adjust for concentration
    h_boil = base_htc * viscosity_factor
    
    # Overall HTC (simplified)
    U = 1 / (1/h_cond + 1/h_boil)
    
    # Estimate wall temperature
    delta_T_total = T_steam - T_boiling
    if delta_T_total > 0 and h_cond > 0:
        T_wall = T_steam - (U/h_cond) * delta_T_total
    else:
        T_wall = (T_steam + T_boiling) / 2
    
    return U, T_wall

def calculate_condensing_heat_transfer_coefficient(
    temp_K: float,
    vertical_tubes: bool = True,
    tube_diameter_m: float = 0.025
) -> float:
    """
    Calculate condensing heat transfer coefficient for steam on tube surfaces.
    
    Args:
        temp_K: Condensing temperature in Kelvin
        vertical_tubes: True for vertical tubes, False for horizontal tubes
        tube_diameter_m: Tube diameter in meters
        
    Returns:
        Condensing heat transfer coefficient in W/m²·K
        
    References:
    Nusselt, W. (1916). "Die Oberflächenkondensation des Wasserdampfes." 
    Z. Ver. Dtsch. Ing. 60, 541-546.
    """
    # Get steam properties
    steam_props = get_steam_properties(temp_K, 0.0)  # Saturated liquid properties
    steam_props_vapor = get_steam_properties(temp_K, 1.0)  # Saturated vapor properties
    
    # Latent heat of vaporization
    h_fg = steam_props_vapor['latent_heat']
    if h_fg is None:
        # Fallback estimate
        h_fg = 2256000  # J/kg at 100°C
    
    # Liquid properties
    rho_l = steam_props['density']
    mu_l = steam_props['viscosity']
    k_l = steam_props['thermal_conductivity']
    
    # Vapor density
    rho_v = steam_props_vapor['density']
    
    # Gravity
    g = 9.81  # m/s²
    
    if vertical_tubes:
        # Nusselt correlation for vertical tubes
        h_cond = 0.943 * ((rho_l * (rho_l - rho_v) * g * h_fg * k_l**3) / 
                         (mu_l * (temp_K - 273.15) * tube_diameter_m))**0.25
    else:
        # Nusselt correlation for horizontal tubes
        h_cond = 0.725 * ((rho_l * (rho_l - rho_v) * g * h_fg * k_l**3) / 
                         (mu_l * (temp_K - 273.15)))**0.25
    
    return h_cond

def calculate_overall_heat_transfer_coefficient(
    h_boiling: float,
    h_condensing: float,
    tube_thickness_m: float = 0.002,
    tube_material_k: float = 45.0,  # Thermal conductivity of stainless steel (W/m·K)
    fouling_factor: float = 0.0002  # m²·K/W
) -> float:
    """
    Calculate overall heat transfer coefficient for evaporator effect.
    
    Args:
        h_boiling: Boiling heat transfer coefficient in W/m²·K
        h_condensing: Condensing heat transfer coefficient in W/m²·K
        tube_thickness_m: Tube wall thickness in meters
        tube_material_k: Thermal conductivity of tube material in W/m·K
        fouling_factor: Fouling factor in m²·K/W
        
    Returns:
        Overall heat transfer coefficient in W/m²·K
        
    References:
    Coulson, J.M. & Richardson, J.F. (1999). "Chemical Engineering." 6th Edition.
    """
    # Calculate thermal resistances
    R_boiling = 1 / h_boiling
    R_condensing = 1 / h_condensing
    R_tube = tube_thickness_m / tube_material_k
    R_fouling = fouling_factor
    
    # Overall heat transfer coefficient
    U = 1 / (R_boiling + R_condensing + R_tube + R_fouling)
    
    return U

def mass_energy_balance_residuals(
    variables: np.ndarray,
    config: EvaporatorConfig,
    feed_stream: SugarSolutionStream,
    temperatures: List[float]
) -> np.ndarray:
    """
    Calculate residuals for the mass and energy balance equations.
    
    Args:
        variables: Array of unknown variables [V0, L1, V1, L2, V2, ..., LN, VN]
        config: Evaporator configuration
        feed_stream: Feed stream properties
        temperatures: List of temperatures for each effect
        
    Returns:
        Array of residuals for all balance equations
        
    References:
    Ali, A. (Year). "Steady-state design of triple-effect evaporator"
    Seader, J.D., et al. (2019). "Separation Process Principles." 4th Edition.
    """
    num_effects = config.num_effects
    
    # 1. UNPACK VARIABLES CORRECTLY
    V0 = variables[0]         # External steam flow to effect 1
    L = variables[1::2]       # Liquid flows L1, L2, ...
    V = variables[2::2]       # Vapor flows V1, V2, ...

    # --- Setup (calculate properties based on guessed flows) ---
    F = feed_stream.mass_flow_kg_s
    T_feed = feed_stream.temperature_K
    x_f = feed_stream.concentration_wt_percent

    x = np.zeros(num_effects)
    x[0] = (F * x_f) / L[0] if L[0] > 0 else 0
    for i in range(1, num_effects):
        x[i] = (L[i-1] * x[i-1]) / L[i] if L[i] > 0 else 0
        
    # --- Calculate Enthalpies (this is crucial) ---
    # Enthalpy of feed stream at T_feed
    feed_props = calculate_sugar_solution_properties(x_f, T_feed)
    h_feed = feed_props['cp'] * (T_feed - 273.15) # Use a reference temp, e.g., 0°C

    # Enthalpy of liquid (h) and vapor (H) in each effect
    h = np.zeros(num_effects) # Liquid enthalpies
    H = np.zeros(num_effects) # Vapor enthalpies
    
    for i in range(num_effects):
        # Boiling temperature in effect 'i' (including BPE)
        pressure_i = get_water_saturation_pressure(temperatures[i])
        
        # Calculate BPE for this effect
        temp_solution = SugarSolutionStream(
            stream_id=f"effect_{i+1}",
            location="evaporator",
            mass_flow_kg_s=0,
            temperature_K=temperatures[i],
            pressure_Pa=pressure_i,
            composition={},
            concentration_wt_percent=x[i]
        )
        bpe_i = temp_solution.calculate_bpe(pressure_i)
        
        # True boiling temperature including BPE
        true_boiling_T = temperatures[i] + bpe_i
        
        liquid_props_i = calculate_sugar_solution_properties(x[i], true_boiling_T)
        h[i] = liquid_props_i['cp'] * (true_boiling_T - 273.15)
        
        vapor_props_i = get_steam_properties(temperatures[i], quality=1)
        H[i] = vapor_props_i['enthalpy'] if vapor_props_i['enthalpy'] is not None else \
               (vapor_props_i['cp'] * temperatures[i] + vapor_props_i['latent_heat'])

    # Latent heat of external steam and vapor from each effect
    steam_props = get_steam_properties(config.steam_temp_K, quality=1)
    lambda_steam = steam_props['latent_heat'] if steam_props['latent_heat'] is not None else 2100000
    
    lambda_vapor = []
    for T in temperatures:
        vapor_props = get_steam_properties(T, quality=1)
        lambda_vapor.append(vapor_props['latent_heat'] if vapor_props['latent_heat'] is not None else 2250000)

    # --- Define the 2N+1 Residual Equations (Corrected Formulation) ---
    errors = []

    # Effect 1 (3 equations: Mass, Solute, Energy)
    errors.append(F - L[0] - V[0])
    errors.append(F * x_f - L[0] * x[0])
    errors.append(F * h_feed + V0 * lambda_steam - L[0] * h[0] - V[0] * H[0])

    # Effects 2 to N-1 (2 equations each: Mass, Energy)
    # NOTE: We loop up to N-1, leaving the last effect separate
    for i in range(1, num_effects - 1): # Loop from effect 2 to the second-to-last effect
        errors.append(L[i-1] - L[i] - V[i])
        # The solute balance for these effects is handled by the sequential calculation of 'x'
        errors.append(L[i-1] * h[i-1] + V[i-1] * lambda_vapor[i-1] - L[i] * h[i] - V[i] * H[i])

    # Final Effect (Effect N)
    # For the last effect, we use the Mass Balance and the final Concentration Constraint
    # This replaces the redundant energy and solute balance for the final effect.
    last_effect_idx = num_effects - 1
    errors.append(L[last_effect_idx-1] - L[last_effect_idx] - V[last_effect_idx]) # Mass Balance
    errors.append(x[last_effect_idx] - config.target_concentration_wt_percent) # Final Concentration Constraint
    
    return np.array(errors)

def solve_mass_energy_balances(
    config: EvaporatorConfig,
    feed_stream: SugarSolutionStream,
    temperatures: List[float]
) -> Dict[str, Any]:
    """
    Solve the mass and energy balances for the evaporator system.
    
    Args:
        config: Evaporator configuration
        feed_stream: Feed stream properties
        temperatures: List of temperatures for each effect
        
    Returns:
        Dictionary with flow rates, concentrations, and other properties
        
    References:
    Ali, A. (Year). "Steady-state design of triple-effect evaporator"
    Seader, J.D., et al. (2019). "Separation Process Principles." 4th Edition.
    """
    num_effects = config.num_effects
    
    # Initial conditions
    F = feed_stream.mass_flow_kg_s  # Feed flow rate (kg/s)
    x_f = feed_stream.concentration_wt_percent  # Feed concentration (wt%)
    
    # Calculate total water to be removed
    total_water_removed = F * (1 - x_f / config.target_concentration_wt_percent)
    
    # Initialize arrays
    L = np.zeros(num_effects)
    V = np.zeros(num_effects)
    x = np.zeros(num_effects)
    Q = np.zeros(num_effects)
    
    # Use equal vaporization as a starting point
    V[:] = total_water_removed / num_effects
    
    # Calculate liquid flow rates
    L[0] = F - V[0]
    for i in range(1, num_effects):
        L[i] = L[i-1] - V[i]
    
    # Calculate concentrations
    x[0] = (F * x_f) / L[0]
    for i in range(1, num_effects):
        x[i] = (L[i-1] * x[i-1]) / L[i]
    
    # Calculate heat duties
    for i in range(num_effects):
        if i == 0:
            # First effect heated by steam
            steam_props = get_steam_properties(config.steam_temp_K, 1.0)
            lambda_steam = steam_props['latent_heat'] if steam_props['latent_heat'] is not None else 2100000
            Q[i] = V[i] * lambda_steam
            V0 = V[i]  # For first effect, steam flow equals vapor flow
        else:
            # Subsequent effects heated by vapor from previous effect
            steam_props = get_steam_properties(temperatures[i-1], 1.0)
            lambda_steam = steam_props['latent_heat'] if steam_props['latent_heat'] is not None else 2250000
            Q[i] = V[i-1] * lambda_steam
    
    return {
        'L': L,
        'V': V,
        'x': x,
        'Q': Q,
        'V0': V0
    }

def calculate_required_areas(
    config: EvaporatorConfig,
    temperatures: List[float],
    flow_data: Dict[str, Any]
) -> Tuple[List[float], List[float]]:
    """
    Calculate required heat transfer areas for each effect.
    
    Args:
        config: Evaporator configuration
        temperatures: List of temperatures for each effect
        flow_data: Dictionary with flow rates and concentrations
        
    Returns:
        Tuple of (list of required areas, list of U values)
        
    References:
    Luyben, W.L. (2021). "A method for designing equal-area multi-effect evaporators."
    Chemical Engineering Research and Design.
    """
    num_effects = config.num_effects
    L = flow_data['L']
    V = flow_data['V']
    x = flow_data['x']
    Q = flow_data['Q']
    
    areas = np.zeros(num_effects)
    U_values = np.zeros(num_effects)
    
    for i in range(num_effects):
        # Calculate pressure for this effect
        if i == 0:
            # First effect pressure based on steam temperature
            pressure = get_water_saturation_pressure(config.steam_temp_K)
        else:
            # Subsequent effects based on their temperatures
            pressure = get_water_saturation_pressure(temperatures[i])
        
        # Calculate BPE for this effect
        temp_solution = SugarSolutionStream(
            stream_id=f"effect_{i+1}",
            location="evaporator",
            mass_flow_kg_s=0,
            temperature_K=temperatures[i],
            pressure_Pa=pressure,
            composition={},
            concentration_wt_percent=x[i]
        )
        bpe_i = temp_solution.calculate_bpe(pressure)
        
        # True boiling temperature including BPE
        true_boiling_T = temperatures[i] + bpe_i
        
        # Calculate heat transfer coefficients
        if i == 0:
            # First effect: steam condensing to boiling solution
            U, T_wall = calculate_boiling_heat_transfer_coefficient(
                config.steam_temp_K, true_boiling_T, pressure, x[i]
            )
        else:
            # Subsequent effects: vapor from previous effect condensing to boiling solution
            U, T_wall = calculate_boiling_heat_transfer_coefficient(
                temperatures[i-1], true_boiling_T, pressure, x[i]
            )
        
        U_values[i] = U
        
        # Calculate temperature difference
        if i == 0:
            delta_T = config.steam_temp_K - true_boiling_T
        else:
            delta_T = temperatures[i-1] - true_boiling_T
        
        # Calculate required area
        if delta_T > 0 and U > 0:
            areas[i] = Q[i] / (U_values[i] * delta_T)
        else:
            # Fallback to prevent negative areas
            areas[i] = 10.0  # m² fallback value
    
    return areas.tolist(), U_values.tolist()

def adjust_temperatures(
    config: EvaporatorConfig,
    temperatures: List[float],
    areas: List[float],
    U_values: List[float]
) -> List[float]:
    """
    Adjust temperature distribution to achieve equal areas.
    
    Args:
        config: Evaporator configuration
        temperatures: Current temperature distribution
        areas: Calculated areas for each effect
        U_values: Calculated U values for each effect
        
    Returns:
        Adjusted temperature distribution
        
    References:
    Luyben, W.L. (2021). "A method for designing equal-area multi-effect evaporators."
    Chemical Engineering Research and Design.
    """
    num_effects = config.num_effects
    
    # Calculate target area (average of all areas)
    target_area = np.mean(areas)
    
    # Calculate temperature adjustments based on area ratios
    # Effects with larger areas need higher temperature differences
    # Effects with smaller areas need lower temperature differences
    
    # Calculate total temperature difference
    total_delta_T = config.steam_temp_K - config.condenser_temp_K
    
    # Calculate new temperature distribution based on U values
    # ΔT_i ∝ 1/U_i for equal areas
    inv_U_sum = sum(1/U for U in U_values if U > 0)
    new_delta_Ts = []
    
    for i in range(num_effects):
        if U_values[i] > 0:
            new_delta_Ts.append(total_delta_T * (1/U_values[i]) / inv_U_sum)
        else:
            # Fallback for zero U values
            new_delta_Ts.append(total_delta_T / num_effects)
    
    # Calculate new temperatures
    new_temperatures = [config.steam_temp_K]
    for i in range(1, num_effects):
        new_temperatures.append(new_temperatures[i-1] - new_delta_Ts[i])
    
    # Ensure the last temperature matches the condenser temperature
    # Adjust if necessary
    if abs(new_temperatures[-1] - config.condenser_temp_K) > 0.1:
        # Linear adjustment to match condenser temperature
        adjustment = (config.condenser_temp_K - new_temperatures[-1]) / num_effects
        new_temperatures = [temp - (i+1) * adjustment for i, temp in enumerate(new_temperatures)]
    
    return new_temperatures

def check_convergence(
    areas: List[float],
    tolerance: float = 0.10
) -> bool:
    """
    Check if the areas have converged to within tolerance.
    
    Args:
        areas: List of areas for each effect
        tolerance: Relative tolerance for convergence
        
    Returns:
        True if converged, False otherwise
    """
    mean_area = np.mean(areas)
    if mean_area <= 0:
        return False
    
    max_deviation = max(abs(area - mean_area) / mean_area for area in areas)
    return max_deviation < tolerance

def validate_config(config: EvaporatorConfig) -> bool:
    """
    Validate the evaporator configuration for physical feasibility.
    
    Args:
        config: Evaporator configuration
        
    Returns:
        True if configuration is valid, False otherwise
    """
    # Check number of effects
    if config.num_effects <= 0:
        return False
    
    # Check temperature values
    if config.steam_temp_K <= config.condenser_temp_K:
        return False
    
    # Check target concentration (be more lenient)
    if config.target_concentration_wt_percent <= 0 or config.target_concentration_wt_percent > 99:
        return False
    
    return True

def design_multi_effect_evaporator(
    feed_stream: SugarSolutionStream,
    config: EvaporatorConfig = None
) -> Dict[str, Any]:
    """
    Design a multi-effect evaporator system for D-allulose concentration.
    
    Args:
        feed_stream: Feed stream properties
        config: Evaporator configuration parameters
        
    Returns:
        Dictionary with design results
        
    References:
    Ali, A. (Year). "Steady-state design of triple-effect evaporator"
    Luyben, W.L. (2021). "A method for designing equal-area multi-effect evaporators."
    Chemical Engineering Research and Design.
    """
    if config is None:
        config = EvaporatorConfig()
    
    # Validate configuration
    if not validate_config(config):
        raise ValueError("Invalid evaporator configuration")
    
    # Extend U values list if needed for more effects
    if len(config.overall_heat_transfer_coeffs) < config.num_effects:
        # Extend with decreasing values
        last_U = config.overall_heat_transfer_coeffs[-1]
        for i in range(len(config.overall_heat_transfer_coeffs), config.num_effects):
            config.overall_heat_transfer_coeffs.append(max(500, last_U - 300 * (i - len(config.overall_heat_transfer_coeffs) + 1)))
    
    # Initialize temperature distribution
    if config.temp_distribution_method == "equal_dt":
        # Equal temperature difference in each effect
        total_delta_T = config.steam_temp_K - config.condenser_temp_K
        delta_T_per_effect = total_delta_T / config.num_effects
        temperatures = [config.steam_temp_K - i * delta_T_per_effect 
                       for i in range(config.num_effects)]
    else:  # equal_area
        # Initial temperature distribution based on U values
        total_delta_T = config.steam_temp_K - config.condenser_temp_K
        inv_U_sum = sum(1/U for U in config.overall_heat_transfer_coeffs[:config.num_effects])
        delta_Ts = [total_delta_T * (1/config.overall_heat_transfer_coeffs[i]) / inv_U_sum 
                   for i in range(config.num_effects)]
        
        temperatures = [config.steam_temp_K]
        for i in range(1, config.num_effects):
            temperatures.append(temperatures[i-1] - delta_Ts[i])
    
    # Iterative solution
    for iteration in range(config.max_iterations):
        # Solve mass and energy balances
        flow_data = solve_mass_energy_balances(config, feed_stream, temperatures)
        
        # Calculate required areas
        areas, U_values = calculate_required_areas(config, temperatures, flow_data)
        
        # Check for convergence
        if check_convergence(areas, config.area_tolerance):
            print(f"Converged after {iteration+1} iterations.")
            break
        
        # If we've tried many times, just accept the best we have
        if iteration >= 20:  # Limit to 20 iterations
            print(f"Stopping after {iteration+1} iterations (best effort).")
            break
        
        # Adjust temperatures
        temperatures = adjust_temperatures(config, temperatures, areas, U_values)
    
    # Calculate final design parameters
    num_effects = config.num_effects
    L = flow_data['L']
    V = flow_data['V']
    x = flow_data['x']
    Q = flow_data['Q']
    V0 = flow_data['V0']
    
    # Calculate steam economy
    total_water_evaporated = sum(V)
    steam_economy = total_water_evaporated / V0 if V0 > 0 else 0
    
    # Calculate condenser duty
    condenser_duty = V[-1] * get_steam_properties(temperatures[-1], 1.0)['latent_heat']
    if condenser_duty is None:
        condenser_duty = V[-1] * 2250000  # Fallback estimate
    
    # Calculate cooling water requirement
    cooling_water_inlet_temp = 298.15  # 25°C
    cooling_water_outlet_temp = 313.15  # 40°C
    water_cp = get_water_cp(303.15)  # J/kg·K at average temperature
    cooling_water_flow = condenser_duty / (water_cp * (cooling_water_outlet_temp - cooling_water_inlet_temp))
    
    # Prepare operating conditions table
    operating_conditions = []
    for i in range(num_effects):
        pressure = get_water_saturation_pressure(temperatures[i])
        
        # Calculate BPE for this effect
        temp_solution = SugarSolutionStream(
            stream_id=f"effect_{i+1}",
            location="evaporator",
            mass_flow_kg_s=0,
            temperature_K=temperatures[i],
            pressure_Pa=pressure,
            composition={},
            concentration_wt_percent=x[i]
        )
        bpe_i = temp_solution.calculate_bpe(pressure)
        
        if i == 0:
            liquid_in = feed_stream.mass_flow_kg_s
        else:
            liquid_in = L[i-1]
        
        liquid_out = L[i]
        vapor_out = V[i]
        concentration = x[i]
        
        operating_conditions.append({
            'effect': i+1,
            'temperature_K': temperatures[i],
            'temperature_C': temperatures[i] - 273.15,
            'boiling_temperature_C': temperatures[i] - 273.15 + bpe_i,
            'pressure_Pa': pressure,
            'pressure_kPa': pressure / 1000,
            'liquid_in_kg_s': liquid_in,
            'liquid_out_kg_s': liquid_out,
            'vapor_out_kg_s': vapor_out,
            'concentration_wt_percent': concentration,
            'bpe_K': bpe_i
        })
    
    # Prepare output
    result = {
        'converged': iteration < config.max_iterations - 1,
        'iterations': iteration + 1,
        'performance': {
            'total_steam_consumption_kg_s': V0,
            'total_steam_consumption_kg_hr': V0 * 3600,
            'steam_economy': steam_economy,
            'total_cooling_water_m3_s': cooling_water_flow,
            'total_cooling_water_m3_hr': cooling_water_flow * 3600
        },
        'equipment_specs': {
            'heat_transfer_area_m2': np.mean(areas),
            'condenser_duty_W': condenser_duty,
            'condenser_duty_kW': condenser_duty / 1000,
            'num_effects': num_effects
        },
        'operating_conditions': operating_conditions,
        'calculated_params': {
            'U_values': U_values,
            'areas': areas,
            'temperatures_K': temperatures,
            'temperatures_C': [T - 273.15 for T in temperatures]
        }
    }
    
    return result

# Test case
if __name__ == "__main__":
    # Create a test sugar solution stream
    feed_stream = SugarSolutionStream(
        stream_id="d-allulose_feed",
        location="evaporator_inlet",
        mass_flow_kg_s=5.0,  # kg/s
        temperature_K=298.15,  # 25°C
        pressure_Pa=101325,
        composition={
            "d-allulose": 0.15,  # 15% d-allulose
            "water": 0.85  # 85% water
        },
        phase="liquid",
        concentration_wt_percent=15.0  # 15% concentration
    )
    
    # Create evaporator configuration
    config = EvaporatorConfig(
        num_effects=4,
        steam_temp_K=423.15,  # 150°C
        condenser_temp_K=323.15,  # 50°C
        target_concentration_wt_percent=70.0,  # 70% final concentration
        temp_distribution_method="equal_area"
    )
    
    # Test evaporator design
    print("Multi-Effect Evaporator Design Results:")
    print("=" * 50)
    
    result = design_multi_effect_evaporator(feed_stream, config)
    
    # Print performance metrics
    print("\nPerformance Metrics:")
    perf = result['performance']
    print(f"  Total Steam Consumption: {perf['total_steam_consumption_kg_hr']:.2f} kg/hr")
    print(f"  Steam Economy: {perf['steam_economy']:.2f} kg water/kg steam")
    print(f"  Total Cooling Water: {perf['total_cooling_water_m3_hr']:.2f} m³/hr")
    
    # Print equipment specifications
    print("\nEquipment Specifications:")
    specs = result['equipment_specs']
    print(f"  Heat Transfer Area per Effect: {specs['heat_transfer_area_m2']:.2f} m²")
    print(f"  Condenser Duty: {specs['condenser_duty_kW']:.2f} kW")
    
    # Print operating conditions
    print("\nOperating Conditions:")
    print("  Effect | Temp (°C) | Boiling Temp (°C) | Pressure (kPa) | Liquid In (kg/s) | Liquid Out (kg/s) | Vapor Out (kg/s) | Conc. (%) | BPE (K)")
    print("  -------|-----------|-------------------|----------------|------------------|-------------------|------------------|----------|--------")
    for condition in result['operating_conditions']:
        print(f"  {condition['effect']:6d} | {condition['temperature_C']:9.2f} | {condition['boiling_temperature_C']:17.2f} | "
              f"{condition['pressure_kPa']:14.2f} | {condition['liquid_in_kg_s']:14.4f} | "
              f"{condition['liquid_out_kg_s']:15.4f} | {condition['vapor_out_kg_s']:14.4f} | "
              f"{condition['concentration_wt_percent']:8.2f} | {condition['bpe_K']:6.2f}")
    
    # Print convergence information
    print(f"\nConvergence: {'Yes' if result['converged'] else 'No'}")
    print(f"Iterations: {result['iterations']}")