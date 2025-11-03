from dataclasses import dataclass
from typing import Dict, Any, Optional, List, Tuple, Callable
import warnings
import numpy as np
import math
import sys
from scipy.integrate import solve_ivp
from scipy.optimize import minimize
from process_blocks.stream import Stream

# Placeholder physical properties (to be replaced with actual module later)
def get_cp_solid(T_K: float) -> float:
    """Placeholder for specific heat of dry stover (J/kg·K)"""
    return 1700.0  # [Ref: Czajkowski, Ł., et al. (2017)]

def get_cp_liquid(T_K: float) -> float:
    """Placeholder for specific heat of liquid water (J/kg·K)"""
    return 4187.0  # Standard value

def get_cp_vapor(T_K: float) -> float:
    """Placeholder for specific heat of water vapor (J/kg·K)"""
    return 1880.0  # Standard value

def get_cp_air(T_K: float) -> float:
    """Placeholder for specific heat of dry air (J/kg·K)"""
    return 1005.0  # Standard value

def get_latent_heat(T_K: float) -> float:
    """Placeholder for latent heat of vaporization (J/kg)"""
    return 2257000.0  # Standard value at 100°C

@dataclass
class RotaryDryerConfig:
    """Configuration parameters for rotary dryer design."""
    # Stream properties
    MC_in_wet: float = 0.60  # Initial moisture content (wet basis) # [Ref: Wendt, L. M., et al. (2018)]
    MC_out_wet: float = 0.10  # Target final moisture content (wet basis) # [Ref: RAG based on Wendt et al.]
    T_s_in: float = 298.15  # Inlet solids temperature (K)
    T_g_in: float = 523.15  # Inlet air temperature (K) - Changed from 673.15K to 523.15K (250°C)
    T_g_out: float = 383.15  # Outlet air temperature (K) # [Ref: AI Report #1]
    Y_in: float = 0.01  # Inlet air absolute humidity (kg H₂O / kg dry air)
    
    # Design heuristics
    L_D_ratio: float = 9.0  # Length-to-diameter ratio # [Ref: Iguaz, A., et al. (2003)]
    v_air: float = 2.0  # Superficial air velocity (m/s) # [Ref: Ngnassi Djami, A. B. (2024)]
    heat_loss_factor: float = 0.15  # Heat loss factor # [Ref: Dicalcium Phosphate Design Document]
    
    # Kinetic parameters
    k_ref: float = 0.18 / 3600  # Reference drying rate constant (s⁻¹) at T_ref # [Ref: Roy, J., et al. (2017)]
    T_ref: float = 333.15  # Reference temperature (K) - 60°C
    Ea: float = 11.09 * 4184  # Activation energy (J/mol) # [Ref: Roy, J., et al. (2017)]
    Xe: float = 0.0  # Equilibrium moisture content (dry basis)
    
    # Mechanical parameters
    slope_deg: float = 2.0  # Dryer slope (degrees)
    rotation_rpm: float = 4.0  # Rotational speed (rpm)
    d_p_microns: float = 5000.0  # Particle diameter (microns)
    delta_p_Pa: float = 2000.0  # Pressure drop for fan calculation (Pa)
    
    # Numerical parameters
    L_max: float = 100.0  # Maximum dryer length to consider (m)
    max_practical_length_m: float = 100.0  # Maximum practical dryer length (m)
    
    # Minimum dryer size constraints
    min_dryer_diameter_m: float = 2.0  # Minimum practical dryer diameter (m)
    min_dryer_length_m: float = 10.0  # Minimum practical dryer length (m)

def calculate_k_T(T_K: float, config: RotaryDryerConfig) -> float:
    """
    Calculate the temperature-dependent drying rate constant using the Arrhenius equation.
    
    Formula: k(T) = k_ref * exp( (-Ea/R) * (1/T - 1/T_ref) )
    
    Args:
        T_K: Temperature in Kelvin
        config: Configuration parameters
        
    Returns:
        Temperature-dependent drying rate constant (s⁻¹)
        
    References:
    Roy, J., et al. (2017). Drying kinetics and determination of water sorption isotherms of corn.
    """
    R = 8.314  # Universal gas constant (J/mol·K)
    k_T = config.k_ref * math.exp((-config.Ea / R) * (1/T_K - 1/config.T_ref))
    return k_T

def calculate_drying_rate(Ts_K: float, X: float, config: RotaryDryerConfig) -> float:
    """
    Calculate the drying rate based on temperature and moisture content.
    
    Formula: Rw = k(Ts) * (X - Xe)
    
    Args:
        Ts_K: Solid temperature in Kelvin
        X: Moisture content (dry basis)
        config: Configuration parameters
        
    Returns:
        Drying rate (kg H₂O / kg dry solid · s)
        
    References:
    Chanpet, M., et al. (2020). Effect of air velocity, temperature, and relative humidity on drying kinetics.
    """
    k_T = calculate_k_T(Ts_K, config)
    Rw = k_T * (X - config.Xe)
    return Rw

def dryer_ode_system(z: float, y: np.ndarray, config: RotaryDryerConfig, 
                     vs: float, vg: float, rho_b: float, Ua: float, pressure_Pa: float) -> np.ndarray:
    """
    Define the system of ODEs for the rotary dryer model.
    
    Args:
        z: Axial position (m)
        y: State vector [X, Ts, Tg]
        config: Configuration parameters
        vs: Solid velocity (m/s)
        vg: Gas velocity (m/s)
        rho_b: Bulk density of solids (kg/m³)
        Ua: Volumetric heat transfer coefficient (W/m³·K)
        pressure_Pa: System pressure (Pa)
        
    Returns:
        Derivatives [dX/dz, dTs/dz, dTg/dz]
    """
    X, Ts, Tg = y
    
    # Calculate drying rate
    Rw = calculate_drying_rate(Ts, X, config)
    
    # Calculate latent heat (could be temperature-dependent in a more advanced model)
    lambda_w = get_latent_heat(Ts)
    
    # Calculate specific heats
    Cp_s = get_cp_solid(Ts)
    Cp_g = get_cp_air(Tg)
    
    # Calculate gas density
    M_air = 0.029  # kg/mol (molar mass of air)
    R = 8.314  # J/mol·K (universal gas constant)
    rho_g = pressure_Pa * M_air / (R * Tg)
    
    # ODEs
    dX_dz = -Rw / vs
    dTs_dz = (1 / (vs * rho_b * Cp_s)) * (Ua * (Tg - Ts) - Rw * lambda_w)
    dTg_dz = -(Ua / (vg * rho_g * Cp_g)) * (Tg - Ts)
    
    return np.array([dX_dz, dTs_dz, dTg_dz])

def reach_target_moisture(z: float, y: np.ndarray, X_out: float) -> float:
    """
    Event function to stop integration when target moisture content is reached.
    
    Args:
        z: Axial position (m)
        y: State vector [X, Ts, Tg]
        X_out: Target moisture content (dry basis)
        
    Returns:
        Difference between current and target moisture content
    """
    return y[0] - X_out

def design_rotary_dryer(inlet_stream: Stream, config: RotaryDryerConfig, k_factor: float = 1.0) -> Dict[str, Any]:
    """
    Design a co-current, direct-heat rotary dryer for corn stover using a distributed parameter model.
    
    This function solves the steady-state PDE model numerically to determine the required dryer length.
    The model simulates the coupled heat and mass transfer processes inside the dryer.
    
    Assumptions:
    - Co-current flow configuration
    - Steady-state operation
    - Constant physical properties (will be updated with dynamic properties later)
    - Negligible axial dispersion
    
    Args:
        inlet_stream: A dataclass object representing the material entering the dryer
        config: A dataclass object with the dryer configuration parameters
        k_factor: Factor to multiply the drying rate constant for sensitivity analysis
        
    Returns:
        A dictionary containing:
        - output_stream: Stream leaving the dryer
        - equipment_specs: Dictionary with equipment design parameters
        - performance_metrics: Dictionary with performance indicators
        - warnings: List of any warnings generated during calculation
        
    References:
    1. Wendt, L. M., et al. (2018). Techno-Economic Assessment... Frontiers in Energy Research.
    2. Iguaz, A., et al. (2003). Mathematical modelling and simulation for the drying process.
    3. Dicalcium Phosphate Design Document.
    4. Echeeri, A., & Maalmi, M. (2021). Performance evaluation of a rotary dryer.
    5. Roy, J., et al. (2017). Drying kinetics and determination of water sorption isotherms of corn.
    6. Chanpet, M., et al. (2020). Effect of air velocity, temperature, and relative humidity on drying kinetics.
    """
    # Initialize warnings list
    warning_messages = []
    
    # Input validation
    if inlet_stream.mass_flow_kg_s <= 0:
        raise ValueError(f"Invalid mass flow rate: {inlet_stream.mass_flow_kg_s} kg/s")
    if inlet_stream.temperature_K < 273.15:
        raise ValueError(f"Temperature too low: {inlet_stream.temperature_K} K")
    if not (0.40 <= config.MC_in_wet <= 0.75):
        warning_messages.append(f"Initial moisture content {config.MC_in_wet} outside validated range (0.40-0.75)")
    if not (0.05 <= config.MC_out_wet <= 0.15):
        warning_messages.append(f"Final moisture content {config.MC_out_wet} outside validated range (0.05-0.15)")
    
    try:
        # --- 1. Mass Balance Calculations ---
        
        # Extract dry solids flow rate from composition
        solids_fraction = inlet_stream.composition.get('solids', 0.40)  # Default to 40% if not specified
        Ls = inlet_stream.mass_flow_kg_s * solids_fraction  # Dry solids flow rate (kg/s)
        
        # Convert moisture contents from wet-basis to dry-basis
        X_in = config.MC_in_wet / (1 - config.MC_in_wet)  # [Ref: Dicalcium Phosphate Design Document]
        X_out = config.MC_out_wet / (1 - config.MC_out_wet)
        
        # Calculate evaporation load
        m_dot_w = Ls * (X_in - X_out)  # [Ref: Dicalcium Phosphate Design Document]
        
        # --- 2. Energy Balance Calculations ---
        
        # Get physical properties (placeholder functions)
        Cp_s = get_cp_solid(config.T_s_in)
        Cp_L = get_cp_liquid(config.T_s_in)
        Cp_v = get_cp_vapor(config.T_g_out)
        Cp_air = get_cp_air(config.T_g_in)
        lambda_w = get_latent_heat(373.15)  # At 100°C
        
        # Calculate heat duty components
        T_s_out = config.T_g_out  # Assumption: T_s_out = T_g_out
        T_vap = 373.15  # Vaporization temperature
        
        Q_sens_solid = Ls * Cp_s * (T_s_out - config.T_s_in)
        Q_sens_liquid = m_dot_w * Cp_L * (T_vap - config.T_s_in)
        Q_latent_evap = m_dot_w * lambda_w
        Q_sens_vapor = m_dot_w * Cp_v * (config.T_g_out - T_vap)
        
        # Total heat duty with heat losses
        Q_total = (Q_sens_solid + Q_sens_liquid + Q_latent_evap + Q_sens_vapor) * (1 + config.heat_loss_factor)
        
        # --- 3. Calculate Required Residence Time from Kinetics ---
        
        # Calculate required residence time from kinetics
        k_adjusted = config.k_ref * k_factor
        tau_req_sec = (1 / k_adjusted) * math.log((X_in - config.Xe) / (X_out - config.Xe))
        
        # --- 4. Calculate Air Flow and Initial Diameter Estimate ---
        
        # Calculate required dry air flow rate
        Gs = Q_total / (Cp_air * (config.T_g_in - config.T_g_out))  # [Ref: Dicalcium Phosphate Design Document]
        
        # Calculate air density at inlet conditions using ideal gas law
        M_air = 0.029  # kg/mol (molar mass of air)
        R = 8.314  # J/mol·K (universal gas constant)
        
        # Standard ideal gas law: rho = P * M / (R * T)
        rho_air_in = inlet_stream.pressure_Pa * M_air / (R * config.T_g_in)
        
        # Calculate volumetric flow rate
        V_dot_air = Gs / rho_air_in
        
        # --- 5. NEW DESIGN APPROACH: Start with L/D Ratio ---
        
        # Calculate cross-sectional area based on velocity constraint
        Ac = V_dot_air / config.v_air
        D_air = math.sqrt(4 * Ac / math.pi)
        
        # Start with a reasonable diameter based on air flow
        D = max(D_air, 1.0)  # Minimum diameter of 1.0 m
        
        # Calculate length based on target L/D ratio
        L = D * config.L_D_ratio
        
        # Ensure length doesn't exceed maximum practical length
        if L > config.max_practical_length_m:
            L = config.max_practical_length_m
            D = L / config.L_D_ratio
            warning_messages.append(f"Diameter adjusted to {D:.2f}m to maintain L/D ratio within practical length limit.")
        
        # Recalculate cross-sectional area with the final diameter
        Ac = math.pi * D**2 / 4
        
        # --- 6. Calculate Solids Velocity Based on Dryer Dimensions ---
        
        # Calculate solids velocity based on dryer dimensions and residence time
        vs = L / tau_req_sec
        
        # Check if solids velocity is reasonable (should be between 0.01 and 0.1 m/s)
        if vs < 0.01:
            warning_messages.append(f"Calculated solids velocity ({vs:.4f} m/s) is very low. Consider increasing dryer length or using multiple dryers.")
        elif vs > 0.1:
            warning_messages.append(f"Calculated solids velocity ({vs:.4f} m/s) is high. Consider decreasing dryer length or increasing dryer diameter.")
        
        vg = config.v_air  # Gas velocity (m/s)
        
        # Calculate bulk density
        rho_b = inlet_stream.bulk_density_kg_m3 if inlet_stream.bulk_density_kg_m3 > 0 else 500.0  # Default to 500 kg/m³
        
        # Calculate gas mass velocity
        G = Gs / Ac
        
        # Calculate volumetric heat transfer coefficient
        k_corr = 4.75  # Empirical constant
        Ua = (k_corr * (G * 3600)**0.67) / D  # [Ref: Dicalcium Phosphate Design Document]
        
        # Apply k_factor to the reference drying rate constant
        config.k_ref = config.k_ref * k_factor
        
        # --- 7. Distributed Parameter Model Simulation ---
        
        # Set up ODE system
        ode_system = lambda z, y: dryer_ode_system(z, y, config, vs, vg, rho_b, Ua, inlet_stream.pressure_Pa)
        
        # Set up event function
        event_function = lambda z, y: reach_target_moisture(z, y, X_out)
        event_function.terminal = True  # Stop when target moisture is reached
        event_function.direction = -1  # Only trigger when decreasing
        
        # Initial conditions
        y0 = [X_in, config.T_s_in, config.T_g_in]
        
        # Solve ODE system
        sol = solve_ivp(
            ode_system,
            [0, L],
            y0,
            method='BDF',  # Good for stiff systems
            events=event_function,
            dense_output=True,
            rtol=1e-6,
            atol=1e-9
        )
        
        # Check if solution was found
        if sol.status == 1:
            # Event triggered - solution found
            L_required = sol.t_events[0][0]
            
            # Get final state
            y_final = sol.y_events[0][0]
            X_final, Ts_final, Tg_final = y_final
            
            # Check if required length is close to our assumed length
            if abs(L_required - L) / L > 0.1:  # If more than 10% difference
                warning_messages.append(f"Kinetic model suggests length of {L_required:.2f}m, but design uses {L:.2f}m. Consider adjusting design parameters.")
        else:
            # Event not triggered - use full length
            L_required = L
            X_final, Ts_final, Tg_final = sol.y[:, -1]
            warning_messages.append(f"Target moisture content not reached within dryer length. Final moisture: {X_final:.4f}")
        
        # --- 8. Final Design Calculations ---
        
        # Check L/D ratio
        L_D_ratio = L / D
        if not (8 <= L_D_ratio <= 10):
            warning_messages.append(f"Warning: L/D ratio ({L_D_ratio:.2f}) outside ideal range (8-10). Consider adjusting air velocity or using multiple dryers.")
        
        # --- 9. Power Requirement Calculations ---
        
        # Fan power calculation - corrected formula
        Q_inlet_air_m3_hr = V_dot_air * 3600
        P_fan_kW = (Q_inlet_air_m3_hr * config.delta_p_Pa) / (3600 * 1000)  # Corrected fan power formula
        
        # Drum rotational power calculation
        D_ft = D * 3.28084
        D_prime_ft = D_ft + 2
        
        # Calculate material holdup
        W_material_lbs = L * Ls * 2.20462  # Convert to lbs
        
        # Estimate shell weight (simplified)
        shell_thickness_m = 0.05  # Assumed shell thickness
        shell_density_kg_m3 = 7850  # Steel density
        shell_volume_m3 = math.pi * ((D/2 + shell_thickness_m)**2 - (D/2)**2) * L
        W_shell_lbs = shell_volume_m3 * shell_density_kg_m3 * 2.20462
        
        W_total_lbs = W_material_lbs + W_shell_lbs
        
        P_D_bhp = config.rotation_rpm * (4.75 * D_ft * W_material_lbs + \
                                         0.1925 * D_prime_ft * W_total_lbs + \
                                         0.33 * W_total_lbs) / 100000
        P_rot_kW = P_D_bhp * 0.7457
        
        # --- 10. Dryer Internals Specifications ---
        
        N_flights = round(10 * D)  # [Ref: RAG based on NPTEL Documents]
        H_f_min = D / 12
        H_f_max = D / 8
        
        # --- 11. Prepare Outputs ---
        
        # Create output stream
        outlet_composition = inlet_stream.composition.copy()
        outlet_composition['solids'] = 1 / (1 + X_final)  # Update solids fraction
        outlet_composition['water'] = X_final / (1 + X_final)  # Update water fraction
        
        output_stream = Stream(
            stream_id=f"{inlet_stream.stream_id}_dried",
            location=f"{inlet_stream.location}_out",
            mass_flow_kg_s=inlet_stream.mass_flow_kg_s - m_dot_w,
            temperature_K=Ts_final,
            pressure_Pa=inlet_stream.pressure_Pa,
            composition=outlet_composition,
            phase="solid",
            bulk_density_kg_m3=inlet_stream.bulk_density_kg_m3
        )
        
        # Prepare equipment specifications
        equipment_specs = {
            'equipment_type': 'Rotary Dryer',
            'design_case': 'Baseline' if k_factor == 1.0 else f'k_factor={k_factor}',
            'dimensions': {
                'diameter_m': D,
                'length_m': L,
                'L_D_ratio': L / D
            },
            'performance': {
                'total_heat_duty_kW': Q_total / 1000,
                'evaporation_load_kg_hr': m_dot_w * 3600,
                'final_moisture_content_dry_basis': X_final,
                'final_solids_temperature_K': Ts_final,
                'final_gas_temperature_K': Tg_final,
                'required_residence_time_min': tau_req_sec / 60,
                'calculated_solids_velocity_m_s': vs,
                'actual_residence_time_min': L / vs / 60  # Actual residence time based on final dimensions
            },
            'operating_conditions': {
                'air_flow_rate_kg_hr': Gs * 3600,
                'gas_mass_velocity_kg_m2_s': G,
                'solid_velocity_m_s': vs,
                'gas_velocity_m_s': vg,
                'slope_deg': config.slope_deg,
                'rotation_speed_rpm': config.rotation_rpm
            },
            'power_requirements': {
                'fan_power_kW': P_fan_kW,
                'rotational_power_kW': P_rot_kW
            },
            'mechanical_specs': {
                'number_of_flights': N_flights,
                'flight_depth_range_m': [H_f_min, H_f_max]
            }
        }
        
        # Prepare performance metrics
        performance_metrics = {
            'drying_efficiency': m_dot_w / (inlet_stream.mass_flow_kg_s * config.MC_in_wet),
            'thermal_efficiency': (Q_sens_solid + Q_sens_liquid + Q_latent_evap + Q_sens_vapor) / Q_total,
            'L_D_ratio': L / D,
            'L_D_in_ideal_range': 8 <= L / D <= 10,
            'target_moisture_reached': abs(X_final - X_out) <= 0.01,
            'length_within_practical_limit': L <= config.max_practical_length_m,
            'residence_time_adequate': (L / vs) >= tau_req_sec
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
        warnings.warn(error_msg)
        warning_messages.append(error_msg)
        
        # Implement fallback solution
        try:
            # Simplified design based on throughput only
            D_simple = 3.0  # Default diameter
            L_simple = min(config.max_practical_length_m, D_simple * config.L_D_ratio)
            
            output_stream = Stream(
                stream_id=f"{inlet_stream.stream_id}_dried",
                location=f"{inlet_stream.location}_out",
                mass_flow_kg_s=inlet_stream.mass_flow_kg_s * 0.5,
                temperature_K=config.T_g_out,
                pressure_Pa=inlet_stream.pressure_Pa,
                composition={'solids': 0.9, 'water': 0.1},
                phase="solid",
                bulk_density_kg_m3=inlet_stream.bulk_density_kg_m3
            )
            
            equipment_specs = {
                'equipment_type': 'Rotary Dryer (Simplified)',
                'design_case': 'Fallback',
                'dimensions': {
                    'diameter_m': D_simple,
                    'length_m': L_simple,
                    'L_D_ratio': L_simple / D_simple
                },
                'performance': {
                    'total_heat_duty_kW': 0.0,
                    'evaporation_load_kg_hr': 0.0,
                    'final_moisture_content_dry_basis': 0.111,
                    'final_solids_temperature_K': config.T_g_out,
                    'final_gas_temperature_K': config.T_g_out,
                    'required_residence_time_min': 0.0,
                    'calculated_solids_velocity_m_s': 0.0,
                    'actual_residence_time_min': 0.0
                },
                'operating_conditions': {
                    'air_flow_rate_kg_hr': 0.0,
                    'gas_mass_velocity_kg_m2_s': 0.0,
                    'solid_velocity_m_s': 0.0,
                    'gas_velocity_m_s': 0.0,
                    'slope_deg': config.slope_deg,
                    'rotation_speed_rpm': config.rotation_rpm
                },
                'power_requirements': {
                    'fan_power_kW': 0.0,
                    'rotational_power_kW': 0.0
                },
                'mechanical_specs': {
                    'number_of_flights': 30,
                    'flight_depth_range_m': [0.25, 0.375]
                }
            }
            
            performance_metrics = {
                'drying_efficiency': 0.0,
                'thermal_efficiency': 0.0,
                'L_D_ratio': L_simple / D_simple,
                'L_D_in_ideal_range': 8 <= (L_simple / D_simple) <= 10,
                'target_moisture_reached': False,
                'length_within_practical_limit': True,
                'residence_time_adequate': False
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
                'output_stream': inlet_stream,
                'equipment_specs': {'type': 'Rotary Dryer (Error)', 'error': str(e)},
                'performance_metrics': {'error': str(e)},
                'warnings': warning_messages
            }

def design_dryer_system(inlet_stream: Stream, config: RotaryDryerConfig, 
                        max_solids_per_dryer_kg_s: float = 0.5, 
                        k_factor: float = 1.0) -> Dict[str, Any]:
    """
    Design a system of parallel rotary dryers for large-scale operations using minimum size constraints.
    
    This function first attempts to design a single dryer. If the single dryer meets the minimum
    size constraints, it is used. Otherwise, the function determines the number of parallel dryers
    needed based on the total plant capacity and a maximum capacity per dryer.
    
    Args:
        inlet_stream: A dataclass object representing the material entering the dryer system
        config: A dataclass object with the dryer configuration parameters
        max_solids_per_dryer_kg_s: Maximum dry solids capacity per dryer (kg/s)
        k_factor: Factor to multiply the drying rate constant for sensitivity analysis
        
    Returns:
        A dictionary containing:
        - system_specs: Dictionary with system-level specifications
        - dryer_specs: List of dictionaries with individual dryer specifications
        - warnings: List of any warnings generated during calculation
    """
    # Initialize warnings list
    warning_messages = []
    
    try:
        # Extract dry solids flow rate from composition
        solids_fraction = inlet_stream.composition.get('solids', 0.40)  # Default to 40% if not specified
        total_solids_flow_kg_s = inlet_stream.mass_flow_kg_s * solids_fraction  # Total dry solids flow rate (kg/s)
        
        # --- NEW: Try to design a single dryer first ---
        single_dryer_design = design_rotary_dryer(inlet_stream, config, k_factor)
        
        # Check if single dryer meets minimum size constraints
        single_dryer_D = single_dryer_design['equipment_specs']['dimensions']['diameter_m']
        single_dryer_L = single_dryer_design['equipment_specs']['dimensions']['length_m']
        
        if (single_dryer_D >= config.min_dryer_diameter_m and 
            single_dryer_L >= config.min_dryer_length_m):
            # Single dryer is acceptable
            warning_messages.append("Single dryer design meets minimum size constraints.")
            
            # Create system specifications for single dryer
            system_specs = {
                'system_type': 'Single Rotary Dryer System',
                'num_dryers': 1,
                'total_solids_capacity_kg_s': total_solids_flow_kg_s,
                'solids_capacity_per_dryer_kg_s': total_solids_flow_kg_s,
                'total_heat_duty_kW': single_dryer_design['equipment_specs']['performance']['total_heat_duty_kW'],
                'total_fan_power_kW': single_dryer_design['equipment_specs']['power_requirements']['fan_power_kW'],
                'total_rotational_power_kW': single_dryer_design['equipment_specs']['power_requirements']['rotational_power_kW'],
                'total_evaporation_load_kg_hr': single_dryer_design['equipment_specs']['performance']['evaporation_load_kg_hr']
            }
            
            # Create a list with the single dryer specification
            dryer_spec = single_dryer_design['equipment_specs'].copy()
            dryer_spec['unit_id'] = "DRYER-001"
            dryer_specs = [dryer_spec]
            
            return {
                'system_specs': system_specs,
                'dryer_specs': dryer_specs,
                'warnings': warning_messages
            }
        
        # --- If single dryer is too small, use multiple dryers ---
        warning_messages.append(f"Single dryer (D={single_dryer_D:.2f}m, L={single_dryer_L:.2f}m) is below minimum size constraints. Using multiple dryers.")
        
        # Calculate number of dryers needed
        num_dryers = math.ceil(total_solids_flow_kg_s / max_solids_per_dryer_kg_s)
        
        if num_dryers > 1:
            warning_messages.append(f"System requires {num_dryers} parallel dryers due to capacity constraints.")
        
        # Calculate flow rate per dryer
        solids_flow_per_dryer_kg_s = total_solids_flow_kg_s / num_dryers
        total_flow_per_dryer_kg_s = inlet_stream.mass_flow_kg_s / num_dryers
        
        # Create a modified inlet stream for each dryer
        dryer_inlet_stream = Stream(
            stream_id=f"{inlet_stream.stream_id}_split",
            location=f"{inlet_stream.location}_split",
            mass_flow_kg_s=total_flow_per_dryer_kg_s,
            temperature_K=inlet_stream.temperature_K,
            pressure_Pa=inlet_stream.pressure_Pa,
            composition=inlet_stream.composition.copy(),
            phase=inlet_stream.phase,
            bulk_density_kg_m3=inlet_stream.bulk_density_kg_m3
        )
        
        # Design a single dryer
        dryer_design = design_rotary_dryer(dryer_inlet_stream, config, k_factor)
        
        # Collect warnings from the dryer design
        warning_messages.extend(dryer_design['warnings'])
        
        # Create system specifications
        system_specs = {
            'system_type': 'Parallel Rotary Dryer System',
            'num_dryers': num_dryers,
            'total_solids_capacity_kg_s': total_solids_flow_kg_s,
            'solids_capacity_per_dryer_kg_s': solids_flow_per_dryer_kg_s,
            'total_heat_duty_kW': dryer_design['equipment_specs']['performance']['total_heat_duty_kW'] * num_dryers,
            'total_fan_power_kW': dryer_design['equipment_specs']['power_requirements']['fan_power_kW'] * num_dryers,
            'total_rotational_power_kW': dryer_design['equipment_specs']['power_requirements']['rotational_power_kW'] * num_dryers,
            'total_evaporation_load_kg_hr': dryer_design['equipment_specs']['performance']['evaporation_load_kg_hr'] * num_dryers
        }
        
        # Create a list of dryer specifications (all identical in this design)
        dryer_specs = []
        for i in range(num_dryers):
            dryer_spec = dryer_design['equipment_specs'].copy()
            dryer_spec['unit_id'] = f"DRYER-{i+1:03d}"
            dryer_specs.append(dryer_spec)
        
        return {
            'system_specs': system_specs,
            'dryer_specs': dryer_specs,
            'warnings': warning_messages
        }
        
    except Exception as e:
        # Handle numerical errors
        error_msg = f"System design failed: {e}."
        warnings.warn(error_msg)
        warning_messages.append(error_msg)
        
        return {
            'system_specs': {'type': 'Rotary Dryer System (Error)', 'error': str(e)},
            'dryer_specs': [],
            'warnings': warning_messages
        }

def simulate_rotary_dryer_system(inlet_stream: Stream, equipment_specs: Dict[str, Any]) -> Dict[str, Any]:
    """
    Simulate the mass and energy balance in a system of parallel rotary dryers.
    
    This function performs a rigorous mass and energy balance for a system of parallel rotary dryers,
    calculating the composition and flow rates of the dried solids and exhaust gas streams based on the 
    equipment specifications and drying efficiencies.
    
    Assumptions:
    - Isothermal operation for the solids stream: The temperature of the output solids equals the 
      temperature specified in the equipment specifications
    - The exhaust gas stream contains all the evaporated water
    - The composition of non-solid components (other than water) is proportional to their mass 
      fractions in the inlet stream
    - No significant heat of reaction or heat transfer effects beyond the specified heat duty
    
    Args:
        inlet_stream: Stream representing the wet stover input
        equipment_specs: Dictionary containing equipment specifications from the design function
        
    Returns:
        A dictionary containing:
        - solids_out: Stream representing the dried corn stover
        - exhaust_gas_out: Stream representing the hot, moist air leaving the system
        - hot_air_in: Stream representing the required hot air input
        - performance_metrics: Dictionary with performance indicators
        
    References:
    1. Wendt, L. M., et al. (2018). Techno-Economic Assessment... Frontiers in Energy Research.
    2. Iguaz, A., et al. (2003). Mathematical modelling and simulation for the drying process.
    3. Dicalcium Phosphate Design Document.
    """
    # Initialize warnings list
    warning_messages = []
    
    # Input validation
    if inlet_stream.mass_flow_kg_s <= 0:
        raise ValueError(f"Invalid mass flow rate: {inlet_stream.mass_flow_kg_s} kg/s")
    
    try:
        # --- 1. Extract System Specifications ---
        
        num_dryers = equipment_specs.get('num_dryers', 1)
        total_heat_duty_kW = equipment_specs.get('total_heat_duty_kW', 0.0)
        total_fan_power_kW = equipment_specs.get('total_fan_power_kW', 0.0)
        total_rotational_power_kW = equipment_specs.get('total_rotational_power_kW', 0.0)
        
        # Get individual dryer specs if available
        dryer_specs = equipment_specs.get('dryer_specs', [])
        if dryer_specs:
            dryer_spec = dryer_specs[0]  # Use first dryer as representative
            final_solids_temp_K = dryer_spec['performance']['final_solids_temperature_K']
            final_gas_temp_K = dryer_spec['performance']['final_gas_temperature_K']
            final_moisture_content_dry_basis = dryer_spec['performance']['final_moisture_content_dry_basis']
            air_flow_rate_kg_hr = dryer_spec['operating_conditions']['air_flow_rate_kg_hr']
        else:
            # Use default values if specs not available
            final_solids_temp_K = 383.15  # 110°C
            final_gas_temp_K = 383.15  # 110°C
            final_moisture_content_dry_basis = 0.111  # 10% wet basis
            air_flow_rate_kg_hr = 10000.0  # Default value
        
        # --- 2. Calculate Component Flows (Mass Balance) ---
        
        # Extract dry solids flow rate from composition
        solids_fraction = inlet_stream.composition.get('solids', 0.40)  # Default to 40% if not specified
        Ls = inlet_stream.mass_flow_kg_s * solids_fraction  # Dry solids flow rate (kg/s)
        
        # Convert moisture contents from wet-basis to dry-basis
        MC_in_wet = inlet_stream.composition.get('water', 0.60) / (solids_fraction + inlet_stream.composition.get('water', 0.60))
        X_in = MC_in_wet / (1 - MC_in_wet)  # [Ref: Dicalcium Phosphate Design Document]
        X_out = final_moisture_content_dry_basis
        
        # Calculate evaporation load
        m_dot_w = Ls * (X_in - X_out)  # [Ref: Dicalcium Phosphate Design Document]
        
        # Calculate mass of solids in dried product
        solids_out_kg_s = Ls
        
        # Calculate mass of water in dried product
        water_out_kg_s = solids_out_kg_s * X_out
        
        # Calculate total mass of dried product
        total_dried_mass_kg_s = solids_out_kg_s + water_out_kg_s
        
        # Calculate mass of water evaporated
        water_evap_kg_s = inlet_stream.mass_flow_kg_s - total_dried_mass_kg_s
        
        # --- 3. Calculate Air Stream Properties ---
        
        # Calculate air flow rate
        air_flow_rate_kg_s = air_flow_rate_kg_hr / 3600
        
        # Calculate inlet air humidity (from config or default)
        Y_in = 0.01  # kg H₂O / kg dry air
        
        # Calculate water in inlet air
        water_in_air_kg_s = air_flow_rate_kg_s * Y_in
        
        # Calculate total water in exhaust air
        water_out_air_kg_s = water_in_air_kg_s + water_evap_kg_s
        
        # Calculate exhaust air humidity
        Y_out = water_out_air_kg_s / air_flow_rate_kg_s
        
        # Calculate total exhaust air mass flow
        total_exhaust_air_kg_s = air_flow_rate_kg_s + water_out_air_kg_s
        
        # --- 4. Reconstruct the Output Streams ---
        
        # Calculate composition of dried solids
        solids_composition = inlet_stream.composition.copy()
        solids_composition['solids'] = solids_out_kg_s / total_dried_mass_kg_s
        solids_composition['water'] = water_out_kg_s / total_dried_mass_kg_s
        
        # Calculate composition of exhaust air
        exhaust_air_composition = {
            'dry_air': air_flow_rate_kg_s / total_exhaust_air_kg_s,
            'water_vapor': water_out_air_kg_s / total_exhaust_air_kg_s
        }
        
        # Calculate composition of hot air inlet
        hot_air_composition = {
            'dry_air': air_flow_rate_kg_s / (air_flow_rate_kg_s + water_in_air_kg_s),
            'water_vapor': water_in_air_kg_s / (air_flow_rate_kg_s + water_in_air_kg_s)
        }
        
        # --- 5. Create Output Streams ---
        
        # Create dried solids stream
        solids_out = Stream(
            stream_id=f"{inlet_stream.stream_id}_dried",
            location=f"{inlet_stream.location}_out",
            mass_flow_kg_s=total_dried_mass_kg_s,
            temperature_K=final_solids_temp_K,
            pressure_Pa=inlet_stream.pressure_Pa,
            composition=solids_composition,
            phase="solid",
            bulk_density_kg_m3=inlet_stream.bulk_density_kg_m3
        )
        
        # Create exhaust gas stream
        exhaust_gas_out = Stream(
            stream_id=f"{inlet_stream.stream_id}_exhaust",
            location=f"{inlet_stream.location}_exhaust",
            mass_flow_kg_s=total_exhaust_air_kg_s,
            temperature_K=final_gas_temp_K,
            pressure_Pa=inlet_stream.pressure_Pa,
            composition=exhaust_air_composition,
            phase="gas",
            bulk_density_kg_m3=1.0  # Approximate density
        )
        
        # Create hot air inlet stream
        hot_air_in = Stream(
            stream_id=f"{inlet_stream.stream_id}_hot_air",
            location=f"{inlet_stream.location}_hot_air_in",
            mass_flow_kg_s=air_flow_rate_kg_s + water_in_air_kg_s,
            temperature_K=523.15,  # 250°C (from config)
            pressure_Pa=inlet_stream.pressure_Pa,
            composition=hot_air_composition,
            phase="gas",
            bulk_density_kg_m3=0.7  # Approximate density at high temperature
        )
        
        # --- 6. Calculate Performance Metrics ---
        
        # Calculate actual solids recovery
        actual_solids_recovery = solids_out_kg_s / Ls
        
        # Calculate drying efficiency
        drying_efficiency = water_evap_kg_s / (inlet_stream.mass_flow_kg_s * MC_in_wet)
        
        # Calculate thermal efficiency
        Q_sensible = Ls * get_cp_solid(final_solids_temp_K) * (final_solids_temp_K - inlet_stream.temperature_K)
        Q_latent = water_evap_kg_s * get_latent_heat(373.15)
        Q_useful = Q_sensible + Q_latent
        thermal_efficiency = Q_useful / (total_heat_duty_kW * 1000)
        
        # Prepare performance metrics
        performance_metrics = {
            'solids_in_kg_s': Ls,
            'solids_out_kg_s': solids_out_kg_s,
            'water_in_kg_s': inlet_stream.mass_flow_kg_s - Ls,
            'water_out_kg_s': water_out_kg_s,
            'water_evap_kg_s': water_evap_kg_s,
            'total_dried_mass_kg_s': total_dried_mass_kg_s,
            'air_flow_rate_kg_s': air_flow_rate_kg_s,
            'exhaust_air_flow_rate_kg_s': total_exhaust_air_kg_s,
            'inlet_air_humidity': Y_in,
            'outlet_air_humidity': Y_out,
            'solids_recovery': actual_solids_recovery,
            'drying_efficiency': drying_efficiency,
            'thermal_efficiency': thermal_efficiency,
            'total_heat_duty_kW': total_heat_duty_kW,
            'total_fan_power_kW': total_fan_power_kW,
            'total_rotational_power_kW': total_rotational_power_kW,
            'num_dryers_operating': num_dryers
        }
        
        return {
            'solids_out': solids_out,
            'exhaust_gas_out': exhaust_gas_out,
            'hot_air_in': hot_air_in,
            'performance_metrics': performance_metrics,
            'warnings': warning_messages
        }
        
    except Exception as e:
        # Handle numerical errors
        error_msg = f"Simulation failed: {e}. Using simplified model."
        warnings.warn(error_msg)
        warning_messages.append(error_msg)
        
        # Implement fallback solution
        try:
            # Simple split of streams without detailed composition changes
            solids_fraction = inlet_stream.composition.get('solids', 0.40)  # Default to 40% if not specified
            Ls = inlet_stream.mass_flow_kg_s * solids_fraction  # Dry solids flow rate (kg/s)
            
            # Simplified mass balance
            solids_out_kg_s = Ls
            water_out_kg_s = Ls * 0.111  # 10% wet basis
            total_dried_mass_kg_s = solids_out_kg_s + water_out_kg_s
            water_evap_kg_s = inlet_stream.mass_flow_kg_s - total_dried_mass_kg_s
            
            # Create dried solids stream
            solids_out = Stream(
                stream_id=f"{inlet_stream.stream_id}_dried",
                location=f"{inlet_stream.location}_out",
                mass_flow_kg_s=total_dried_mass_kg_s,
                temperature_K=383.15,  # 110°C
                pressure_Pa=inlet_stream.pressure_Pa,
                composition={'solids': 0.9, 'water': 0.1},
                phase="solid",
                bulk_density_kg_m3=inlet_stream.bulk_density_kg_m3
            )
            
            # Create exhaust gas stream
            exhaust_gas_out = Stream(
                stream_id=f"{inlet_stream.stream_id}_exhaust",
                location=f"{inlet_stream.location}_exhaust",
                mass_flow_kg_s=water_evap_kg_s + 5.0,  # Simplified
                temperature_K=383.15,  # 110°C
                pressure_Pa=inlet_stream.pressure_Pa,
                composition={'dry_air': 0.5, 'water_vapor': 0.5},
                phase="gas",
                bulk_density_kg_m3=1.0
            )
            
            # Create hot air inlet stream
            hot_air_in = Stream(
                stream_id=f"{inlet_stream.stream_id}_hot_air",
                location=f"{inlet_stream.location}_hot_air_in",
                mass_flow_kg_s=5.0,  # Simplified
                temperature_K=523.15,  # 250°C
                pressure_Pa=inlet_stream.pressure_Pa,
                composition={'dry_air': 0.99, 'water_vapor': 0.01},
                phase="gas",
                bulk_density_kg_m3=0.7
            )
            
            performance_metrics = {
                'solids_in_kg_s': Ls,
                'solids_out_kg_s': solids_out_kg_s,
                'water_in_kg_s': inlet_stream.mass_flow_kg_s - Ls,
                'water_out_kg_s': water_out_kg_s,
                'water_evap_kg_s': water_evap_kg_s,
                'total_dried_mass_kg_s': total_dried_mass_kg_s,
                'air_flow_rate_kg_s': 5.0,
                'exhaust_air_flow_rate_kg_s': water_evap_kg_s + 5.0,
                'inlet_air_humidity': 0.01,
                'outlet_air_humidity': 0.5,
                'solids_recovery': 1.0,
                'drying_efficiency': 0.8,
                'thermal_efficiency': 0.7,
                'total_heat_duty_kW': equipment_specs.get('total_heat_duty_kW', 0.0),
                'total_fan_power_kW': equipment_specs.get('total_fan_power_kW', 0.0),
                'total_rotational_power_kW': equipment_specs.get('total_rotational_power_kW', 0.0),
                'num_dryers_operating': equipment_specs.get('num_dryers', 1)
            }
            
            return {
                'solids_out': solids_out,
                'exhaust_gas_out': exhaust_gas_out,
                'hot_air_in': hot_air_in,
                'performance_metrics': performance_metrics,
                'warnings': warning_messages
            }
            
        except Exception as fallback_error:
            # If even the fallback fails, return a minimal response
            error_msg = f"Fallback simulation also failed: {fallback_error}"
            warnings.warn(error_msg)
            warning_messages.append(error_msg)
            
            return {
                'solids_out': Stream(
                    stream_id=f"{inlet_stream.stream_id}_dried",
                    location=f"{inlet_stream.location}_out",
                    mass_flow_kg_s=inlet_stream.mass_flow_kg_s * 0.5,
                    temperature_K=383.15,
                    pressure_Pa=inlet_stream.pressure_Pa,
                    composition={'solids': 0.9, 'water': 0.1},
                    phase="solid",
                    bulk_density_kg_m3=inlet_stream.bulk_density_kg_m3
                ),
                'exhaust_gas_out': Stream(
                    stream_id=f"{inlet_stream.stream_id}_exhaust",
                    location=f"{inlet_stream.location}_exhaust",
                    mass_flow_kg_s=inlet_stream.mass_flow_kg_s * 0.5,
                    temperature_K=383.15,
                    pressure_Pa=inlet_stream.pressure_Pa,
                    composition={'dry_air': 0.5, 'water_vapor': 0.5},
                    phase="gas",
                    bulk_density_kg_m3=1.0
                ),
                'hot_air_in': Stream(
                    stream_id=f"{inlet_stream.stream_id}_hot_air",
                    location=f"{inlet_stream.location}_hot_air_in",
                    mass_flow_kg_s=5.0,
                    temperature_K=523.15,
                    pressure_Pa=inlet_stream.pressure_Pa,
                    composition={'dry_air': 0.99, 'water_vapor': 0.01},
                    phase="gas",
                    bulk_density_kg_m3=0.7
                ),
                'performance_metrics': {'error': str(e)},
                'warnings': warning_messages
            }

# Test case
if __name__ == "__main__":
    # Create a test inlet stream
    inlet_stream = Stream(
        stream_id="wet_stover_01",
        location="dryer_inlet",
        mass_flow_kg_s=10.0,  # 10 kg/s of wet stover
        temperature_K=298.15,  # 25°C
        pressure_Pa=101325,  # Atmospheric pressure
        composition={"solids": 0.40, "water": 0.60},  # 40% solids, 60% water
        phase="mixed",
        bulk_density_kg_m3=500.0  # Assumed bulk density
    )
    
    # Create a test configuration
    test_config = RotaryDryerConfig(
        MC_in_wet=0.60,  # 60% initial moisture
        MC_out_wet=0.10,  # 10% final moisture
        T_s_in=298.15,  # 25°C inlet solids
        T_g_in=523.15,  # 250°C inlet air
        T_g_out=383.15,  # 110°C outlet air
        Y_in=0.01,  # Inlet air humidity
        L_D_ratio=9.0,  # Length-to-diameter ratio
        v_air=2.0,  # Air velocity
        heat_loss_factor=0.15,  # Heat loss factor
        k_ref=0.18 / 3600,  # Reference drying rate constant
        T_ref=333.15,  # Reference temperature (60°C)
        Ea=11.09 * 4184,  # Activation energy
        Xe=0.0,  # Equilibrium moisture
        slope_deg=2.0,  # Slope
        rotation_rpm=4.0,  # Rotation speed
        d_p_microns=5000.0,  # Particle size
        delta_p_Pa=2000.0,  # Pressure drop
        L_max=100.0,  # Maximum dryer length
        max_practical_length_m=100.0,  # Maximum practical dryer length
        min_dryer_diameter_m=2.0,  # Minimum practical dryer diameter
        min_dryer_length_m=10.0  # Minimum practical dryer length
    )
    
    # Test system design
    print("Rotary Dryer System Design Results:")
    print("=" * 50)
    
    system_result = design_dryer_system(inlet_stream, test_config, max_solids_per_dryer_kg_s=0.5, k_factor=1.0)
    
    # Print system specifications
    print("\nSystem Specifications:")
    sys_specs = system_result['system_specs']
    print(f"  System Type: {sys_specs['system_type']}")
    print(f"  Number of Dryers: {sys_specs['num_dryers']}")
    print(f"  Total Solids Capacity: {sys_specs['total_solids_capacity_kg_s']:.2f} kg/s")
    print(f"  Solids Capacity per Dryer: {sys_specs['solids_capacity_per_dryer_kg_s']:.2f} kg/s")
    print(f"  Total Heat Duty: {sys_specs['total_heat_duty_kW']:.2f} kW")
    print(f"  Total Fan Power: {sys_specs['total_fan_power_kW']:.2f} kW")
    print(f"  Total Rotational Power: {sys_specs['total_rotational_power_kW']:.2f} kW")
    
    # Print individual dryer specifications
    print("\nIndividual Dryer Specifications:")
    for i, dryer in enumerate(system_result['dryer_specs']):
        print(f"\n  Dryer {i+1} ({dryer['unit_id']}):")
        print(f"    Diameter: {dryer['dimensions']['diameter_m']:.2f} m")
        print(f"    Length: {dryer['dimensions']['length_m']:.2f} m")
        print(f"    L/D Ratio: {dryer['dimensions']['L_D_ratio']:.2f}")
        print(f"    Heat Duty: {dryer['performance']['total_heat_duty_kW']:.2f} kW")
        print(f"    Final Moisture Content: {dryer['performance']['final_moisture_content_dry_basis']:.4f} (dry basis)")
    
    # Print system warnings
    if system_result['warnings']:
        print("\nSystem Warnings:")
        for warning in system_result['warnings']:
            print(f"  - {warning}")
    else:
        print("\nNo system warnings generated.")
    
    # Test simulation
    print("\n" + "=" * 50)
    print("Rotary Dryer System Simulation Results:")
    print("=" * 50)
    
    simulation_result = simulate_rotary_dryer_system(inlet_stream, system_result['system_specs'])
    
    # Print dried solids stream
    print("\nDried Solids Stream:")
    solids_out = simulation_result['solids_out']
    print(f"  Stream ID: {solids_out.stream_id}")
    print(f"  Mass Flow: {solids_out.mass_flow_kg_s:.2f} kg/s")
    print(f"  Temperature: {solids_out.temperature_K:.2f} K ({solids_out.temperature_K - 273.15:.2f}°C)")
    print(f"  Composition:")
    for component, fraction in solids_out.composition.items():
        print(f"    {component}: {fraction:.4f} ({fraction * solids_out.mass_flow_kg_s:.2f} kg/s)")
    
    # Print exhaust gas stream
    print("\nExhaust Gas Stream:")
    exhaust_gas_out = simulation_result['exhaust_gas_out']
    print(f"  Stream ID: {exhaust_gas_out.stream_id}")
    print(f"  Mass Flow: {exhaust_gas_out.mass_flow_kg_s:.2f} kg/s")
    print(f"  Temperature: {exhaust_gas_out.temperature_K:.2f} K ({exhaust_gas_out.temperature_K - 273.15:.2f}°C)")
    print(f"  Composition:")
    for component, fraction in exhaust_gas_out.composition.items():
        print(f"    {component}: {fraction:.4f} ({fraction * exhaust_gas_out.mass_flow_kg_s:.2f} kg/s)")
    
    # Print hot air inlet stream
    print("\nHot Air Inlet Stream:")
    hot_air_in = simulation_result['hot_air_in']
    print(f"  Stream ID: {hot_air_in.stream_id}")
    print(f"  Mass Flow: {hot_air_in.mass_flow_kg_s:.2f} kg/s")
    print(f"  Temperature: {hot_air_in.temperature_K:.2f} K ({hot_air_in.temperature_K - 273.15:.2f}°C)")
    print(f"  Composition:")
    for component, fraction in hot_air_in.composition.items():
        print(f"    {component}: {fraction:.4f} ({fraction * hot_air_in.mass_flow_kg_s:.2f} kg/s)")
    
    # Print performance metrics
    print("\nPerformance Metrics:")
    metrics = simulation_result['performance_metrics']
    print(f"  Solids In: {metrics['solids_in_kg_s']:.2f} kg/s")
    print(f"  Solids Out: {metrics['solids_out_kg_s']:.2f} kg/s")
    print(f"  Water In: {metrics['water_in_kg_s']:.2f} kg/s")
    print(f"  Water Out (in solids): {metrics['water_out_kg_s']:.2f} kg/s")
    print(f"  Water Evaporated: {metrics['water_evap_kg_s']:.2f} kg/s")
    print(f"  Air Flow Rate: {metrics['air_flow_rate_kg_s']:.2f} kg/s")
    print(f"  Exhaust Air Flow Rate: {metrics['exhaust_air_flow_rate_kg_s']:.2f} kg/s")
    print(f"  Inlet Air Humidity: {metrics['inlet_air_humidity']:.4f} kg H₂O / kg dry air")
    print(f"  Outlet Air Humidity: {metrics['outlet_air_humidity']:.4f} kg H₂O / kg dry air")
    print(f"  Solids Recovery: {metrics['solids_recovery']:.2%}")
    print(f"  Drying Efficiency: {metrics['drying_efficiency']:.2%}")
    print(f"  Thermal Efficiency: {metrics['thermal_efficiency']:.2%}")
    print(f"  Total Heat Duty: {metrics['total_heat_duty_kW']:.2f} kW")
    print(f"  Total Fan Power: {metrics['total_fan_power_kW']:.2f} kW")
    print(f"  Total Rotational Power: {metrics['total_rotational_power_kW']:.2f} kW")
    print(f"  Number of Dryers Operating: {metrics['num_dryers_operating']}")
    
    # Print warnings
    if simulation_result['warnings']:
        print("\nWarnings:")
        for warning in simulation_result['warnings']:
            print(f"  - {warning}")
    else:
        print("\nNo warnings generated.")
    
    # Verify mass balance
    total_input_mass = inlet_stream.mass_flow_kg_s + hot_air_in.mass_flow_kg_s
    total_output_mass = solids_out.mass_flow_kg_s + exhaust_gas_out.mass_flow_kg_s
    mass_balance_error = abs(total_input_mass - total_output_mass) / total_input_mass * 100
    
    print(f"\nMass Balance Check:")
    print(f"  Total Input Mass Flow: {total_input_mass:.4f} kg/s")
    print(f"  Total Output Mass Flow: {total_output_mass:.4f} kg/s")
    print(f"  Mass Balance Error: {mass_balance_error:.2f}%")
    
    if mass_balance_error < 0.01:
        print("  Mass balance is maintained.")
    else:
        print("  Warning: Mass balance is not maintained.")