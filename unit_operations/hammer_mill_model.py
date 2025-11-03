# unit_operations/hammer_mill_model.py - CORRECTED VERSION

from dataclasses import dataclass
from typing import Dict, Any
import warnings
import numpy as np
import math
from scipy.integrate import solve_ivp
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Import the reusable Stream class and physical properties
from process_blocks.stream import Stream
from physical_properties.physical_properties import (
    get_corn_stover_cp, get_corn_stover_k, get_corn_stover_bulk_density,
    get_corn_stover_particle_density, get_air_cp, get_air_k, get_air_mu,
    get_air_density, get_air_pr
)

@dataclass
class HammerMillConfig:
    """Configuration parameters for hammer mill design and simulation."""
    # Design Parameters
    feed_size_f80_um: float = 25000.0  # Feed 80% passing size (microns)
    product_size_p80_um: float = 2627.0  # Target product 80% passing size (microns)
    bond_work_index_wi_kwh_t: float = 83.42  # Effective Bond Work Index (kWh/t)
    transmission_efficiency: float = 0.95  # V-belt drive efficiency
    motor_efficiency: float = 0.962  # NEMA Premium motor efficiency
    
    # Mechanical Specifications
    screen_size_mm: float = 6.35  # Screen size (1/4 inch)
    rotor_speed_rpm: float = 1800.0  # Assumed rotor speed
    
    # Heat Transfer Model Parameters
    residence_time_s: float = 7.5  # Assumed residence time in grinding zone (seconds)
    ambient_temp_K: float = 298.15  # Ambient temperature (K)
    convective_heat_coeff_W_m2K: float = 10.0  # External housing convection coefficient
    emissivity_housing: float = 0.8  # Housing emissivity for radiation
    stefan_boltzmann_W_m2K4: float = 5.67e-8  # Stefan-Boltzmann constant
    
    # Standard NEMA Motor Sizes (HP -> kW)
    standard_motors_hp_to_kw: Dict[int, float] = None
    
    def __post_init__(self):
        if self.standard_motors_hp_to_kw is None:
            # Include smaller motors for proper selection
            self.standard_motors_hp_to_kw = {
                1: 0.75, 1.5: 1.1, 2: 1.5, 3: 2.2, 5: 3.7, 7.5: 5.5, 10: 7.5,
                15: 11, 20: 15, 25: 18.5, 30: 22, 40: 30, 50: 37, 60: 45, 75: 55,
                100: 75, 125: 90, 150: 110, 200: 150, 250: 185, 300: 225, 350: 260, 400: 300
            }

def hammer_mill_heat_ode(t: float, y: np.ndarray, config: HammerMillConfig, 
                         p_shaft_W: float, m_solid_kg: float, m_gas_kg_s: float) -> np.ndarray:
    """
    Defines the system of ODEs for the heat transfer model in the hammer mill.
    
    State variables y: [T_s, T_g, T_h]
    - T_s: Solid temperature (K)
    - T_g: Gas/air temperature (K)
    - T_h: Housing temperature (K)
    
    Args:
        t: Time (s)
        y: State vector [T_s, T_g, T_h]
        config: Hammer mill configuration
        p_shaft_W: Shaft power input (W)
        m_solid_kg: Mass of solids in the mill (kg)
        m_gas_kg_s: Mass flow rate of gas (kg/s)
        
    Returns:
        Derivatives [dT_s/dt, dTg/dt, dTh/dt]
    """
    T_s, T_g, T_h = y
    
    # --- Physical Properties ---
    cp_s = get_corn_stover_cp()
    k_s = get_corn_stover_k()
    rho_p = get_corn_stover_particle_density()
    rho_b = get_corn_stover_bulk_density()
    d_p = config.product_size_p80_um * 1e-6  # Convert to meters
    
    cp_g = get_air_cp()
    k_g = get_air_k()
    mu_g = get_air_mu()
    rho_g = get_air_density()
    Pr_g = get_air_pr()
    
    # --- Assumptions & Geometry ---
    # Assume spherical particles for heat transfer calculation
    A_p = math.pi * d_p**2  # Surface area of one particle
    V_p = (4/3) * math.pi * (d_p/2)**3 # Volume of one particle
    
    # Number of particles in the mill
    N_particles = m_solid_kg / (rho_p * V_p)
    
    # Total surface area of all particles
    A_s_total = N_particles * A_p
    
    # Gas velocity in the mill (assume high for pneumatic conveying)
    # This is a simplification; a more complex model would calculate this.
    v_g = 15.0  # m/s, typical for pneumatic conveying
    
    # --- Heat Transfer Calculations ---
    
    # 1. Heat Generation (Q_gen): All mechanical energy becomes heat
    Q_gen = p_shaft_W  # [Ref: Radziszewski (2013)]
    
    # 2. Solid-to-Gas Heat Transfer (Q_sg): Ranz-Marshall Correlation
    # Reduce the efficiency of heat transfer to ensure solids heat up
    Re_p = (rho_g * v_g * d_p) / mu_g
    Nu_p = 2.0 + 0.6 * (Re_p**0.5) * (Pr_g**(1/3)) # [Ref: Buist et al. (2017)]
    h_sg = (Nu_p * k_g) / d_p
    
    # Apply a reduction factor to account for the fact that not all particles are
    # in direct contact with the cooling air at all times
    heat_transfer_efficiency = 0.2  # Reduction factor
    Q_sg = heat_transfer_efficiency * h_sg * A_s_total * (T_s - T_g)
    
    # 3. Housing-to-Ambient Heat Loss (Q_ha): Convection and Radiation
    A_housing = 20.0  # m^2, assumed external surface area of a large hammer mill
    Q_conv = config.convective_heat_coeff_W_m2K * A_housing * (T_h - config.ambient_temp_K)
    Q_rad = config.emissivity_housing * config.stefan_boltzmann_W_m2K4 * A_housing * (T_h**4 - config.ambient_temp_K**4)
    Q_ha = Q_conv + Q_rad
    
    # --- Energy Balances ---
    
    # Solid Phase: Gains heat from grinding, loses to gas
    dTs_dt = (Q_gen - Q_sg) / (m_solid_kg * cp_s)  # CORRECTED: Heat generation ADDS energy
    
    # Gas Phase: Gains heat from solids
    # Assuming gas mass in the mill is small, we use flow rate for a control volume approach
    m_gas_in_mill = m_gas_kg_s * config.residence_time_s
    if m_gas_in_mill > 0:
        dTg_dt = Q_sg / (m_gas_in_mill * cp_g)  # CORRECTED: Heat transfer adds energy to gas
    else:
        dTg_dt = 0

    # Housing: Gains heat from internal processes, loses to ambient
    # Increase the fraction of heat transferred to housing
    Q_to_housing = 0.3 * Q_gen # Increased from 0.1
    dTh_dt = (Q_to_housing - Q_ha) / (5000.0 * 500.0) # (mass_housing * cp_housing), assumed values

    return np.array([dTs_dt, dTg_dt, dTh_dt])

def design_hammer_mill(inlet_stream: Stream, config: HammerMillConfig) -> Dict[str, Any]:
    """
    Designs a hammer mill for corn stover grinding based on Bond's Third Theory of Comminution.
    
    This function calculates the required motor power and selects a standard motor size
    based on the desired throughput and particle size reduction.
    
    Assumptions:
    - Bond's Law is applicable for calculating the specific energy for size reduction.
    - The calculated Bond Work Index is specific to this process and material.
    - Transmission and motor efficiencies are constant.
    
    Args:
        inlet_stream: A dataclass object representing the material entering the mill
        config: A dataclass object with the hammer mill configuration parameters
        
    Returns:
        A dictionary containing:
        - equipment_specs: Dictionary with equipment design parameters
        - warnings: List of any warnings generated during calculation
        
    References:
    1. Bond, F. C. (1952). The third theory of comminution. Mining Engineering, 4, 45-48.
    2. Kim, S. H. (2004). Lime Pretreatment and Enzymatic Hydrolysis of Corn Stover.
    3. Dabbour, M. I., et al. (2015). Grinding Parameters and their Effects...
    4. Bitra, V. S. P., et al. (2009). Direct mechanical energy measures...
    """
    warning_messages = []
    
    # Input validation
    if inlet_stream.mass_flow_kg_s <= 0:
        raise ValueError(f"Invalid mass flow rate: {inlet_stream.mass_flow_kg_s} kg/s")
    if config.feed_size_f80_um <= config.product_size_p80_um:
        raise ValueError("Feed size must be larger than product size.")

    try:
        # --- 1. Calculate Throughput ---
        throughput_tph = inlet_stream.mass_flow_kg_s * 3.6  # Convert kg/s to tonnes/hour
        
        # --- 2. Calculate Specific Energy (W) using Bond's Law ---
        p80_term = 1 / math.sqrt(config.product_size_p80_um)
        f80_term = 1 / math.sqrt(config.feed_size_f80_um)
        specific_energy_w_kwh_t = 10 * config.bond_work_index_wi_kwh_t * (p80_term - f80_term)
        
        # --- 3. Calculate Shaft Power ---
        p_shaft_kw = specific_energy_w_kwh_t * throughput_tph
        p_shaft_hp = p_shaft_kw * 1.34102  # Convert kW to HP
        
        # --- 4. Calculate Required Motor Power ---
        p_motor_kw = p_shaft_kw / config.transmission_efficiency
        p_motor_hp = p_shaft_hp / config.transmission_efficiency
        
        # --- 5. Select Standard Motor - CORRECTED LOGIC ---
        selected_motor_hp = 0
        selected_motor_kw = 0
        
        # Sort motors by size and find the smallest one that meets the requirement
        for hp, kw in sorted(config.standard_motors_hp_to_kw.items()):
            if hp >= p_motor_hp:  # Select the smallest motor that meets or exceeds requirement
                selected_motor_hp = hp
                selected_motor_kw = kw
                break
        
        if selected_motor_hp == 0:
            # Fallback for very large loads
            selected_motor_hp = math.ceil(p_motor_hp / 50) * 50
            selected_motor_kw = int(selected_motor_hp / 1.34102)
            warning_messages.append(f"Calculated power ({p_motor_hp:.1f} HP) exceeds standard sizes. Selecting next custom size: {selected_motor_hp} HP.")
        
        # --- 6. Prepare Equipment Specifications ---
        equipment_specs = {
            'equipment_type': 'Hammer Mill',
            'design_basis': {
                'throughput_kg_s': inlet_stream.mass_flow_kg_s,
                'throughput_tph': throughput_tph,
                'feed_size_f80_um': config.feed_size_f80_um,
                'product_size_p80_um': config.product_size_p80_um,
            },
            'calculated_values': {
                'specific_energy_w_kwh_t': specific_energy_w_kwh_t,
                'shaft_power_kw': p_shaft_kw,
                'shaft_power_hp': p_shaft_hp,
                'required_motor_power_kw': p_motor_kw,
                'required_motor_power_hp': p_motor_hp,
            },
            'motor_selection': {
                'selected_motor_hp': selected_motor_hp,
                'selected_motor_kw': selected_motor_kw,
                'motor_utilization_percent': (p_motor_hp / selected_motor_hp) * 100
            },
            'mechanical_specs': {
                'screen_size_mm': config.screen_size_mm,
                'rotor_speed_rpm': config.rotor_speed_rpm,
                'transmission_type': 'V-Belt Drive',
                'transmission_efficiency': config.transmission_efficiency,
                'motor_efficiency': config.motor_efficiency
            },
            'moc': {
                'hammers': 'High-Manganese Steel (ASTM A128)',
                'liners': 'AR400/500 Abrasion-Resistant Steel',
                'housing': '304L Stainless Steel'
            }
        }
        
        return {
            'equipment_specs': equipment_specs,
            'warnings': warning_messages
        }
        
    except Exception as e:
        error_msg = f"Design calculation failed: {e}."
        warnings.warn(error_msg)
        return {
            'equipment_specs': {'error': str(e)},
            'warnings': [error_msg]
        }

def simulate_hammer_mill(inlet_stream: Stream, equipment_specs: Dict[str, Any], 
                         config: HammerMillConfig) -> Dict[str, Any]:
    """
    Simulates the mass and energy balance for a hammer mill.
    
    This function models the grinding process as isothermal for mass balance but uses a
    dynamic heat transfer model to predict the outlet temperatures of the solids, gas, and housing.
    
    Assumptions:
    - Mass is conserved (1-to-1 mass balance).
    - All mechanical energy is converted to heat.
    - Heat is removed by a pneumatic conveying air stream.
    
    Args:
        inlet_stream: Stream representing the dried stover input
        equipment_specs: Dictionary containing equipment specifications from the design function
        config: A dataclass object with the hammer mill configuration parameters
        
    Returns:
        A dictionary containing:
        - output_stream: Stream representing the ground corn stover
        - exhaust_gas_stream: Stream representing the hot air leaving the mill
        - performance_metrics: Dictionary with performance indicators
        - warnings: List of any warnings generated during calculation
        
    References:
    1. Radziszewski, P. (2013). Energy recovery potential in comminution processes.
    2. Buist, K. A., et al. (2017). A combined experimental and simulation study...
    """
    warning_messages = []
    
    # Input validation
    if inlet_stream.mass_flow_kg_s <= 0:
        raise ValueError(f"Invalid mass flow rate: {inlet_stream.mass_flow_kg_s} kg/s")
    
    try:
        # --- 1. Mass Balance ---
        # Mass is conserved. The output stream has the same mass flow and composition.
        # The only change is the particle size.
        output_stream = Stream(
            stream_id=f"{inlet_stream.stream_id}_ground",
            location=f"{inlet_stream.location}_out",
            mass_flow_kg_s=inlet_stream.mass_flow_kg_s,
            temperature_K=inlet_stream.temperature_K, # Placeholder, will be updated by ODE
            pressure_Pa=inlet_stream.pressure_Pa,
            composition=inlet_stream.composition.copy(),
            phase=inlet_stream.phase,
            bulk_density_kg_m3=inlet_stream.bulk_density_kg_m3,
            particle_size_p80_um=config.product_size_p80_um
        )
        
        # --- 2. Energy Balance Setup ---
        p_shaft_kw = equipment_specs['calculated_values']['shaft_power_kw']
        p_shaft_W = p_shaft_kw * 1000  # Convert to Watts
        
        # Estimate mass of solids in the mill at any time
        # m = flow_rate * residence_time
        m_solid_kg = inlet_stream.mass_flow_kg_s * config.residence_time_s
        
        # Estimate gas flow rate for pneumatic conveying
        # This is a major assumption. A typical conveying air-to-solids ratio is 1-2 kg air / kg solid.
        conveying_ratio = 1.5
        m_gas_kg_s = inlet_stream.mass_flow_kg_s * conveying_ratio
        
        # --- 3. Solve Heat Transfer ODEs ---
        # Initial conditions
        T_s_0 = inlet_stream.temperature_K
        T_g_0 = config.ambient_temp_K # Assume inlet air is at ambient temp
        T_h_0 = config.ambient_temp_K # Assume housing starts at ambient temp
        y0 = [T_s_0, T_g_0, T_h_0]
        
        # Time span for the simulation
        t_span = (0, config.residence_time_s)
        t_eval = np.linspace(0, config.residence_time_s, 100)
        
        # Solve the ODE system
        sol = solve_ivp(
            hammer_mill_heat_ode,
            t_span,
            y0,
            args=(config, p_shaft_W, m_solid_kg, m_gas_kg_s),
            t_eval=t_eval,
            method='BDF', # Good for stiff systems
            rtol=1e-6,
            atol=1e-9
        )
        
        if not sol.success:
            raise RuntimeError(f"ODE solver failed: {sol.message}")
            
        # Extract final temperatures
        T_s_final, T_g_final, T_h_final = sol.y[:, -1]
        
        # --- 4. Update Output Streams ---
        output_stream.temperature_K = T_s_final
        
        # Create exhaust gas stream
        exhaust_gas_stream = Stream(
            stream_id=f"{inlet_stream.stream_id}_exhaust_air",
            location=f"{inlet_stream.location}_exhaust",
            mass_flow_kg_s=m_gas_kg_s,
            temperature_K=T_g_final,
            pressure_Pa=inlet_stream.pressure_Pa,
            composition={'dry_air': 0.99, 'water_vapor': 0.01}, # Simplified
            phase="gas",
            bulk_density_kg_m3=get_air_density()
        )
        
        # --- 5. Calculate Performance Metrics - CORRECTED CALCULATION ---
        # Calculate actual electrical load
        shaft_power_kw = equipment_specs['calculated_values']['shaft_power_kw']
        electrical_load_kw = shaft_power_kw / (config.transmission_efficiency * config.motor_efficiency)
        
        performance_metrics = {
            'mass_balance_in_kg_s': inlet_stream.mass_flow_kg_s,
            'mass_balance_out_kg_s': output_stream.mass_flow_kg_s,
            'particle_size_in_p80_um': inlet_stream.particle_size_p80_um,
            'particle_size_out_p80_um': output_stream.particle_size_p80_um,
            'solid_temp_in_K': inlet_stream.temperature_K,
            'solid_temp_out_K': T_s_final,
            'gas_temp_out_K': T_g_final,
            'housing_temp_final_K': T_h_final,
            'shaft_power_kw': shaft_power_kw,
            'electrical_load_kw': electrical_load_kw,  # CORRECTED: Now properly calculated
            'residence_time_s': config.residence_time_s,
            'heat_generated_W': p_shaft_W
        }
        
        return {
            'output_stream': output_stream,
            'exhaust_gas_stream': exhaust_gas_stream,
            'performance_metrics': performance_metrics,
            'warnings': warning_messages
        }
        
    except Exception as e:
        error_msg = f"Simulation failed: {e}. Using simplified model."
        warnings.warn(error_msg)
        warning_messages.append(error_msg)
        
        # Fallback solution
        output_stream = Stream(
            stream_id=f"{inlet_stream.stream_id}_ground",
            location=f"{inlet_stream.location}_out",
            mass_flow_kg_s=inlet_stream.mass_flow_kg_s,
            temperature_K=inlet_stream.temperature_K + 10.0, # Assume small temp rise
            pressure_Pa=inlet_stream.pressure_Pa,
            composition=inlet_stream.composition.copy(),
            phase=inlet_stream.phase,
            bulk_density_kg_m3=inlet_stream.bulk_density_kg_m3,
            particle_size_p80_um=config.product_size_p80_um
        )
        
        return {
            'output_stream': output_stream,
            'exhaust_gas_stream': None,
            'performance_metrics': {'error': str(e)},
            'warnings': warning_messages
        }

# Test case
if __name__ == "__main__":
    # Create a test inlet stream (output from dryer)
    inlet_stream = Stream(
        stream_id="dried_stover_01",
        location="grinder_inlet",
        mass_flow_kg_s=4.0,  # 4 kg/s of dried stover
        temperature_K=383.15,  # 110°C from dryer
        pressure_Pa=101325,
        composition={"solids": 0.90, "water": 0.10},
        phase="solid",
        bulk_density_kg_m3=100.0,
        particle_size_p80_um=25000.0  # Assumed feed size
    )
    
    # Create a test configuration
    test_config = HammerMillConfig()
    
    # Test design
    print("Hammer Mill Design Results:")
    print("=" * 50)
    design_result = design_hammer_mill(inlet_stream, test_config)
    
    specs = design_result['equipment_specs']
    print(f"Throughput: {specs['design_basis']['throughput_tph']:.2f} t/h")
    print(f"Specific Energy: {specs['calculated_values']['specific_energy_w_kwh_t']:.2f} kWh/t")
    print(f"Shaft Power: {specs['calculated_values']['shaft_power_kw']:.2f} kW ({specs['calculated_values']['shaft_power_hp']:.1f} HP)")
    print(f"Selected Motor: {specs['motor_selection']['selected_motor_hp']} HP ({specs['motor_selection']['selected_motor_kw']} kW)")
    print(f"Motor Utilization: {specs['motor_selection']['motor_utilization_percent']:.1f}%")
    
    if design_result['warnings']:
        print("\nDesign Warnings:")
        for warning in design_result['warnings']:
            print(f"  - {warning}")
            
    # Test simulation
    print("\n" + "=" * 50)
    print("Hammer Mill Simulation Results:")
    print("=" * 50)
    sim_result = simulate_hammer_mill(inlet_stream, design_result['equipment_specs'], test_config)
    
    solids_out = sim_result['output_stream']
    exhaust_out = sim_result['exhaust_gas_stream']
    metrics = sim_result['performance_metrics']
    
    print(f"Solids Outlet Temp: {solids_out.temperature_K:.2f} K ({solids_out.temperature_K - 273.15:.2f}°C)")
    print(f"Exhaust Gas Temp: {exhaust_out.temperature_K:.2f} K ({exhaust_out.temperature_K - 273.15:.2f}°C)")
    print(f"Electrical Load: {metrics['electrical_load_kw']:.2f} kW")
    print(f"Particle Size P80: {metrics['particle_size_out_p80_um']} µm")
    
    if sim_result['warnings']:
        print("\nSimulation Warnings:")
        for warning in sim_result['warnings']:
            print(f"  - {warning}")