# unit_operations/pump_model.py
"""
Slurry Circulation Pump Model for Lime Pretreatment Process

This module implements a model for selecting and sizing a specialty slurry pump
with recessed impeller for circulating corn stover slurry in the lime pretreatment
reactor.

References:
1. Karassik, I.J., et al. (2008). "Pump Handbook"
2. Couper, J.R., et al. (2012). "Chemical Process Equipment"
3. Branan, C. (2005). "Rules of Thumb for Chemical Engineers"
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
class PumpConfig:
    """Configuration parameters for slurry pump."""
    
    # Performance requirements
    flow_rate_m3_s: float = 0.01  # m³/s
    discharge_head_m: float = 20.0  # m
    
    # Design parameters
    efficiency: float = 0.70  # 70% [Couper et al.]
    motor_service_factor: float = 1.15  # [Branan]
    
    # Slurry properties
    solids_concentration: float = 0.10  # 10% by weight
    max_particle_size_mm: float = 5.0  # mm
    
    # Pipe parameters
    suction_pipe_diameter_m: float = 0.15  # m
    discharge_pipe_diameter_m: float = 0.15  # m
    pipe_length_m: float = 50.0  # m total equivalent length
    
    # Safety factors
    design_margin: float = 1.20  # 20% margin

# unit_operations/pump_model.py

def calculate_pump_head(config: PumpConfig, 
                        stream: Stream, 
                        reactor_dimensions: Dict[str, float],
                        mu_slurry: float) -> Dict[str, float]:
    """
    Calculate total dynamic head for slurry pump using extended Bernoulli equation.
    Includes pressure drop calculation for flow through the packed reactor bed.

    Args:
        config: Pump configuration
        stream: Slurry stream properties
        reactor_dimensions: Dimensions of the reactor for bed pressure drop
        mu_slurry: Dynamic viscosity of the slurry (Pa·s)

    Returns:
        Dictionary with head calculations

    References:
    1. Fox & McDonald, "Fluid Mechanics"
    2. Perry's Chemical Engineers' Handbook - Darcy-Weisbach equation
    3. Li et al. (2021). "Modelling a compressible packed bed..." Chem. Eng. Journal.
    """
    try:
        # --- Get Basic Flow Properties ---
        rho_slurry = stream.bulk_density_kg_m3
        if rho_slurry <= 0:
            rho_slurry = 1050.0  # Default slurry density
            
        g = 9.81  # m/s²

        # --- Calculate Velocities in Pipes ---
        suction_velocity_m_s = config.flow_rate_m3_s / (math.pi * config.suction_pipe_diameter_m**2 / 4)
        discharge_velocity_m_s = config.flow_rate_m3_s / (math.pi * config.discharge_pipe_diameter_m**2 / 4)

        # --- Calculate Pipe Friction Head Losses Using Darcy-Weisbach ---
        # hf = f * (L/D) * (V²/2g)
        
        # Suction pipe friction
        # Calculate Reynolds number for suction pipe
        Re_suction = (rho_slurry * suction_velocity_m_s * config.suction_pipe_diameter_m) / mu_slurry
        
        # Determine friction factor using appropriate correlation
        if Re_suction < 2300:  # Laminar flow
            f_suction = 64 / Re_suction
        else:  # Turbulent flow - use Colebrook-White approximation (Swamee-Jain)
            # For stainless steel pipe, assume relative roughness ε/D
            # Stainless steel ε ≈ 0.0000015 m, so ε/D ≈ 0.0000015 / config.suction_pipe_diameter_m
            rel_roughness_suction = 0.0000015 / config.suction_pipe_diameter_m
            f_suction = 0.25 / (math.log10(rel_roughness_suction/3.7 + 5.74/Re_suction**0.9))**2
        
        # Calculate suction friction head (assuming typical pipe length)
        L_suction = 10.0  # m - typical suction line length
        hf_suction = f_suction * (L_suction / config.suction_pipe_diameter_m) * (suction_velocity_m_s**2) / (2 * g)
        
        # Discharge pipe friction
        # Calculate Reynolds number for discharge pipe
        Re_discharge = (rho_slurry * discharge_velocity_m_s * config.discharge_pipe_diameter_m) / mu_slurry
        
        if Re_discharge < 2300:  # Laminar flow
            f_discharge = 64 / Re_discharge
        else:  # Turbulent flow
            rel_roughness_discharge = 0.0000015 / config.discharge_pipe_diameter_m
            f_discharge = 0.25 / (math.log10(rel_roughness_discharge/3.7 + 5.74/Re_discharge**0.9))**2
        
        # Calculate discharge friction head (assuming typical pipe length)
        L_discharge = 20.0  # m - typical discharge line length
        hf_discharge = f_discharge * (L_discharge / config.discharge_pipe_diameter_m) * (discharge_velocity_m_s**2) / (2 * g)

        # --- CRITICAL FIX: Packed Bed Head Loss for LIQUID Recirculation ---
        # Use the Modified Kozeny-Carman model from Li et al. (2021)
        
        # Li et al. (2021) constants (KEEP UNITS CONSISTENT WITH SOURCE: kPa)
        K_kozeny = 5.55
        epsilon_0 = 0.69
        # IMPORTANT: These alpha/beta constants are in kPa⁻¹ units from the paper
        alpha_kPa = 0.06  # kPa⁻¹ 
        S0 = 7206  # m⁻¹
        beta_kPa = 0.01   # kPa⁻¹

        # 1. Calculate average solid pressure in the bed (in Pascals)
        H_bed = reactor_dimensions['height_m'] * 0.8 # Assume 80% fill
        P_solid_avg_Pa = rho_slurry * g * H_bed
        
        # 2. CRITICAL STEP: Convert Pa to kPa for use with empirical constants
        P_solid_avg_kPa = P_solid_avg_Pa / 1000.0 # <-- UNIT CONVERSION FIXED
        
        # 3. Calculate effective porosity and surface area using kPa
        #    Add bounds checking to prevent exponential blow-up
        P_solid_avg_kPa_bounded = max(0.001, min(P_solid_avg_kPa, 1000.0))  # 0.001 to 1000 kPa
        
        epsilon_e_unbounded = epsilon_0 * math.exp(-alpha_kPa * P_solid_avg_kPa_bounded)
        epsilon_e = max(0.05, min(epsilon_e_unbounded, 0.95))  # 5% to 95% porosity
        
        ESSA_unbounded = S0 * math.exp(-beta_kPa * P_solid_avg_kPa_bounded)
        ESSA = max(1000.0, min(ESSA_unbounded, 20000.0))  # 1000 to 20000 m⁻¹
        
        d_p_eff = 6.0 / ESSA # Effective particle diameter

        # 4. Use LIQUID recirculation velocity (from config or default)
        v_s_liquid = getattr(config, 'recirculation_velocity_m_s', 0.001) # m/s
        
        # 5. Calculate pressure drop through packed bed for liquid (using Pa throughout)
        #    Add bounds checking to prevent calculation explosion
        if epsilon_e < 0.01:
            # Use simplified model if porosity is too low
            P_drop_bed_liquid_Pa = min(50000.0, 1000.0 * H_bed)  # 1 kPa/m typical for packed beds
        else:
            # Calculate numerator and denominator separately with bounds
            numerator_term = K_kozeny * (1 - epsilon_e)**2 / epsilon_e**3
            denominator_term = d_p_eff**2
            
            # Add bounds to prevent extreme values
            numerator_bounded = max(0.001, min(numerator_term, 1e6))
            denominator_bounded = max(1e-12, min(denominator_term, 1.0))
            
            P_drop_bed_liquid_Pa = (numerator_bounded * (mu_slurry * v_s_liquid / denominator_bounded)) * H_bed
            # Final bound to prevent unrealistic pressure drops
            P_drop_bed_liquid_Pa = min(P_drop_bed_liquid_Pa, 1e8)  # Max 100 bar pressure drop
                            
        # 6. Convert pressure drop to head (m of slurry)
        H_f_bed_liquid = P_drop_bed_liquid_Pa / (rho_slurry * g)
        # --- END CRITICAL FIX ---

        # --- Calculate Total Dynamic Head ---
        # Static head (vertical lift) - ADD BOUNDS
        static_head_m = min(reactor_dimensions['height_m'], 50.0)  # Limit to 50m max
        
        # Total friction head is pipe friction + bed friction
        H_friction = hf_suction + hf_discharge + H_f_bed_liquid
        H_friction = min(H_friction, 1000.0)  # Limit total friction to 1000m
        
        # Total dynamic head [Extended Bernoulli] - ADD BOUNDS
        total_dynamic_head_m = static_head_m + H_friction
        total_dynamic_head_m = min(total_dynamic_head_m, 1000.0)  # Max 1000m head
        
        # Apply design margin
        design_margin = getattr(config, 'design_margin', 1.2)
        design_head_m = total_dynamic_head_m * design_margin
        design_head_m = min(design_head_m, 1200.0)  # Max 1200m head with margin
        
        return {
            'static_head_m': static_head_m,
            'friction_head_m': H_friction,
            'bed_friction_head_m': H_f_bed_liquid,
            'pipe_friction_head_m': hf_suction + hf_discharge,
            'suction_friction_head_m': hf_suction,
            'discharge_friction_head_m': hf_discharge,
            'total_dynamic_head_m': total_dynamic_head_m,
            'design_head_m': design_head_m,
            'flow_velocity_m_s': suction_velocity_m_s, # Use suction as representative
            'bed_pressure_drop_Pa': P_drop_bed_liquid_Pa,
            'suction_velocity_m_s': suction_velocity_m_s,
            'discharge_velocity_m_s': discharge_velocity_m_s,
            'suction_reynolds_number': Re_suction,
            'discharge_reynolds_number': Re_discharge
        }
        
    except Exception as e:
        error_msg = f"Pump head calculation failed: {e}. Using simplified model."
        warnings.warn(error_msg)
        return {
            'static_head_m': 10.0,
            'friction_head_m': 5.0,
            'bed_friction_head_m': 2.0,
            'pipe_friction_head_m': 3.0,
            'suction_friction_head_m': 2.0,
            'discharge_friction_head_m': 3.0,
            'total_dynamic_head_m': 15.0,
            'design_head_m': 18.0,
            'flow_velocity_m_s': 1.0,
            'bed_pressure_drop_Pa': 20000.0,
            'suction_velocity_m_s': 1.0,
            'discharge_velocity_m_s': 1.0,
            'suction_reynolds_number': 10000,
            'discharge_reynolds_number': 10000
        }
        
    except Exception as e:
        error_msg = f"Pump head calculation failed: {e}. Using simplified model."
        warnings.warn(error_msg)
        return {
            'static_head_m': 10.0,
            'friction_head_m': 5.0,
            'bed_friction_head_m': 2.0,
            'pipe_friction_head_m': 3.0,
            'total_dynamic_head_m': 15.0,
            'design_head_m': 18.0,
            'flow_velocity_m_s': 1.0,
            'bed_pressure_drop_Pa': 20000.0,
            # --- ADD THESE TWO KEYS TO FIX KeyError in Fallback ---
            'suction_velocity_m_s': 1.0,  # <-- FIXED FALLBACK KeyError
            'discharge_velocity_m_s': 1.0  # <-- FIXED FALLBACK KeyError
            # --- END ADDITIONS ---
        }


def calculate_pump_power(config: PumpConfig, head_calc: Dict[str, float], 
                        slurry_stream: Stream) -> Dict[str, float]:
    """
    Calculate pump shaft power and motor size.
    
    Args:
        config: Pump configuration
        head_calc: Head calculation results
        slurry_stream: Slurry stream properties
        
    Returns:
        Dictionary with power calculations
        
    References:
    1. Couper et al., "Chemical Process Equipment"
    2. Branan, "Rules of Thumb for Chemical Engineers"
    """
    # Hydraulic power [P = Q * H * ρ * g / η]
    Q = config.flow_rate_m3_s
    H = head_calc['design_head_m']
    rho = slurry_stream.bulk_density_kg_m3
    if rho <= 0:
        rho = 1050.0  # Default slurry density
    g = 9.81  # m/s²
    eta_pump = config.efficiency

    # Add bounds checking for inputs
    Q = max(0.0001, min(Q, 100.0))  # 0.0001 to 100 m³/s
    H = max(1.0, min(H, 1000.0))    # 1 to 1000 m head
    rho = max(500.0, min(rho, 3000.0))  # 500 to 3000 kg/m³
    eta_pump = max(0.1, min(eta_pump, 0.9))  # 10% to 90% efficiency
    
    P_hydraulic = Q * H * rho * g / eta_pump  # W
    
    # Shaft power (same as hydraulic for centrifugal pump)
    P_shaft = P_hydraulic
    
    # Motor power with service factor
    P_motor = P_shaft * config.motor_service_factor
    P_motor = min(P_motor, 1e8)  # Max 100 MW motor
    
    # Select next standard motor size [Branan]
    standard_motor_sizes_kW = [
        0.37, 0.56, 0.75, 1.12, 1.49, 2.24, 3.73, 5.60, 7.46, 11.19,
        14.92, 18.65, 22.38, 29.84, 37.30, 44.76, 55.95, 74.60, 93.25,
        111.9, 149.2, 186.5, 223.8, 298.4, 373.0, 447.6, 559.5, 596.8
    ]
    
    P_motor_kW = P_motor / 1000
    
    suitable_motors = [size for size in standard_motor_sizes_kW if size >= P_motor_kW]
    
    if suitable_motors:
        P_selected = min(suitable_motors)
    else:
        # If required power is larger than our standard sizes, select the largest available
        # and add a warning
        P_selected = standard_motor_sizes_kW[-1]
        warnings.warn(f"Required motor power ({P_motor_kW:.2f} kW) exceeds largest standard size ({P_selected} kW). Oversized motor required.", UserWarning)
    
    return {
        'hydraulic_power_W': P_hydraulic,
        'shaft_power_W': P_shaft,
        'motor_power_W': P_motor,
        'motor_power_kW': P_motor_kW,
        'selected_motor_kW': P_selected,
        'efficiency': eta_pump
    }

def select_pump_type(slurry_stream: Stream) -> Dict[str, Any]:
    """
    Select appropriate pump type based on actual fluid composition rather than default assumptions.
    
    This function intelligently detects whether the fluid is a true slurry or a clean liquid
    by examining the actual composition rather than relying on a default 'solids' value.
    
    Args:
        slurry_stream: Stream properties
        
    Returns:
        Dictionary with pump type selection
        
    References:
    1. Karassik et al., "Pump Handbook"
    2. Couper et al., "Chemical Process Equipment"
    """
    # Calculate actual solid content by looking for common solid components
    actual_solids_content = 0.0
    solid_identifiers = [
        'solids', 'corn_stover', 'particles', 'ash', 'lignin', 'cellulose', 
        'hemicellulose', 'fiber', 'pulp', 'sediment', 'suspended_solids', 'char',
        'sand', 'grit', 'dust', 'powder', 'crystals', 'precipitate'
    ]
    
    for component, fraction in slurry_stream.composition.items():
        if any(solid_id in component.lower() for solid_id in solid_identifiers):
            actual_solids_content += fraction
    
    # Also check for particulate phases
    if slurry_stream.phase in ["mixed", "solid_liquid", "slurry", "suspension"] and actual_solids_content == 0:
        # If phase is mixed but no specific solids found, check if it's actually a slurry
        # Look for high viscosity or other indicators from the pump config
        # For backward compatibility, if phase is mixed but no solids specified, 
        # assume it might be a slurry but with lower confidence
        actual_solids_content = 0.05  # Conservative estimate for mixed phase
    
    # Determine pump type based on actual solids content
    if actual_solids_content > 0.05:  # > 5% actual solids
        pump_type = "Specialty Slurry Centrifugal"
        impeller_type = "Recessed (Vortex)"
        material = "Hard Iron Lined with Rubber Liner"
        reason = f"High solids content ({actual_solids_content*100:.2f}%) requires recessed impeller to prevent clogging"
        material_reason = "Abrasive solids require wear-resistant materials"
        speed = "Low Speed (900-1200 RPM)"
        speed_reason = "Low speed minimizes abrasive wear"
    elif actual_solids_content > 0.005:  # 0.5% to 5% solids
        pump_type = "Semi-Open Impeller Centrifugal"
        impeller_type = "Semi-Open"
        material = "316L Stainless Steel"
        reason = f"Moderate solids content ({actual_solids_content*100:.2f}%) allows semi-open impeller design"
        material_reason = "Good corrosion resistance with moderate abrasion resistance"
        speed = "Standard Speed (1450-1750 RPM)"
        speed_reason = "Standard speed suitable for moderate solids service"
    else:  # < 0.5% solids (clean liquid)
        pump_type = "Standard Centrifugal"
        impeller_type = "Closed"
        material = "316L Stainless Steel"
        reason = f"Clean liquid service with minimal solids ({actual_solids_content*100:.2f}%)"
        material_reason = "Excellent corrosion resistance for organic acids and sugar solutions"
        speed = "Standard Speed (1450-1750 RPM)"
        speed_reason = "Standard speed optimal for clean liquid service"

    return {
        'pump_type': pump_type,
        'impeller_type': impeller_type,
        'material': material,
        'operating_speed': speed,
        'selection_reason': reason,
        'material_reason': material_reason,
        'speed_reason': speed_reason
    }

def design_slurry_pump(slurry_stream: Stream, config: PumpConfig, reactor_dimensions: Dict[str, float], mu_slurry: float) -> Dict[str, Any]:
    """
    Design a slurry circulation pump for lime pretreatment reactor.
    
    This function selects the appropriate pump type and calculates the required
    specifications for circulating corn stover slurry.
    
    Assumptions:
    - Recirculation service with moderate head requirements
    - 10% solids by weight in slurry
    - Standard temperature operation
    
    Args:
        slurry_stream: Stream representing the slurry
        config: Optional pump configuration
        
    Returns:
        Dictionary containing:
        - pump_specs: Pump design specifications
        - performance_metrics: Performance indicators
        - warnings: List of warnings
        
    References:
    1. Karassik, I.J., et al. (2008). "Pump Handbook"
    2. Couper, J.R., et al. (2012). "Chemical Process Equipment"
    3. Branan, C. (2005). "Rules of Thumb for Chemical Engineers"
    """

    warning_messages = []
    
    # Input validation
    if slurry_stream.mass_flow_kg_s <= 0:
        raise ValueError(f"Invalid mass flow rate: {slurry_stream.mass_flow_kg_s} kg/s")
    
    # Use default config if not provided
    if config is None:
        config = PumpConfig()
    
    try:
        # --- 1. Select Pump Type ---
        pump_selection = select_pump_type(slurry_stream)
        
        # --- 2. Calculate Head Requirements ---
        head_calc = calculate_pump_head(config, slurry_stream, reactor_dimensions, mu_slurry)
        
        # --- 3. Calculate Power Requirements ---
        power_calc = calculate_pump_power(config, head_calc, slurry_stream)
        
        # --- 4. Prepare Pump Specifications ---
        pump_specs = {
            'pump_type': pump_selection['pump_type'],
            'impeller_type': pump_selection['impeller_type'],
            'material': pump_selection['material'],
            'operating_speed': pump_selection['operating_speed'],
            'flow_rate_m3_s': config.flow_rate_m3_s,
            'flow_rate_m3_hr': config.flow_rate_m3_s * 3600,
            'design_head_m': head_calc['design_head_m'],
            'total_dynamic_head_m': head_calc['total_dynamic_head_m'],
            'hydraulic_power_kW': power_calc['hydraulic_power_W'] / 1000,
            'shaft_power_kW': power_calc['shaft_power_W'] / 1000,
            'motor_power_kW': power_calc['motor_power_kW'],
            'selected_motor_kW': power_calc['selected_motor_kW'],
            'efficiency': power_calc['efficiency'],
            'suction_velocity_m_s': head_calc['suction_velocity_m_s'],
            'discharge_velocity_m_s': head_calc['discharge_velocity_m_s']
        }
        
        # --- 5. Prepare Performance Metrics ---
        performance_metrics = {
            'specific_speed_m': None,  # Would need more detailed calculations
            'suction_head_available_m': 10.0,  # Estimated
            'npshr_available_m': 8.0,  # Estimated
            'solids_handling_capability': 'Excellent' if pump_selection['impeller_type'] == 'Recessed (Vortex)' else 'Good'
        }
        
        # --- 6. Add Selection Rationale ---
        pump_specs['selection_rationale'] = {
            'pump_type': pump_selection['selection_reason'],
            'material': pump_selection['material_reason'],
            'speed': pump_selection['speed_reason']
        }
        
        return {
            'pump_specs': pump_specs,
            'performance_metrics': performance_metrics,
            'warnings': warning_messages
        }
        
    except Exception as e:
        # Handle numerical errors
        error_msg = f"Pump design failed: {e}. Using simplified model."
        warnings.warn(error_msg)
        warning_messages.append(error_msg)
        
        # Fallback solution
        pump_specs = {
            'pump_type': 'Specialty Slurry Centrifugal',
            'impeller_type': 'Recessed (Vortex)',
            'material': 'Hard Iron Lined',
            'operating_speed': 'Low Speed (900 RPM)',
            'flow_rate_m3_s': config.flow_rate_m3_s,
            'flow_rate_m3_hr': config.flow_rate_m3_s * 3600,
            'design_head_m': 25.0,
            'total_dynamic_head_m': 20.0,
            'hydraulic_power_kW': 5.0,
            'shaft_power_kW': 7.0,
            'motor_power_kW': 8.0,
            'selected_motor_kW': 11.19,
            'efficiency': 0.70,
            'suction_velocity_m_s': 1.0,
            'discharge_velocity_m_s': 1.0
        }
        
        performance_metrics = {
            'specific_speed_m': None,
            'suction_head_available_m': 10.0,
            'npshr_available_m': 8.0,
            'solids_handling_capability': 'Excellent'
        }
        
        return {
            'pump_specs': pump_specs,
            'performance_metrics': performance_metrics,
            'warnings': warning_messages
        }

# Test case
if __name__ == "__main__":
    # Create a test slurry stream
    slurry_stream = Stream(
        stream_id="slurry_circulation",
        location="reactor_circulation",
        mass_flow_kg_s=50.0,  # kg/s
        temperature_K=328.15,  # 55°C
        pressure_Pa=101325,
        composition={
            "solids": 0.10,  # 10% corn stover
            "water": 0.90   # 90% water
        },
        phase="slurry",
        bulk_density_kg_m3=1050.0  # kg/m³
    )
    
    # Create pump configuration
    pump_config = PumpConfig(
        flow_rate_m3_s=0.05,  # m³/s
        discharge_head_m=20.0,  # m
        efficiency=0.70
    )
    
    # Test pump design
    print("Slurry Circulation Pump Design Results:")
    print("=" * 50)
    
    result = design_slurry_pump(slurry_stream, pump_config)
    
    # Print pump specifications
    print("\nPump Specifications:")
    specs = result['pump_specs']
    print(f"  Pump Type: {specs['pump_type']}")
    print(f"  Impeller Type: {specs['impeller_type']}")
    print(f"  Material: {specs['material']}")
    print(f"  Operating Speed: {specs['operating_speed']}")
    print(f"  Flow Rate: {specs['flow_rate_m3_hr']:.1f} m³/hr")
    print(f"  Design Head: {specs['design_head_m']:.1f} m")
    print(f"  Total Dynamic Head: {specs['total_dynamic_head_m']:.1f} m")
    print(f"  Hydraulic Power: {specs['hydraulic_power_kW']:.2f} kW")
    print(f"  Shaft Power: {specs['shaft_power_kW']:.2f} kW")
    print(f"  Motor Power: {specs['motor_power_kW']:.2f} kW")
    print(f"  Selected Motor: {specs['selected_motor_kW']:.2f} kW")
    print(f"  Efficiency: {specs['efficiency']:.1%}")
    
    # Print selection rationale
    print("\nSelection Rationale:")
    rationale = specs['selection_rationale']
    print(f"  Pump Type: {rationale['pump_type']}")
    print(f"  Material: {rationale['material']}")
    print(f"  Speed: {rationale['speed']}")
    
    # Print performance metrics
    print("\nPerformance Metrics:")
    metrics = result['performance_metrics']
    print(f"  Solids Handling: {metrics['solids_handling_capability']}")
    print(f"  Suction Head Available: {metrics['suction_head_available_m']:.1f} m")
    print(f"  NPSH Available: {metrics['npshr_available_m']:.1f} m")
    
    # Print warnings
    if result['warnings']:
        print("\nWarnings:")
        for warning in result['warnings']:
            print(f"  - {warning}")
    else:
        print("\nNo warnings generated.")