"""
Belt Conveyor Model for D-Allulose Plant Simulation

This module implements the CEMA-based calculations for belt conveyor design,
including capacity, tension, and power requirements.

References:
- CEMA Belt Conveyors for Bulk Materials, 6th Edition
- ANSI/NEMA MG 1-2016 (Rev. 2018)
"""

from dataclasses import dataclass
from typing import Dict, Any, Optional
import math
import warnings
from process_blocks.stream import Stream


@dataclass
class BeltConveyorConfig:
    """Configuration parameters for belt conveyor design."""
    length_m: float  # Conveyor length
    lift_m: float  # Vertical lift (positive for incline, negative for decline)
    belt_width_m: float  # Belt width
    belt_speed_m_s: float  # Belt speed
    troughing_angle_deg: float  # Troughing angle (typically 35°)
    surcharge_angle_deg: float  # Surcharge angle (25-30° for corn stover)
    idler_spacing_m: float  # Idler spacing
    ambient_temp_C: float  # Ambient temperature


@dataclass
class BeltConveyorResults:
    """Results from belt conveyor calculations."""
    output_stream: Stream
    equipment_specs: Dict[str, Any]
    performance_metrics: Dict[str, Any]
    warnings: list

def calculate_required_input(target_output_stream: Stream, config: BeltConveyorConfig, 
                           tolerance: float = 0.01, max_iterations: int = 20) -> Dict[str, Any]:
    """
    Calculate the required input stream to achieve a target output.
    
    For a conveyor, the output is the same as the input (no transformation),
    but we'll use this structure for consistency with other units.
    
    Args:
        target_output_stream: Target output stream
        config: Belt conveyor configuration parameters
        tolerance: Convergence tolerance (fraction)
        max_iterations: Maximum number of iterations
        
    Returns:
        Dictionary with converged results
    """
    # Initial guess for input (same as target for a conveyor)
    initial_guess = target_output_stream.mass_flow_kg_s
    
    # Convergence parameters
    current_guess = initial_guess
    
    for iteration in range(max_iterations):
        # Create input stream with current guess
        input_stream = Stream(
            stream_id="conveyor_input",
            location="before_conveyor",
            mass_flow_kg_s=current_guess,
            temperature_K=target_output_stream.temperature_K,
            pressure_Pa=target_output_stream.pressure_Pa,
            composition=target_output_stream.composition,
            phase=target_output_stream.phase,
            bulk_density_kg_m3=target_output_stream.bulk_density_kg_m3,
            particle_size_p80_um=target_output_stream.particle_size_p80_um
        )
        
        # Run the conveyor design
        result = design_belt_conveyor(input_stream, config)
        
        # Calculate output (for a conveyor, it's the same as input)
        actual_output_kg_s = result['output_stream'].mass_flow_kg_s
        
        # Check convergence
        error = abs(actual_output_kg_s - target_output_stream.mass_flow_kg_s) / target_output_stream.mass_flow_kg_s
        
        if error < tolerance:
            return {
                'converged': True,
                'input_stream': input_stream,
                'output_stream': result['output_stream'],  # Fixed this line
                'iterations': iteration + 1,
                'result': result
            }
        
        # Adjust guess (simple proportional control)
        adjustment = (target_output_stream.mass_flow_kg_s - actual_output_kg_s) * 0.5
        current_guess += adjustment
    
    # Return the last result even if not converged
    return {
        'converged': False,
        'input_stream': input_stream,
        'output_stream': result['output_stream'],  # Fixed this line too
        'iterations': max_iterations,
        'result': result
    }

def calculate_cross_sectional_area(config: BeltConveyorConfig) -> float:
    """
    Calculate the cross-sectional area of material on the belt using CEMA methodology.
    
    This calculates A = At + As, where:
    - At is the trapezoidal area formed by the belt trough
    - As is the circular segment area (surcharge) on top of the trapezoid
    
    Args:
        config: Belt conveyor configuration parameters
        
    Returns:
        Cross-sectional area in m²
    """
    # Convert angles to radians
    troughing_angle_rad = math.radians(config.troughing_angle_deg)
    surcharge_angle_rad = math.radians(config.surcharge_angle_deg)
    
    # Calculate usable belt width (accounting for edge distance)
    # CEMA standard edge distance: 0.055 * belt_width + 0.9 inches
    edge_distance_m = 0.055 * config.belt_width_m + 0.02286  # 0.9 inches = 0.02286 m
    usable_width_m = config.belt_width_m - 2 * edge_distance_m
    
    # For a 3-roll equal idler set, the center roll is 1/3 of usable width
    center_roll_width_m = usable_width_m / 3
    
    # Calculate trapezoidal area (At)
    # Height of trapezoid
    h_trap = (usable_width_m - center_roll_width_m) / 2 * math.tan(troughing_angle_rad)
    
    # Trapezoidal area
    At = (center_roll_width_m + usable_width_m) * h_trap / 2
    
    # Calculate surcharge area (As)
    # Width of material at top of trapezoid
    top_width_m = usable_width_m + 2 * h_trap * math.tan(surcharge_angle_rad)
    
    # Radius of circular segment
    R = (top_width_m / 2) / math.sin(surcharge_angle_rad)
    
    # Height of circular segment
    h_seg = R * (1 - math.cos(surcharge_angle_rad))
    
    # Circular segment area
    As = R**2 * surcharge_angle_rad - R**2 * math.sin(surcharge_angle_rad) * math.cos(surcharge_angle_rad)
    
    # Total area
    total_area_m2 = At + As
    
    return total_area_m2


def calculate_effective_tension(stream: Stream, config: BeltConveyorConfig) -> float:
    """
    Calculate the effective tension (Te) using CEMA methodology.
    
    Te = L⋅Kt⋅(Kx+Ky⋅Wb) + Wm⋅(L⋅Ky+H) + Tp + Tam + Tac
    
    Args:
        stream: Input material stream
        config: Belt conveyor configuration parameters
        
    Returns:
        Effective tension in N
    """
    # Convert to imperial units for CEMA calculations
    L_ft = config.length_m * 3.28084
    H_ft = config.lift_m * 3.28084
    
    # Get factors
    Kx = get_kx_factor(stream, config)
    Ky = get_ky_factor(stream, config)
    Kt = get_kt_factor(config)
    
    # Calculate weights in lb/ft
    belt_width_in = config.belt_width_m * 39.3701
    
    # Estimate belt weight in lb/ft
    if belt_width_in <= 18:
        wb_lb_ft = 3.5
    elif belt_width_in <= 24:
        wb_lb_ft = 4.5
    elif belt_width_in <= 30:
        wb_lb_ft = 6.0
    elif belt_width_in <= 36:
        wb_lb_ft = 9.0
    elif belt_width_in <= 42:
        wb_lb_ft = 11.0
    elif belt_width_in <= 48:
        wb_lb_ft = 14.0
    else:
        wb_lb_ft = 18.0
    
    wm_lb_ft = stream.mass_flow_kg_s * 2.20462 * 60 / config.belt_speed_m_s
    
    # Calculate accessory tensions
    accessory_tension_N = calculate_accessory_tensions(stream, config)
    accessory_tension_lbs = accessory_tension_N / 4.44822  # Convert to lbs
    
    # Calculate effective tension using CEMA formula
    Te_lbs = (L_ft * Kt * (Kx + Ky * wb_lb_ft) + 
              wm_lb_ft * (L_ft * Ky + H_ft) + 
              accessory_tension_lbs)
    
    # Convert to Newtons
    Te_N = Te_lbs * 4.44822
    
    return Te_N


def calculate_power_at_pulley(effective_tension_N: float, belt_speed_m_s: float) -> float:
    """
    Calculate the power required at the drive pulley.
    
    Args:
        effective_tension_N: Effective tension in Newtons
        belt_speed_m_s: Belt speed in m/s
        
    Returns:
        Power required in kW
    """
    # Power = Force × Velocity
    power_W = effective_tension_N * belt_speed_m_s
    power_kW = power_W / 1000
    return power_kW

def calculate_motor_size(power_at_pulley_kW: float, config: BeltConveyorConfig) -> dict:
    """
    Calculate the required motor size and efficiency.
    
    Args:
        power_at_pulley_kW: Power required at the drive pulley in kW
        config: Belt conveyor configuration parameters
        
    Returns:
        Dictionary with motor specifications
    """
    # Drive component efficiencies
    vfd_efficiency = 0.97  # Variable Frequency Drive
    gearbox_efficiency = 0.96  # Helical gearbox
    coupling_efficiency = 0.99  # Flexible couplings
    
    # Calculate total drive efficiency (excluding motor)
    drive_components_efficiency = vfd_efficiency * gearbox_efficiency * coupling_efficiency
    
    # Calculate required power at motor shaft
    motor_shaft_power_kW = power_at_pulley_kW / drive_components_efficiency
    
    # Select standard motor size (next standard size above requirement)
    standard_motor_sizes_hp = [1, 1.5, 2, 3, 5, 7.5, 10, 15, 20, 25, 30, 40, 50, 60, 75, 100, 125, 150, 200, 250, 300, 400, 450, 500]
    
    # Convert kW to HP
    motor_shaft_power_hp = motor_shaft_power_kW * 1.34102  # 1 kW = 1.34102 HP
    
    # Find the next standard motor size
    selected_motor_hp = None
    for size_hp in standard_motor_sizes_hp:
        if size_hp >= motor_shaft_power_hp:
            selected_motor_hp = size_hp
            break
    
    # Get motor efficiency from NEMA Premium table (4-pole TEFC motors)
    motor_efficiency = get_nema_motor_efficiency(selected_motor_hp)
    
    # Calculate actual motor power requirement
    actual_motor_power_kW = motor_shaft_power_kW / motor_efficiency
    
    return {
        'motor_shaft_power_hp': motor_shaft_power_hp,
        'selected_motor_hp': selected_motor_hp,
        'motor_efficiency': motor_efficiency,
        'actual_motor_power_kW': actual_motor_power_kW,
        'drive_components_efficiency': drive_components_efficiency,
        'power_at_pulley_kW': power_at_pulley_kW
    }


def get_nema_motor_efficiency(motor_hp: float) -> float:
    """
    Get NEMA Premium efficiency for 4-pole TEFC motors.
    
    Args:
        motor_hp: Motor horsepower
        
    Returns:
        Motor efficiency as a decimal (e.g., 0.945 for 94.5%)
    """
    # NEMA Premium efficiencies for 4-pole TEFC motors (enclosed)
    efficiency_table = {
        1: 0.855,
        1.5: 0.865,
        2: 0.865,
        3: 0.895,
        5: 0.895,
        7.5: 0.917,
        10: 0.917,
        15: 0.924,
        20: 0.930,
        25: 0.936,
        30: 0.936,
        40: 0.941,
        50: 0.945,
        60: 0.950,
        75: 0.954,
        100: 0.954,
        125: 0.954,
        150: 0.958,
        200: 0.962,
        250: 0.958,
        300: 0.958
    }
    
    # Find the closest motor size in the table
    closest_hp = min(efficiency_table.keys(), key=lambda x: abs(x - motor_hp))
    
    return efficiency_table[closest_hp]

def get_kx_factor(stream: Stream, config: BeltConveyorConfig) -> float:
    """
    Calculate the Kx factor (idler friction factor).
    
    Args:
        stream: Input material stream
        config: Belt conveyor configuration parameters
        
    Returns:
        Kx factor in lb/ft
    """
    # Convert to imperial units for CEMA calculations
    belt_width_in = config.belt_width_m * 39.3701
    belt_speed_fpm = config.belt_speed_m_s * 196.8504
    
    # Estimate belt weight in lb/ft (using CEMA Table 6-1)
    # For light materials (30-74 lb/ft³)
    if belt_width_in <= 18:
        wb_lb_ft = 3.5
    elif belt_width_in <= 24:
        wb_lb_ft = 4.5
    elif belt_width_in <= 30:
        wb_lb_ft = 6.0
    elif belt_width_in <= 36:
        wb_lb_ft = 9.0
    elif belt_width_in <= 42:
        wb_lb_ft = 11.0
    elif belt_width_in <= 48:
        wb_lb_ft = 14.0
    else:
        wb_lb_ft = 18.0
    
    # Calculate material weight in lb/ft
    wm_lb_ft = stream.mass_flow_kg_s * 2.20462 * 60 / config.belt_speed_m_s
    
    # Select Ai value based on idler type (assuming 5" CEMA C5 idlers)
    Ai = 1.8  # lbs
    
    # Calculate idler spacing in ft
    Si_ft = config.idler_spacing_m * 3.28084
    
    # Calculate Kx using CEMA formula
    Kx = 0.00068 * (wb_lb_ft + wm_lb_ft) + Ai / Si_ft
    
    return Kx


def get_ky_factor(stream: Stream, config: BeltConveyorConfig) -> float:
    """
    Calculate the Ky factor (belt and material flexure factor) using CEMA tables.
    
    Args:
        stream: Input material stream
        config: Belt conveyor configuration parameters
        
    Returns:
        Ky factor
    """
    # Convert to imperial units
    L_ft = config.length_m * 3.28084
    
    # Calculate belt weight in lb/ft
    belt_width_in = config.belt_width_m * 39.3701
    
    if belt_width_in <= 18:
        wb_lb_ft = 3.5
    elif belt_width_in <= 24:
        wb_lb_ft = 4.5
    elif belt_width_in <= 30:
        wb_lb_ft = 6.0
    elif belt_width_in <= 36:
        wb_lb_ft = 9.0
    elif belt_width_in <= 42:
        wb_lb_ft = 11.0
    elif belt_width_in <= 48:
        wb_lb_ft = 14.0
    else:
        wb_lb_ft = 18.0
    
    # Calculate material weight in lb/ft
    wm_lb_ft = stream.mass_flow_kg_s * 2.20462 * 60 / config.belt_speed_m_s
    
    # Calculate total weight per foot
    total_weight_lb_ft = wb_lb_ft + wm_lb_ft
    
    # Calculate percent slope
    percent_slope = (config.lift_m / config.length_m) * 100
    
    # Determine which table to use based on conveyor length
    if L_ft <= 250:
        # Use 250 ft table
        table_data = {
            (20, 50): [0.035, 0.035, 0.035, 0.035, 0.035, 0.035, 0.035],
            (50, 75): [0.035, 0.034, 0.033, 0.032, 0.031, 0.028, 0.027],
            (75, 100): [0.035, 0.034, 0.032, 0.032, 0.030, 0.027, 0.025],
            (100, 150): [0.035, 0.033, 0.032, 0.031, 0.030, 0.026, 0.023],
            (150, 200): [0.035, 0.035, 0.034, 0.033, 0.031, 0.025, 0.021],
            (200, 250): [0.035, 0.035, 0.035, 0.035, 0.032, 0.024, 0.018],
            (250, 300): [0.035, 0.035, 0.035, 0.035, 0.033, 0.021, 0.018]
        }
    elif L_ft <= 400:
        # Use 400 ft table
        table_data = {
            (20, 50): [0.035, 0.031, 0.030, 0.029, 0.029, 0.029, 0.029],
            (50, 75): [0.035, 0.032, 0.029, 0.027, 0.026, 0.023, 0.021],
            (75, 100): [0.034, 0.033, 0.030, 0.029, 0.028, 0.024, 0.021],
            (100, 150): [0.034, 0.032, 0.030, 0.028, 0.028, 0.022, 0.019],
            (150, 200): [0.035, 0.034, 0.031, 0.028, 0.027, 0.019, 0.016],
            (200, 250): [0.035, 0.035, 0.033, 0.030, 0.027, 0.016, 0.014],
            (250, 300): [0.035, 0.035, 0.034, 0.030, 0.026, 0.017, 0.016]
        }
    elif L_ft <= 500:
        # Use 500 ft table
        table_data = {
            (20, 50): [0.035, 0.031, 0.030, 0.029, 0.029, 0.029, 0.029],
            (50, 75): [0.035, 0.032, 0.030, 0.028, 0.028, 0.024, 0.023],
            (75, 100): [0.033, 0.032, 0.029, 0.027, 0.027, 0.021, 0.019],
            (100, 150): [0.033, 0.031, 0.029, 0.028, 0.026, 0.019, 0.016],
            (150, 200): [0.035, 0.033, 0.030, 0.027, 0.024, 0.016, 0.016],
            (200, 250): [0.035, 0.035, 0.030, 0.027, 0.023, 0.016, 0.016],
            (250, 300): [0.035, 0.035, 0.030, 0.025, 0.021, 0.016, 0.015]
        }
    elif L_ft <= 600:
        # Use 600 ft table
        table_data = {
            (20, 50): [0.035, 0.031, 0.030, 0.029, 0.029, 0.029, 0.029],
            (50, 75): [0.032, 0.029, 0.028, 0.026, 0.025, 0.021, 0.018],
            (75, 100): [0.031, 0.029, 0.026, 0.024, 0.022, 0.016, 0.016],
            (100, 150): [0.032, 0.030, 0.027, 0.025, 0.022, 0.016, 0.016],
            (150, 200): [0.035, 0.031, 0.026, 0.024, 0.019, 0.016, 0.016],
            (200, 250): [0.035, 0.031, 0.026, 0.021, 0.017, 0.016, 0.016],
            (250, 300): [0.035, 0.031, 0.024, 0.020, 0.017, 0.016, 0.016]
        }
    elif L_ft <= 800:
        # Use 800 ft table
        table_data = {
            (20, 50): [0.035, 0.031, 0.030, 0.029, 0.029, 0.029, 0.029],
            (50, 75): [0.031, 0.028, 0.025, 0.022, 0.020, 0.016, 0.016],
            (75, 100): [0.026, 0.021, 0.019, 0.016, 0.016, 0.016, 0.016],
            (100, 150): [0.031, 0.028, 0.025, 0.022, 0.020, 0.016, 0.016],
            (150, 200): [0.034, 0.028, 0.023, 0.019, 0.017, 0.016, 0.016],
            (200, 250): [0.035, 0.027, 0.021, 0.016, 0.016, 0.016, 0.016],
            (250, 300): [0.035, 0.026, 0.020, 0.017, 0.016, 0.016, 0.016]
        }
    elif L_ft <= 1000:
        # Use 1000 ft table
        table_data = {
            (50, 75): [0.031, 0.028, 0.026, 0.024, 0.023, 0.019, 0.016],
            (75, 100): [0.030, 0.027, 0.024, 0.022, 0.019, 0.016, 0.016],
            (100, 150): [0.030, 0.026, 0.022, 0.019, 0.017, 0.016, 0.016],
            (150, 200): [0.033, 0.024, 0.019, 0.016, 0.016, 0.016, 0.016],
            (200, 250): [0.032, 0.023, 0.017, 0.016, 0.016, 0.016, 0.016],
            (250, 300): [0.033, 0.022, 0.017, 0.016, 0.016, 0.016, 0.016]
        }
    elif L_ft <= 1400:
        # Use 1400 ft table
        table_data = {
            (50, 75): [0.029, 0.026, 0.024, 0.022, 0.021, 0.016, 0.016],
            (75, 100): [0.028, 0.024, 0.021, 0.019, 0.016, 0.016, 0.016],
            (100, 150): [0.028, 0.023, 0.019, 0.016, 0.016, 0.016, 0.016],
            (150, 200): [0.029, 0.020, 0.016, 0.016, 0.016, 0.016, 0.016],
            (200, 250): [0.030, 0.021, 0.016, 0.016, 0.016, 0.016, 0.016],
            (250, 300): [0.030, 0.020, 0.017, 0.016, 0.016, 0.016, 0.016]
        }
    elif L_ft <= 2000:
        # Use 2000 ft table
        table_data = {
            (50, 75): [0.025, 0.020, 0.016, 0.016, 0.016, 0.016, 0.016],
            (75, 100): [0.023, 0.019, 0.016, 0.016, 0.016, 0.016, 0.016],
            (100, 150): [0.022, 0.017, 0.016, 0.016, 0.016, 0.016, 0.016],
            (150, 200): [0.024, 0.016, 0.016, 0.016, 0.016, 0.016, 0.016],
            (200, 250): [0.021, 0.016, 0.016, 0.016, 0.016, 0.016, 0.016],
            (250, 300): [0.023, 0.016, 0.016, 0.016, 0.016, 0.016, 0.016]
        }
    elif L_ft <= 2400:
        # Use 2400 ft table
        table_data = {
            (50, 75): [0.024, 0.022, 0.019, 0.017, 0.016, 0.016, 0.016],
            (75, 100): [0.023, 0.019, 0.016, 0.016, 0.016, 0.016, 0.016],
            (100, 150): [0.022, 0.017, 0.016, 0.016, 0.016, 0.016, 0.016],
            (150, 200): [0.024, 0.016, 0.016, 0.016, 0.016, 0.016, 0.016],
            (200, 250): [0.021, 0.016, 0.016, 0.016, 0.016, 0.016, 0.016],
            (250, 300): [0.021, 0.016, 0.016, 0.016, 0.016, 0.016, 0.016]
        }
    else:
        # Use 3000 ft table for longer conveyors
        table_data = {
            (50, 75): [0.022, 0.017, 0.016, 0.016, 0.016, 0.016, 0.016],
            (75, 100): [0.023, 0.019, 0.016, 0.016, 0.016, 0.016, 0.016],
            (100, 150): [0.022, 0.017, 0.016, 0.016, 0.016, 0.016, 0.016],
            (150, 200): [0.022, 0.016, 0.016, 0.016, 0.016, 0.016, 0.016],
            (200, 250): [0.019, 0.016, 0.016, 0.016, 0.016, 0.016, 0.016],
            (250, 300): [0.018, 0.018, 0.018, 0.018, 0.018, 0.018, 0.018]
        }
    
    # Find the appropriate row based on total weight
    row = None
    for (min_weight, max_weight), values in table_data.items():
        if min_weight <= total_weight_lb_ft <= max_weight:
            row = values
            break
    
    # If no exact match, find the closest
    if row is None:
        # Find the row with the closest min_weight
        closest_row = min(table_data.keys(), key=lambda x: abs(x[0] - total_weight_lb_ft))
        row = table_data[closest_row]
    
    # Determine which column to use based on percent slope
    # Columns correspond to: 0%, 3%, 6%, 9%, 12%, 24%, 33%
    if percent_slope <= 0:
        column_index = 0
    elif percent_slope <= 3:
        column_index = 1
    elif percent_slope <= 6:
        column_index = 2
    elif percent_slope <= 9:
        column_index = 3
    elif percent_slope <= 12:
        column_index = 4
    elif percent_slope <= 24:
        column_index = 5
    else:
        column_index = 6
    
    return row[column_index]


def get_kt_factor(config: BeltConveyorConfig) -> float:
    """
    Calculate the Kt factor (temperature correction factor).
    
    Args:
        config: Belt conveyor configuration parameters
        
    Returns:
        Kt factor
    """
    # For normal operating temperatures (around 25°C), Kt = 1.0
    # For cold temperatures, this would be > 1.0
    if config.ambient_temp_C >= 15:
        return 1.0
    elif config.ambient_temp_C >= 0:
        return 1.1
    else:
        return 1.2


def calculate_accessory_tensions(stream: Stream, config: BeltConveyorConfig) -> float:
    """
    Calculate accessory tensions (Tp, Tam, Tac).
    
    Args:
        stream: Input material stream
        config: Belt conveyor configuration parameters
        
    Returns:
        Total accessory tension in N
    """
    # Convert to imperial units
    belt_speed_fpm = config.belt_speed_m_s * 196.8504
    
    # Pulley resistance (Tp) - simplified estimation
    # Assuming 2 pulleys (head and tail) at 150 lbs each
    Tp_lbs = 300  # lbs
    
    # Material acceleration tension (Tam)
    # Assuming material is loaded from rest (v0 = 0)
    wm_lb_ft = stream.mass_flow_kg_s * 2.20462 * 60 / config.belt_speed_m_s
    V_ft_s = config.belt_speed_m_s * 3.28084
    Tam_lbs = wm_lb_ft * V_ft_s**2 / (2 * 32.2)  # g = 32.2 ft/s²
    
    # Accessory resistance (Tac) - simplified
    # Assuming belt cleaner and skirtboards
    Tbc_lbs = 3 * config.belt_width_m * 39.3701  # 3 lbs per inch
    Tsb_lbs = 50  # Estimated skirtboard friction
    Tac_lbs = Tbc_lbs + Tsb_lbs
    
    # Total accessory tension in N
    total_accessory_lbs = Tp_lbs + Tam_lbs + Tac_lbs
    total_accessory_N = total_accessory_lbs * 4.44822  # Convert lbs to N
    
    return total_accessory_N

def design_belt_conveyor(inlet_stream: Stream, config: BeltConveyorConfig) -> Dict[str, Any]:
    """
    Design a belt conveyor based on input stream and configuration.
    
    Args:
        inlet_stream: Input material stream
        config: Belt conveyor configuration parameters
        
    Returns:
        Dictionary with standardized results format
    """
    # Initialize warnings list
    warnings_list = []
    
    # Validate inputs
    stream_errors = validate_stream(inlet_stream)
    if stream_errors:
        raise ValueError(f"Invalid stream parameters:\n" + "\n".join(stream_errors))
    
    config_warnings = validate_conveyor_config(config)
    warnings_list.extend(config_warnings)
    
    # Input validation
    if inlet_stream.mass_flow_kg_s <= 0:
        raise ValueError(f"Mass flow rate must be positive. Received: {inlet_stream.mass_flow_kg_s} kg/s")
    
    if config.belt_width_m <= 0:
        raise ValueError(f"Belt width must be positive. Received: {config.belt_width_m} m")
    
    if config.belt_speed_m_s <= 0:
        raise ValueError(f"Belt speed must be positive. Received: {config.belt_speed_m_s} m/s")
    
    if config.length_m <= 0:
        raise ValueError(f"Conveyor length must be positive. Received: {config.length_m} m")
    
    # Check for reasonable values
    if config.belt_width_m > 3.0:
        warnings_list.append(f"Belt width very large: {config.belt_width_m} m")
    
    if config.belt_speed_m_s > 5.0:
        warnings_list.append(f"Belt speed very high: {config.belt_speed_m_s} m/s")
    
    # Calculate cross-sectional area
    area_m2 = calculate_cross_sectional_area(config)
    
    # Calculate effective tension
    effective_tension_N = calculate_effective_tension(inlet_stream, config)
    
    # Calculate power at pulley
    power_at_pulley_kW = calculate_power_at_pulley(effective_tension_N, config.belt_speed_m_s)
    
    # Calculate motor sizing
    motor_specs = calculate_motor_size(power_at_pulley_kW, config)
    
    # Create output stream (same as input for a conveyor)
    output_stream = Stream(
        stream_id="conveyor_output",
        location="after_conveyor",
        mass_flow_kg_s=inlet_stream.mass_flow_kg_s,
        temperature_K=inlet_stream.temperature_K,
        pressure_Pa=inlet_stream.pressure_Pa,
        composition=inlet_stream.composition,
        phase=inlet_stream.phase,
        bulk_density_kg_m3=inlet_stream.bulk_density_kg_m3,
        particle_size_p80_um=inlet_stream.particle_size_p80_um
    )
    
    # Calculate residence time
    residence_time_s = config.length_m / config.belt_speed_m_s
    
    # Prepare equipment specifications
    equipment_specs = {
        'length_m': config.length_m,
        'lift_m': config.lift_m,
        'belt_width_m': config.belt_width_m,
        'belt_speed_m_s': config.belt_speed_m_s,
        'troughing_angle_deg': config.troughing_angle_deg,
        'surcharge_angle_deg': config.surcharge_angle_deg,
        'cross_sectional_area_m2': area_m2,
        'effective_tension_N': effective_tension_N,
        'power_at_pulley_kW': power_at_pulley_kW,
        'motor_hp': motor_specs['selected_motor_hp'],
        'motor_efficiency': motor_specs['motor_efficiency'],
        'actual_motor_power_kW': motor_specs['actual_motor_power_kW'],
        'residence_time_s': residence_time_s  # Add this line
    }
    
    # Prepare performance metrics
    performance_metrics = {
        'capacity_kg_s': inlet_stream.mass_flow_kg_s,
        'capacity_ton_per_hr': inlet_stream.mass_flow_kg_s * 3.6,
        'power_per_ton_kW_per_ton': power_at_pulley_kW / (inlet_stream.mass_flow_kg_s * 3.6),
        'energy_consumption_kW_per_ton_per_km': power_at_pulley_kW / (inlet_stream.mass_flow_kg_s * 3.6) / (config.length_m / 1000)
    }
    
    # Prepare energy data
    energy_data = {
        'mechanical_energy_input_kW': motor_specs['actual_motor_power_kW'],
        'useful_energy_transfer_kW': power_at_pulley_kW,
        'heat_generated_kW': motor_specs['actual_motor_power_kW'] - power_at_pulley_kW,
        'efficiency': power_at_pulley_kW / motor_specs['actual_motor_power_kW']
    }
    
    # Return standardized results
    return {
        'output_stream': output_stream,
        'equipment_specs': equipment_specs,
        'performance_metrics': performance_metrics,
        'energy_data': energy_data,
        'warnings': warnings_list
    }

def calculate_minimum_belt_width(flow_rate_kg_s, bulk_density_kg_m3, belt_speed_m_s, 
                               troughing_angle_deg=35.0, surcharge_angle_deg=25.0):
    """
    Calculate the minimum belt width required for a given flow rate.
    
    Args:
        flow_rate_kg_s: Material flow rate in kg/s
        bulk_density_kg_m3: Bulk density of material in kg/m³
        belt_speed_m_s: Belt speed in m/s
        troughing_angle_deg: Troughing angle in degrees
        surcharge_angle_deg: Surcharge angle in degrees
        
    Returns:
        Minimum belt width in meters
    """
    # Calculate required cross-sectional area
    required_area_m2 = flow_rate_kg_s / (bulk_density_kg_m3 * belt_speed_m_s)
    
    # Create a temporary config to calculate the area for different belt widths
    temp_config = BeltConveyorConfig(
        length_m=1.0,  # Not used for this calculation
        lift_m=0.0,   # Not used for this calculation
        belt_width_m=1.0,  # Will be adjusted
        belt_speed_m_s=belt_speed_m_s,
        troughing_angle_deg=troughing_angle_deg,
        surcharge_angle_deg=surcharge_angle_deg,
        idler_spacing_m=1.0,  # Not used for this calculation
        ambient_temp_C=25.0    # Not used for this calculation
    )
    
    # Binary search for minimum belt width
    min_width = 0.3  # Minimum practical belt width (m)
    max_width = 2.0  # Maximum practical belt width (m)
    tolerance = 0.001  # 1mm tolerance
    
    while max_width - min_width > tolerance:
        mid_width = (min_width + max_width) / 2
        temp_config.belt_width_m = mid_width
        area = calculate_cross_sectional_area(temp_config)
        
        if area >= required_area_m2:
            max_width = mid_width
        else:
            min_width = mid_width
    
    # Round up to nearest standard belt width (inches)
    width_in = max_width * 39.3701
    standard_widths_in = [18, 24, 30, 36, 42, 48]
    
    for std_width in standard_widths_in:
        if std_width >= width_in:
            return std_width / 39.3701  # Convert back to meters
    
    # If above standard sizes, return the calculated value
    return max_width

def optimize_belt_speed(config: BeltConveyorConfig, stream: Stream, 
                       min_speed_m_s=0.5, max_speed_m_s=5.0, speed_steps=20):
    """
    Find the optimal belt speed to minimize power consumption.
    
    Args:
        config: Belt conveyor configuration
        stream: Input material stream
        min_speed_m_s: Minimum belt speed to consider (m/s)
        max_speed_m_s: Maximum belt speed to consider (m/s)
        speed_steps: Number of speed values to test
        
    Returns:
        Optimal belt speed in m/s and corresponding power consumption
    """
    best_speed = config.belt_speed_m_s
    min_power = float('inf')
    
    # Test different belt speeds
    for i in range(speed_steps):
        test_speed = min_speed_m_s + (max_speed_m_s - min_speed_m_s) * i / (speed_steps - 1)
        
        # Create a temporary config with the test speed
        test_config = BeltConveyorConfig(
            length_m=config.length_m,
            lift_m=config.lift_m,
            belt_width_m=config.belt_width_m,
            belt_speed_m_s=test_speed,
            troughing_angle_deg=config.troughing_angle_deg,
            surcharge_angle_deg=config.surcharge_angle_deg,
            idler_spacing_m=config.idler_spacing_m,
            ambient_temp_C=config.ambient_temp_C
        )
        
        # Calculate power consumption
        result = design_belt_conveyor(stream, test_config)
        power = result['equipment_specs']['actual_motor_power_kW']
        
        # Check if this is the most efficient speed
        if power < min_power:
            min_power = power
            best_speed = test_speed
    
    return best_speed, min_power

def auto_configure_belt_conveyor(stream: Stream, length_m=10.0, lift_m=2.0, 
                               troughing_angle_deg=35.0, surcharge_angle_deg=25.0,
                               idler_spacing_m=1.2, ambient_temp_C=25.0):
    """
    Automatically configure a belt conveyor for optimal performance.
    
    Args:
        stream: Input material stream
        length_m: Conveyor length in meters
        lift_m: Vertical lift in meters
        troughing_angle_deg: Troughing angle in degrees
        surcharge_angle_deg: Surcharge angle in degrees
        idler_spacing_m: Idler spacing in meters
        ambient_temp_C: Ambient temperature in degrees Celsius
        
    Returns:
        Optimized BeltConveyorConfig object
    """
    # Calculate minimum belt width
    # Start with a reasonable belt speed for sizing
    initial_speed_m_s = 2.0
    min_width = calculate_minimum_belt_width(
        stream.mass_flow_kg_s, 
        stream.bulk_density_kg_m3, 
        initial_speed_m_s,
        troughing_angle_deg,
        surcharge_angle_deg
    )
    
    # Create initial configuration
    initial_config = BeltConveyorConfig(
        length_m=length_m,
        lift_m=lift_m,
        belt_width_m=min_width,
        belt_speed_m_s=initial_speed_m_s,
        troughing_angle_deg=troughing_angle_deg,
        surcharge_angle_deg=surcharge_angle_deg,
        idler_spacing_m=idler_spacing_m,
        ambient_temp_C=ambient_temp_C
    )
    
    # Optimize belt speed
    optimal_speed, min_power = optimize_belt_speed(initial_config, stream)
    
    # Create final optimized configuration
    optimized_config = BeltConveyorConfig(
        length_m=length_m,
        lift_m=lift_m,
        belt_width_m=min_width,
        belt_speed_m_s=optimal_speed,
        troughing_angle_deg=troughing_angle_deg,
        surcharge_angle_deg=surcharge_angle_deg,
        idler_spacing_m=idler_spacing_m,
        ambient_temp_C=ambient_temp_C
    )
    
    return optimized_config

def check_convergence(result: Dict[str, Any], tolerance: float = 0.01, max_iterations: int = 20) -> Dict[str, Any]:
    """
    Check if calculation converged properly.
    
    Args:
        result: Result from calculation
        tolerance: Convergence tolerance
        max_iterations: Maximum allowed iterations
        
    Returns:
        Dictionary with convergence diagnostics
    """
    diagnostics = {
        'converged': result.get('converged', False),
        'iterations': result.get('iterations', 0),
        'warnings': []
    }
    
    if not diagnostics['converged']:
        diagnostics['warnings'].append("Calculation did not converge")
    
    if diagnostics['iterations'] >= max_iterations:
        diagnostics['warnings'].append(f"Maximum iterations ({max_iterations}) reached")
    
    if diagnostics['iterations'] == 1:
        diagnostics['warnings'].append("Converged in 1 iteration - check if this is expected")
    
    return diagnostics

def validate_stream(stream: Stream) -> list:
    """
    Validate stream parameters.
    
    Args:
        stream: Stream object to validate
        
    Returns:
        List of validation errors (empty if valid)
    """
    errors = []
    
    if stream.mass_flow_kg_s <= 0:
        errors.append(f"Mass flow must be positive. Received: {stream.mass_flow_kg_s} kg/s")
    
    if stream.temperature_K <= 0:
        errors.append(f"Temperature must be positive (Kelvin). Received: {stream.temperature_K} K")
    
    if stream.pressure_Pa <= 0:
        errors.append(f"Pressure must be positive. Received: {stream.pressure_Pa} Pa")
    
    if not stream.composition:
        errors.append("Composition cannot be empty")
    else:
        total = sum(stream.composition.values())
        if abs(total - 1.0) > 0.01:
            errors.append(f"Composition must sum to 1.0. Received: {total:.4f}")
    
    if stream.bulk_density_kg_m3 <= 0:
        errors.append(f"Bulk density must be positive. Received: {stream.bulk_density_kg_m3} kg/m³")
    
    if stream.particle_size_p80_um <= 0:
        errors.append(f"Particle size must be positive. Received: {stream.particle_size_p80_um} µm")
    
    return errors

def validate_conveyor_config(config: BeltConveyorConfig) -> list:
    """
    Validate belt conveyor configuration parameters.
    
    Args:
        config: BeltConveyorConfig object to validate
        
    Returns:
        List of validation warnings (empty if valid)
    """
    warnings = []
    
    if config.length_m <= 0:
        warnings.append(f"Conveyor length must be positive. Received: {config.length_m} m")
    
    if config.belt_width_m <= 0:
        warnings.append(f"Belt width must be positive. Received: {config.belt_width_m} m")
    elif config.belt_width_m < 0.3 or config.belt_width_m > 2.0:
        warnings.append(f"Belt width {config.belt_width_m}m is outside typical range (0.3-2.0m)")
    
    if config.belt_speed_m_s <= 0:
        warnings.append(f"Belt speed must be positive. Received: {config.belt_speed_m_s} m/s")
    elif config.belt_speed_m_s < 0.1 or config.belt_speed_m_s > 5.0:
        warnings.append(f"Belt speed {config.belt_speed_m_s}m/s is outside typical range (0.1-5.0m/s)")
    
    if config.troughing_angle_deg < 20 or config.troughing_angle_deg > 45:
        warnings.append(f"Troughing angle {config.troughing_angle_deg}° is outside typical range (20-45°)")
    
    if config.surcharge_angle_deg < 15 or config.surcharge_angle_deg > 35:
        warnings.append(f"Surcharge angle {config.surcharge_angle_deg}° is outside typical range (15-35°)")
    
    if config.idler_spacing_m <= 0:
        warnings.append(f"Idler spacing must be positive. Received: {config.idler_spacing_m} m")
    elif config.idler_spacing_m < 0.5 or config.idler_spacing_m > 3.0:
        warnings.append(f"Idler spacing {config.idler_spacing_m}m is outside typical range (0.5-3.0m)")
    
    return warnings

def check_convergence(result: Dict[str, Any], tolerance: float = 0.01, max_iterations: int = 20) -> Dict[str, Any]:
    """
    Check if calculation converged properly.
    
    Args:
        result: Result dictionary from calculation
        tolerance: Convergence tolerance
        max_iterations: Maximum allowed iterations
        
    Returns:
        Dictionary with convergence diagnostics
    """
    diagnostics = {
        'converged': result.get('converged', False),
        'iterations': result.get('iterations', 0),
        'final_error': 0,
        'warnings': []
    }
    
    if not diagnostics['converged']:
        diagnostics['warnings'].append("Calculation did not converge")
    
    if diagnostics['iterations'] >= max_iterations:
        diagnostics['warnings'].append(f"Maximum iterations ({max_iterations}) reached")
    
    if diagnostics['iterations'] == 1:
        diagnostics['warnings'].append("Converged in 1 iteration - check if initial guess was correct")
    
    return diagnostics