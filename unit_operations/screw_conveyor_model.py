# unit_operations/screw_conveyor_model.py

from dataclasses import dataclass
from typing import Dict, Optional
import numpy as np
import warnings
from process_blocks.stream import Stream

@dataclass
class ScrewConveyorConfig:
    """Configuration parameters for a screw conveyor."""
    length_m: float  # Length of the conveyor in meters
    screw_diameter_in: float  # Diameter of the screw in inches
    inlet_height_m: float  # Height of the inlet in meters
    outlet_height_m: float  # Height of the outlet in meters
    material_factor: float  # Material factor (Fm) for corn stover
    trough_loading_percent: float  # Trough loading percentage (15, 30, or 45)
    hanger_bearing_type: str  # Type of hanger bearing ('None', 'Ball', 'Bronze', etc.)
    flight_type: str  # Type of flight ('Standard', 'Cut', 'Ribbon', etc.)
    paddle_count: int  # Number of paddles per pitch (0 if no paddles)
    drive_type: str  # Type of drive ('Motor Reducer With Coupling', etc.)
    max_rpm: Optional[float] = None  # Maximum RPM (optional, will use CEMA defaults if None)

def get_inclination_factor(inclination_deg: float) -> float:
    """
    Get the Conveyor Inclination Factor (Fi) based on the inclination angle.
    
    Args:
        inclination_deg: Inclination angle in degrees
        
    Returns:
        The inclination factor (Fi)
        
    References:
    CEMA Standard 350, "Screw Conveyors for Bulk Materials"
    """
    # CEMA provides specific factors for different inclination angles
    # These values are approximate and should be verified against the latest CEMA standard
    if inclination_deg <= 0:
        return 1.0
    elif inclination_deg <= 5:
        return 1.05
    elif inclination_deg <= 10:
        return 1.10
    elif inclination_deg <= 15:
        return 1.15
    elif inclination_deg <= 20:
        return 1.20
    else:
        return 1.30  # For inclinations up to 30 degrees

def select_standard_motor(required_hp: float) -> float:
    """
    Select the next standard NEMA motor size.
    
    Args:
        required_hp: The calculated required horsepower
        
    Returns:
        The next standard NEMA motor size
        
    References:
    NEMA Standards Publication MG 1
    """
    standard_sizes = [0.25, 0.33, 0.5, 0.75, 1, 1.5, 2, 3, 5, 7.5, 10, 15, 20, 25, 30, 40, 50, 60, 75, 100, 125, 150]
    
    for size in standard_sizes:
        if size >= required_hp:
            return size
    
    # If required HP is larger than our standard sizes, return the largest
    return standard_sizes[-1]

def design_screw_conveyor(inlet_stream: Stream, config: ScrewConveyorConfig) -> dict:
    """
    Design a screw conveyor for handling corn stover in a D-Allulose production plant.
    
    This function implements the CEMA standard equations for screw conveyor design,
    including capacity calculation, horsepower requirements, and equipment sizing.
    
    Assumptions:
    - The material being conveyed is hammermill-ground corn stover
    - The conveyor operates under steady-state conditions
    - Standard CEMA design factors apply unless otherwise specified
    - The conveyor is horizontal or inclined (not vertical)
    
    Args:
        inlet_stream: A Stream object representing the material entering the conveyor
        config: A ScrewConveyorConfig object with the conveyor configuration parameters
        
    Returns:
        A dictionary containing:
        - output_stream: Stream leaving the conveyor (same as inlet for horizontal conveyor)
        - equipment_specs: Dictionary with conveyor design parameters and performance metrics
        
    References:
    1. CONVEY-USA. (n.d.). Screw Conveyor Catalog Engineering Manual.
    2. KWS. (2016). Screw Conveyor Engineering Guide Release 4.1.16.
    3. Martin Engineering. (n.d.). Stock MTO Screw Conveyor Components Catalog.
    4. Orthman. (2004). CEMA Screw Conveyor Catalog Engineering Manual.
    5. Thoreson, C. et al. (2010). "Corn stover densification methods and their large-scale logistical implications: preliminary analysis." ASABE.
    6. Zhou, Y. et al. (2008). "Physical property relationships of bulk corn stover particles."
    7. Crawford, N. et al. (2023). "Effects of physical and chemical preprocessing on the flowability of corn stover."
    """
    # Input validation
    if inlet_stream.mass_flow_kg_s <= 0:
        raise ValueError(f"Invalid mass flow rate: {inlet_stream.mass_flow_kg_s} kg/s")
    if inlet_stream.temperature_K < 273.15:
        raise ValueError(f"Temperature too low: {inlet_stream.temperature_K} K")
    if config.screw_diameter_in <= 0:
        raise ValueError(f"Invalid screw diameter: {config.screw_diameter_in} inches")
    if config.length_m <= 0:
        raise ValueError(f"Invalid conveyor length: {config.length_m} m")
    if config.material_factor <= 0:
        raise ValueError(f"Invalid material factor: {config.material_factor}")
    if config.trough_loading_percent not in [15, 30, 45]:
        raise ValueError(f"Invalid trough loading: {config.trough_loading_percent}%. Must be 15, 30, or 45")
    
    try:
        # --- 1. Property Calculations ---
        # Get bulk density from stream or use default for corn stover
        bulk_density_kg_m3 = inlet_stream.bulk_density_kg_m3
        if bulk_density_kg_m3 <= 0:
            # Use conservative bulk density for hammermill-ground corn stover
            # Range: 130-160 kg/m³ (8-10 lb/ft³) [Ref: Thoreson_2010_ASABE]
            # Using lower end of range for conservative design
            bulk_density_kg_m3 = 130.0  # Conservative value
            warnings.warn(f"Using conservative bulk density of {bulk_density_kg_m3} kg/m³ for corn stover")
        
        # Convert to lb/ft³ for CEMA calculations
        bulk_density_lb_ft3 = bulk_density_kg_m3 * 0.06243  # Conversion factor
        
        # --- 2. Capacity Calculation ---
        # Calculate required capacity in ft³/hr
        mass_flow_lb_hr = inlet_stream.mass_flow_kg_s * 2.20462 * 3600  # kg/s to lb/hr
        required_capacity_ft3_hr = mass_flow_lb_hr / bulk_density_lb_ft3
        
        # Get capacity per 1 RPM from CEMA tables
        # [Ref: Martin-Engineering-Stock-MTO-Screw-Conveyor-Components-Catalog.pdf]
        capacity_1rpm = {
            '6_inch': {'15%': 2.20, '30%': 4.40, '45%': 6.60},
            '9_inch': {'15%': 4.95, '30%': 9.90, '45%': 14.85},
            '10_inch': {'15%': 6.10, '30%': 12.20, '45%': 18.30},
            '12_inch': {'15%': 8.80, '30%': 17.60, '45%': 26.40},
            '14_inch': {'15%': 12.00, '30%': 24.00, '45%': 36.00},
            '16_inch': {'15%': 15.60, '30%': 31.20, '45%': 46.70},
            '18_inch': {'15%': 22.50, '30%': 45.00, '45%': 67.60},
            '20_inch': {'15%': 27.80, '30%': 55.60, '45%': 83.40},
            '24_inch': {'15%': 54.60, '30%': 109.00, '45%': 164.00}
        }
        
        # Find the closest standard screw diameter
        screw_diameter_key = f"{int(round(config.screw_diameter_in))}_inch"
        if screw_diameter_key not in capacity_1rpm:
            # Find the next larger standard diameter
            standard_diameters = sorted([int(d.split('_')[0]) for d in capacity_1rpm.keys()])
            for d in standard_diameters:
                if d >= config.screw_diameter_in:
                    screw_diameter_key = f"{d}_inch"
                    warnings.warn(f"Using next standard screw diameter: {d} inches")
                    break
            else:
                # If no larger diameter found, use the largest available
                screw_diameter_key = f"{standard_diameters[-1]}_inch"
                warnings.warn(f"Using largest standard screw diameter: {standard_diameters[-1]} inches")
        
        # Get capacity per 1 RPM for the selected diameter and loading
        # Fix: Use string formatting without decimal point for the loading key
        loading_key = f"{int(config.trough_loading_percent)}%"
        capacity_per_rpm = capacity_1rpm[screw_diameter_key][loading_key]
        
        # Calculate required RPM
        required_rpm = required_capacity_ft3_hr / capacity_per_rpm
        
        # Check against maximum recommended RPM
        # [Ref: Screw Conveyor Capacity | Engineering Guide]
        max_rpm_table = {
            '6_inch': 165, '9_inch': 150, '10_inch': 145, '12_inch': 145,
            '14_inch': 140, '16_inch': 130, '18_inch': 120, '20_inch': 110, '24_inch': 100
        }
        
        max_rpm = max_rpm_table.get(screw_diameter_key, 100)
        if config.max_rpm is not None:
            max_rpm = min(max_rpm, config.max_rpm)
        
        if required_rpm > max_rpm:
            warnings.warn(f"Required RPM ({required_rpm:.1f}) exceeds maximum recommended ({max_rpm}). Consider larger diameter.")
            required_rpm = max_rpm
        
        # Check tip speed for combustible dust
        # Tip speed limit: 1 m/s (197 ft/min) for combustible dust
        # [Note: While not explicitly in CEMA sources, this is a common safety practice]
        screw_diameter_ft = config.screw_diameter_in / 12
        tip_speed_ft_min = np.pi * screw_diameter_ft * required_rpm
        tip_speed_m_s = tip_speed_ft_min * 0.00508  # ft/min to m/s
        
        if tip_speed_m_s > 1.0:
            warnings.warn(f"Tip speed ({tip_speed_m_s:.2f} m/s) exceeds recommended limit for combustible dust (1.0 m/s)")
        
        # --- 3. Horsepower Calculation ---
        # Convert length to feet for CEMA calculations
        length_ft = config.length_m * 3.28084
        
        # Calculate inclination angle and factor
        lift_m = config.outlet_height_m - config.inlet_height_m
        inclination_deg = np.degrees(np.arctan(lift_m / config.length_m)) if config.length_m > 0 else 0
        inclination_factor = get_inclination_factor(inclination_deg)
        
        # Get diameter factor (Fd)
        # [Ref: Thomas-Conveyor-Company_Material-Handling-Product-Engineering-Guide-Catalog.pdf]
        diameter_factors = {
            6: 18.0, 9: 31.0, 10: 37.0, 12: 55.0, 14: 78.0,
            16: 106.0, 18: 135.0, 20: 165.0, 24: 235.0, 30: 365.0
        }
        screw_diameter_int = int(round(config.screw_diameter_in))
        fd = diameter_factors.get(screw_diameter_int, 235.0)  # Default to 24" value if not found
        
        # Get hanger bearing factor (Fb)
        # [Ref: Orthman_SC-2004-01_CEMA_Screw-Conveyor-Catalog-Engineering-Manual.pdf]
        hanger_bearing_factors = {
            'None': 1.0, 'Ball': 1.0, 'Roller': 1.0,
            'Babbitt': 1.7, 'Bronze': 1.7, 'Wood': 1.7,
            'Bronze Graphite': 1.7, 'Bronze Oil-Impregnated': 1.7,
            'Canvas Base Phenolic': 1.7, 'Wood Oil-Impregnated': 1.7,
            'Nylon': 2.0, 'Plastic': 2.0, 'Teflon': 2.0, 'UHMW': 2.0,
            'Martin Bronze': 2.0, 'Hard Iron': 4.4, 'Stellite': 4.4,
            'Ceramic': 4.4, 'White Iron Alloy': 4.4, 'Martin Hard Iron': 3.4
        }
        fb = hanger_bearing_factors.get(config.hanger_bearing_type, 1.0)
        
        # Calculate frictional horsepower (HPf)
        # HPf = (L × N × Fd × Fb) / 1,000,000
        # [Ref: CONVEY-USA_Screw-Conveyor-Catalog-Engineering-Manual.pdf]
        hp_friction = (length_ft * required_rpm * fd * fb) / 1000000
        
        # Get flight factor (Ff)
        # [Ref: Martin-Engineering-Stock-MTO-Screw-Conveyor-Components-Catalog.pdf]
        flight_factors = {
            'Standard': {'15%': 1.00, '30%': 1.00, '45%': 1.00},
            'Cut': {'15%': 1.10, '30%': 1.15, '45%': 1.20},
            'Cut-and-Folded': {'15%': 0, '30%': 1.50, '45%': 1.70},
            'Ribbon': {'15%': 1.05, '30%': 1.14, '45%': 1.20}
        }
        ff = flight_factors.get(config.flight_type, {'15%': 1.0, '30%': 1.0, '45%': 1.0})
        ff = ff.get(loading_key, 1.0)
        
        if ff == 0:
            warnings.warn(f"Flight type '{config.flight_type}' not recommended for {loading_key} loading")
            ff = 1.0
        
        # Get paddle factor (Fp)
        # [Ref: Conveyor-Engineering-Manufacturing_2012_Screw-conveyor-components-and-design-manual.pdf]
        paddle_factors = {0: 1.0, 1: 1.29, 2: 1.58, 3: 1.87, 4: 2.16}
        fp = paddle_factors.get(config.paddle_count, 1.0)
        
        # Calculate material horsepower (HPm) with inclination factor
        # HPm = (C × L × W × Ff × Fm × Fp × Fi) / 1,000,000
        # [Ref: Thomas-Conveyor-Company_Material-Handling-Product-Engineering-Guide-Catalog.pdf]
        hp_material = (required_capacity_ft3_hr * length_ft * bulk_density_lb_ft3 * 
                      ff * config.material_factor * fp * inclination_factor) / 1000000
        
        # Calculate total shaft horsepower (TSHP)
        total_shaft_hp = hp_friction + hp_material
        
        # Get overload factor (Fo)
        # [Ref: Martin-Engineering-Stock-MTO-Screw-Conveyor-Components-Catalog.pdf]
        if total_shaft_hp > 5.2:
            overload_factor = 1.0
        else:
            # Interpolate from table values
            overload_table = {
                0.5: 2.47, 1.0: 2.03, 1.5: 1.78, 2.0: 1.60,
                2.5: 1.46, 3.0: 1.34, 3.5: 1.24, 4.0: 1.16,
                4.5: 1.09, 5.0: 1.02, 5.2: 1.0
            }
            
            # Find the two closest values for interpolation
            hp_values = sorted(overload_table.keys())
            lower_hp = 0
            upper_hp = 0
            
            for i in range(len(hp_values) - 1):
                if hp_values[i] <= total_shaft_hp <= hp_values[i + 1]:
                    lower_hp = hp_values[i]
                    upper_hp = hp_values[i + 1]
                    break
            
            if lower_hp == 0 and upper_hp == 0:
                # If total_shaft_hp is outside the table range
                if total_shaft_hp < hp_values[0]:
                    overload_factor = overload_table[hp_values[0]]
                else:
                    overload_factor = overload_table[hp_values[-1]]
            else:
                # Linear interpolation
                lower_fo = overload_table[lower_hp]
                upper_fo = overload_table[upper_hp]
                overload_factor = lower_fo + (upper_fo - lower_fo) * (total_shaft_hp - lower_hp) / (upper_hp - lower_hp)
        
        # Get drive efficiency (e)
        # [Ref: CONVEY-USA_Screw-Conveyor-Catalog-Engineering-Manual.pdf]
        drive_efficiencies = {
            'Screw Drive or Shaft Mount With V-Belt': 0.85,
            'V-Belt to Helical Gear and Coupling': 0.85,
            'Motor Reducer With Chain Drive': 0.85,
            'Motor Reducer With Coupling': 0.95
        }
        drive_efficiency = drive_efficiencies.get(config.drive_type, 0.85)
        
        # Calculate required motor horsepower
        motor_hp = (total_shaft_hp * overload_factor) / drive_efficiency
        
        # Select standard motor size
        selected_motor_hp = select_standard_motor(motor_hp)
        
        # --- 4. Prepare Outputs ---
        # For a horizontal or inclined conveyor, the output stream is the same as the inlet
        # If the conveyor is vertical, there might be changes in properties, but that's not covered here
        output_stream = Stream(
            stream_id=inlet_stream.stream_id + "_out",
            location=inlet_stream.location + "_conveyor_outlet",
            mass_flow_kg_s=inlet_stream.mass_flow_kg_s,
            temperature_K=inlet_stream.temperature_K,
            pressure_Pa=inlet_stream.pressure_Pa,
            composition=inlet_stream.composition,
            phase=inlet_stream.phase,
            bulk_density_kg_m3=inlet_stream.bulk_density_kg_m3,
            particle_size_p80_um=inlet_stream.particle_size_p80_um
        )
        
        # Prepare equipment specifications
        equipment_specs = {
            'type': 'Screw Conveyor',
            'length_m': config.length_m,
            'screw_diameter_in': int(round(config.screw_diameter_in)),
            'actual_screw_diameter_in': config.screw_diameter_in,
            'trough_loading_percent': config.trough_loading_percent,
            'required_rpm': required_rpm,
            'max_rpm': max_rpm,
            'tip_speed_m_s': tip_speed_m_s,
            'capacity_ft3_hr': required_capacity_ft3_hr,
            'material_factor': config.material_factor,
            'hanger_bearing_type': config.hanger_bearing_type,
            'flight_type': config.flight_type,
            'paddle_count': config.paddle_count,
            'drive_type': config.drive_type,
            'lift_m': lift_m,
            'inclination_deg': inclination_deg,
            'inclination_factor': inclination_factor,
            'hp_friction': hp_friction,
            'hp_material': hp_material,
            'total_shaft_hp': total_shaft_hp,
            'overload_factor': overload_factor,
            'drive_efficiency': drive_efficiency,
            'calculated_motor_hp': motor_hp,
            'selected_motor_hp': selected_motor_hp,
            'motor_hp': motor_hp,  # Add motor_hp for backward compatibility
            'calculated_motor_kw': motor_hp * 0.7457,  # HP to kW conversion
            'selected_motor_kw': selected_motor_hp * 0.7457
        }
        
        return {
            'output_stream': output_stream,
            'equipment_specs': equipment_specs
        }
        
    except Exception as e:
        # Handle numerical errors
        warnings.warn(f"Calculation failed: {e}. Using simplified model.")
        # Implement fallback solution
        return simplified_screw_conveyor_model(inlet_stream, config)

def simplified_screw_conveyor_model(inlet_stream: Stream, config: ScrewConveyorConfig) -> dict:
    """
    Simplified screw conveyor model for fallback when detailed calculations fail.
    
    This model uses basic assumptions and simplified calculations to provide a
    reasonable estimate when the full model encounters issues.
    """
    warnings.warn("Using simplified screw conveyor model - results may be less accurate")
    
    # Use default values for key parameters
    bulk_density_kg_m3 = inlet_stream.bulk_density_kg_m3 if inlet_stream.bulk_density_kg_m3 > 0 else 130.0
    
    # Simple capacity calculation
    mass_flow_lb_hr = inlet_stream.mass_flow_kg_s * 2.20462 * 3600
    required_capacity_ft3_hr = mass_flow_lb_hr / (bulk_density_kg_m3 * 0.06243)
    
    # Estimate RPM based on screw diameter
    estimated_rpm = min(50, 100 / config.screw_diameter_in)
    
    # Calculate lift and inclination
    lift_m = config.outlet_height_m - config.inlet_height_m
    inclination_deg = np.degrees(np.arctan(lift_m / config.length_m)) if config.length_m > 0 else 0
    inclination_factor = get_inclination_factor(inclination_deg)
    
    # Simple horsepower estimate (1 HP per 1000 lb/hr for corn stover, adjusted for material factor and inclination)
    base_hp = max(1.0, mass_flow_lb_hr / 1000)
    motor_hp = base_hp * config.material_factor * inclination_factor
    
    # Select standard motor size
    selected_motor_hp = select_standard_motor(motor_hp)
    
    # Prepare output stream (same as input)
    output_stream = Stream(
        stream_id=inlet_stream.stream_id + "_out",
        location=inlet_stream.location + "_conveyor_outlet",
        mass_flow_kg_s=inlet_stream.mass_flow_kg_s,
        temperature_K=inlet_stream.temperature_K,
        pressure_Pa=inlet_stream.pressure_Pa,
        composition=inlet_stream.composition,
        phase=inlet_stream.phase,
        bulk_density_kg_m3=inlet_stream.bulk_density_kg_m3,
        particle_size_p80_um=inlet_stream.particle_size_p80_um
    )
    
    # Prepare equipment specifications
    equipment_specs = {
        'type': 'Screw Conveyor (Simplified Model)',
        'length_m': config.length_m,
        'screw_diameter_in': int(round(config.screw_diameter_in)),
        'actual_screw_diameter_in': config.screw_diameter_in,
        'trough_loading_percent': config.trough_loading_percent,
        'required_rpm': estimated_rpm,
        'max_rpm': 100,
        'tip_speed_m_s': np.pi * (config.screw_diameter_in / 12 / 3.28084) * estimated_rpm,
        'capacity_ft3_hr': required_capacity_ft3_hr,
        'material_factor': config.material_factor,
        'hanger_bearing_type': config.hanger_bearing_type,
        'flight_type': config.flight_type,
        'paddle_count': config.paddle_count,
        'drive_type': config.drive_type,
        'lift_m': lift_m,
        'inclination_deg': inclination_deg,
        'inclination_factor': inclination_factor,
        'hp_friction': 0,
        'hp_material': 0,
        'total_shaft_hp': 0,
        'overload_factor': 1.0,
        'drive_efficiency': 0.85,
        'calculated_motor_hp': motor_hp,
        'selected_motor_hp': selected_motor_hp,
        'motor_hp': motor_hp,  # Add motor_hp for backward compatibility
        'calculated_motor_kw': motor_hp * 0.7457,
        'selected_motor_kw': selected_motor_hp * 0.7457
    }
    
    return {
        'output_stream': output_stream,
        'equipment_specs': equipment_specs
    }

if __name__ == "__main__":
    # Test case for screw conveyor model
    test_stream = Stream(
        stream_id="test_stream",
        location="test_location",
        mass_flow_kg_s=0.5,  # 0.5 kg/s = 1800 kg/hr = ~3970 lb/hr
        temperature_K=298.15,
        pressure_Pa=101325,
        composition={'corn_stover': 1.0},
        bulk_density_kg_m3=140.0,  # Hammermill-ground corn stover
        particle_size_p80_um=1000.0
    )
    
    test_config = ScrewConveyorConfig(
        length_m=10.0,  # 10 meters = ~33 feet
        screw_diameter_in=16.0,  # 16 inches
        inlet_height_m=1.0,
        outlet_height_m=3.0,  # 2 meters lift
        material_factor=1.6,  # Data-supported value for corn stover
        trough_loading_percent=15.0,  # Recommended for sluggish materials
        hanger_bearing_type='None',  # No hanger bearings for short conveyor
        flight_type='Standard',  # Standard flights
        paddle_count=0,  # No paddles
        drive_type='Motor Reducer With Coupling'
    )
    
    # Run the design
    result = design_screw_conveyor(test_stream, test_config)
    
    # Print results for verification
    print("Screw Conveyor Design Results:")
    print(f"Mass Flow Rate: {test_stream.mass_flow_kg_s} kg/s")
    print(f"Bulk Density: {test_stream.bulk_density_kg_m3} kg/m³")
    print(f"Screw Diameter: {result['equipment_specs']['screw_diameter_in']} inches")
    print(f"Required RPM: {result['equipment_specs']['required_rpm']:.1f}")
    print(f"Tip Speed: {result['equipment_specs']['tip_speed_m_s']:.2f} m/s")
    print(f"Inclination: {result['equipment_specs']['inclination_deg']:.1f}°")
    print(f"Inclination Factor: {result['equipment_specs']['inclination_factor']:.2f}")
    print(f"Calculated Motor HP: {result['equipment_specs']['calculated_motor_hp']:.2f}")
    print(f"Selected Motor HP: {result['equipment_specs']['selected_motor_hp']:.2f}")
    print(f"Selected Motor kW: {result['equipment_specs']['selected_motor_kw']:.2f}")
    
    # Verify mass balance
    assert abs(result['output_stream'].mass_flow_kg_s - test_stream.mass_flow_kg_s) < 1e-6
    print("\nMass balance verified!")