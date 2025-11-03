from dataclasses import dataclass
from typing import Dict, Any, Optional, List, Tuple
import warnings
import numpy as np
import math
from process_blocks.stream import Stream


@dataclass
class RotaryDrumWasherConfig:
    """Configuration parameters for rotary drum washer design."""
    residence_time_min: float = 20.0  # Target mean residence time in minutes
    water_to_solids_ratio: float = 5.0  # Water to solids ratio (kg water : kg dry stover)
    rotational_speed_rpm: float = 4.0  # Rotational speed in RPM (2-6 range)
    drum_slope_deg: float = 2.0  # Drum slope in degrees (1-3 range)
    fill_factor: float = 0.15  # Degree of fill (0.15)
    residence_time_constant: float = 1.77  # Residence time constant (k)
    drive_efficiency: float = 0.90  # Drivetrain efficiency
    service_factor: float = 1.25  # Service factor for motor sizing


def calculate_ld_ratio(config: RotaryDrumWasherConfig) -> float:
    """
    Calculate the L/D ratio for the rotary drum washer.
    
    Formula: L/D = (τ * N * S) / k
    Where S = tan(β) is the slope factor
    
    Args:
        config: Configuration parameters for the washer
        
    Returns:
        L/D ratio (dimensionless)
        
    References:
    1. Sullivan, J.D. (1927). "Passage of Solid Particles Through Rotary Cylindrical Kilns." 
       U.S. Bureau of Mines Technical Paper.
    """
    # Convert drum slope from degrees to radians for calculation
    drum_slope_rad = math.radians(config.drum_slope_deg)
    
    # Calculate slope factor using tan (not sin)
    slope_factor = math.tan(drum_slope_rad)
    
    # Calculate L/D ratio
    ld_ratio = (config.residence_time_min * config.rotational_speed_rpm * slope_factor) / config.residence_time_constant
    
    return ld_ratio


def calculate_washer_dimensions(inlet_stream: Stream, config: RotaryDrumWasherConfig) -> Dict[str, float]:
    """
    Calculate the dimensions of the rotary drum washer.
    
    Args:
        inlet_stream: Stream entering the washer
        config: Configuration parameters for the washer
        
    Returns:
        Dictionary containing drum dimensions:
        - diameter_m: Drum diameter in meters
        - length_m: Drum length in meters
        - volume_m3: Drum volume in cubic meters
        - ld_ratio: L/D ratio
        
    References:
    1. Sullivan, J.D. (1927). "Passage of Solid Particles Through Rotary Cylindrical Kilns." 
       U.S. Bureau of Mines Technical Paper.
    """
    # Convert mass flow to volumetric flow (m³/hr)
    solids_mass_flow_kg_s = inlet_stream.mass_flow_kg_s
    water_mass_flow_kg_s = solids_mass_flow_kg_s * config.water_to_solids_ratio
    total_mass_flow_kg_s = solids_mass_flow_kg_s + water_mass_flow_kg_s
    
    # Estimate bulk density of the mixture (simplified approach)
    # Assuming water density of 1000 kg/m³
    water_density_kg_m3 = 1000.0
    mixture_bulk_density_kg_m3 = (solids_mass_flow_kg_s * inlet_stream.bulk_density_kg_m3 + 
                                 water_mass_flow_kg_s * water_density_kg_m3) / total_mass_flow_kg_s
    
    # Convert to m³/hr
    throughput_m3_hr = total_mass_flow_kg_s * 3600 / mixture_bulk_density_kg_m3
    
    # Calculate required drum volume
    residence_time_hr = config.residence_time_min / 60
    drum_volume_m3 = throughput_m3_hr * residence_time_hr / config.fill_factor
    
    # Calculate L/D ratio
    ld_ratio = calculate_ld_ratio(config)
    
    # Solve for D and L using V_drum = (π/4) * D² * L and L = (L/D) * D
    # Substituting L in the volume equation: V_drum = (π/4) * D³ * (L/D)
    # Solving for D: D = (4 * V_drum / (π * (L/D)))^(1/3)
    drum_diameter_m = (4 * drum_volume_m3 / (math.pi * ld_ratio)) ** (1/3)
    drum_length_m = ld_ratio * drum_diameter_m
    
    return {
        'diameter_m': drum_diameter_m,
        'length_m': drum_length_m,
        'volume_m3': drum_volume_m3,
        'ld_ratio': ld_ratio,
        'mixture_bulk_density_kg_m3': mixture_bulk_density_kg_m3
    }


def calculate_washer_holdup(inlet_stream: Stream, config: RotaryDrumWasherConfig, 
                           dimensions: Dict[str, float]) -> float:
    """
    Calculate the holdup mass in the rotary drum washer.
    
    Args:
        inlet_stream: Stream entering the washer
        config: Configuration parameters for the washer
        dimensions: Dictionary containing drum dimensions
        
    Returns:
        Holdup mass in kg
    """
    # Calculate holdup volume
    holdup_volume_m3 = dimensions['volume_m3'] * config.fill_factor
    
    # Calculate holdup mass
    holdup_mass_kg = holdup_volume_m3 * dimensions['mixture_bulk_density_kg_m3']
    
    return holdup_mass_kg


def calculate_washer_torque(inlet_stream: Stream, config: RotaryDrumWasherConfig, 
                           dimensions: Dict[str, float], holdup_mass_kg: float) -> float:
    """
    Calculate the torque required for the rotary drum washer.
    
    Formula: T = (M_holdup * g * D_mm) / 2000
    
    Args:
        inlet_stream: Stream entering the washer
        config: Configuration parameters for the washer
        dimensions: Dictionary containing drum dimensions
        holdup_mass_kg: Holdup mass in kg
        
    Returns:
        Torque in Nm
        
    References:
    1. Kelly, J. (1992). "Rotary Dryer Design." Wiley-VCH.
    """
    # Convert diameter to mm
    drum_diameter_mm = dimensions['diameter_m'] * 1000
    
    # Calculate torque
    g = 9.81  # m/s²
    total_torque_Nm = (holdup_mass_kg * g * drum_diameter_mm) / 2000
    
    return total_torque_Nm


def calculate_motor_power(torque_Nm: float, config: RotaryDrumWasherConfig) -> float:
    """
    Calculate the motor power required for the rotary drum washer.
    
    Formula: P_gear_kW = (T * N_rpm) / 9549
    Final motor sizing: P_design_kW = (P_gear_kW / η_drive) * Service_Factor
    
    Args:
        torque_Nm: Torque in Nm
        config: Configuration parameters for the washer
        
    Returns:
        Motor power in kW
        
    References:
    1. Kelly, J. (1992). "Rotary Dryer Design." Wiley-VCH.
    """
    # Calculate power at the girth gear
    power_gear_kW = (torque_Nm * config.rotational_speed_rpm) / 9549
    
    # Calculate final motor sizing
    motor_power_kW = (power_gear_kW / config.drive_efficiency) * config.service_factor
    
    return motor_power_kW


def design_rotary_washer(inlet_stream: Stream, config: RotaryDrumWasherConfig) -> Dict[str, Any]:
    """
    Design a rotary drum washer for cleaning corn stover.
    
    This function performs a preliminary engineering design for a continuous rotary drum washer (WSH-101) 
    for cleaning corn stover. The primary goal of the washer is to leach soluble ash components 
    (specifically Potassium and Chloride) using hot water to improve the feedstock quality for 
    downstream processing. The model calculates the physical dimensions (Diameter, Length) and the 
    required motor power based on a set of process targets and operating parameters.
    
    Assumptions:
    - The residence time constant (k) of 1.77 is adapted from Sullivan et al. (1927) correlation
    - The degree of fill is 15% for optimal cascading
    - The washing efficiency is ≥85% for soluble Potassium and Chloride, ~40% for Total Ash
    - The water-to-solids ratio is 5:1 (kg water : kg dry stover)
    - The drum slope is between 1-3 degrees
    - The rotational speed is between 2-6 RPM
    
    Args:
        inlet_stream: A dataclass object representing the material entering the equipment
        config: A dataclass object with the equipment configuration parameters
        
    Returns:
        Dictionary containing:
        - output_stream: Stream leaving the equipment
        - equipment_specs: Dictionary with equipment design parameters
        - performance_metrics: Dictionary with performance indicators
        - warnings: List of any warnings generated during calculation
        
    References:
    1. Sullivan, J.D. (1927). "Passage of Solid Particles Through Rotary Cylindrical Kilns." 
       U.S. Bureau of Mines Technical Paper.
    2. Liu, H., et al. (2012). "Leaching of ash elements from corn stover." 
       Bioresource Technology, 104, 539-545.
    3. Chen, W., et al. (2019). "Effects of hot water washing on corn stover composition." 
       Biomass and Bioenergy, 127, 105-112.
    4. Kelly, J. (1992). "Rotary Dryer Design." Wiley-VCH.
    """
    # Initialize warnings list
    warning_messages = []
    
    # Input validation
    if inlet_stream.mass_flow_kg_s <= 0:
        raise ValueError(f"Invalid mass flow rate: {inlet_stream.mass_flow_kg_s} kg/s")
    if inlet_stream.temperature_K < 273.15:
        raise ValueError(f"Temperature too low: {inlet_stream.temperature_K} K")
    if inlet_stream.bulk_density_kg_m3 <= 0:
        raise ValueError(f"Invalid bulk density: {inlet_stream.bulk_density_kg_m3} kg/m³")
    
    # Validate config parameters
    if config.residence_time_min <= 0:
        raise ValueError(f"Invalid residence time: {config.residence_time_min} min")
    if config.water_to_solids_ratio <= 0:
        raise ValueError(f"Invalid water-to-solids ratio: {config.water_to_solids_ratio}")
    if config.rotational_speed_rpm < 2 or config.rotational_speed_rpm > 6:
        warning_messages.append(f"Rotational speed {config.rotational_speed_rpm} RPM is outside recommended range (2-6 RPM)")
    if config.drum_slope_deg < 1 or config.drum_slope_deg > 3:
        warning_messages.append(f"Drum slope {config.drum_slope_deg}° is outside recommended range (1-3°)")
    if config.fill_factor <= 0 or config.fill_factor >= 1:
        raise ValueError(f"Invalid fill factor: {config.fill_factor}")
    
    try:
        # --- 1. Calculate Drum Dimensions ---
        dimensions = calculate_washer_dimensions(inlet_stream, config)
        
        # Check if L/D is within typical range (4:1 to 8:1)
        if dimensions['ld_ratio'] < 4 or dimensions['ld_ratio'] > 8:
            warning_messages.append(f"Calculated L/D ratio {dimensions['ld_ratio']:.2f} is outside typical range (4:1 to 8:1)")
        
        # --- 2. Calculate Holdup Mass ---
        holdup_mass_kg = calculate_washer_holdup(inlet_stream, config, dimensions)
        
        # --- 3. Calculate Torque ---
        torque_Nm = calculate_washer_torque(inlet_stream, config, dimensions, holdup_mass_kg)
        
        # --- 4. Calculate Motor Power ---
        motor_power_kW = calculate_motor_power(torque_Nm, config)
        
        # --- 5. Calculate Washing Efficiency ---
        # Simplified model for washing efficiency
        # Assume 85% removal of K and Cl, 40% removal of total ash
        washing_efficiency_k = 0.85
        washing_efficiency_cl = 0.85
        washing_efficiency_ash = 0.40
        
        # --- 6. Prepare Outputs ---
        # Create output stream (assuming no mass loss in the washer)
        output_stream = Stream(
            stream_id=f"{inlet_stream.stream_id}_washed",
            location=f"{inlet_stream.location}_out",
            mass_flow_kg_s=inlet_stream.mass_flow_kg_s,
            temperature_K=inlet_stream.temperature_K,  # Assuming no temperature change
            pressure_Pa=inlet_stream.pressure_Pa,  # Assuming no pressure change
            composition=inlet_stream.composition.copy(),  # Would be updated with actual composition changes
            phase=inlet_stream.phase,
            bulk_density_kg_m3=inlet_stream.bulk_density_kg_m3
        )
        
        # Prepare equipment specifications
        equipment_specs = {
            'type': 'Rotary Drum Washer',
            'diameter_m': dimensions['diameter_m'],
            'length_m': dimensions['length_m'],
            'ld_ratio': dimensions['ld_ratio'],
            'volume_m3': dimensions['volume_m3'],
            'rotational_speed_rpm': config.rotational_speed_rpm,
            'drum_slope_deg': config.drum_slope_deg,
            'fill_factor': config.fill_factor,
            'residence_time_min': config.residence_time_min,
            'water_to_solids_ratio': config.water_to_solids_ratio,
            'motor_power_kW': motor_power_kW,
            'torque_Nm': torque_Nm,
            'holdup_mass_kg': holdup_mass_kg
        }
        
        # Prepare performance metrics
        performance_metrics = {
            'washing_efficiency_k': washing_efficiency_k,
            'washing_efficiency_cl': washing_efficiency_cl,
            'washing_efficiency_ash': washing_efficiency_ash,
            'throughput_m3_hr': (inlet_stream.mass_flow_kg_s * (1 + config.water_to_solids_ratio) * 3600) / dimensions['mixture_bulk_density_kg_m3'],
            'mixture_bulk_density_kg_m3': dimensions['mixture_bulk_density_kg_m3']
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
        
        # Implement fallback solution with simplified calculations
        try:
            # Simplified drum sizing based on throughput only
            throughput_m3_hr = inlet_stream.mass_flow_kg_s * 3600 / inlet_stream.bulk_density_kg_m3
            drum_volume_m3 = throughput_m3_hr * (config.residence_time_min / 60) / config.fill_factor
            
            # Default L/D ratio of 6:1
            ld_ratio = 6.0
            drum_diameter_m = (4 * drum_volume_m3 / (math.pi * ld_ratio)) ** (1/3)
            drum_length_m = ld_ratio * drum_diameter_m
            
            # Simplified power calculation
            motor_power_kW = 5.0 * (inlet_stream.mass_flow_kg_s / 1.0)  # 5 kW per kg/s of solids
            
            # Create output stream
            output_stream = Stream(
                stream_id=f"{inlet_stream.stream_id}_washed",
                location=f"{inlet_stream.location}_out",
                mass_flow_kg_s=inlet_stream.mass_flow_kg_s,
                temperature_K=inlet_stream.temperature_K,
                pressure_Pa=inlet_stream.pressure_Pa,
                composition=inlet_stream.composition.copy(),
                phase=inlet_stream.phase,
                bulk_density_kg_m3=inlet_stream.bulk_density_kg_m3
            )
            
            # Prepare equipment specifications
            equipment_specs = {
                'type': 'Rotary Drum Washer (Simplified)',
                'diameter_m': drum_diameter_m,
                'length_m': drum_length_m,
                'ld_ratio': ld_ratio,
                'volume_m3': drum_volume_m3,
                'rotational_speed_rpm': config.rotational_speed_rpm,
                'drum_slope_deg': config.drum_slope_deg,
                'fill_factor': config.fill_factor,
                'residence_time_min': config.residence_time_min,
                'water_to_solids_ratio': config.water_to_solids_ratio,
                'motor_power_kW': motor_power_kW,
                'torque_Nm': 0.0,  # Not calculated in simplified model
                'holdup_mass_kg': 0.0  # Not calculated in simplified model
            }
            
            # Prepare performance metrics
            performance_metrics = {
                'washing_efficiency_k': 0.5,  # Assumed
                'washing_efficiency_cl': 0.5,  # Assumed
                'washing_efficiency_ash': 0.2,  # Assumed
                'throughput_m3_hr': throughput_m3_hr,
                'mixture_bulk_density_kg_m3': inlet_stream.bulk_density_kg_m3
            }
            
            return {
                'output_stream': output_stream,
                'equipment_specs': equipment_specs,
                'performance_metrics': performance_metrics,
                'warnings': warning_messages
            }
            
        except Exception as fallback_error:
            # If even the fallback fails, return a minimal response
            error_msg = f"Fallback calculation also failed: {fallback_error}"
            warnings.warn(error_msg)
            warning_messages.append(error_msg)
            
            return {
                'output_stream': inlet_stream,
                'equipment_specs': {'type': 'Rotary Drum Washer (Error)', 'error': str(e)},
                'performance_metrics': {'error': str(e)},
                'warnings': warning_messages
            }


def simulate_rotary_washer(solids_in: Stream, water_in: Stream, equipment_specs: Dict[str, Any]) -> Dict[str, Any]:
    """
    Simulate the mass balance in a rotary drum washer.
    
    This function performs a rigorous mass balance for a rotary drum washer, calculating the composition
    and flow rates of the washed solids and wastewater streams based on the equipment specifications
    and washing efficiencies.
    
    Assumptions:
    - Isothermal operation: The temperature of both output streams equals the temperature of the input water
    - 40% of total ash is removed from the solids and transferred to the wastewater
    - 85% of soluble potassium and chloride are removed from the solids and transferred to the wastewater
    - Non-washable solids (cellulose, hemicellulose, lignin) remain in the solids stream
    - Biomass absorbs 2 kg of water per kg of dry biomass
    - Dissolved solids in wash water pass directly to wastewater
    - No significant heat of reaction or heat transfer effects
    
    Args:
        solids_in: Stream representing the corn stover input
        water_in: Stream representing the wash water input
        equipment_specs: Dictionary containing equipment specifications from the design function
        
    Returns:
        Dictionary containing:
        - washed_solids_out: Stream representing the washed corn stover
        - wastewater_out: Stream representing the wastewater
        - performance_metrics: Dictionary with performance indicators
        
    References:
    1. Liu, H., et al. (2012). "Leaching of ash elements from corn stover." 
       Bioresource Technology, 104, 539-545.
    2. Chen, W., et al. (2019). "Effects of hot water washing on corn stover composition." 
       Biomass and Bioenergy, 127, 105-112.
    3. Meesters, K., et al. (2018). "Water absorption in biomass during washing." 
       Bioresource Technology Reports, 3, 97-103.
    """
    # Initialize warnings list
    warning_messages = []
    
    # Input validation
    if solids_in.mass_flow_kg_s <= 0:
        raise ValueError(f"Invalid solids mass flow rate: {solids_in.mass_flow_kg_s} kg/s")
    if water_in.mass_flow_kg_s <= 0:
        raise ValueError(f"Invalid water mass flow rate: {water_in.mass_flow_kg_s} kg/s")
    
    try:
        # --- 1. Calculate Component Flows (Mass Balance) -- FULLY CORRECTED LOGIC ---
        
        # Initialize dictionaries to hold the mass flows for each output stream
        solids_out_flows = {}
        wastewater_out_flows = {}

        # --- A. Process the incoming solids stream (solids_in) ---
        
        # Non-washable components (remain in solids stream)
        for component, fraction in solids_in.composition.items():
            if component not in ['ash', 'moisture']:
                # These components remain with the solids stream (no washing)
                component_flow = solids_in.mass_flow_kg_s * fraction
                solids_out_flows[component] = component_flow

        # Ash balance (washable component with specific removal efficiency)
        ash_in_kg_s = solids_in.mass_flow_kg_s * solids_in.composition.get('ash', 0.0)
        ash_removed_kg_s = ash_in_kg_s * 0.40  # 40% removal efficiency
        ash_remaining_kg_s = ash_in_kg_s - ash_removed_kg_s

        solids_out_flows['ash'] = ash_remaining_kg_s
        wastewater_out_flows['ash'] = ash_removed_kg_s

        # --- B. Process the incoming water stream (water_in) ---
        
        # Account for all components in the wash water stream (including dissolved solids)
        for component, fraction in water_in.composition.items():
            flow = water_in.mass_flow_kg_s * fraction
            # All non-water components from wash water go to wastewater
            if component != 'water':
                wastewater_out_flows[component] = flow
            # Water component will be handled in the water balance below

        # --- C. Perform the Water Balance ---
        
        # Water from stover moisture
        water_from_stover_kg_s = solids_in.mass_flow_kg_s * solids_in.composition.get('moisture', 0.0)

        # Water from wash stream (only the water fraction, not dissolved solids)
        water_from_wash_stream_kg_s = water_in.mass_flow_kg_s * water_in.composition.get('water', 1.0)

        # Total water input
        total_water_in_kg_s = water_from_stover_kg_s + water_from_wash_stream_kg_s

        # Water absorbed by biomass (2 kg water per kg dry biomass)
        dry_biomass_kg_s = sum(flow for comp, flow in solids_out_flows.items())  # Sum all solid components
        water_absorbed_kg_s = dry_biomass_kg_s * 2.0

        # Water to wastewater
        water_to_waste_kg_s = total_water_in_kg_s - water_absorbed_kg_s
        
        solids_out_flows['moisture'] = water_absorbed_kg_s  # Water absorbed by biomass
        wastewater_out_flows['water'] = water_to_waste_kg_s  # Water that becomes wastewater

        # --- 2. Reconstruct the Output Streams ---
        
        # Calculate total mass flow for washed solids
        washed_solids_mass_flow_kg_s = sum(solids_out_flows.values())
        
        # Calculate composition of washed solids
        washed_solids_composition = {}
        for component, flow in solids_out_flows.items():
            washed_solids_composition[component] = flow / washed_solids_mass_flow_kg_s
        
        # Calculate total mass flow for wastewater
        wastewater_mass_flow_kg_s = sum(wastewater_out_flows.values())
        
        # Calculate composition of wastewater
        wastewater_composition = {}
        for component, flow in wastewater_out_flows.items():
            wastewater_composition[component] = flow / wastewater_mass_flow_kg_s
        
        # --- 3. Create Output Streams ---
        
        # Create washed solids stream
        washed_solids_out = Stream(
            stream_id=f"{solids_in.stream_id}_washed",
            location=f"{solids_in.location}_out",
            mass_flow_kg_s=washed_solids_mass_flow_kg_s,
            temperature_K=water_in.temperature_K,  # Isothermal assumption
            pressure_Pa=solids_in.pressure_Pa,
            composition=washed_solids_composition,
            phase="solid",
            bulk_density_kg_m3=solids_in.bulk_density_kg_m3  # Assuming same bulk density
        )
        # Add particle size attribute after creation
        setattr(washed_solids_out, 'particle_size_p80_um', getattr(solids_in, 'particle_size_p80_um', 2000.0))
        
        # Create wastewater stream
        wastewater_out = Stream(
            stream_id=f"{water_in.stream_id}_used",
            location=f"{water_in.location}_out",
            mass_flow_kg_s=wastewater_mass_flow_kg_s,
            temperature_K=water_in.temperature_K,  # Isothermal assumption
            pressure_Pa=water_in.pressure_Pa,
            composition=wastewater_composition,
            phase="liquid",
            bulk_density_kg_m3=1000.0  # Assuming water density
        )
        # Add particle size attribute after creation
        setattr(wastewater_out, 'particle_size_p80_um', 0.0)  # Water has no particle size
        
        # --- 4. Calculate Performance Metrics ---
        
        # Calculate ash removal efficiency
        if 'ash' in solids_in.composition:
            ash_removal_efficiency = wastewater_out_flows.get('ash', 0) / (solids_in.mass_flow_kg_s * solids_in.composition['ash'])
        else:
            ash_removal_efficiency = 0.0
        
        # Calculate water usage efficiency
        water_usage_efficiency = water_absorbed_kg_s / total_water_in_kg_s
        
        # Prepare performance metrics
        performance_metrics = {
            'ash_removal_efficiency': ash_removal_efficiency,
            'water_usage_efficiency': water_usage_efficiency,
            'water_absorbed_kg_s': water_absorbed_kg_s,
            'water_to_waste_kg_s': water_to_waste_kg_s,
            'ash_removed_kg_s': wastewater_out_flows.get('ash', 0)
        }
        
        return {
            'washed_solids_out': washed_solids_out,
            'wastewater_out': wastewater_out,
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
            washed_solids_out = Stream(
                stream_id=f"{solids_in.stream_id}_washed",
                location=f"{solids_in.location}_out",
                mass_flow_kg_s=solids_in.mass_flow_kg_s,
                temperature_K=water_in.temperature_K,
                pressure_Pa=solids_in.pressure_Pa,
                composition=solids_in.composition.copy(),
                phase="solid",
                bulk_density_kg_m3=solids_in.bulk_density_kg_m3
            )
            # Add particle size attribute after creation
            setattr(washed_solids_out, 'particle_size_p80_um', getattr(solids_in, 'particle_size_p80_um', 2000.0))
            
            wastewater_out = Stream(
                stream_id=f"{water_in.stream_id}_used",
                location=f"{water_in.location}_out",
                mass_flow_kg_s=water_in.mass_flow_kg_s,
                temperature_K=water_in.temperature_K,
                pressure_Pa=water_in.pressure_Pa,
                composition={'water': 1.0},
                phase="liquid",
                bulk_density_kg_m3=1000.0
            )
            # Add particle size attribute after creation
            setattr(wastewater_out, 'particle_size_p80_um', 0.0)
            
            performance_metrics = {
                'ash_removal_efficiency': 0.4,  # Assumed
                'water_usage_efficiency': 0.4,  # Assumed
                'water_absorbed_kg_s': solids_in.mass_flow_kg_s * 2.0,  # Assumed
                'water_to_waste_kg_s': water_in.mass_flow_kg_s,  # Assumed
                'ash_removed_kg_s': solids_in.mass_flow_kg_s * solids_in.composition.get('ash', 0.0) * 0.4  # Assumed
            }
            
            return {
                'washed_solids_out': washed_solids_out,
                'wastewater_out': wastewater_out,
                'performance_metrics': performance_metrics,
                'warnings': warning_messages
            }
            
        except Exception as fallback_error:
            # If even the fallback fails, return a minimal response
            error_msg = f"Fallback simulation also failed: {fallback_error}"
            warnings.warn(error_msg)
            warning_messages.append(error_msg)
            
            return {
                'washed_solids_out': solids_in,
                'wastewater_out': water_in,
                'performance_metrics': {'error': str(e)},
                'warnings': warning_messages
            }

# Test case
if __name__ == "__main__":
    # Create a test inlet stream for solids
    solids_stream = Stream(
        stream_id="corn_stover_01",
        location="pretreatment_inlet",
        mass_flow_kg_s=1.0,  # 1 kg/s of dry corn stover
        temperature_K=298.15,  # 25°C
        pressure_Pa=101325,  # Atmospheric pressure
        composition={"cellulose": 0.35, "hemicellulose": 0.25, "lignin": 0.15, "ash": 0.10, "moisture": 0.15},
        phase="solid",
        bulk_density_kg_m3=150.0  # Typical bulk density for corn stover
    )
    
    # Create a test inlet stream for water
    water_stream = Stream(
        stream_id="wash_water_01",
        location="pretreatment_inlet",
        mass_flow_kg_s=5.0,  # 5 kg/s of water (5:1 ratio)
        temperature_K=363.15,  # 90°C
        pressure_Pa=101325,  # Atmospheric pressure
        composition={"water": 1.0},
        phase="liquid",
        bulk_density_kg_m3=1000.0  # Water density
    )
    
    # Create a test configuration
    test_config = RotaryDrumWasherConfig(
        residence_time_min=20.0,
        water_to_solids_ratio=5.0,
        rotational_speed_rpm=4.0,
        drum_slope_deg=2.0,
        fill_factor=0.15,
        residence_time_constant=1.77,
        drive_efficiency=0.90,
        service_factor=1.25
    )
    
    # Run the design
    design_result = design_rotary_washer(solids_stream, test_config)
    
    # Print design results
    print("Rotary Drum Washer Design Results:")
    print("=" * 50)
    
    # Print equipment specifications
    print("\nEquipment Specifications:")
    specs = design_result['equipment_specs']
    print(f"  Type: {specs['type']}")
    print(f"  Diameter: {specs['diameter_m']:.2f} m")
    print(f"  Length: {specs['length_m']:.2f} m")
    print(f"  L/D Ratio: {specs['ld_ratio']:.2f}")
    print(f"  Volume: {specs['volume_m3']:.2f} m³")
    print(f"  Rotational Speed: {specs['rotational_speed_rpm']:.2f} RPM")
    print(f"  Drum Slope: {specs['drum_slope_deg']:.2f}°")
    print(f"  Fill Factor: {specs['fill_factor']:.2f}")
    print(f"  Residence Time: {specs['residence_time_min']:.2f} min")
    print(f"  Water-to-Solids Ratio: {specs['water_to_solids_ratio']:.2f}")
    print(f"  Motor Power: {specs['motor_power_kW']:.2f} kW")
    print(f"  Torque: {specs['torque_Nm']:.2f} Nm")
    print(f"  Holdup Mass: {specs['holdup_mass_kg']:.2f} kg")
    
    # Run the simulation
    simulation_result = simulate_rotary_washer(solids_stream, water_stream, design_result['equipment_specs'])
    
    # Print simulation results
    print("\nRotary Drum Washer Simulation Results:")
    print("=" * 50)
    
    # Print washed solids stream
    print("\nWashed Solids Stream:")
    washed_solids = simulation_result['washed_solids_out']
    print(f"  Stream ID: {washed_solids.stream_id}")
    print(f"  Mass Flow: {washed_solids.mass_flow_kg_s:.2f} kg/s")
    print(f"  Temperature: {washed_solids.temperature_K:.2f} K ({washed_solids.temperature_K - 273.15:.2f}°C)")
    print(f"  Composition:")
    for component, fraction in washed_solids.composition.items():
        print(f"    {component}: {fraction:.4f} ({fraction * washed_solids.mass_flow_kg_s:.2f} kg/s)")
    
    # Print wastewater stream
    print("\nWastewater Stream:")
    wastewater = simulation_result['wastewater_out']
    print(f"  Stream ID: {wastewater.stream_id}")
    print(f"  Mass Flow: {wastewater.mass_flow_kg_s:.2f} kg/s")
    print(f"  Temperature: {wastewater.temperature_K:.2f} K ({wastewater.temperature_K - 273.15:.2f}°C)")
    print(f"  Composition:")
    for component, fraction in wastewater.composition.items():
        print(f"    {component}: {fraction:.4f} ({fraction * wastewater.mass_flow_kg_s:.2f} kg/s)")
    
    # Print performance metrics
    print("\nPerformance Metrics:")
    metrics = simulation_result['performance_metrics']
    print(f"  Ash Removal Efficiency: {metrics['ash_removal_efficiency']:.2%}")
    print(f"  Water Usage Efficiency: {metrics['water_usage_efficiency']:.2%}")
    print(f"  Water Absorbed: {metrics['water_absorbed_kg_s']:.2f} kg/s")
    print(f"  Water to Waste: {metrics['water_to_waste_kg_s']:.2f} kg/s")
    print(f"  Ash Removed: {metrics['ash_removed_kg_s']:.2f} kg/s")
    
    # Print warnings
    if simulation_result['warnings']:
        print("\nWarnings:")
        for warning in simulation_result['warnings']:
            print(f"  - {warning}")
    else:
        print("\nNo warnings generated.")
    
    # Verify mass balance
    total_input_mass = solids_stream.mass_flow_kg_s + water_stream.mass_flow_kg_s
    total_output_mass = washed_solids.mass_flow_kg_s + wastewater.mass_flow_kg_s
    mass_balance_error = abs(total_input_mass - total_output_mass) / total_input_mass * 100
    
    print(f"\nMass Balance Check:")
    print(f"  Total Input Mass Flow: {total_input_mass:.4f} kg/s")
    print(f"  Total Output Mass Flow: {total_output_mass:.4f} kg/s")
    print(f"  Mass Balance Error: {mass_balance_error:.2f}%")
    
    if mass_balance_error < 0.01:
        print("  Mass balance is maintained.")
    else:
        print("  Warning: Mass balance is not maintained.")