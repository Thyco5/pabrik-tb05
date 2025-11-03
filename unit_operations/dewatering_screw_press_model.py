from dataclasses import dataclass
from typing import Dict, Any, Optional, List, Tuple
import warnings
import numpy as np
import math
from process_blocks.stream import Stream


@dataclass
class ScrewPressConfig:
    """Configuration parameters for dewatering screw press design."""
    target_solids_content_cake: float = 0.45  # Target dry solids content in press cake (45% w/w) # [Ref: 2]
    solids_recovery_efficiency: float = 0.98  # Solids recovery efficiency (98%) # [Ref: 3]
    unit_diameter_m: float = 0.914  # Single unit diameter (36-inch industrial press) # [Ref: 7]
    pressing_factor: float = 0.1  # Heuristic pressing factor # [Ref: 4]
    rotational_speed_rpm: float = 8.0  # Rotational speed # [Ref: 4]
    pitch_to_diameter_ratio: float = 1.0  # Pitch-to-diameter ratio (Square Pitch) # [Ref: 4, 5]
    shaft_to_diameter_ratio: float = 0.3  # Shaft-to-diameter ratio # [Ref: 4]
    specific_energy_kwh_per_kg: float = 0.0083  # Specific energy consumption (8.3 kWh/ODMT) # [Ref: 6]
    ld_ratio_min: float = 6.0  # Minimum L/D ratio # [Ref: 5]
    ld_ratio_max: float = 9.0  # Maximum L/D ratio # [Ref: 5]
    screen_slot_size_mm: float = 0.5  # Screen slot size # [Ref: 5]
    slurry_density_kg_m3: float = 1000.0  # Density of dilute inlet slurry # [Ref: 6]


def calculate_unit_capacity(config: ScrewPressConfig) -> float:
    """
    Calculate the capacity of a single screw press unit.
    
    Formula: Q_unit = (π/4) * (D_unit² - d²) * S * n * Ψ_press
    
    Args:
        config: Configuration parameters for the screw press
        
    Returns:
        Capacity of a single unit in m³/s
        
    References:
    4. Kataria, M. B., et al. (2018). DESIGN OF A SCREW PRESS FOR DEWATERING OF CATTLE DUNG SLURRY. IJSDR.
    5. KWS Manufacturing Company, Ltd. Screw Conveyor Engineering Guide.
    """
    # Calculate shaft diameter
    shaft_diameter_m = config.unit_diameter_m * config.shaft_to_diameter_ratio  # [Ref: 4]
    
    # Calculate pitch
    pitch_m = config.unit_diameter_m * config.pitch_to_diameter_ratio  # [Ref: 4, 5]
    
    # Calculate capacity using the governing equation
    capacity_m3_s = (math.pi / 4) * (config.unit_diameter_m**2 - shaft_diameter_m**2) * pitch_m * (config.rotational_speed_rpm / 60) * config.pressing_factor  # [Ref: 4, 5]
    
    return capacity_m3_s


def calculate_unit_power(mass_flow_solids_kg_s: float, config: ScrewPressConfig) -> float:
    """
    Calculate the power consumption of a single screw press unit.
    
    Formula: Power_unit (kW) = E_spec * ṁ_solids_unit
    
    Args:
        mass_flow_solids_kg_s: Mass flow of dry solids in kg/s
        config: Configuration parameters for the screw press
        
    Returns:
        Power consumption in kW
        
    References:
    6. Tumuluru, J.S. (2023). High moisture pelleting of corn stover... Biofuels, Bioprod. Biorefin.
    """
    # Calculate power consumption
    power_kw = config.specific_energy_kwh_per_kg * mass_flow_solids_kg_s * 3600  # Convert kWh/kg to kW·s/kg # [Ref: 6]
    
    return power_kw


def calculate_number_of_units(total_flow_m3_s: float, unit_capacity_m3_s: float) -> int:
    """
    Calculate the number of parallel screw press units required.
    
    Args:
        total_flow_m3_s: Total volumetric flow rate in m³/s
        unit_capacity_m3_s: Capacity of a single unit in m³/s
        
    Returns:
        Number of parallel units required
    """
    # Calculate the number of units needed (round up to nearest integer)
    num_units = math.ceil(total_flow_m3_s / unit_capacity_m3_s)
    
    return num_units


def design_screw_press_train(inlet_stream: Stream, config: ScrewPressConfig) -> Dict[str, Any]:
    """
    Design a train of parallel dewatering screw presses.
    
    This function performs a preliminary engineering design for a train of parallel dewatering screw presses (P-10X) 
    for mechanically dewatering a dilute, pre-treated corn stover slurry. The model calculates the required number 
    of parallel press units, the specifications of each unit, and the required motor power based on a set of 
    process targets and operating parameters.
    
    Assumptions:
    - The density of the dilute inlet slurry is approximately that of water (1000 kg/m³) # [Ref: 6]
    - The shaft-to-diameter ratio (d/D) is 0.3, based on common practice for standard-duty screw conveyors # [Ref: 4]
    - The inlet slurry has a dry solids content of 8% w/w (design basis) # [Ref: 1]
    - The press is designed to produce a press cake with a dry solids content of 45% w/w # [Ref: 2]
    - The Solids Recovery Efficiency (η_solids) is 98% # [Ref: 3]
    
    Args:
        inlet_stream: A dataclass object representing the material entering the equipment
        config: A dataclass object with the equipment configuration parameters
        
    Returns:
        Dictionary containing:
        - output_stream: Stream leaving the equipment (before splitting)
        - equipment_specs: Dictionary with equipment design parameters
        - performance_metrics: Dictionary with performance indicators
        - warnings: List of any warnings generated during calculation
        
    References:
    1. Li, Y., et al. (2023). Impact of Mechanical Refining Conditions on the Energy Consumption, Enzymatic Digestibility, and Economics of Sugar Production from Corn Stover.
    2. Chen, X., et al. (2016). DMR at high solids. OSTI ID: 1248075.
    3. Abelha, P., et al. (2021). CAPCOM-NL D3: Process design. Wageningen Food & Biobased Research Report 2179.
    4. Kataria, M. B., et al. (2018). DESIGN OF A SCREW PRESS FOR DEWATERING OF CATTLE DUNG SLURRY. IJSDR.
    5. KWS Manufacturing Company, Ltd. Screw Conveyor Engineering Guide.
    6. Tumuluru, J.S. (2023). High moisture pelleting of corn stover... Biofuels, Bioprod. Biorefin.
    7. Vincent Corporation & a-series-dewatering-screw-press.com for maximum available industrial press diameters.
    """
    # Initialize warnings list
    warning_messages = []
    
    # Input validation
    if inlet_stream.mass_flow_kg_s <= 0:
        raise ValueError(f"Invalid mass flow rate: {inlet_stream.mass_flow_kg_s} kg/s")
    if inlet_stream.temperature_K < 273.15:
        raise ValueError(f"Temperature too low: {inlet_stream.temperature_K} K")
    
    try:
        # --- 1. Calculate Inlet Stream Properties ---
        
        # Calculate volumetric flow rate
        if inlet_stream.bulk_density_kg_m3 > 0:
            volumetric_flow_m3_s = inlet_stream.mass_flow_kg_s / inlet_stream.bulk_density_kg_m3
        else:
            volumetric_flow_m3_s = inlet_stream.mass_flow_kg_s / config.slurry_density_kg_m3  # [Ref: 6]
            warning_messages.append(f"Using default slurry density of {config.slurry_density_kg_m3} kg/m³")
        
        # Calculate dry solids flow rate (using actual composition or defaulting to 8%) # [Ref: 1]
        solids_fraction = inlet_stream.composition.get('solids', 0.08)  # Default to 8% if not specified [Ref: 1]
        dry_solids_flow_kg_s = inlet_stream.mass_flow_kg_s * solids_fraction  # [Ref: 1]
        
        # --- 2. Calculate Unit Capacity and Number of Units ---
        
        # Calculate capacity of a single unit
        unit_capacity_m3_s = calculate_unit_capacity(config)
        
        # Calculate number of units required
        num_units = calculate_number_of_units(volumetric_flow_m3_s, unit_capacity_m3_s)
        
        # Calculate actual flow per unit
        flow_per_unit_m3_s = volumetric_flow_m3_s / num_units
        solids_flow_per_unit_kg_s = dry_solids_flow_kg_s / num_units
        
        # --- 3. Calculate Unit Dimensions ---
        
        # Calculate shaft diameter
        shaft_diameter_m = config.unit_diameter_m * config.shaft_to_diameter_ratio  # [Ref: 4]
        
        # Calculate pitch
        pitch_m = config.unit_diameter_m * config.pitch_to_diameter_ratio  # [Ref: 4, 5]
        
        # Calculate screen length (using mid-range L/D ratio of 7.5) # [Ref: 5]
        screen_length_m = config.unit_diameter_m * 7.5  # [Ref: 5]
        
        # --- 4. Calculate Power Requirements ---
        
        # Calculate power consumption per unit
        power_per_unit_kw = calculate_unit_power(solids_flow_per_unit_kg_s, config)
        
        # Calculate total power consumption
        total_power_kw = power_per_unit_kw * num_units
        
        # --- 5. Calculate Expected Performance ---
        
        # Calculate mass of solids in press cake (98% recovery) # [Ref: 3]
        solids_in_cake_kg_s = dry_solids_flow_kg_s * config.solids_recovery_efficiency  # [Ref: 3]
        
        # Calculate mass of solids in press liquor (2% loss) # [Ref: 3]
        solids_in_liquor_kg_s = dry_solids_flow_kg_s * (1 - config.solids_recovery_efficiency)  # [Ref: 3]
        
        # Calculate total mass of press cake (assuming 45% dry solids) # [Ref: 2]
        total_cake_mass_kg_s = solids_in_cake_kg_s / config.target_solids_content_cake  # [Ref: 2]
        
        # Calculate mass of water in press cake
        water_in_cake_kg_s = total_cake_mass_kg_s - solids_in_cake_kg_s
        
        # Calculate total mass of press liquor
        total_liquor_mass_kg_s = inlet_stream.mass_flow_kg_s - total_cake_mass_kg_s
        
        # Calculate mass of water in press liquor
        water_in_liquor_kg_s = total_liquor_mass_kg_s - solids_in_liquor_kg_s
        
        # --- 6. Prepare Outputs ---
        
        # Create output stream (before splitting)
        output_stream = Stream(
            stream_id=f"{inlet_stream.stream_id}_processed",
            location=f"{inlet_stream.location}_out",
            mass_flow_kg_s=inlet_stream.mass_flow_kg_s,
            temperature_K=inlet_stream.temperature_K,  # Assuming no temperature change
            pressure_Pa=inlet_stream.pressure_Pa,  # Assuming no pressure change
            composition=inlet_stream.composition.copy(),  # Will be split in simulation
            phase=inlet_stream.phase,
            bulk_density_kg_m3=inlet_stream.bulk_density_kg_m3
        )
        
        # Prepare equipment specifications
        equipment_specs = {
            'type': 'Dewatering Screw Press Train',
            'num_units': num_units,
            'unit_diameter_m': config.unit_diameter_m,
            'shaft_diameter_m': shaft_diameter_m,
            'screen_length_m': screen_length_m,
            'ld_ratio': screen_length_m / config.unit_diameter_m,
            'pitch_m': pitch_m,
            'rotational_speed_rpm': config.rotational_speed_rpm,
            'screen_slot_size_mm': config.screen_slot_size_mm,
            'unit_capacity_m3_s': unit_capacity_m3_s,
            'flow_per_unit_m3_s': flow_per_unit_m3_s,
            'power_per_unit_kw': power_per_unit_kw,
            'total_power_kw': total_power_kw,
            'solids_recovery_efficiency': config.solids_recovery_efficiency,
            'target_solids_content_cake': config.target_solids_content_cake
        }
        
        # Prepare performance metrics
        performance_metrics = {
            'solids_in_cake_kg_s': solids_in_cake_kg_s,
            'solids_in_liquor_kg_s': solids_in_liquor_kg_s,
            'water_in_cake_kg_s': water_in_cake_kg_s,
            'water_in_liquor_kg_s': water_in_liquor_kg_s,
            'total_cake_mass_kg_s': total_cake_mass_kg_s,
            'total_liquor_mass_kg_s': total_liquor_mass_kg_s,
            'cake_solids_content': solids_in_cake_kg_s / total_cake_mass_kg_s,
            'liquor_solids_content': solids_in_liquor_kg_s / total_liquor_mass_kg_s if total_liquor_mass_kg_s > 0 else 0,
            'solids_recovery': solids_in_cake_kg_s / dry_solids_flow_kg_s,
            'dewatering_efficiency': (inlet_stream.mass_flow_kg_s - total_cake_mass_kg_s) / inlet_stream.mass_flow_kg_s,
            'inlet_solids_fraction': solids_fraction  # Track the actual inlet solids fraction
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
            # Simplified design based on throughput only
            solids_fraction = inlet_stream.composition.get('solids', 0.08)  # Default to 8% if not specified [Ref: 1]
            dry_solids_flow_kg_s = inlet_stream.mass_flow_kg_s * solids_fraction  # [Ref: 1]
            
            # Default to 1 unit
            num_units = 1
            
            # Default dimensions
            unit_diameter_m = 0.914  # [Ref: 7]
            screen_length_m = unit_diameter_m * 7.5  # [Ref: 5]
            
            # Simplified power calculation
            power_per_unit_kw = 5.0 * dry_solids_flow_kg_s  # 5 kW per kg/s of dry solids
            total_power_kw = power_per_unit_kw * num_units
            
            # Create output stream
            output_stream = Stream(
                stream_id=f"{inlet_stream.stream_id}_processed",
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
                'type': 'Dewatering Screw Press Train (Simplified)',
                'num_units': num_units,
                'unit_diameter_m': unit_diameter_m,
                'shaft_diameter_m': unit_diameter_m * 0.3,  # [Ref: 4]
                'screen_length_m': screen_length_m,
                'ld_ratio': screen_length_m / unit_diameter_m,
                'pitch_m': unit_diameter_m,  # [Ref: 4, 5]
                'rotational_speed_rpm': 8.0,  # [Ref: 4]
                'screen_slot_size_mm': 0.5,  # [Ref: 5]
                'unit_capacity_m3_s': 0.0,  # Not calculated in simplified model
                'flow_per_unit_m3_s': 0.0,  # Not calculated in simplified model
                'power_per_unit_kw': power_per_unit_kw,
                'total_power_kw': total_power_kw,
                'solids_recovery_efficiency': 0.98,  # [Ref: 3]
                'target_solids_content_cake': 0.45  # [Ref: 2]
            }
            
            # Prepare performance metrics
            performance_metrics = {
                'solids_in_cake_kg_s': dry_solids_flow_kg_s * 0.98,  # [Ref: 3]
                'solids_in_liquor_kg_s': dry_solids_flow_kg_s * 0.02,  # [Ref: 3]
                'water_in_cake_kg_s': 0.0,  # Not calculated in simplified model
                'water_in_liquor_kg_s': 0.0,  # Not calculated in simplified model
                'total_cake_mass_kg_s': 0.0,  # Not calculated in simplified model
                'total_liquor_mass_kg_s': 0.0,  # Not calculated in simplified model
                'cake_solids_content': 0.0,  # Not calculated in simplified model
                'liquor_solids_content': 0.0,  # Not calculated in simplified model
                'solids_recovery': 0.98,  # [Ref: 3]
                'dewatering_efficiency': 0.0,  # Not calculated in simplified model
                'inlet_solids_fraction': solids_fraction  # Track the actual inlet solids fraction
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
                'equipment_specs': {'type': 'Dewatering Screw Press Train (Error)', 'error': str(e)},
                'performance_metrics': {'error': str(e)},
                'warnings': warning_messages
            }


def simulate_screw_press_train(inlet_stream: Stream, equipment_specs: Dict[str, Any]) -> Dict[str, Any]:
    """
    Simulate the mass balance in a train of parallel dewatering screw presses.
    
    This function performs a rigorous mass balance for a train of parallel dewatering screw presses, 
    calculating the composition and flow rates of the press cake and press liquor streams based on the 
    equipment specifications and dewatering efficiencies.
    
    Assumptions:
    - Isothermal operation: The temperature of both output streams equals the temperature of the input stream
    - 98% of the dry solids are recovered in the press cake # [Ref: 3]
    - The press cake has a dry solids content of 45% w/w # [Ref: 2]
    - The composition of non-solid components (other than water) is proportional to their mass fractions in the inlet stream
    - No significant heat of reaction or heat transfer effects
    
    Args:
        inlet_stream: Stream representing the slurry input
        equipment_specs: Dictionary containing equipment specifications from the design function
        
    Returns:
        Dictionary containing:
        - press_cake_out: Stream representing the dewatered solids
        - press_liquor_out: Stream representing the liquid effluent
        - performance_metrics: Dictionary with performance indicators
        
    References:
    1. Li, Y., et al. (2023). Impact of Mechanical Refining Conditions on the Energy Consumption, Enzymatic Digestibility, and Economics of Sugar Production from Corn Stover.
    2. Chen, X., et al. (2016). DMR at high solids. OSTI ID: 1248075.
    3. Abelha, P., et al. (2021). CAPCOM-NL D3: Process design. Wageningen Food & Biobased Research Report 2179.
    """
    # Initialize warnings list
    warning_messages = []
    
    # Input validation
    if inlet_stream.mass_flow_kg_s <= 0:
        raise ValueError(f"Invalid mass flow rate: {inlet_stream.mass_flow_kg_s} kg/s")
    
    try:
        # --- 1. Extract Equipment Specifications ---
        
        num_units = equipment_specs.get('num_units', 1)
        solids_recovery_efficiency = equipment_specs.get('solids_recovery_efficiency', 0.98)  # [Ref: 3]
        target_solids_content_cake = equipment_specs.get('target_solids_content_cake', 0.45)  # [Ref: 2]
        
        # --- 2. Calculate Component Flows (Mass Balance) ---
        
        # Calculate dry solids flow rate from moisture content
        # Instead of looking for 'solids' component, calculate from moisture content
        moisture_content = inlet_stream.composition.get('moisture', 0.0)
        dry_solids_fraction = 1.0 - moisture_content
        dry_solids_flow_kg_s = inlet_stream.mass_flow_kg_s * dry_solids_fraction
        
        # Calculate water flow rate (includes moisture from biomass plus any other water)
        water_flow_kg_s = inlet_stream.mass_flow_kg_s * moisture_content
        
        # Calculate mass of solids in press cake (98% recovery) # [Ref: 3]
        solids_in_cake_kg_s = dry_solids_flow_kg_s * solids_recovery_efficiency  # [Ref: 3]
        
        # Calculate mass of solids in press liquor (2% loss) # [Ref: 3]
        solids_in_liquor_kg_s = dry_solids_flow_kg_s * (1 - solids_recovery_efficiency)  # [Ref: 3]
        
        # Calculate total mass of press cake (assuming 45% dry solids) # [Ref: 2]
        total_cake_mass_kg_s = solids_in_cake_kg_s / target_solids_content_cake  # [Ref: 2]
        
        # Calculate mass of water in press cake
        water_in_cake_kg_s = total_cake_mass_kg_s - solids_in_cake_kg_s
        
        # Calculate total mass of press liquor
        total_liquor_mass_kg_s = inlet_stream.mass_flow_kg_s - total_cake_mass_kg_s
        
        # Calculate mass of water in press liquor
        water_in_liquor_kg_s = total_liquor_mass_kg_s - solids_in_liquor_kg_s
        
        # --- 3. Calculate Other Components ---
        
        # Initialize dictionaries for component flows
        cake_component_flows = {'moisture': water_in_cake_kg_s}  # Use 'moisture' instead of 'water' to match composition
        liquor_component_flows = {'moisture': water_in_liquor_kg_s}  # Use 'moisture' instead of 'water' to match composition
        
        # Add dry solids to cake (distribute non-moisture components)
        for component, fraction in inlet_stream.composition.items():
            if component != 'moisture':  # Non-moisture components go to cake
                component_flow = inlet_stream.mass_flow_kg_s * fraction
                # Distribute between cake and liquor based on solids recovery
                cake_component_flows[component] = component_flow * solids_recovery_efficiency
                # The remaining fraction goes to liquor
                liquor_component_flows[component] = component_flow * (1 - solids_recovery_efficiency)
        
        # --- 4. Reconstruct the Output Streams ---
        
        # Calculate composition of press cake
        cake_composition = {}
        for component, flow in cake_component_flows.items():
            cake_composition[component] = flow / total_cake_mass_kg_s
        
        # Calculate composition of press liquor
        liquor_composition = {}
        for component, flow in liquor_component_flows.items():
            liquor_composition[component] = flow / total_liquor_mass_kg_s
        
        # --- 5. Create Output Streams ---
        
        # Create press cake stream
        press_cake_out = Stream(
            stream_id=f"{inlet_stream.stream_id}_cake",
            location=f"{inlet_stream.location}_cake_out",
            mass_flow_kg_s=total_cake_mass_kg_s,
            temperature_K=inlet_stream.temperature_K,  # Isothermal assumption
            pressure_Pa=inlet_stream.pressure_Pa,
            composition=cake_composition,
            phase="solid",
            bulk_density_kg_m3=500.0  # Assumed bulk density for dewatered solids
        )
        # Add particle size attribute after creation
        setattr(press_cake_out, 'particle_size_p80_um', getattr(inlet_stream, 'particle_size_p80_um', 2000.0))
        
        # Create press liquor stream
        press_liquor_out = Stream(
            stream_id=f"{inlet_stream.stream_id}_liquor",
            location=f"{inlet_stream.location}_liquor_out",
            mass_flow_kg_s=total_liquor_mass_kg_s,
            temperature_K=inlet_stream.temperature_K,  # Isothermal assumption
            pressure_Pa=inlet_stream.pressure_Pa,
            composition=liquor_composition,
            phase="liquid",
            bulk_density_kg_m3=1000.0  # Assuming water density
        )
        # Add particle size attribute after creation
        setattr(press_liquor_out, 'particle_size_p80_um', 0.0)  # Liquor has no particle size
        
        # --- 6. Calculate Performance Metrics ---
        
        # Calculate actual solids recovery
        actual_solids_recovery = solids_in_cake_kg_s / dry_solids_flow_kg_s
        
        # Calculate dewatering efficiency
        dewatering_efficiency = (inlet_stream.mass_flow_kg_s - total_cake_mass_kg_s) / inlet_stream.mass_flow_kg_s
        
        # Prepare performance metrics
        performance_metrics = {
            'solids_in_cake_kg_s': solids_in_cake_kg_s,
            'solids_in_liquor_kg_s': solids_in_liquor_kg_s,
            'water_in_cake_kg_s': water_in_cake_kg_s,
            'water_in_liquor_kg_s': water_in_liquor_kg_s,
            'total_cake_mass_kg_s': total_cake_mass_kg_s,
            'total_liquor_mass_kg_s': total_liquor_mass_kg_s,
            'cake_solids_content': solids_in_cake_kg_s / total_cake_mass_kg_s,
            'liquor_solids_content': solids_in_liquor_kg_s / total_liquor_mass_kg_s if total_liquor_mass_kg_s > 0 else 0,
            'solids_recovery': actual_solids_recovery,
            'dewatering_efficiency': dewatering_efficiency,
            'num_units_operating': num_units,
            'inlet_moisture_content': moisture_content  # Track the actual inlet moisture content
        }
        
        return {
            'press_cake_out': press_cake_out,
            'press_liquor_out': press_liquor_out,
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
            # Calculate dry solids flow rate from moisture content
            moisture_content = inlet_stream.composition.get('moisture', 0.0)
            dry_solids_fraction = 1.0 - moisture_content
            dry_solids_flow_kg_s = inlet_stream.mass_flow_kg_s * dry_solids_fraction
            
            # Simplified mass balance
            solids_in_cake_kg_s = dry_solids_flow_kg_s * 0.98  # [Ref: 3]
            solids_in_liquor_kg_s = dry_solids_flow_kg_s * 0.02  # [Ref: 3]
            
            total_cake_mass_kg_s = solids_in_cake_kg_s / 0.45  # [Ref: 2]
            water_in_cake_kg_s = total_cake_mass_kg_s - solids_in_cake_kg_s
            
            total_liquor_mass_kg_s = inlet_stream.mass_flow_kg_s - total_cake_mass_kg_s
            water_in_liquor_kg_s = total_liquor_mass_kg_s - solids_in_liquor_kg_s
            
            # Create press cake stream
            cake_composition = inlet_stream.composition.copy()
            # Adjust moisture content in cake
            cake_composition['moisture'] = water_in_cake_kg_s / total_cake_mass_kg_s
            # Adjust other components proportionally
            for component in cake_composition:
                if component != 'moisture':
                    cake_composition[component] = (inlet_stream.mass_flow_kg_s * inlet_stream.composition[component] * 0.98) / total_cake_mass_kg_s
            
            press_cake_out = Stream(
                stream_id=f"{inlet_stream.stream_id}_cake",
                location=f"{inlet_stream.location}_cake_out",
                mass_flow_kg_s=total_cake_mass_kg_s,
                temperature_K=inlet_stream.temperature_K,
                pressure_Pa=inlet_stream.pressure_Pa,
                composition=cake_composition,
                phase="solid",
                bulk_density_kg_m3=500.0
            )
            # Add particle size attribute after creation
            setattr(press_cake_out, 'particle_size_p80_um', getattr(inlet_stream, 'particle_size_p80_um', 2000.0))
            
            # Create press liquor stream
            liquor_composition = inlet_stream.composition.copy()
            # Adjust moisture content in liquor
            liquor_composition['moisture'] = water_in_liquor_kg_s / total_liquor_mass_kg_s
            # Adjust other components proportionally
            for component in liquor_composition:
                if component != 'moisture':
                    liquor_composition[component] = (inlet_stream.mass_flow_kg_s * inlet_stream.composition[component] * 0.02) / total_liquor_mass_kg_s
            
            press_liquor_out = Stream(
                stream_id=f"{inlet_stream.stream_id}_liquor",
                location=f"{inlet_stream.location}_liquor_out",
                mass_flow_kg_s=total_liquor_mass_kg_s,
                temperature_K=inlet_stream.temperature_K,
                pressure_Pa=inlet_stream.pressure_Pa,
                composition=liquor_composition,
                phase="liquid",
                bulk_density_kg_m3=1000.0
            )
            # Add particle size attribute after creation
            setattr(press_liquor_out, 'particle_size_p80_um', 0.0)
            
            performance_metrics = {
                'solids_in_cake_kg_s': solids_in_cake_kg_s,
                'solids_in_liquor_kg_s': solids_in_liquor_kg_s,
                'water_in_cake_kg_s': water_in_cake_kg_s,
                'water_in_liquor_kg_s': water_in_liquor_kg_s,
                'total_cake_mass_kg_s': total_cake_mass_kg_s,
                'total_liquor_mass_kg_s': total_liquor_mass_kg_s,
                'cake_solids_content': solids_in_cake_kg_s / total_cake_mass_kg_s,
                'liquor_solids_content': solids_in_liquor_kg_s / total_liquor_mass_kg_s if total_liquor_mass_kg_s > 0 else 0,
                'solids_recovery': 0.98,  # [Ref: 3]
                'dewatering_efficiency': (inlet_stream.mass_flow_kg_s - total_cake_mass_kg_s) / inlet_stream.mass_flow_kg_s,
                'num_units_operating': equipment_specs.get('num_units', 1),
                'inlet_moisture_content': moisture_content  # Track the actual inlet moisture content
            }
            
            return {
                'press_cake_out': press_cake_out,
                'press_liquor_out': press_liquor_out,
                'performance_metrics': performance_metrics,
                'warnings': warning_messages
            }
            
        except Exception as fallback_error:
            # If even the fallback fails, return a minimal response
            error_msg = f"Fallback simulation also failed: {fallback_error}"
            warnings.warn(error_msg)
            warning_messages.append(error_msg)
            
            return {
                'press_cake_out': Stream(
                    stream_id=f"{inlet_stream.stream_id}_cake",
                    location=f"{inlet_stream.location}_cake_out",
                    mass_flow_kg_s=inlet_stream.mass_flow_kg_s * 0.2,
                    temperature_K=inlet_stream.temperature_K,
                    pressure_Pa=inlet_stream.pressure_Pa,
                    composition={'moisture': 0.55, 'glucan': 0.1, 'xylan': 0.05, 'lignin': 0.05, 'protein': 0.02, 'ash': 0.01, 'acetyl_groups': 0.01, 'extractives': 0.01},
                    phase="solid",
                    bulk_density_kg_m3=500.0
                ),
                'press_liquor_out': Stream(
                    stream_id=f"{inlet_stream.stream_id}_liquor",
                    location=f"{inlet_stream.location}_liquor_out",
                    mass_flow_kg_s=inlet_stream.mass_flow_kg_s * 0.8,
                    temperature_K=inlet_stream.temperature_K,
                    pressure_Pa=inlet_stream.pressure_Pa,
                    composition={'moisture': 0.99, 'ash': 0.005, 'protein': 0.005},
                    phase="liquid",
                    bulk_density_kg_m3=1000.0
                ),
                'performance_metrics': {'error': str(e)},
                'warnings': warning_messages
            }


# Test case
if __name__ == "__main__":
    # Create a test inlet stream
    inlet_stream = Stream(
        stream_id="corn_stover_slurry_01",
        location="pretreatment_inlet",
        mass_flow_kg_s=10.0,  # 10 kg/s of slurry
        temperature_K=298.15,  # 25°C
        pressure_Pa=101325,  # Atmospheric pressure
        composition={"solids": 0.08, "water": 0.92},  # 8% solids, 92% water
        phase="mixed",
        bulk_density_kg_m3=1000.0  # Assuming water density
    )
    
    # Create a test configuration
    test_config = ScrewPressConfig(
        target_solids_content_cake=0.45,  # 45% dry solids in press cake
        solids_recovery_efficiency=0.98,  # 98% solids recovery
        unit_diameter_m=0.914,  # 36-inch press
        pressing_factor=0.1,  # Heuristic pressing factor
        rotational_speed_rpm=8.0,  # 8 RPM
        pitch_to_diameter_ratio=1.0,  # Square pitch
        shaft_to_diameter_ratio=0.3,  # Shaft diameter ratio
        specific_energy_kwh_per_kg=0.0083,  # Specific energy consumption
        ld_ratio_min=6.0,  # Minimum L/D ratio
        ld_ratio_max=9.0,  # Maximum L/D ratio
        screen_slot_size_mm=0.5,  # Screen slot size
        slurry_density_kg_m3=1000.0  # Slurry density
    )
    
    # Run the design
    design_result = design_screw_press_train(inlet_stream, test_config)
    
    # Print design results
    print("Dewatering Screw Press Train Design Results:")
    print("=" * 50)
    
    # Print equipment specifications
    print("\nEquipment Specifications:")
    specs = design_result['equipment_specs']
    print(f"  Type: {specs['type']}")
    print(f"  Number of Units: {specs['num_units']}")
    print(f"  Unit Diameter: {specs['unit_diameter_m']:.3f} m")
    print(f"  Shaft Diameter: {specs['shaft_diameter_m']:.3f} m")
    print(f"  Screen Length: {specs['screen_length_m']:.2f} m")
    print(f"  L/D Ratio: {specs['ld_ratio']:.2f}")
    print(f"  Pitch: {specs['pitch_m']:.3f} m")
    print(f"  Rotational Speed: {specs['rotational_speed_rpm']:.1f} RPM")
    print(f"  Screen Slot Size: {specs['screen_slot_size_mm']:.1f} mm")
    print(f"  Unit Capacity: {specs['unit_capacity_m3_s']:.4f} m³/s")
    print(f"  Flow per Unit: {specs['flow_per_unit_m3_s']:.4f} m³/s")
    print(f"  Power per Unit: {specs['power_per_unit_kw']:.2f} kW")
    print(f"  Total Power: {specs['total_power_kw']:.2f} kW")
    print(f"  Solids Recovery Efficiency: {specs['solids_recovery_efficiency']:.2%}")
    print(f"  Target Solids Content in Cake: {specs['target_solids_content_cake']:.2%}")
    
    # Run the simulation
    simulation_result = simulate_screw_press_train(inlet_stream, design_result['equipment_specs'])
    
    # Print simulation results
    print("\nDewatering Screw Press Train Simulation Results:")
    print("=" * 50)
    
    # Print press cake stream
    print("\nPress Cake Stream:")
    press_cake = simulation_result['press_cake_out']
    print(f"  Stream ID: {press_cake.stream_id}")
    print(f"  Mass Flow: {press_cake.mass_flow_kg_s:.2f} kg/s")
    print(f"  Temperature: {press_cake.temperature_K:.2f} K ({press_cake.temperature_K - 273.15:.2f}°C)")
    print(f"  Composition:")
    for component, fraction in press_cake.composition.items():
        print(f"    {component}: {fraction:.4f} ({fraction * press_cake.mass_flow_kg_s:.2f} kg/s)")
    
    # Print press liquor stream
    print("\nPress Liquor Stream:")
    press_liquor = simulation_result['press_liquor_out']
    print(f"  Stream ID: {press_liquor.stream_id}")
    print(f"  Mass Flow: {press_liquor.mass_flow_kg_s:.2f} kg/s")
    print(f"  Temperature: {press_liquor.temperature_K:.2f} K ({press_liquor.temperature_K - 273.15:.2f}°C)")
    print(f"  Composition:")
    for component, fraction in press_liquor.composition.items():
        print(f"    {component}: {fraction:.4f} ({fraction * press_liquor.mass_flow_kg_s:.2f} kg/s)")
    
    # Print performance metrics
    print("\nPerformance Metrics:")
    metrics = simulation_result['performance_metrics']
    print(f"  Solids in Cake: {metrics['solids_in_cake_kg_s']:.2f} kg/s")
    print(f"  Solids in Liquor: {metrics['solids_in_liquor_kg_s']:.2f} kg/s")
    print(f"  Water in Cake: {metrics['water_in_cake_kg_s']:.2f} kg/s")
    print(f"  Water in Liquor: {metrics['water_in_liquor_kg_s']:.2f} kg/s")
    print(f"  Total Cake Mass: {metrics['total_cake_mass_kg_s']:.2f} kg/s")
    print(f"  Total Liquor Mass: {metrics['total_liquor_mass_kg_s']:.2f} kg/s")
    print(f"  Cake Solids Content: {metrics['cake_solids_content']:.2%}")
    print(f"  Liquor Solids Content: {metrics['liquor_solids_content']:.2%}")
    print(f"  Solids Recovery: {metrics['solids_recovery']:.2%}")
    print(f"  Dewatering Efficiency: {metrics['dewatering_efficiency']:.2%}")
    print(f"  Number of Units Operating: {metrics['num_units_operating']}")
    print(f"  Inlet Solids Fraction: {metrics['inlet_solids_fraction']:.2%}")
    
    # Print warnings
    if simulation_result['warnings']:
        print("\nWarnings:")
        for warning in simulation_result['warnings']:
            print(f"  - {warning}")
    else:
        print("\nNo warnings generated.")
    
    # Verify mass balance
    total_input_mass = inlet_stream.mass_flow_kg_s
    total_output_mass = press_cake.mass_flow_kg_s + press_liquor.mass_flow_kg_s
    mass_balance_error = abs(total_input_mass - total_output_mass) / total_input_mass * 100
    
    print(f"\nMass Balance Check:")
    print(f"  Total Input Mass Flow: {total_input_mass:.4f} kg/s")
    print(f"  Total Output Mass Flow: {total_output_mass:.4f} kg/s")
    print(f"  Mass Balance Error: {mass_balance_error:.2f}%")
    
    if mass_balance_error < 0.01:
        print("  Mass balance is maintained.")
    else:
        print("  Warning: Mass balance is not maintained.")