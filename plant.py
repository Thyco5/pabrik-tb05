"""
Plant Simulation - D-Allulose Production Facility

This script demonstrates the backward calculation approach for plant simulation,
starting from a target output and working backward to determine required inputs.

Process Flow: Corn Stover Input -> Belt Conveyor -> Rotary Drum Washer -> (Future units)
"""

import sys
import os
import json

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from unit_operations.corn_stover_model import generate_corn_stover_stream, CornStoverConfig
from unit_operations.belt_conveyor_model import design_belt_conveyor, calculate_required_input, BeltConveyorConfig
from unit_operations.rotary_drum_washer_model import design_rotary_washer, simulate_rotary_washer, RotaryDrumWasherConfig
from reporting.reporting_system import SimulationDataCollector, ReportGenerator
from process_blocks.stream import Stream


def setup_target_output():
    """
    Define the target output for our simulation.
    
    For this example, we'll target a specific mass flow rate
    of washed corn stover after the rotary drum washer.
    """
    # Target: 1000 kg/hr of washed corn stover
    target_mass_flow_kg_hr = 1000.0
    target_mass_flow_kg_s = target_mass_flow_kg_hr / 3600.0
    
    # Create target output stream
    target_output = Stream(
        stream_id="target_output",
        location="after_washer",
        mass_flow_kg_s=target_mass_flow_kg_s,
        temperature_K=363.15,  # 90°C (after washing)
        pressure_Pa=101325,    # 1 atm
        composition={
            'glucan': 0.3619,
            'xylan': 0.2005,
            'lignin': 0.1794,
            'protein': 0.0540,
            'ash': 0.0405,     # Reduced ash content after washing (40% removal)
            'acetyl_groups': 0.0270,
            'extractives': 0.0097,
            'moisture': 0.6769  # Increased moisture content after washing
        },
        phase="mixed",
        bulk_density_kg_m3=60.0,
        particle_size_p80_um=2000.0
    )
    
    return target_output


def load_config(config_file_path="config/plant_config.json"):
    """
    Load configuration from JSON file.
    
    Args:
        config_file_path: Path to the configuration file
        
    Returns:
        Dictionary with configuration parameters
    """
    try:
        with open(config_file_path, 'r') as f:
            return json.load(f)
    except FileNotFoundError:
        print(f"Warning: Configuration file {config_file_path} not found. Using default values.")
        return None
    except json.JSONDecodeError as e:
        print(f"Error parsing configuration file: {e}")
        return None


def setup_target_output_from_config(config):
    """
    Set up target output from configuration.
    
    Args:
        config: Configuration dictionary
        
    Returns:
        Stream object representing target output
    """
    if not config or 'target_output' not in config:
        # Fall back to default values
        return setup_target_output()
    
    target_config = config['target_output']
    
    # Create target output stream
    target_output = Stream(
        stream_id="target_output",
        location="after_washer",
        mass_flow_kg_s=target_config['mass_flow_kg_hr'] / 3600.0,
        temperature_K=target_config['temperature_K'],
        pressure_Pa=target_config['pressure_Pa'],
        composition=target_config['composition'],
        phase="mixed",
        bulk_density_kg_m3=target_config.get('bulk_density_kg_m3', 60.0),
        particle_size_p80_um=target_config.get('particle_size_p80_um', 2000.0)
    )
    
    return target_output


def setup_belt_conveyor_config_from_config(config):
    """
    Set up belt conveyor configuration from configuration.
    
    Args:
        config: Configuration dictionary
        
    Returns:
        BeltConveyorConfig object
    """
    if not config or 'belt_conveyor' not in config:
        # Fall back to default values
        return setup_belt_conveyor_config()
    
    conveyor_config = config['belt_conveyor']
    
    return BeltConveyorConfig(
        length_m=conveyor_config['length_m'],
        lift_m=conveyor_config['lift_m'],
        belt_width_m=conveyor_config['belt_width_m'],
        belt_speed_m_s=conveyor_config['belt_speed_m_s'],
        troughing_angle_deg=conveyor_config['troughing_angle_deg'],
        surcharge_angle_deg=conveyor_config['surcharge_angle_deg'],
        idler_spacing_m=conveyor_config['idler_spacing_m'],
        ambient_temp_C=conveyor_config['ambient_temp_C']
    )


def setup_corn_stover_config_from_config(config):
    """
    Set up corn stover configuration from configuration.
    
    Args:
        config: Configuration dictionary
        
    Returns:
        CornStoverConfig object
    """
    if not config or 'corn_stover' not in config:
        # Fall back to default values
        return setup_corn_stover_config()
    
    corn_config = config['corn_stover']
    
    return CornStoverConfig(
        mass_flow_kg_s=1.0,  # Will be overridden by backward calculation
        moisture_content_percent=corn_config['moisture_content_percent'],
        temperature_K=corn_config['temperature_K'],
        pressure_Pa=corn_config['pressure_Pa'],
        particle_size_p80_um=corn_config['particle_size_p80_um'],
        feedstock_type=corn_config['feedstock_type']
    )


def setup_washer_config_from_config(config):
    """
    Set up rotary drum washer configuration from configuration.
    
    Args:
        config: Configuration dictionary
        
    Returns:
        RotaryDrumWasherConfig object
    """
    if not config or 'rotary_drum_washer' not in config:
        # Fall back to default values
        return setup_washer_config()
    
    washer_config = config['rotary_drum_washer']
    
    # Create the basic configuration
    config = RotaryDrumWasherConfig(
        residence_time_min=washer_config['residence_time_min'],
        water_to_solids_ratio=washer_config['water_to_solids_ratio'],
        rotational_speed_rpm=washer_config['rotational_speed_rpm'],
        drum_slope_deg=washer_config['drum_slope_deg'],
        fill_factor=washer_config['fill_factor'],
        residence_time_constant=washer_config['residence_time_constant'],
        drive_efficiency=washer_config['drive_efficiency'],
        service_factor=washer_config['service_factor']
    )
    
    # Add water composition if available
    if 'water_components' in washer_config:
        config.water_components = washer_config['water_components']
    
    return config


def setup_belt_conveyor_config():
    """Set up the belt conveyor configuration."""
    return BeltConveyorConfig(
        length_m=10.0,
        lift_m=2.0,
        belt_width_m=0.6,
        belt_speed_m_s=2.0,
        troughing_angle_deg=35.0,
        surcharge_angle_deg=28.0,
        idler_spacing_m=1.2,
        ambient_temp_C=25.0
    )


def setup_corn_stover_config():
    """Set up the corn stover configuration."""
    return CornStoverConfig(
        mass_flow_kg_s=1.0,  # Will be overridden by backward calculation
        moisture_content_percent=10.0,
        temperature_K=298.15,
        pressure_Pa=101325,
        particle_size_p80_um=2000.0,
        feedstock_type="default_corn_stover"
    )


def setup_washer_config():
    """Set up the rotary drum washer configuration."""
    return RotaryDrumWasherConfig(
        residence_time_min=20.0,
        water_to_solids_ratio=5.0,
        rotational_speed_rpm=4.0,
        drum_slope_deg=2.0,
        fill_factor=0.15,
        residence_time_constant=1.77,
        drive_efficiency=0.90,
        service_factor=1.25
    )


def setup_belt_conveyor_config_auto(stream):
    """
    Set up belt conveyor configuration using auto-configuration.
    
    Args:
        stream: Input material stream
        
    Returns:
        BeltConveyorConfig object with optimized parameters
    """
    from unit_operations.belt_conveyor_model import auto_configure_belt_conveyor
    
    # Use auto-configuration to determine optimal parameters
    return auto_configure_belt_conveyor(stream)


def calculate_washer_input(target_washed_solids, washer_config, water_stream):
    """
    Calculate the required input stream to achieve a target washed solids output.
    
    This function performs a backward calculation for the rotary drum washer,
    determining the required input of corn stover to achieve the target washed solids.
    
    Args:
        target_washed_solids: Target washed solids output stream
        washer_config: Rotary drum washer configuration
        water_stream: Water input stream
        
    Returns:
        Dictionary with calculation results
    """
    # For the washer, we need to account for:
    # 1. Ash removal (40% of ash is removed)
    # 2. Water absorption (2 kg water per kg dry biomass)
    # 3. No loss of non-washable components (cellulose, hemicellulose, lignin)
    
    # Initial guess based on our previous calculation
    target_dry_mass_flow = target_washed_solids.mass_flow_kg_s * (1 - target_washed_solids.composition.get('moisture', 0.0))
    original_dry_mass_flow = target_dry_mass_flow / 3.0  # Initial guess
    original_moisture_mass_flow = original_dry_mass_flow * 0.1 / 0.9
    original_mass_flow = original_dry_mass_flow + original_moisture_mass_flow
    
    # Calculate water based on DRY corn stover, not wet output
    # This is the key fix!
    water_mass_flow = original_dry_mass_flow * washer_config.water_to_solids_ratio
    
    # Update the water stream with the correct mass flow
    water_stream.mass_flow_kg_s = water_mass_flow
    
    # Iterative approach to find the exact input
    tolerance = 0.01  # 1% tolerance
    max_iterations = 10
    
    for iteration in range(max_iterations):
        # Create input stream with current guess
        input_stream = Stream(
            stream_id="washer_input",
            location="before_washer",
            mass_flow_kg_s=original_mass_flow,
            temperature_K=298.15,
            pressure_Pa=101325,
            composition={
                'glucan': 0.3619,
                'xylan': 0.2005,
                'lignin': 0.1794,
                'protein': 0.0540,
                'ash': 0.0675,
                'acetyl_groups': 0.0270,
                'extractives': 0.0097,
                'moisture': 0.1000
            },
            phase="mixed",
            bulk_density_kg_m3=60.0
        )
        setattr(input_stream, 'particle_size_p80_um', 2000.0)
        
        # Update water stream
        setattr(water_stream, 'particle_size_p80_um', 0.0)
        
        # Simulate the washer
        washer_design = design_rotary_washer(input_stream, washer_config)
        washer_simulation = simulate_rotary_washer(input_stream, water_stream, washer_design['equipment_specs'])
        
        # Check if we're close to the target
        actual_output = washer_simulation['washed_solids_out'].mass_flow_kg_s
        error = abs(actual_output - target_washed_solids.mass_flow_kg_s) / target_washed_solids.mass_flow_kg_s
        
        if error < tolerance:
            print(f"✓ Converged after {iteration + 1} iterations")
            break
        
        # Adjust the input proportionally
        adjustment_factor = target_washed_solids.mass_flow_kg_s / actual_output
        original_mass_flow *= adjustment_factor
        original_dry_mass_flow *= adjustment_factor
        
        # Recalculate water based on updated dry mass flow
        water_mass_flow = original_dry_mass_flow * washer_config.water_to_solids_ratio
        water_stream.mass_flow_kg_s = water_mass_flow
    
    return {
        'input_stream': input_stream,
        'water_stream': water_stream,
        'washer_design': washer_design,
        'washer_simulation': washer_simulation,
        'converged': error < tolerance,
        'iterations': iteration + 1
    }


def run_backward_calculation(target_output, corn_stover_config, conveyor_config, washer_config):
    """
    Run the backward calculation to determine required inputs.
    
    Args:
        target_output: Target output stream
        corn_stover_config: Corn stover configuration
        conveyor_config: Belt conveyor configuration
        washer_config: Rotary drum washer configuration
        
    Returns:
        Dictionary with all calculation results
    """
    print("="*80)
    print("BACKWARD CALCULATION WORKFLOW")
    print("="*80)
    
    # Step 1: Calculate required corn stover feedstock for washer...
    print("\nStep 1: Calculating required corn stover mass flow for washer...")
    
    # Calculate the dry mass flow of the target washed solids
    target_dry_mass_flow = target_output.mass_flow_kg_s * (1 - target_output.composition.get('moisture', 0.0))
    
    # Calculate the original ash content before washing (40% removal efficiency)
    target_ash_fraction = target_output.composition.get('ash', 0.0)
    target_ash_mass_flow = target_output.mass_flow_kg_s * target_ash_fraction
    original_ash_mass_flow = target_ash_mass_flow / 0.6  # 60% remains after washing
    
    # Calculate the original dry mass flow before washing
    # Assuming ash was 6.75% of the original dry mass
    original_dry_mass_flow = original_ash_mass_flow / 0.0675
    
    # Calculate the original moisture content (10%)
    original_moisture_mass_flow = original_dry_mass_flow * 0.1 / 0.9  # 10% of total mass
    
    # Calculate the total original mass flow
    original_mass_flow = original_dry_mass_flow + original_moisture_mass_flow
    
    # Calculate water based on DRY corn stover (5:1 ratio)
    water_mass_flow = original_dry_mass_flow * washer_config.water_to_solids_ratio
    
    # Create water stream with composition
    water_stream = Stream(
        stream_id="wash_water",
        location="washer_input",
        mass_flow_kg_s=water_mass_flow,
        temperature_K=363.15, # 90°C
        pressure_Pa=101325,    # 1 atm
        composition={'water': 0.99, 'potassium': 0.005, 'chloride': 0.002, 'other_water': 0.003},  # Small amounts of dissolved components
        phase="liquid",
        bulk_density_kg_m3=1000.0
    )
    setattr(water_stream, 'particle_size_p80_um', 0.0)  # Water has no particle size
    
    # Iterative approach to find the exact input
    tolerance = 0.01  # 1% tolerance
    max_iterations = 10
    
    for iteration in range(max_iterations):
        # Create input stream with current guess
        input_stream = Stream(
            stream_id="washer_input",
            location="before_washer",
            mass_flow_kg_s=original_mass_flow,
            temperature_K=298.15,
            pressure_Pa=101325,
            composition={
                'glucan': 0.3619,
                'xylan': 0.2005,
                'lignin': 0.1794,
                'protein': 0.0540,
                'ash': 0.0675,
                'acetyl_groups': 0.0270,
                'potassium': 0.005,
                'extractives': 0.0097,
                'moisture': 0.1000
            },
            phase="mixed",
            bulk_density_kg_m3=60.0
        )
        setattr(input_stream, 'particle_size_p80_um', 2000.0)
        
        # Update water stream particle size
        setattr(water_stream, 'water_stream.particle_size_p80_um', 0.0)  # Water has no particle size
        
        # Simulate the washer
        washer_design = design_rotary_washer(input_stream, washer_config)
        washer_simulation = simulate_rotary_washer(input_stream, water_stream, washer_design['equipment_specs'])
        
        # Check if we're close to the target
        actual_output = washer_simulation['washed_solids_out'].mass_flow_kg_s
        error = abs(actual_output - target_output.mass_flow_kg_s) / target_output.mass_flow_kg_s
        
        if error < tolerance:
            print(f"✓ Converged after {iteration + 1} iterations")
            break
        
        # Adjust the input proportionally
        adjustment_factor = target_output.mass_flow_kg_s / actual_output
        original_mass_flow *= adjustment_factor
        original_dry_mass_flow *= adjustment_factor
        
        # Recalculate water based on updated dry mass flow
        water_mass_flow = original_dry_mass_flow * washer_config.water_to_solids_ratio
        water_stream.mass_flow_kg_s = water_mass_flow
        
        # Update water composition
        water_stream = Stream(
            stream_id="wash_water",
            location="washer_input",
            mass_flow_kg_s=water_mass_flow,
            temperature_K=363.15, # 90°C
            pressure_Pa=101325,    # 1 atm
            composition={'water': 0.99, 'potassium': 0.005, 'chloride': 0.002, 'other_water': 0.003},  # Small amounts of dissolved components
            phase="liquid",
            bulk_density_kg_m3=1000.0
        )
        setattr(water_stream, 'water_stream.particle_size_p80_um', 0.0)  # Water has no particle size
        
        print(f"✓ Washer calculation converged")
        print(f"  Required corn stover input: {original_mass_flow*3600:.2f} kg/hr")
        print(f"  Water input: {water_mass_flow*3600:.2f} (5:1 ratio)")
    
    # Step 2: Calculate required input for belt conveyor...
    print("\nStep 2: Calculating required input for belt conveyor...")
    
    # The output of the conveyor is the input to the washer
    conveyor_result = calculate_required_input(washer_simulation['washed_solids_out'], conveyor_config)
    
    if conveyor_result['converged']:
        print(f"✓ Converged after {conveyor_result['iterations']} iterations")
        print(f"  Required input: {conveyor_result['input_stream'].mass_flow_kg_s*3600:.2f} kg/hr")
    else:
        print(f"⚠ Warning: Did not converge after {conveyor_result['iterations']} iterations")
        print(f"  Last iteration input: {conveyor_result['input_stream'].mass_flow_kg_s*3600:.2f} kg/hr")
    
    # Step 3: Generate corn stover feedstock...
    print("\nStep 3: Generating corn stover feedstock...")
    
    # Update corn stover config with required mass flow
    corn_stover_config.mass_flow_kg_s = conveyor_result['input_stream'].mass_flow_kg_s
    
    # Generate corn stover stream
    corn_stover_result = generate_corn_stover_stream(corn_stover_config)
    
    print(f"✓ Corn stover feedstock generated")
    print(f"  Mass flow: {corn_stover_result['output_stream'].mass_flow_kg_s*3600:.2f} kg/hr")
    print(f"  Moisture content: {corn_stover_result['corn_stover_specs']['moisture_content_percent']:.1f}%")
    
    return {
        'target_output': target_output,
        'corn_stover_result': corn_stover_result,
        'conveyor_result': conveyor_result,
        'washer_result': {
            'input_stream': input_stream,
            'water_stream': water_stream,
            'washer_design': washer_design,
            'washer_simulation': washer_simulation,
            'converged': error < tolerance,
            'iterations': iteration + 1
        }
    }


def collect_simulation_data(results):
    """
    Collect all simulation data for reporting.
    
    Args:
        results: Dictionary with all calculation results
        
    Returns:
        SimulationDataCollector with all data
    """
    data_collector = SimulationDataCollector()
    
    # Register streams
    data_collector.register_stream(
        "S01", 
        results['corn_stover_result']['output_stream'], 
        "Corn Stover Receiving"
    )
    
    data_collector.register_stream(
        "S02", 
        results['conveyor_result']['output_stream'], 
        "After Belt Conveyor"
    )
    
    data_collector.register_stream(
        "S03", 
        results['washer_result']['water_stream'], 
        "Washer Water Input"
    )
    
    data_collector.register_stream(
        "S04", 
        results['washer_result']['washer_simulation']['washed_solids_out'], 
        "After Washer (Solids)"
    )
    
    data_collector.register_stream(
        "S05", 
        results['washer_result']['washer_simulation']['wastewater_out'], 
        "After Washer (Wastewater)"
    )
    
    data_collector.register_stream(
        "TARGET", 
        results['target_output'], 
        "Target Output"
    )
    
    # Register units
    data_collector.register_unit(
        "CS-01", 
        {
            'unit_type': 'Corn Stover Feed',
            'equipment_specs': results['corn_stover_result']['corn_stover_specs'],
            'warnings': results['corn_stover_result'].get('warnings', []),
            'is_feedstock': True  # Add this flag to identify feedstock units
        }
    )
    
    data_collector.register_unit(
        "BC-01", 
        {
            'unit_type': 'Belt Conveyor',
            'equipment_specs': results['conveyor_result']['result']['equipment_specs'],
            'performance_metrics': results['conveyor_result']['result']['performance_metrics'],
            'energy_data': results['conveyor_result']['result']['energy_data'],
            'warnings': results['conveyor_result']['result'].get('warnings', [])
        }
    )
    
    # Create energy data for the washer
    washer_motor_power = results['washer_result']['washer_design']['equipment_specs']['motor_power_kW']
    washer_energy_data = {
        'mechanical_energy_input_kW': washer_motor_power,
        'useful_energy_transfer_kW': washer_motor_power * 0.9,  # Assuming 90% efficiency
        'heat_generated_kW': washer_motor_power * 0.1,  # 10% as heat
        'efficiency': 0.9
    }
    
    data_collector.register_unit(
        "WSH-01", 
        {
            'unit_type': 'Rotary Drum Washer',
            'equipment_specs': results['washer_result']['washer_design']['equipment_specs'],
            'performance_metrics': results['washer_result']['washer_design']['performance_metrics'],
            'energy_data': washer_energy_data,
            'warnings': results['washer_result']['washer_design'].get('warnings', [])
        }
    )
    
    # Register the water input unit
    data_collector.register_unit(
        "WTR-01", 
        {
            'unit_type': 'Water Input',
            'equipment_specs': {'temperature_K': 363.15, 'pressure_Pa': 101325},
            'is_feedstock': True
        }
    )
    
    # Register the wastewater output unit
    data_collector.register_unit(
        "WST-01", 
        {
            'unit_type': 'Wastewater Output',
            'equipment_specs': {'temperature_K': 363.15, 'pressure_Pa': 101325}
        }
    )
    
    # Register the TARGET unit (NEW)
    data_collector.register_unit(
        "TARGET", 
        {
            'unit_type': 'Target Output',
            'equipment_specs': {'temperature_K': results['target_output'].temperature_K, 'pressure_Pa': results['target_output'].pressure_Pa}
        }
    )
    
    # Record connections
    data_collector.record_connection("CS-01", "BC-01", "S01")
    data_collector.record_connection("BC-01", "WSH-01", "S02")
    data_collector.record_connection("WTR-01", "WSH-01", "S03")
    data_collector.record_connection("WSH-01", "TARGET", "S04")
    data_collector.record_connection("WSH-01", "WST-01", "S05")
    
    # Calculate balances
    data_collector.calculate_mass_balances()
    data_collector.calculate_energy_balances()
    
    return data_collector


def main():
    """Main simulation function."""
    print("\n" + "="*80)
    print("D-ALLULOSE PLANT SIMULATION")
    print("Process: Corn Stover -> Belt Conveyor -> Rotary Drum Washer")
    print("="*80)
    
    # Load configuration
    config = load_config()
    if config:
        print("Configuration loaded from config/plant_config.json")
    else:
        print("Using default configuration values")
    
    # Setup from configuration
    target_output = setup_target_output_from_config(config)
    corn_stover_config = setup_corn_stover_config_from_config(config)
    conveyor_config = setup_belt_conveyor_config_from_config(config)
    washer_config = setup_washer_config_from_config(config)
    
    print(f"\nTarget Output: {target_output.mass_flow_kg_s*3600:.2f} kg/hr of washed corn stover")
    
    # Run backward calculation
    results = run_backward_calculation(target_output, corn_stover_config, conveyor_config, washer_config)
    
    # Collect data for reporting
    data_collector = collect_simulation_data(results)
    
    # Generate reports
    print("\n" + "="*80)
    print("GENERATING REPORTS")
    print("="*80)
    
    report_generator = ReportGenerator(data_collector)
    
    # Get report format from config
    report_format = 'excel'  # Changed from 'console' to 'excel'
    if config and 'simulation' in config and 'report_format' in config['simulation']:
        report_format = config['simulation']['report_format']
    
    # Console reports
    report_generator.generate_full_report('console')
    
    # File reports
    base_filename = "plant_simulation_results"
    report_generator.generate_full_report(report_format, base_filename)
    
    print("\n" + "="*80)
    print("SIMULATION COMPLETE")
    print("="*80)
    print(f"Target output: {target_output.mass_flow_kg_s*3600:.2f} kg/hr")
    print(f"Required corn stover: {results['corn_stover_result']['output_stream'].mass_flow_kg_s*3600:.2f} kg/hr")
    print(f"Conveyor motor power: {results['conveyor_result']['result']['equipment_specs']['actual_motor_power_kW']:.2f} kW")
    print(f"Washer motor power: {results['washer_result']['washer_design']['equipment_specs']['motor_power_kW']:.2f} kW")
    print(f"Water usage: {results['washer_result']['water_stream'].mass_flow_kg_s*3600:.2f} kg/hr")
    print(f"Reports saved to: {base_filename}_full_report.{report_format}")
    print("="*80)


if __name__ == "__main__":
    main()