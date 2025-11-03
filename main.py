"""
Simple test main.py with convergence loop for belt conveyor
Extended with train optimisation, detailed stream table, mass/energy/economic analysis
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from unit_operations.belt_conveyor_model import design_belt_conveyor, Stream, BeltConveyorConfig
import pandas as pd


def calculate_output(input_stream, config):
    """
    Calculate the output from the conveyor.
    
    For a conveyor, the output is the same as the input (no transformation),
    but we'll use this structure for consistency with other blocks.
    """
    return {
        'output_stream': input_stream,
        'equipment_specs': {},
        'performance_metrics': {}
    }


def run_conveyor_convergence(target_output_kg_hr):
    """
    Run convergence loop to find required input for target output.
    
    Args:
        target_output_kg_hr: Target output in kg/hr
        
    Returns:
        Dictionary with converged results
    """
    # Initial guess for input
    initial_guess = target_output_kg_hr * 1.2  # Start with 20% higher than target
    
    # Convergence parameters
    tolerance = 0.01  # 1% tolerance
    max_iterations = 20
    
    current_guess = initial_guess
    
    print("Starting convergence loop...")
    print(f"Target output: {target_output_kg_hr} kg/hr")
    print(f"Initial guess: {initial_guess} kg/hr")
    print("-" * 50)
    
    for iteration in range(max_iterations):
        # Create input stream with current guess
        input_stream = Stream(
            mass_flow_kg_s=current_guess / 3600,  # Convert kg/hr to kg/s
            temperature_K=298.15,
            pressure_Pa=101325,
            composition={'corn_stover': 1.0},
            bulk_density_kg_m3=127.32
        )
        
        # Create conveyor configuration
        config = BeltConveyorConfig(
            length_m=10.0,
            lift_m=2.0,
            belt_width_m=0.6,
            belt_speed_m_s=2.0,
            troughing_angle_deg=35.0,
            surcharge_angle_deg=28.0,
            idler_spacing_m=1.2,
            ambient_temp_C=25.0
        )
        
        # Run the conveyor design
        result = design_belt_conveyor(input_stream, config)
        
        # Calculate output (for a conveyor, it's the same as input)
        output = calculate_output(input_stream, config)
        actual_output_kg_hr = output['output_stream'].mass_flow_kg_s * 3600
        
        # Check convergence
        error = abs(actual_output_kg_hr - target_output_kg_hr) / target_output_kg_hr
        
        print(f"Iteration {iteration + 1}: Input = {current_guess:.2f} kg/hr, Output = {actual_output_kg_hr:.2f} kg/hr, Error = {error:.2%}")
        
        if error < tolerance:
            print("-" * 50)
            print(f"Converged after {iteration + 1} iterations!")
            print(f"Required corn stover input: {current_guess:.2f} kg/hr")
            
            # Generate stream table
            generate_stream_table(input_stream, output, result)
            
            # Display key design parameters
            print("\nKey Design Parameters:")
            print(f"Belt Width: {result.equipment_specs['belt_width_m']:.3f} m")
            print(f"Belt Speed: {result.equipment_specs['belt_speed_m_s']:.2f} m/s")
            print(f"Motor HP: {result.equipment_specs['motor_hp']} HP")
            print(f"Power at Pulley: {result.equipment_specs['power_at_pulley_kW']:.2f} kW")
            
            return {
                'converged': True,
                'input_kg_hr': current_guess,
                'output_kg_hr': actual_output_kg_hr,
                'iterations': iteration + 1,
                'result': result,
                'input_stream': input_stream,
                'output_stream': output['output_stream']
            }
        
        # Adjust guess (simple proportional control)
        adjustment = (target_output_kg_hr - actual_output_kg_hr) * 0.5
        current_guess += adjustment
    
    print("\nWarning: Maximum iterations reached without convergence")
    return {
        'converged': False,
        'input_kg_hr': current_guess,
        'output_kg_hr': actual_output_kg_hr,
        'iterations': max_iterations,
        'result': result
    }


def generate_stream_table(input_stream, output, result):
    """Generate a simple stream table and save to CSV."""
    # Create a list of streams
    streams = [
        {
            'Name': 'Input',
            'Mass Flow (kg/s)': input_stream.mass_flow_kg_s,
            'Mass Flow (kg/hr)': input_stream.mass_flow_kg_s * 3600,
            'Temperature (K)': input_stream.temperature_K,
            'Pressure (Pa)': input_stream.pressure_Pa,
            'Composition': input_stream.composition
        },
        {
            'Name': 'Output',
            'Mass Flow (kg/s)': output['output_stream'].mass_flow_kg_s,
            'Mass Flow (kg/hr)': output['output_stream'].mass_flow_kg_s * 3600,
            'Temperature (K)': output['output_stream'].temperature_K,
            'Pressure (Pa)': output['output_stream'].pressure_Pa,
            'Composition': output['output_stream'].composition
        }
    ]
    
    # Convert to DataFrame
    df = pd.DataFrame(streams)
    
    # Save to CSV
    df.to_csv('conveyor_stream_table.csv', index=False)
    print("Stream table saved to 'conveyor_stream_table.csv'")
    
    # Display the table
    print("\nStream Table:")
    print(df.to_string(index=False))


def optimize_train_schedule(target_output_kg_hr, results):
    """
    Determine optimal train schedule for the plant.
    
    This would consider:
    - Train capacity
    - Loading/unloading times
    - Transportation costs
    - Storage capacity
    - Plant operating schedule
    """
    # This would be a complex optimization problem
    # For now, we can calculate how many trains per day/week
    daily_input = results['input_kg_hr'] * 24  # kg/day
    train_capacity = 50000  # kg per train (example)
    trains_per_day = daily_input / train_capacity
    
    print("\n=== TRAIN-SCHEDULE ANALYSIS ===")
    print(f"Daily corn stover requirement: {daily_input:,.0f} kg")
    print(f"With 50,000 kg train capacity: {trains_per_day:.2f} trains per day")
    
    # Build a simple weekly timetable
    df = pd.DataFrame({
        "Day": ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"],
        "Trains": [round(trains_per_day)] * 7
    })
    df.to_csv("weekly_train_schedule.csv", index=False)
    print("Weekly schedule saved → weekly_train_schedule.csv")
    return trains_per_day


def generate_detailed_stream_table(all_results):
    """Generate a detailed stream table with all intermediate streams."""
    
    streams = []
    
    # Add input stream
    streams.append({
        'Stream ID': 'S01',
        'Location': 'Corn Stover Receiving',
        'Mass Flow (kg/s)': all_results['input_stream'].mass_flow_kg_s,
        'Mass Flow (kg/hr)': all_results['input_stream'].mass_flow_kg_s * 3600,
        'Temperature (K)': all_results['input_stream'].temperature_K,
        'Pressure (Pa)': all_results['input_stream'].pressure_Pa,
        'Corn Stover (%)': 100.0,
        'Water (%)': 0.0,
        'Cellulose (%)': 0.0,
        'Hemicellulose (%)': 0.0,
        'Lignin (%)': 0.0,
        'Ash (%)': 0.0,
        'Other (%)': 0.0
    })
    
    # Add intermediate streams (pretreatment output)
    if 'pretreatment' in all_results:
        pretreat_out = all_results['pretreatment']['output_stream']
        streams.append({
            'Stream ID': 'S02',
            'Location': 'After Pretreatment',
            'Mass Flow (kg/s)': pretreat_out.mass_flow_kg_s,
            'Mass Flow (kg/hr)': pretreat_out.mass_flow_kg_s * 3600,
            'Temperature (K)': pretreat_out.temperature_K,
            'Pressure (Pa)': pretreat_out.pressure_Pa,
            'Corn Stover (%)': pretreat_out.composition.get('corn_stover', 0) * 100,
            'Water (%)': pretreat_out.composition.get('water', 0) * 100,
            'Cellulose (%)': pretreat_out.composition.get('cellulose', 0) * 100,
            'Hemicellulose (%)': pretreat_out.composition.get('hemicellulose', 0) * 100,
            'Lignin (%)': pretreat_out.composition.get('lignin', 0) * 100,
            'Ash (%)': pretreat_out.composition.get('ash', 0) * 100,
            'Other (%)': pretreat_out.composition.get('other', 0) * 100
        })
    
    # Add final product stream
    if 'final_product' in all_results:
        final_out = all_results['final_product']['output_stream']
        streams.append({
            'Stream ID': 'S99',
            'Location': 'Final Product',
            'Mass Flow (kg/s)': final_out.mass_flow_kg_s,
            'Mass Flow (kg/hr)': final_out.mass_flow_kg_s * 3600,
            'Temperature (K)': final_out.temperature_K,
            'Pressure (Pa)': final_out.pressure_Pa,
            'D-Allulose (%)': final_out.composition.get('d_allulose', 0) * 100,
            'Water (%)': final_out.composition.get('water', 0) * 100,
            'Other (%)': final_out.composition.get('other', 0) * 100
        })
    
    df = pd.DataFrame(streams)
    df.to_csv('detailed_stream_table.csv', index=False)
    print("\nDetailed stream table saved → detailed_stream_table.csv")
    print(df.to_string(index=False))
    return df


def analyze_material_balance(streams_df):
    """Perform material balance analysis."""
    total_input = streams_df.iloc[0]['Mass Flow (kg/hr)']
    total_output = streams_df.iloc[-1]['Mass Flow (kg/hr)']
    closure = (total_output / total_input) * 100
    
    print("\n=== MATERIAL BALANCE ===")
    print(f"Total Input: {total_input:,.2f} kg/hr")
    print(f"Total Output: {total_output:,.2f} kg/hr")
    print(f"Mass Balance Closure: {closure:.2f}%")
    
    # Component balance
    print("\nComponent Balance:")
    for component in ['Corn Stover (%)', 'Water (%)', 'Cellulose (%)']:
        input_comp = streams_df.iloc[0].get(component, 0)
        output_comp = streams_df.iloc[-1].get(component, 0)
        print(f"{component}: {input_comp:.1f}% → {output_comp:.1f}%")


def analyze_energy_consumption(result):
    """Analyze energy consumption."""
    power_kW = result.equipment_specs['power_at_pulley_kW']
    motor_power_kW = result.equipment_specs.get('actual_motor_power_kW', power_kW / 0.95)
    drive_eff = (power_kW / motor_power_kW) * 100
    
    # Annual energy consumption
    annual_energy_kwh = motor_power_kW * 8000  # 8000 hours/year
    electricity_rate = 0.10  # $/kWh (example)
    annual_cost = annual_energy_kwh * electricity_rate
    
    print("\n=== ENERGY ANALYSIS ===")
    print(f"Power at Pulley: {power_kW:.2f} kW")
    print(f"Motor Power: {motor_power_kW:.2f} kW")
    print(f"Drive Efficiency: {drive_eff:.1f}%")
    print(f"Annual Energy: {annual_energy_kwh:,.0f} kWh")
    print(f"Annual Electricity Cost: ${annual_cost:,.0f}")


def analyze_economics(result):
    """Perform economic analysis."""
    # Capital cost estimation
    motor_hp = result.equipment_specs['motor_hp']
    belt_width_m = result.equipment_specs['belt_width_m']
    
    motor_cost = motor_hp * 150  # $/HP example
    conveyor_cost = belt_width_m * 5000  # $/m example
    total_capex = motor_cost + conveyor_cost
    
    # Operating cost
    actual_motor_power_kW = result.equipment_specs.get('actual_motor_power_kW', 10)
    annual_opex = actual_motor_power_kW * 8000 * 0.10  # 8000 h/y, 0.10 $/kWh
    
    # Revenue and payback
    annual_revenue = 1000 * 0.5  # 1000 kg/h * 0.5 $/kg (example)
    payback_years = total_capex / (annual_revenue - annual_opex) if annual_revenue > annual_opex else float('inf')
    
    print("\n=== ECONOMIC ANALYSIS ===")
    print(f"Capital Cost (CAPEX): ${total_capex:,.0f}")
    print(f"Annual Operating Cost (OPEX): ${annual_opex:,.0f}")
    print(f"Simple Payback Period: {payback_years:.1f} years")


if __name__ == "__main__":
    # Set target output (1000 kg/hr = 8.76 tons/year at 8000 hrs/year)
    target_output_kg_hr = 1000
    
    # Run the convergence
    results = run_conveyor_convergence(target_output_kg_hr)
    
    if results['converged']:
        print("\n" + "="*60)
        print("RUNNING ADDITIONAL ANALYSES...")
        print("="*60)
        
        # 1. Train schedule
        optimize_train_schedule(target_output_kg_hr, results)
        
        # 2. Detailed stream table
        streams_df = generate_detailed_stream_table(results)
        
        # 3. Material balance
        analyze_material_balance(streams_df)
        
        # 4. Energy
        analyze_energy_consumption(results['result'])
        
        # 5. Economics
        analyze_economics(results['result'])
        
        print("\nSuccess! Conveyor designed for {} kg/hr output.".format(target_output_kg_hr))
    else:
        print("\nWarning: Could not converge for {} kg/hr output.".format(target_output_kg_hr))