# tests/19test_heat_exchanger.py
"""
Test script for the neutralizer tank model.

This script validates the neutralizer tank model by testing it with various inputs,
checking mass balances, and verifying the optimization logic.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from unit_operations.heat_exchanger_model import (
    design_heat_exchanger, HeatExchangerConfig, select_exchanger_type
)
from process_blocks.stream import Stream
from physical_properties.physical_properties import (
    get_water_density, get_steam_density, get_corn_stover_density
)
import json

def print_design_results(result: dict, title: str):
    """
    Print heat exchanger design results in a formatted way.
    
    Args:
        result: Dictionary containing design results
        title: Title for the output
    """
    print(f"\n{'='*70}")
    print(f"  {title}")
    print(f"{'='*70}")
    
    if 'error' in result.get('equipment_specs', {}):
        print(f"❌ Design Failed: {result['equipment_specs']['error']}")
        return
    
    specs = result['equipment_specs']
    
    # Design Basis
    print(f"\n📊 Design Basis:")
    print(f"   Equipment Type: {specs['equipment_type']}")
    print(f"   Heat Duty: {specs['design_basis']['heat_duty_W']/1000:.2f} kW")
    print(f"   Hot Stream: {specs['design_basis']['hot_flow_rate_kg_s']:.2f} kg/s "
          f"from {specs['design_basis']['hot_inlet_temp_K']-273.15:.1f}°C "
          f"to {specs['design_basis']['hot_outlet_temp_K']-273.15:.1f}°C")
    print(f"   Cold Stream: {specs['design_basis']['cold_flow_rate_kg_s']:.2f} kg/s "
          f"from {specs['design_basis']['cold_inlet_temp_K']-273.15:.1f}°C "
          f"to {specs['design_basis']['cold_outlet_temp_K']-273.15:.1f}°C")
    print(f"   LMTD: {specs['design_basis']['LMTD_K']:.2f} K")
    print(f"   Temperature Correction Factor: {specs['design_basis']['temp_correction_factor']:.3f}")
    
    # Thermal Design
    print(f"\n🔥 Thermal Design:")
    print(f"   Overall U (calculated): {specs['thermal_design']['U_calculated_W_m2K']:.0f} W/m².K")
    print(f"   Heat Transfer Area: {specs['thermal_design']['A_provided_m2']:.2f} m²")
    print(f"   Overdesign: {specs['thermal_design']['overdesign_percent']:.1f}%")
    print(f"   Hot Side h: {specs['thermal_design']['h_hot_W_m2K']:.0f} W/m².K")
    print(f"   Cold Side h: {specs['thermal_design']['h_cold_W_m2K']:.0f} W/m².K")
    print(f"   Wall Temperature: {specs['thermal_design']['wall_temp_K']-273.15:.1f}°C")
    print(f"   Fouling Factor (hot): {specs['thermal_design']['fouling_factor_hot_m2K_W']*1e6:.1f} x 10⁻⁶ m².K/W")
    print(f"   Fouling Factor (cold): {specs['thermal_design']['fouling_factor_cold_m2K_W']*1e6:.1f} x 10⁻⁶ m².K/W")
    
    # Mechanical Design
    print(f"\n🔩 Mechanical Design:")
    mech = specs['mechanical_design']
    if specs['equipment_type'] == 'Plate & Frame Heat Exchanger':
        print(f"   Number of Plates: {mech['num_plates']}")
        print(f"   Number of Thermal Plates: {mech['num_thermal_plates']}")
        print(f"   Number of Passes: {mech['num_passes']}")
        print(f"   Plate Area: {mech['plate_area_m2']:.2f} m²")
        print(f"   Plate Dimensions: {mech['plate_width_m']:.2f}m x {mech['plate_length_m']:.2f}m")
        print(f"   Plate Gap: {mech['plate_gap_mm']:.1f} mm")
        print(f"   Port Diameter: {mech['port_diameter_mm']:.0f} mm")
    else:  # Shell & Tube
        print(f"   Shell Diameter: {mech['shell_id_m']:.3f} m ({mech['shell_id_m']*1000:.0f} mm)")
        print(f"   Number of Tubes: {mech['num_tubes']}")
        print(f"   Number of Passes: {mech['num_passes']}")
        print(f"   Tube Dimensions: {mech['tube_od_mm']:.1f}mm OD x {mech['tube_id_mm']:.1f}mm ID x {mech['tube_length_m']:.1f}m")
        print(f"   Tube Pitch: {mech['tube_pitch_mm']:.1f} mm ({mech['tube_layout']})")
        print(f"   Baffle Spacing: {mech['baffle_spacing_m']:.3f} m")
        print(f"   Baffle Cut: {mech['baffle_cut_percent']:.0f}%")
    
    print(f"   Material: {mech['shell_material']}")
    print(f"   Design Pressure: {mech['design_pressure_Pa']/1e5:.1f} bar")
    print(f"   Corrosion Allowance: {mech['corrosion_allowance_mm']:.1f} mm")
    
    # Hydraulic Design
    print(f"\n💧 Hydraulic Design:")
    hyd = specs['hydraulic_design']
    print(f"   Hot Side ΔP: {hyd['hot_delta_p_Pa']/1000:.1f} kPa (limit: {hyd['max_pressure_drop_hot_Pa']/1000:.1f} kPa)")
    print(f"   Cold Side ΔP: {hyd['cold_delta_p_Pa']/1000:.1f} kPa (limit: {hyd['max_pressure_drop_cold_Pa']/1000:.1f} kPa)")
    if 'hot_velocity_m_s' in hyd:
        print(f"   Hot Side Velocity: {hyd['hot_velocity_m_s']:.2f} m/s")
    if 'cold_velocity_m_s' in hyd:
        print(f"   Cold Side Velocity: {hyd['cold_velocity_m_s']:.2f} m/s")
    if 'tube_velocity_m_s' in hyd:
        print(f"   Tube Velocity: {hyd['tube_velocity_m_s']:.2f} m/s")
    
    # Warnings
    if result.get('warnings'):
        print(f"\n⚠️  Warnings:")
        for warning in result['warnings']:
            print(f"   - {warning}")
    
    print(f"\n✅ Design Complete!")

def test_case_1_water_heating():
    """Test Case 1: Water heating using steam (Shell & Tube)"""
    print("\n" + "="*80)
    print("TEST CASE 1: Water Heating Using Steam")
    print("="*80)
    
    # Hot stream (steam)
    hot_stream = Stream(
        stream_id="steam_01",
        location="he_inlet",
        mass_flow_kg_s=2.0,  # 2 kg/s of steam
        temperature_K=423.15,  # 150°C steam
        pressure_Pa=476000,  # 4.76 bar (saturated at 150°C)
        composition={"steam": 1.0},
        phase="gas",
        bulk_density_kg_m3=get_steam_density(423.15, 476000)
    )
    
    # Cold stream (water)
    cold_stream = Stream(
        stream_id="water_01",
        location="he_inlet",
        mass_flow_kg_s=10.0,  # 10 kg/s of water
        temperature_K=298.15,  # 25°C water
        pressure_Pa=300000,  # 3 bar
        composition={"water": 1.0},
        phase="liquid",
        bulk_density_kg_m3=get_water_density(298.15)
    )
    
    # Configuration
    config = HeatExchangerConfig()
    config.exchanger_type = "shell_and_tube"  # Force S&T for high temp steam
    config.cold_outlet_temp_K = 353.15  # Target: heat water to 80°C
    config.max_pressure_drop_hot = 50000  # 50 kPa for steam
    config.max_pressure_drop_cold = 70000  # 70 kPa for water
    config.fouling_factor_hot = 0.00009  # Steam fouling
    config.fouling_factor_cold = 0.0002   # Water fouling
    
    # Design
    result = design_heat_exchanger(hot_stream, cold_stream, config)
    print_design_results(result, "Water Heater (Shell & Tube)")
    
    return result

def test_case_2_slurry_cooling():
    """Test Case 2: Corn stover slurry cooling (Plate & Frame)"""
    print("\n" + "="*80)
    print("TEST CASE 2: Corn Stover Slurry Cooling")
    print("="*80)
    
    # Hot stream (corn stover slurry)
    hot_stream = Stream(
        stream_id="slurry_01",
        location="he_inlet",
        mass_flow_kg_s=5.0,  # 5 kg/s of slurry
        temperature_K=363.15,  # 90°C slurry
        pressure_Pa=200000,  # 2 bar
        composition={"corn_stover": 0.15, "water": 0.85},  # 15% solids
        phase="mixed",
        bulk_density_kg_m3=get_corn_stover_density(363.15)
    )
    
    # Cold stream (water)
    cold_stream = Stream(
        stream_id="cooling_water_01",
        location="he_inlet",
        mass_flow_kg_s=8.0,  # 8 kg/s of cooling water
        temperature_K=288.15,  # 15°C cooling water
        pressure_Pa=200000,  # 2 bar
        composition={"water": 1.0},
        phase="liquid",
        bulk_density_kg_m3=get_water_density(288.15)
    )
    
    # Configuration
    config = HeatExchangerConfig()
    config.exchanger_type = "plate_and_frame"  # Force P&F for slurry
    config.cold_outlet_temp_K = 308.15  # Target: heat water to 35°C
    config.max_pressure_drop_hot = 100000  # 100 kPa for slurry
    config.max_pressure_drop_cold = 90000   # 90 kPa for water
    config.fouling_factor_hot = 0.0004   # Slurry fouling
    config.fouling_factor_cold = 0.0002   # Water fouling
    
    # Design
    result = design_heat_exchanger(hot_stream, cold_stream, config)
    print_design_results(result, "Slurry Cooler (Plate & Frame)")
    
    return result

def test_case_3_auto_selection():
    """Test Case 3: Automatic selection based on process conditions"""
    print("\n" + "="*80)
    print("TEST CASE 3: Automatic Heat Exchanger Selection")
    print("="*80)
    
    # Hot stream (viscous oil)
    hot_stream = Stream(
        stream_id="oil_01",
        location="he_inlet",
        mass_flow_kg_s=3.0,  # 3 kg/s of oil
        temperature_K=373.15,  # 100°C oil
        pressure_Pa=200000,  # 2 bar
        composition={"oil": 1.0},  # Simulated oil
        phase="liquid",
        bulk_density_kg_m3=850.0  # Typical oil density
    )
    
    # Cold stream (water)
    cold_stream = Stream(
        stream_id="water_01",
        location="he_inlet",
        mass_flow_kg_s=5.0,  # 5 kg/s of water
        temperature_K=293.15,  # 20°C water
        pressure_Pa=200000,  # 2 bar
        composition={"water": 1.0},
        phase="liquid",
        bulk_density_kg_m3=get_water_density(293.15)
    )
    
    # Configuration with auto selection
    config = HeatExchangerConfig()
    config.exchanger_type = "auto"  # Let the algorithm decide
    config.cold_outlet_temp_K = 333.15  # Target: heat water to 60°C
    config.max_pressure_drop_hot = 80000
    config.max_pressure_drop_cold = 70000
    
    # First, test the selection logic
    selected_type = select_exchanger_type(hot_stream, cold_stream)
    print(f"\n🤖 Automatic Selection Result: {selected_type}")
    
    # Design
    result = design_heat_exchanger(hot_stream, cold_stream, config)
    print_design_results(result, "Automatic Selection Test")
    
    return result

def test_case_4_high_pressure():
    """Test Case 4: High pressure application (forces Shell & Tube)"""
    print("\n" + "="*80)
    print("TEST CASE 4: High Pressure Application")
    print("="*80)
    
    # Hot stream (high pressure steam)
    hot_stream = Stream(
        stream_id="hp_steam_01",
        location="he_inlet",
        mass_flow_kg_s=1.5,  # 1.5 kg/s of steam
        temperature_K=523.15,  # 250°C steam
        pressure_Pa=4000000,  # 40 bar (high pressure)
        composition={"steam": 1.0},
        phase="gas",
        bulk_density_kg_m3=get_steam_density(523.15, 4000000)
    )
    
    # Cold stream (water)
    cold_stream = Stream(
        stream_id="water_01",
        location="he_inlet",
        mass_flow_kg_s=15.0,  # 15 kg/s of water
        temperature_K=303.15,  # 30°C water
        pressure_Pa=5000000,  # 50 bar
        composition={"water": 1.0},
        phase="liquid",
        bulk_density_kg_m3=get_water_density(303.15)
    )
    
    # Configuration
    config = HeatExchangerConfig()
    config.exchanger_type = "auto"  # Should select S&T due to high pressure
    config.cold_outlet_temp_K = 353.15  # Target: heat water to 80°C
    config.design_pressure = 6000000  # 60 bar design pressure
    config.max_pressure_drop_hot = 100000  # 100 kPa for steam
    config.max_pressure_drop_cold = 150000  # 150 kPa for water
    
    # First, test the selection logic
    selected_type = select_exchanger_type(hot_stream, cold_stream)
    print(f"\n🤖 Automatic Selection Result: {selected_type}")
    print("   (Expected: Shell & Tube due to high pressure)")
    
    # Design
    result = design_heat_exchanger(hot_stream, cold_stream, config)
    print_design_results(result, "High Pressure Steam Heater")
    
    return result

def validate_results(results: list):
    """
    Validate the design results against expected values.
    
    Args:
        results: List of design results
    """
    print("\n" + "="*80)
    print("VALIDATION SUMMARY")
    print("="*80)
    
    validation_passed = True
    
    for i, result in enumerate(results, 1):
        print(f"\nTest Case {i}:")
        
        if 'error' in result.get('equipment_specs', {}):
            print(f"  ❌ FAILED: {result['equipment_specs']['error']}")
            validation_passed = False
            continue
        
        specs = result['equipment_specs']
        
        # Energy balance check
        Q_design = specs['design_basis']['heat_duty_W']
        Q_calc = specs.get('thermal_design', {}).get('Q_calculated', Q_design)
        if abs(Q_calc - Q_design) / Q_design > 0.1:  # 10% tolerance
            print(f"  ❌ Energy balance error: {(Q_calc-Q_design)/Q_design*100:.1f}%")
            validation_passed = False
        else:
            print(f"  ✅ Energy balance: OK")
        
        # Pressure drop check
        hyd = specs.get('hydraulic_design', {})
        if hyd:
            if hyd['hot_delta_p_Pa'] > hyd['max_pressure_drop_hot_Pa']:
                print(f"  ❌ Hot side pressure drop exceeds limit")
                validation_passed = False
            else:
                print(f"  ✅ Hot side pressure drop: OK")
            
            if hyd['cold_delta_p_Pa'] > hyd['max_pressure_drop_cold_Pa']:
                print(f"  ❌ Cold side pressure drop exceeds limit")
                validation_passed = False
            else:
                print(f"  ✅ Cold side pressure drop: OK")
        
        # Area check
        thermal = specs.get('thermal_design', {})
        if thermal:
            if thermal['A_provided_m2'] <= 0:
                print(f"  ❌ Invalid heat transfer area")
                validation_passed = False
            else:
                print(f"  ✅ Heat transfer area: OK")
    
    print(f"\n{'='*80}")
    if validation_passed:
        print("🎉 ALL TESTS PASSED! The heat exchanger model is working correctly.")
    else:
        print("⚠️  SOME TESTS FAILED. Please review the results above.")
    print("="*80)

def save_results_to_json(results: list, filename: str = "heat_exchanger_test_results.json"):
    """
    Save test results to a JSON file for further analysis.
    
    Args:
        results: List of design results
        filename: Output filename
    """
    # Convert dataclasses to dictionaries for JSON serialization
    json_results = []
    for result in results:
        if 'output_stream_hot' in result:
            # Convert Stream objects to dictionaries
            result_copy = result.copy()
            result_copy['output_stream_hot'] = result['output_stream_hot'].__dict__
            result_copy['output_stream_cold'] = result['output_stream_cold'].__dict__
            json_results.append(result_copy)
        else:
            json_results.append(result)
    
    with open(filename, 'w') as f:
        json.dump(json_results, f, indent=2, default=str)
    
    print(f"\n💾 Results saved to {filename}")

def main():
    """Main test function"""
    print("🧪 COMPREHENSIVE HEAT EXCHANGER MODEL TEST")
    print("="*80)
    print("Testing the heat exchanger design model with various scenarios...")
    
    # Run test cases
    results = []
    
    try:
        # Test Case 1: Water heating with steam
        results.append(test_case_1_water_heating())
        
        # Test Case 2: Slurry cooling
        results.append(test_case_2_slurry_cooling())
        
        # Test Case 3: Automatic selection
        results.append(test_case_3_auto_selection())
        
        # Test Case 4: High pressure
        results.append(test_case_4_high_pressure())
        
        # Validate results
        validate_results(results)
        
        # Save results
        save_results_to_json(results)
        
    except Exception as e:
        print(f"\n❌ Test execution failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()