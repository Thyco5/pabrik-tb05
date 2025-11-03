# tests/22test_ion_exchange_model.py

import pytest
import sys
import os
from dataclasses import dataclass
import warnings

# Add parent directory to path to import from other modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from process_blocks.stream import Stream
from unit_operations.ion_exchange_model import (
    IonComposition, 
    model_cation_column, 
    model_anion_column,
    calculate_ionic_load,
    calculate_resin_volume,
    calculate_column_dimensions,
    calculate_regeneration_requirements
)
from unit_operations.ion_exchange_model import IonExchangeConfig

def test_ionic_load_calculation():
    """Test the ionic load calculation with known values."""
    print("\n=== Testing Ionic Load Calculation ===")
    
    # Create test stream
    test_stream = Stream(
        stream_id="test_stream",
        location="Test location",
        mass_flow_kg_s=1.0,  # 1 kg/s
        temperature_K=298.15,  # 25°C
        pressure_Pa=101325,  # 1 atm
        composition={'water': 1.0},
        phase="liquid",
        density_kg_m3=1000.0  # 1000 kg/m³
    )
    
    # Create ion composition with known values
    ion_comp = IonComposition(
        na_mg_L=1000.0,  # 1000 mg/L Na+
        ca_mg_L=400.0,   # 400 mg/L Ca2+
        cl_mg_L=1500.0,  # 1500 mg/L Cl-
        so4_mg_L=960.0   # 960 mg/L SO4²-
    )
    
    # Calculate ionic loads
    cation_load, anion_load = calculate_ionic_load(test_stream, ion_comp)
    
    print(f"Stream flow rate: {test_stream.mass_flow_kg_s * 3600:.2f} kg/h")
    print(f"Volumetric flow rate: {test_stream.mass_flow_kg_s * 3600 / test_stream.density_kg_m3 * 1000:.2f} L/h")
    print(f"Cation load: {cation_load:.4f} eq/h")
    print(f"Anion load: {anion_load:.4f} eq/h")
    
    # Verify calculations manually
    # Na+: 1000 mg/L * 3600 L/h = 3,600,000 mg/h = 3600 g/h
    # 3600 g/h / (22.99 g/mol / 1 eq/mol) = 156.59 eq/h
    expected_na_load = 1000.0 * 3600 / 1000 / (22.99 / 1)
    
    # Ca2+: 400 mg/L * 3600 L/h = 1,440,000 mg/h = 1440 g/h
    # 1440 g/h / (40.08 g/mol / 2 eq/mol) = 71.86 eq/h
    expected_ca_load = 400.0 * 3600 / 1000 / (40.08 / 2)
    
    expected_total_cation = expected_na_load + expected_ca_load
    
    print(f"Expected Na+ load: {expected_na_load:.4f} eq/h")
    print(f"Expected Ca2+ load: {expected_ca_load:.4f} eq/h")
    print(f"Expected total cation load: {expected_total_cation:.4f} eq/h")
    
    # Check if calculations are within 1% tolerance
    assert abs(cation_load - expected_total_cation) / expected_total_cation < 0.01, \
        f"Cation load calculation error: {cation_load} vs {expected_total_cation}"
    
    print("✅ Ionic load calculation test passed!")

def test_resin_volume_calculation():
    """Test resin volume calculation."""
    print("\n=== Testing Resin Volume Calculation ===")
    
    # Test with known ionic load
    ionic_load_eq_h = 100.0  # 100 eq/h
    
    # Create test config
    config = IonExchangeConfig(
        resin_capacity_eq_L=2.0,
        operating_cycle_h=24.0,
        safety_factor=1.2
    )
    
    # Calculate resin volume
    resin_volume = calculate_resin_volume(ionic_load_eq_h, config)
    
    # Expected: 100 eq/h * 24 h = 2400 eq
    # 2400 eq / 2.0 eq/L = 1200 L
    # 1200 L * 1.2 = 1440 L
    expected_volume = 100.0 * 24.0 / 2.0 * 1.2
    
    print(f"Ionic load: {ionic_load_eq_h} eq/h")
    print(f"Operating cycle: {config.operating_cycle_h} h")
    print(f"Resin capacity: {config.resin_capacity_eq_L} eq/L")
    print(f"Safety factor: {config.safety_factor}")
    print(f"Calculated resin volume: {resin_volume:.2f} L")
    print(f"Expected resin volume: {expected_volume:.2f} L")
    
    assert abs(resin_volume - expected_volume) < 0.01, \
        f"Resin volume calculation error: {resin_volume} vs {expected_volume}"
    
    print("✅ Resin volume calculation test passed!")

def test_column_dimensions():
    """Test column dimension calculations."""
    print("\n=== Testing Column Dimensions ===")
    
    # Test with known values
    resin_volume_L = 1000.0  # 1000 L = 1 m³
    flow_rate_m3_h = 10.0  # 10 m³/h
    
    config = IonExchangeConfig(
        min_bed_depth_m=1.2
    )
    
    # Calculate dimensions
    diameter, bed_depth, linear_velocity = calculate_column_dimensions(
        resin_volume_L, config, flow_rate_m3_h
    )
    
    print(f"Resin volume: {resin_volume_L} L")
    print(f"Flow rate: {flow_rate_m3_h} m³/h")
    print(f"Minimum bed depth: {config.min_bed_depth_m} m")
    print(f"Calculated diameter: {diameter:.3f} m")
    print(f"Calculated bed depth: {bed_depth:.3f} m")
    print(f"Calculated linear velocity: {linear_velocity:.2f} m/h")
    
    # Verify bed depth is at least minimum
    assert bed_depth >= config.min_bed_depth_m, \
        f"Bed depth {bed_depth} is less than minimum {config.min_bed_depth_m}"
    
    # Verify linear velocity is reasonable
    assert linear_velocity <= 50.0, \
        f"Linear velocity {linear_velocity} exceeds maximum 50 m/h"
    
    print("✅ Column dimensions test passed!")

def test_regeneration_requirements():
    """Test regeneration requirement calculations."""
    print("\n=== Testing Regeneration Requirements ===")
    
    resin_volume_L = 1000.0  # 1000 L
    
    # Test cation regeneration
    cation_config = IonExchangeConfig(
        regenerant_type="H2SO4",
        regenerant_dosage_kg_L=0.1,
        regenerant_concentration_percent=4.0
    )
    
    cation_reg = calculate_regeneration_requirements(resin_volume_L, cation_config)
    
    print(f"Cation regeneration:")
    print(f"  Regenerant type: {cation_reg['regenerant_type']}")
    print(f"  Regenerant amount: {cation_reg['regenerant_amount_kg']:.2f} kg")
    print(f"  Solution volume: {cation_reg['regenerant_solution_volume_L']:.2f} L")
    print(f"  Rinse water: {cation_reg['rinse_water_volume_L']:.2f} L")
    
    # Expected: 1000 L * 0.1 kg/L = 100 kg
    # 100 kg / 0.04 = 2500 L solution
    expected_amount = 1000.0 * 0.1
    expected_volume = expected_amount / 0.04
    
    assert abs(cation_reg['regenerant_amount_kg'] - expected_amount) < 0.01, \
        f"Regenerant amount error: {cation_reg['regenerant_amount_kg']} vs {expected_amount}"
    
    assert abs(cation_reg['regenerant_solution_volume_L'] - expected_volume) < 0.01, \
        f"Solution volume error: {cation_reg['regenerant_solution_volume_L']} vs {expected_volume}"
    
    print("✅ Regeneration requirements test passed!")

def test_cation_column_model():
    """Test the complete cation column model."""
    print("\n=== Testing Complete Cation Column Model ===")
    
    # Create inlet stream based on your process data
    inlet_stream = Stream(
        stream_id="iex_cation_inlet",
        location="Before cation IEX",
        mass_flow_kg_s=12644.90 / 3600,  # kg/s
        temperature_K=62.0 + 273.15,  # K
        pressure_Pa=135.7e3,  # Pa
        composition={
            'water': 0.923964,
            'glucose': 0.016884,
            'xylose': 0.020551,
            'cellobiose': 0.020736,
            'NaOH_added': 0.000940,
            'fructose': 0.011806,
            'allulose': 0.005077
        },
        phase="liquid",
        density_kg_m3=1012.2,  # kg/m³
        viscosity_Pa_s=1.8e-3  # Pa·s
    )
    
    # Create ion composition
    ion_comp = IonComposition(
        na_mg_L=540.87,  # mg/L
        ca_mg_L=100.0,   # mg/L (example)
        mg_mg_L=50.0,    # mg/L (example)
        k_mg_L=20.0,     # mg/L (example)
        oh_mg_L=400.19   # mg/L
    )
    
    # Run model
    result = model_cation_column(inlet_stream, ion_comp)
    output_stream = result['output_stream']
    specs = result['equipment_specs']
    
    print(f"Inlet stream:")
    print(f"  Mass flow: {inlet_stream.mass_flow_kg_s * 3600:.2f} kg/h")
    print(f"  Temperature: {inlet_stream.temperature_K - 273.15:.1f}°C")
    print(f"  Pressure: {inlet_stream.pressure_Pa / 1000:.1f} kPa")
    
    print(f"\nCation column design:")
    print(f"  Resin volume: {specs['resin_volume_L']:.2f} L")
    print(f"  Column diameter: {specs['column_diameter_m']:.3f} m")
    print(f"  Bed depth: {specs['column_bed_depth_m']:.3f} m")
    print(f"  Vessel height: {specs['column_height_m']:.3f} m")
    print(f"  Linear velocity: {specs['linear_velocity_m_h']:.2f} m/h")
    print(f"  Pressure drop: {specs['pressure_drop_bar']:.3f} bar")
    print(f"  Ionic load: {specs['ionic_load_eq_h']:.4f} eq/h")
    
    print(f"\nRegeneration requirements:")
    print(f"  H2SO4 amount: {specs['regeneration']['regenerant_amount_kg']:.2f} kg/cycle")
    print(f"  Solution volume: {specs['regeneration']['regenerant_solution_volume_L']:.2f} L/cycle")
    
    # Verify mass balance
    assert abs(output_stream.mass_flow_kg_s - inlet_stream.mass_flow_kg_s) < 0.001, \
        "Mass balance error in cation column"
    
    # Verify pressure drop
    assert output_stream.pressure_Pa < inlet_stream.pressure_Pa, \
        "Pressure should decrease across the column"
    
    # Verify reasonable dimensions
    assert specs['column_diameter_m'] > 0 and specs['column_diameter_m'] < 10, \
        "Column diameter out of reasonable range"
    
    assert specs['column_bed_depth_m'] > 0.5 and specs['column_bed_depth_m'] < 5, \
        "Bed depth out of reasonable range"
    
    print("✅ Cation column model test passed!")

def test_anion_column_model():
    """Test the complete anion column model."""
    print("\n=== Testing Complete Anion Column Model ===")
    
    # Create inlet stream (output from cation column)
    inlet_stream = Stream(
        stream_id="iex_anion_inlet",
        location="Before anion IEX",
        mass_flow_kg_s=12644.90 / 3600,  # kg/s
        temperature_K=60.0 + 273.15,  # K (slightly cooler)
        pressure_Pa=130.0e3,  # Pa (slightly lower)
        composition={
            'water': 0.923964,
            'glucose': 0.016884,
            'xylose': 0.020551,
            'cellobiose': 0.020736,
            'fructose': 0.011806,
            'allulose': 0.005077
        },
        phase="liquid",
        density_kg_m3=1012.2,  # kg/m³
        viscosity_Pa_s=1.8e-3  # Pa·s
    )
    
    # Create ion composition
    ion_comp = IonComposition(
        cl_mg_L=354.5,   # mg/L (example)
        so4_mg_L=960.6,  # mg/L (example)
        oh_mg_L=400.19   # mg/L
    )
    
    # Run model
    result = model_anion_column(inlet_stream, ion_comp)
    output_stream = result['output_stream']
    specs = result['equipment_specs']
    
    print(f"Inlet stream:")
    print(f"  Mass flow: {inlet_stream.mass_flow_kg_s * 3600:.2f} kg/h")
    print(f"  Temperature: {inlet_stream.temperature_K - 273.15:.1f}°C")
    print(f"  Pressure: {inlet_stream.pressure_Pa / 1000:.1f} kPa")
    
    print(f"\nAnion column design:")
    print(f"  Resin volume: {specs['resin_volume_L']:.2f} L")
    print(f"  Column diameter: {specs['column_diameter_m']:.3f} m")
    print(f"  Bed depth: {specs['column_bed_depth_m']:.3f} m")
    print(f"  Vessel height: {specs['column_height_m']:.3f} m")
    print(f"  Linear velocity: {specs['linear_velocity_m_h']:.2f} m/h")
    print(f"  Pressure drop: {specs['pressure_drop_bar']:.3f} bar")
    print(f"  Ionic load: {specs['ionic_load_eq_h']:.4f} eq/h")
    
    print(f"\nRegeneration requirements:")
    print(f"  NaOH amount: {specs['regeneration']['regenerant_amount_kg']:.2f} kg/cycle")
    print(f"  Solution volume: {specs['regeneration']['regenerant_solution_volume_L']:.2f} L/cycle")
    
    # Verify mass balance
    assert abs(output_stream.mass_flow_kg_s - inlet_stream.mass_flow_kg_s) < 0.001, \
        "Mass balance error in anion column"
    
    # Verify pressure drop
    assert output_stream.pressure_Pa < inlet_stream.pressure_Pa, \
        "Pressure should decrease across the column"
    
    print("✅ Anion column model test passed!")

def test_error_handling():
    """Test error handling in the model."""
    print("\n=== Testing Error Handling ===")
    
    # Test with invalid mass flow
    invalid_stream = Stream(
        stream_id="invalid",
        location="Test",
        mass_flow_kg_s=-1.0,  # Invalid negative flow
        temperature_K=298.15,
        pressure_Pa=101325,
        composition={'water': 1.0},
        phase="liquid"
    )
    
    ion_comp = IonComposition()
    
    try:
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            result = model_cation_column(invalid_stream, ion_comp)
            assert len(w) > 0, "Should have raised a warning for invalid input"
            assert "fallback" in result['equipment_specs']['type'], \
                "Should have used fallback model"
            print("✅ Error handling test passed!")
    except ValueError as e:
        print(f"✅ Correctly caught error: {e}")

def test_complete_system():
    """Test the complete IEX system (cation + anion)."""
    print("\n=== Testing Complete IEX System ===")
    
    # Create inlet stream
    inlet_stream = Stream(
        stream_id="iex_system_inlet",
        location="Before IEX system",
        mass_flow_kg_s=12644.90 / 3600,  # kg/s
        temperature_K=62.0 + 273.15,  # K
        pressure_Pa=135.7e3,  # Pa
        composition={
            'water': 0.923964,
            'glucose': 0.016884,
            'xylose': 0.020551,
            'cellobiose': 0.020736,
            'NaOH_added': 0.000940,
            'fructose': 0.011806,
            'allulose': 0.005077
        },
        phase="liquid",
        density_kg_m3=1012.2,  # kg/m³
        viscosity_Pa_s=1.8e-3  # Pa·s
    )
    
    # Create ion composition
    ion_comp = IonComposition(
        na_mg_L=540.87,  # mg/L
        ca_mg_L=100.0,   # mg/L
        mg_mg_L=50.0,    # mg/L
        k_mg_L=20.0,     # mg/L
        cl_mg_L=354.5,   # mg/L
        so4_mg_L=960.6,  # mg/L
        oh_mg_L=400.19   # mg/L
    )
    
    # Run cation column
    cation_result = model_cation_column(inlet_stream, ion_comp)
    cation_specs = cation_result['equipment_specs']
    
    # Run anion column
    anion_result = model_anion_column(cation_result['output_stream'], ion_comp)
    anion_specs = anion_result['equipment_specs']
    
    print(f"System summary:")
    print(f"  Inlet flow: {inlet_stream.mass_flow_kg_s * 3600:.2f} kg/h")
    print(f"  Cation resin: {cation_specs['resin_volume_L']:.2f} L")
    print(f"  Anion resin: {anion_specs['resin_volume_L']:.2f} L")
    print(f"  Total pressure drop: {(cation_specs['pressure_drop_bar'] + anion_specs['pressure_drop_bar']):.3f} bar")
    print(f"  Daily H2SO4 usage: {cation_specs['regeneration']['regenerant_amount_kg']:.2f} kg")
    print(f"  Daily NaOH usage: {anion_specs['regeneration']['regenerant_amount_kg']:.2f} kg")
    
    # Verify overall mass balance
    final_stream = anion_result['output_stream']
    assert abs(final_stream.mass_flow_kg_s - inlet_stream.mass_flow_kg_s) < 0.001, \
        "Overall mass balance error"
    
    print("✅ Complete system test passed!")

if __name__ == "__main__":
    print("=" * 60)
    print("ION EXCHANGE MODEL TEST SUITE")
    print("=" * 60)
    
    # Run all tests
    test_ionic_load_calculation()
    test_resin_volume_calculation()
    test_column_dimensions()
    test_regeneration_requirements()
    test_cation_column_model()
    test_anion_column_model()
    test_error_handling()
    test_complete_system()
    
    print("\n" + "=" * 60)
    print("ALL TESTS PASSED SUCCESSFULLY! 🎉")
    print("=" * 60)