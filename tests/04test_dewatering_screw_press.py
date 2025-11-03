"""
Tests for dewatering screw press model
"""

import unittest
import math  # Missing import that's causing the error
from unit_operations.dewatering_screw_press_model import (
    design_screw_press_train,
    simulate_screw_press_train,
    Stream,
    ScrewPressConfig,
    calculate_unit_capacity,
    calculate_unit_power,
    calculate_number_of_units
)
from process_blocks.stream import Stream


class TestDewateringScrewPress(unittest.TestCase):
    """Test cases for dewatering screw press model."""
    
    def test_basic_design(self):
        """Test basic dewatering screw press design."""
        # Create test input stream
        test_stream = Stream(
            stream_id="corn_stover_slurry_01",
            location="pretreatment_inlet",
            mass_flow_kg_s=10.0,  # 10 kg/s of slurry
            temperature_K=298.15,  # 25°C
            pressure_Pa=101325,  # Atmospheric pressure
            composition={"solids": 0.08, "water": 0.92},  # 8% solids, 92% water
            phase="mixed",
            bulk_density_kg_m3=1000.0  # Assuming water density
        )
        
        # Create test configuration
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
        result = design_screw_press_train(test_stream, test_config)
        
        # Check that we got a result
        self.assertIsNotNone(result)
        self.assertEqual(result['output_stream'].stream_id, "corn_stover_slurry_01_processed")
        self.assertIn('num_units', result['equipment_specs'])
        self.assertIn('unit_diameter_m', result['equipment_specs'])
        self.assertIn('total_power_kw', result['equipment_specs'])
        self.assertIn('solids_recovery', result['performance_metrics'])
    
    def test_invalid_input(self):
        """Test handling of invalid inputs."""
        # Create test input stream with negative flow
        test_stream = Stream(
            stream_id="corn_stover_slurry_01",
            location="pretreatment_inlet",
            mass_flow_kg_s=-1.0,  # Invalid
            temperature_K=298.15,
            pressure_Pa=101325,
            composition={"solids": 0.08, "water": 0.92},
            phase="mixed",
            bulk_density_kg_m3=1000.0
        )
        
        # Create test configuration
        test_config = ScrewPressConfig()
        
        # Check that it raises an error
        with self.assertRaises(ValueError):
            design_screw_press_train(test_stream, test_config)
    
    def test_unit_capacity_calculation(self):
        """Test unit capacity calculation."""
        # Create test configuration
        test_config = ScrewPressConfig(
            unit_diameter_m=0.914,  # 36-inch press
            pressing_factor=0.1,  # Heuristic pressing factor
            rotational_speed_rpm=8.0,  # 8 RPM
            pitch_to_diameter_ratio=1.0,  # Square pitch
            shaft_to_diameter_ratio=0.3  # Shaft diameter ratio
        )
        
        # Calculate unit capacity
        capacity = calculate_unit_capacity(test_config)
        
        # Check that capacity is positive and reasonable
        self.assertGreater(capacity, 0)
        
        # Manual calculation for verification
        shaft_diameter = test_config.unit_diameter_m * test_config.shaft_to_diameter_ratio
        pitch = test_config.unit_diameter_m * test_config.pitch_to_diameter_ratio
        expected_capacity = (3.14159 / 4) * (test_config.unit_diameter_m**2 - shaft_diameter**2) * pitch * (test_config.rotational_speed_rpm / 60) * test_config.pressing_factor
        
        self.assertAlmostEqual(capacity, expected_capacity, places=4)
    
    def test_unit_power_calculation(self):
        """Test unit power calculation."""
        # Create test configuration
        test_config = ScrewPressConfig(
            specific_energy_kwh_per_kg=0.0083  # Specific energy consumption
        )
        
        # Test with a mass flow of 1 kg/s of dry solids
        mass_flow_solids = 1.0  # kg/s
        
        # Calculate power consumption
        power = calculate_unit_power(mass_flow_solids, test_config)
        
        # Check that power is positive and reasonable
        self.assertGreater(power, 0)
        
        # Manual calculation for verification
        expected_power = test_config.specific_energy_kwh_per_kg * mass_flow_solids * 3600  # Convert kWh/kg to kW·s/kg
        
        self.assertAlmostEqual(power, expected_power, places=4)
    
    def test_number_of_units_calculation(self):
        """Test number of units calculation."""
        # Test with total flow of 0.1 m³/s and unit capacity of 0.03 m³/s
        total_flow = 0.1  # m³/s
        unit_capacity = 0.03  # m³/s
        
        # Calculate number of units
        num_units = calculate_number_of_units(total_flow, unit_capacity)
        
        # Check that number of units is positive and reasonable
        self.assertGreater(num_units, 0)
        
        # Manual calculation for verification
        expected_units = math.ceil(total_flow / unit_capacity)
        
        self.assertEqual(num_units, expected_units)
    
    def test_mass_balance(self):
        """Test that mass balance is maintained."""
        # Create test input stream
        test_stream = Stream(
            stream_id="corn_stover_slurry_01",
            location="pretreatment_inlet",
            mass_flow_kg_s=10.0,
            temperature_K=298.15,
            pressure_Pa=101325,
            composition={"solids": 0.08, "water": 0.92},
            phase="mixed",
            bulk_density_kg_m3=1000.0
        )
        
        # Create test configuration
        test_config = ScrewPressConfig()
        
        # Run the design
        design_result = design_screw_press_train(test_stream, test_config)
        
        # Check that mass balance is maintained
        self.assertEqual(test_stream.mass_flow_kg_s, design_result['output_stream'].mass_flow_kg_s)


if __name__ == '__main__':
    unittest.main()