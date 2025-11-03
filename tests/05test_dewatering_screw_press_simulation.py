"""
Tests for dewatering screw press simulation
"""

import unittest
from unit_operations.dewatering_screw_press_model import (
    design_screw_press_train,
    simulate_screw_press_train,
    Stream,
    ScrewPressConfig
)
from process_blocks.stream import Stream


class TestDewateringScrewPressSimulation(unittest.TestCase):
    """Test cases for dewatering screw press simulation."""
    
    def test_basic_simulation(self):
        """Test basic dewatering screw press simulation."""
        # Create test inlet stream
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
        
        # Run the simulation
        result = simulate_screw_press_train(inlet_stream, design_result['equipment_specs'])
        
        # Check that we got a result
        self.assertIsNotNone(result)
        self.assertIn('press_cake_out', result)
        self.assertIn('press_liquor_out', result)
        self.assertIn('performance_metrics', result)
        
        # Check that output streams have the expected properties
        self.assertEqual(result['press_cake_out'].stream_id, "corn_stover_slurry_01_cake")
        self.assertEqual(result['press_liquor_out'].stream_id, "corn_stover_slurry_01_liquor")
        
        # Check isothermal assumption
        self.assertEqual(result['press_cake_out'].temperature_K, inlet_stream.temperature_K)
        self.assertEqual(result['press_liquor_out'].temperature_K, inlet_stream.temperature_K)
    
    def test_mass_balance(self):
        """Test that mass balance is maintained in the simulation."""
        # Create test inlet stream
        inlet_stream = Stream(
            stream_id="corn_stover_slurry_01",
            location="pretreatment_inlet",
            mass_flow_kg_s=10.0,
            temperature_K=298.15,
            pressure_Pa=101325,
            composition={"solids": 0.08, "water": 0.92},
            phase="mixed",
            bulk_density_kg_m3=1000.0
        )
        
        # Create a test configuration
        test_config = ScrewPressConfig()
        
        # Run the design
        design_result = design_screw_press_train(inlet_stream, test_config)
        
        # Run the simulation
        result = simulate_screw_press_train(inlet_stream, design_result['equipment_specs'])
        
        # Check mass balance
        total_input_mass = inlet_stream.mass_flow_kg_s
        total_output_mass = result['press_cake_out'].mass_flow_kg_s + result['press_liquor_out'].mass_flow_kg_s
        
        # Allow for small numerical errors
        self.assertAlmostEqual(total_input_mass, total_output_mass, places=4)
    
    def test_solids_recovery(self):
        """Test that solids are properly recovered."""
        # Create test inlet stream with solids
        inlet_stream = Stream(
            stream_id="corn_stover_slurry_01",
            location="pretreatment_inlet",
            mass_flow_kg_s=10.0,
            temperature_K=298.15,
            pressure_Pa=101325,
            composition={"solids": 0.08, "water": 0.92},
            phase="mixed",
            bulk_density_kg_m3=1000.0
        )
        
        # Create a test configuration
        test_config = ScrewPressConfig()
        
        # Run the design
        design_result = design_screw_press_train(inlet_stream, test_config)
        
        # Run the simulation
        result = simulate_screw_press_train(inlet_stream, design_result['equipment_specs'])
        
        # Check solids recovery
        initial_solids_mass = inlet_stream.mass_flow_kg_s * inlet_stream.composition['solids']
        solids_in_cake = result['press_cake_out'].mass_flow_kg_s * result['press_cake_out'].composition.get('solids', 0.0)
        solids_in_liquor = result['press_liquor_out'].mass_flow_kg_s * result['press_liquor_out'].composition.get('solids', 0.0)
        
        # Check that solids are split between streams
        self.assertAlmostEqual(initial_solids_mass, solids_in_cake + solids_in_liquor, places=4)
        
        # Check that approximately 98% of solids are recovered
        solids_recovery_efficiency = result['performance_metrics']['solids_recovery']
        self.assertAlmostEqual(solids_recovery_efficiency, 0.98, places=2)
    
    def test_cake_solids_content(self):
        """Test that press cake has the correct solids content."""
        # Create test inlet stream
        inlet_stream = Stream(
            stream_id="corn_stover_slurry_01",
            location="pretreatment_inlet",
            mass_flow_kg_s=10.0,
            temperature_K=298.15,
            pressure_Pa=101325,
            composition={"solids": 0.08, "water": 0.92},
            phase="mixed",
            bulk_density_kg_m3=1000.0
        )
        
        # Create a test configuration
        test_config = ScrewPressConfig()
        
        # Run the design
        design_result = design_screw_press_train(inlet_stream, test_config)
        
        # Run the simulation
        result = simulate_screw_press_train(inlet_stream, design_result['equipment_specs'])
        
        # Check cake solids content
        cake_solids_content = result['performance_metrics']['cake_solids_content']
        self.assertAlmostEqual(cake_solids_content, 0.45, places=2)
    
    def test_invalid_input(self):
        """Test handling of invalid inputs."""
        # Create test inlet stream with negative flow
        inlet_stream = Stream(
            stream_id="corn_stover_slurry_01",
            location="pretreatment_inlet",
            mass_flow_kg_s=-1.0,  # Invalid
            temperature_K=298.15,
            pressure_Pa=101325,
            composition={"solids": 0.08, "water": 0.92},
            phase="mixed",
            bulk_density_kg_m3=1000.0
        )
        
        # Create dummy equipment specs
        equipment_specs = {
            'type': 'Dewatering Screw Press Train',
            'num_units': 1,
            'unit_diameter_m': 0.914,
            'shaft_diameter_m': 0.274,
            'screen_length_m': 6.855,
            'ld_ratio': 7.5,
            'pitch_m': 0.914,
            'rotational_speed_rpm': 8.0,
            'screen_slot_size_mm': 0.5,
            'unit_capacity_m3_s': 0.01,
            'flow_per_unit_m3_s': 0.01,
            'power_per_unit_kw': 5.0,
            'total_power_kw': 5.0,
            'solids_recovery_efficiency': 0.98,
            'target_solids_content_cake': 0.45
        }
        
        # Check that it raises an error
        with self.assertRaises(ValueError):
            simulate_screw_press_train(inlet_stream, equipment_specs)

    def test_variable_solids_fraction(self):
        """Test that the model correctly handles different inlet solids fractions."""
        # Create test inlet stream with 7.5% solids (different from default 8%)
        test_stream = Stream(
            stream_id="corn_stover_slurry_01",
            location="pretreatment_inlet",
            mass_flow_kg_s=10.0,
            temperature_K=298.15,
            pressure_Pa=101325,
            composition={"solids": 0.075, "water": 0.925},  # 7.5% solids, 92.5% water
            phase="mixed",
            bulk_density_kg_m3=1000.0
        )
        
        # Create test configuration
        test_config = ScrewPressConfig()
        
        # Run the design
        design_result = design_screw_press_train(test_stream, test_config)
        
        # Check that the model correctly used the 7.5% solids fraction
        self.assertEqual(design_result['performance_metrics']['inlet_solids_fraction'], 0.075)
        
        # Run the simulation
        simulation_result = simulate_screw_press_train(test_stream, design_result['equipment_specs'])
        
        # Check that the simulation also correctly used the 7.5% solids fraction
        self.assertEqual(simulation_result['performance_metrics']['inlet_solids_fraction'], 0.075)
        
        # Verify mass balance
        total_input_mass = test_stream.mass_flow_kg_s
        total_output_mass = simulation_result['press_cake_out'].mass_flow_kg_s + simulation_result['press_liquor_out'].mass_flow_kg_s
        self.assertAlmostEqual(total_input_mass, total_output_mass, places=4)


if __name__ == '__main__':
    unittest.main()