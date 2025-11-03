# tests/10test_screw_conveyor.py

"""
Tests for screw conveyor model
"""

import unittest
from unit_operations.screw_conveyor_model import (
    design_screw_conveyor,
    ScrewConveyorConfig,
    get_inclination_factor,
    select_standard_motor,
    simplified_screw_conveyor_model
)
from process_blocks.stream import Stream

class TestScrewConveyor(unittest.TestCase):
    """Test cases for screw conveyor model."""
    
    def test_basic_design(self):
        """Test basic screw conveyor design."""
        # Create test input stream
        test_stream = Stream(
            stream_id="test_stream",
            location="test_location",
            mass_flow_kg_s=0.5,  # 0.5 kg/s = 1800 kg/hr = ~3970 lb/hr
            temperature_K=298.15,
            pressure_Pa=101325,
            composition={'corn_stover': 1.0},
            bulk_density_kg_m3=140.0,
            particle_size_p80_um=1000.0
        )
        
        # Create test configuration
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
        
        # Check that we got a result
        self.assertIsNotNone(result)
        self.assertEqual(result['output_stream'].stream_id, "test_stream_out")
        self.assertIn('motor_hp', result['equipment_specs'])
        self.assertIn('required_rpm', result['equipment_specs'])
        self.assertIn('capacity_ft3_hr', result['equipment_specs'])
    
    def test_invalid_input(self):
        """Test handling of invalid inputs."""
        # Create test input stream with negative flow
        test_stream = Stream(
            stream_id="test_stream",
            location="test_location",
            mass_flow_kg_s=-1.0,  # Invalid
            temperature_K=298.15,
            pressure_Pa=101325,
            composition={'corn_stover': 1.0},
            bulk_density_kg_m3=140.0,
            particle_size_p80_um=1000.0
        )
        
        # Create test configuration
        test_config = ScrewConveyorConfig(
            length_m=10.0,
            screw_diameter_in=16.0,
            inlet_height_m=1.0,
            outlet_height_m=3.0,
            material_factor=1.6,
            trough_loading_percent=15.0,
            hanger_bearing_type='None',
            flight_type='Standard',
            paddle_count=0,
            drive_type='Motor Reducer With Coupling'
        )
        
        # Check that it raises an error
        with self.assertRaises(ValueError):
            design_screw_conveyor(test_stream, test_config)
    
    def test_inclination_factor(self):
        """Test inclination factor calculation."""
        # Test horizontal conveyor
        self.assertEqual(get_inclination_factor(0), 1.0)
        self.assertEqual(get_inclination_factor(-5), 1.0)
        
        # Test various inclinations
        self.assertEqual(get_inclination_factor(3), 1.05)
        self.assertEqual(get_inclination_factor(7), 1.10)
        self.assertEqual(get_inclination_factor(12), 1.15)
        self.assertEqual(get_inclination_factor(18), 1.20)
        self.assertEqual(get_inclination_factor(25), 1.30)
    
    def test_standard_motor_selection(self):
        """Test standard motor size selection."""
        # Test various motor sizes
        self.assertEqual(select_standard_motor(0.3), 0.33)
        self.assertEqual(select_standard_motor(0.5), 0.5)
        self.assertEqual(select_standard_motor(0.8), 1.0)
        self.assertEqual(select_standard_motor(1.2), 1.5)
        self.assertEqual(select_standard_motor(2.5), 3.0)
        self.assertEqual(select_standard_motor(4.0), 5.0)
        self.assertEqual(select_standard_motor(8.0), 10.0)
        self.assertEqual(select_standard_motor(12.0), 15.0)
        self.assertEqual(select_standard_motor(18.0), 20.0)
        
        # Test very large motor
        self.assertEqual(select_standard_motor(200.0), 150.0)
    
    def test_capacity_calculation(self):
        """Test capacity calculation for different screw diameters."""
        # Create test input stream
        test_stream = Stream(
            stream_id="test_stream",
            location="test_location",
            mass_flow_kg_s=1.0,  # 1 kg/s = 3600 kg/hr = ~7940 lb/hr
            temperature_K=298.15,
            pressure_Pa=101325,
            composition={'corn_stover': 1.0},
            bulk_density_kg_m3=140.0,
            particle_size_p80_um=1000.0
        )
        
        # Test 12-inch screw
        config_12 = ScrewConveyorConfig(
            length_m=10.0,
            screw_diameter_in=12.0,
            inlet_height_m=1.0,
            outlet_height_m=1.0,
            material_factor=1.6,
            trough_loading_percent=15.0,
            hanger_bearing_type='None',
            flight_type='Standard',
            paddle_count=0,
            drive_type='Motor Reducer With Coupling'
        )
        
        result_12 = design_screw_conveyor(test_stream, config_12)
        
        # Check that capacity is reasonable
        self.assertGreater(result_12['equipment_specs']['capacity_ft3_hr'], 0)
        self.assertLess(result_12['equipment_specs']['required_rpm'], 200)
        
        # Test 24-inch screw
        config_24 = ScrewConveyorConfig(
            length_m=10.0,
            screw_diameter_in=24.0,
            inlet_height_m=1.0,
            outlet_height_m=1.0,
            material_factor=1.6,
            trough_loading_percent=15.0,
            hanger_bearing_type='None',
            flight_type='Standard',
            paddle_count=0,
            drive_type='Motor Reducer With Coupling'
        )
        
        result_24 = design_screw_conveyor(test_stream, config_24)
        
        # 24-inch screw should require lower RPM than 12-inch for same capacity
        self.assertLess(result_24['equipment_specs']['required_rpm'], 
                       result_12['equipment_specs']['required_rpm'])
    
    def test_horsepower_calculation(self):
        """Test horsepower calculation for different configurations."""
        # Create test input stream
        test_stream = Stream(
            stream_id="test_stream",
            location="test_location",
            mass_flow_kg_s=0.5,
            temperature_K=298.15,
            pressure_Pa=101325,
            composition={'corn_stover': 1.0},
            bulk_density_kg_m3=140.0,
            particle_size_p80_um=1000.0
        )
        
        # Test horizontal conveyor
        config_horizontal = ScrewConveyorConfig(
            length_m=10.0,
            screw_diameter_in=16.0,
            inlet_height_m=1.0,
            outlet_height_m=1.0,
            material_factor=1.6,
            trough_loading_percent=15.0,
            hanger_bearing_type='None',
            flight_type='Standard',
            paddle_count=0,
            drive_type='Motor Reducer With Coupling'
        )
        
        result_horizontal = design_screw_conveyor(test_stream, config_horizontal)
        
        # Test inclined conveyor
        config_inclined = ScrewConveyorConfig(
            length_m=10.0,
            screw_diameter_in=16.0,
            inlet_height_m=1.0,
            outlet_height_m=5.0,  # 4 meters lift
            material_factor=1.6,
            trough_loading_percent=15.0,
            hanger_bearing_type='None',
            flight_type='Standard',
            paddle_count=0,
            drive_type='Motor Reducer With Coupling'
        )
        
        result_inclined = design_screw_conveyor(test_stream, config_inclined)
        
        # Inclined conveyor should require more horsepower
        self.assertGreater(result_inclined['equipment_specs']['calculated_motor_hp'],
                          result_horizontal['equipment_specs']['calculated_motor_hp'])
        
        # Check that inclination factor is applied correctly
        self.assertGreater(result_inclined['equipment_specs']['inclination_factor'], 1.0)
        self.assertEqual(result_horizontal['equipment_specs']['inclination_factor'], 1.0)
    
    def test_material_factors(self):
        """Test different material factors."""
        # Create test input stream
        test_stream = Stream(
            stream_id="test_stream",
            location="test_location",
            mass_flow_kg_s=0.5,
            temperature_K=298.15,
            pressure_Pa=101325,
            composition={'corn_stover': 1.0},
            bulk_density_kg_m3=140.0,
            particle_size_p80_um=1000.0
        )
        
        # Test with low material factor
        config_low = ScrewConveyorConfig(
            length_m=10.0,
            screw_diameter_in=16.0,
            inlet_height_m=1.0,
            outlet_height_m=1.0,
            material_factor=1.0,  # Low material factor
            trough_loading_percent=15.0,
            hanger_bearing_type='None',
            flight_type='Standard',
            paddle_count=0,
            drive_type='Motor Reducer With Coupling'
        )
        
        result_low = design_screw_conveyor(test_stream, config_low)
        
        # Test with high material factor
        config_high = ScrewConveyorConfig(
            length_m=10.0,
            screw_diameter_in=16.0,
            inlet_height_m=1.0,
            outlet_height_m=1.0,
            material_factor=2.0,  # High material factor
            trough_loading_percent=15.0,
            hanger_bearing_type='None',
            flight_type='Standard',
            paddle_count=0,
            drive_type='Motor Reducer With Coupling'
        )
        
        result_high = design_screw_conveyor(test_stream, config_high)
        
        # Higher material factor should require more horsepower
        self.assertGreater(result_high['equipment_specs']['calculated_motor_hp'],
                          result_low['equipment_specs']['calculated_motor_hp'])
    
    def test_hanger_bearing_types(self):
        """Test different hanger bearing types."""
        # Create test input stream
        test_stream = Stream(
            stream_id="test_stream",
            location="test_location",
            mass_flow_kg_s=0.5,
            temperature_K=298.15,
            pressure_Pa=101325,
            composition={'corn_stover': 1.0},
            bulk_density_kg_m3=140.0,
            particle_size_p80_um=1000.0
        )
        
        # Test with no hanger bearings
        config_none = ScrewConveyorConfig(
            length_m=10.0,
            screw_diameter_in=16.0,
            inlet_height_m=1.0,
            outlet_height_m=1.0,
            material_factor=1.6,
            trough_loading_percent=15.0,
            hanger_bearing_type='None',
            flight_type='Standard',
            paddle_count=0,
            drive_type='Motor Reducer With Coupling'
        )
        
        result_none = design_screw_conveyor(test_stream, config_none)
        
        # Test with bronze bearings
        config_bronze = ScrewConveyorConfig(
            length_m=10.0,
            screw_diameter_in=16.0,
            inlet_height_m=1.0,
            outlet_height_m=1.0,
            material_factor=1.6,
            trough_loading_percent=15.0,
            hanger_bearing_type='Bronze',
            flight_type='Standard',
            paddle_count=0,
            drive_type='Motor Reducer With Coupling'
        )
        
        result_bronze = design_screw_conveyor(test_stream, config_bronze)
        
        # Bronze bearings should require more frictional horsepower
        self.assertGreater(result_bronze['equipment_specs']['hp_friction'],
                          result_none['equipment_specs']['hp_friction'])
    
    def test_trough_loading_percentages(self):
        """Test different trough loading percentages."""
        # Create test input stream
        test_stream = Stream(
            stream_id="test_stream",
            location="test_location",
            mass_flow_kg_s=0.5,
            temperature_K=298.15,
            pressure_Pa=101325,
            composition={'corn_stover': 1.0},
            bulk_density_kg_m3=140.0,
            particle_size_p80_um=1000.0
        )
        
        # Test 15% loading
        config_15 = ScrewConveyorConfig(
            length_m=10.0,
            screw_diameter_in=16.0,
            inlet_height_m=1.0,
            outlet_height_m=1.0,
            material_factor=1.6,
            trough_loading_percent=15.0,
            hanger_bearing_type='None',
            flight_type='Standard',
            paddle_count=0,
            drive_type='Motor Reducer With Coupling'
        )
        
        result_15 = design_screw_conveyor(test_stream, config_15)
        
        # Test 30% loading
        config_30 = ScrewConveyorConfig(
            length_m=10.0,
            screw_diameter_in=16.0,
            inlet_height_m=1.0,
            outlet_height_m=1.0,
            material_factor=1.6,
            trough_loading_percent=30.0,
            hanger_bearing_type='None',
            flight_type='Standard',
            paddle_count=0,
            drive_type='Motor Reducer With Coupling'
        )
        
        result_30 = design_screw_conveyor(test_stream, config_30)
        
        # 30% loading should require lower RPM for same capacity
        self.assertLess(result_30['equipment_specs']['required_rpm'],
                       result_15['equipment_specs']['required_rpm'])
    
    def test_mass_balance(self):
        """Test that mass balance is maintained."""
        # Create test input stream
        test_stream = Stream(
            stream_id="test_stream",
            location="test_location",
            mass_flow_kg_s=0.5,
            temperature_K=298.15,
            pressure_Pa=101325,
            composition={'corn_stover': 1.0},
            bulk_density_kg_m3=140.0,
            particle_size_p80_um=1000.0
        )
        
        # Create test configuration
        test_config = ScrewConveyorConfig(
            length_m=10.0,
            screw_diameter_in=16.0,
            inlet_height_m=1.0,
            outlet_height_m=3.0,
            material_factor=1.6,
            trough_loading_percent=15.0,
            hanger_bearing_type='None',
            flight_type='Standard',
            paddle_count=0,
            drive_type='Motor Reducer With Coupling'
        )
        
        # Run the design
        result = design_screw_conveyor(test_stream, test_config)
        
        # Verify mass balance
        self.assertAlmostEqual(result['output_stream'].mass_flow_kg_s, 
                              test_stream.mass_flow_kg_s, places=6)
        self.assertEqual(result['output_stream'].composition, test_stream.composition)
    
    def test_simplified_model(self):
        """Test the simplified model fallback."""
        # Create test input stream
        test_stream = Stream(
            stream_id="test_stream",
            location="test_location",
            mass_flow_kg_s=0.5,
            temperature_K=298.15,
            pressure_Pa=101325,
            composition={'corn_stover': 1.0},
            bulk_density_kg_m3=140.0,
            particle_size_p80_um=1000.0
        )
        
        # Create test configuration
        test_config = ScrewConveyorConfig(
            length_m=10.0,
            screw_diameter_in=16.0,
            inlet_height_m=1.0,
            outlet_height_m=3.0,
            material_factor=1.6,
            trough_loading_percent=15.0,
            hanger_bearing_type='None',
            flight_type='Standard',
            paddle_count=0,
            drive_type='Motor Reducer With Coupling'
        )
        
        # Run the simplified model directly
        result = simplified_screw_conveyor_model(test_stream, test_config)
        
        # Check that we got a result
        self.assertIsNotNone(result)
        self.assertEqual(result['output_stream'].stream_id, "test_stream_out")
        self.assertIn('motor_hp', result['equipment_specs'])
        self.assertEqual(result['equipment_specs']['type'], 'Screw Conveyor (Simplified Model)')
    
    def test_debug_print(self):
        """Debug test to see actual values."""
        # Create test input stream
        test_stream = Stream(
            stream_id="test_stream",
            location="test_location",
            mass_flow_kg_s=0.5,
            temperature_K=298.15,
            pressure_Pa=101325,
            composition={'corn_stover': 1.0},
            bulk_density_kg_m3=140.0,
            particle_size_p80_um=1000.0
        )
        
        # Create test configuration
        test_config = ScrewConveyorConfig(
            length_m=10.0,
            screw_diameter_in=16.0,
            inlet_height_m=1.0,
            outlet_height_m=3.0,
            material_factor=1.6,
            trough_loading_percent=15.0,
            hanger_bearing_type='None',
            flight_type='Standard',
            paddle_count=0,
            drive_type='Motor Reducer With Coupling'
        )
        
        # Run the design
        result = design_screw_conveyor(test_stream, test_config)
        
        # Print the actual values for debugging
        print(f"\nDebug - Screw Conveyor Results:")
        print(f"Required RPM: {result['equipment_specs']['required_rpm']:.2f}")
        print(f"Tip Speed: {result['equipment_specs']['tip_speed_m_s']:.2f} m/s")
        print(f"Inclination: {result['equipment_specs']['inclination_deg']:.1f}°")
        print(f"Inclination Factor: {result['equipment_specs']['inclination_factor']:.2f}")
        print(f"Friction HP: {result['equipment_specs']['hp_friction']:.3f}")
        print(f"Material HP: {result['equipment_specs']['hp_material']:.3f}")
        print(f"Total Shaft HP: {result['equipment_specs']['total_shaft_hp']:.3f}")
        print(f"Calculated Motor HP: {result['equipment_specs']['calculated_motor_hp']:.2f}")
        print(f"Selected Motor HP: {result['equipment_specs']['selected_motor_hp']:.2f}")
        
        # Just check that we get reasonable values
        self.assertGreater(result['equipment_specs']['required_rpm'], 0)
        self.assertLess(result['equipment_specs']['required_rpm'], 200)
        self.assertGreater(result['equipment_specs']['calculated_motor_hp'], 0)
        self.assertLess(result['equipment_specs']['calculated_motor_hp'], 20)

if __name__ == '__main__':
    unittest.main()