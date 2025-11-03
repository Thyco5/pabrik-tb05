# tests/12test_pump_model.py
"""
Tests for pump model
"""

import unittest
from unit_operations.pump_model import (
    design_slurry_pump,
    PumpConfig,
    calculate_pump_head,
    calculate_pump_power,
    select_pump_type
)
from process_blocks.stream import Stream

class TestPumpModel(unittest.TestCase):
    """Test cases for pump model."""
    
    def test_pump_type_selection(self):
        """Test pump type selection logic."""
        # Test high solids slurry - should select specialty slurry pump
        high_solids_stream = Stream(
            stream_id="high_solids",
            location="test",
            mass_flow_kg_s=10.0,
            temperature_K=298.15,
            pressure_Pa=101325,
            composition={"solids": 0.10, "water": 0.90},  # 10% solids
            phase="slurry",
            bulk_density_kg_m3=1050.0
        )
        
        result = select_pump_type(high_solids_stream)
        self.assertEqual(result['pump_type'], "Specialty Slurry Centrifugal")
        self.assertEqual(result['impeller_type'], "Recessed (Vortex)")
        
        # Test low solids slurry - should select standard centrifugal pump
        low_solids_stream = Stream(
            stream_id="low_solids",
            location="test",
            mass_flow_kg_s=10.0,
            temperature_K=298.15,
            pressure_Pa=101325,
            composition={"solids": 0.03, "water": 0.97},  # 3% solids
            phase="slurry",
            bulk_density_kg_m3=1020.0
        )
        
        result = select_pump_type(low_solids_stream)
        self.assertEqual(result['pump_type'], "Standard Centrifugal")
        # Fixed: Check for the exact string returned by the function
        self.assertEqual(result['impeller_type'], "Open or Semi-Open")
    
    def test_head_calculation(self):
        """Test pump head calculation."""
        # Create test slurry stream
        slurry_stream = Stream(
            stream_id="test_slurry",
            location="test",
            mass_flow_kg_s=10.0,
            temperature_K=298.15,
            pressure_Pa=101325,
            composition={"solids": 0.10, "water": 0.90},
            phase="slurry",
            bulk_density_kg_m3=1050.0
        )
        
        # Create test pump config
        pump_config = PumpConfig(
            flow_rate_m3_s=0.05,
            discharge_head_m=20.0,
            efficiency=0.70
        )
        
        # Calculate head
        result = calculate_pump_head(pump_config, slurry_stream)
        
        # Check results
        self.assertIn('static_head_m', result)
        self.assertIn('pressure_head_m', result)
        self.assertIn('friction_head_m', result)
        self.assertIn('velocity_head_m', result)
        self.assertIn('total_dynamic_head_m', result)
        self.assertIn('design_head_m', result)
        
        # Check that design head is greater than total dynamic head
        self.assertGreater(result['design_head_m'], result['total_dynamic_head_m'])
        
        # Check that velocities are positive
        self.assertGreater(result['suction_velocity_m_s'], 0)
        self.assertGreater(result['discharge_velocity_m_s'], 0)
    
    def test_power_calculation(self):
        """Test pump power calculation."""
        # Create test slurry stream
        slurry_stream = Stream(
            stream_id="test_slurry",
            location="test",
            mass_flow_kg_s=10.0,
            temperature_K=298.15,
            pressure_Pa=101325,
            composition={"solids": 0.10, "water": 0.90},
            phase="slurry",
            bulk_density_kg_m3=1050.0
        )
        
        # Create test pump config
        pump_config = PumpConfig(
            flow_rate_m3_s=0.05,
            discharge_head_m=20.0,
            efficiency=0.70
        )
        
        # Calculate head
        head_calc = calculate_pump_head(pump_config, slurry_stream)
        
        # Calculate power
        result = calculate_pump_power(pump_config, head_calc, slurry_stream)
        
        # Check results
        self.assertIn('hydraulic_power_W', result)
        self.assertIn('shaft_power_W', result)
        self.assertIn('motor_power_W', result)
        self.assertIn('motor_power_kW', result)
        self.assertIn('selected_motor_kW', result)
        self.assertIn('efficiency', result)
        
        # Check that motor power is greater than shaft power
        self.assertGreater(result['motor_power_W'], result['shaft_power_W'])
        
        # Check that selected motor is a standard size
        standard_sizes = [
            0.37, 0.56, 0.75, 1.12, 1.49, 2.24, 3.73, 5.60, 7.46, 11.19,
            14.92, 18.65, 22.38, 29.84, 37.30, 44.76, 55.95, 74.60, 93.25,
            111.9, 149.2, 186.5, 223.8, 298.4, 373.0, 447.6, 559.5, 596.8
        ]
        self.assertIn(result['selected_motor_kW'], standard_sizes)
    
    def test_complete_design(self):
        """Test complete pump design process."""
        # Create test slurry stream
        slurry_stream = Stream(
            stream_id="test_slurry",
            location="test",
            mass_flow_kg_s=10.0,
            temperature_K=298.15,
            pressure_Pa=101325,
            composition={"solids": 0.10, "water": 0.90},
            phase="slurry",
            bulk_density_kg_m3=1050.0
        )
        
        # Create test pump config
        pump_config = PumpConfig(
            flow_rate_m3_s=0.05,
            discharge_head_m=20.0,
            efficiency=0.70
        )
        
        # Design pump
        result = design_slurry_pump(slurry_stream, pump_config)
        
        # Check results
        self.assertIn('pump_specs', result)
        self.assertIn('performance_metrics', result)
        self.assertIn('warnings', result)
        
        # Check pump specs
        pump_specs = result['pump_specs']
        self.assertIn('pump_type', pump_specs)
        self.assertIn('impeller_type', pump_specs)
        self.assertIn('material', pump_specs)
        self.assertIn('operating_speed', pump_specs)
        self.assertIn('flow_rate_m3_s', pump_specs)
        self.assertIn('flow_rate_m3_hr', pump_specs)
        self.assertIn('design_head_m', pump_specs)
        self.assertIn('total_dynamic_head_m', pump_specs)
        self.assertIn('hydraulic_power_kW', pump_specs)
        self.assertIn('shaft_power_kW', pump_specs)
        self.assertIn('motor_power_kW', pump_specs)
        self.assertIn('selected_motor_kW', pump_specs)
        self.assertIn('efficiency', pump_specs)
        self.assertIn('selection_rationale', pump_specs)
        
        # Check performance metrics
        performance_metrics = result['performance_metrics']
        self.assertIn('solids_handling_capability', performance_metrics)
        self.assertIn('suction_head_available_m', performance_metrics)
        self.assertIn('npshr_available_m', performance_metrics)
    
    def test_invalid_input(self):
        """Test handling of invalid inputs."""
        # Create test slurry stream with negative flow
        invalid_stream = Stream(
            stream_id="invalid_slurry",
            location="test",
            mass_flow_kg_s=-1.0,  # Invalid
            temperature_K=298.15,
            pressure_Pa=101325,
            composition={"solids": 0.10, "water": 0.90},
            phase="slurry",
            bulk_density_kg_m3=1050.0
        )
        
        # Create test pump config
        pump_config = PumpConfig(
            flow_rate_m3_s=0.05,
            discharge_head_m=20.0,
            efficiency=0.70
        )
        
        # Check that it raises an error
        with self.assertRaises(ValueError):
            design_slurry_pump(invalid_stream, pump_config)
    
    def test_different_flow_rates(self):
        """Test pump design with different flow rates."""
        # Create test slurry stream
        slurry_stream = Stream(
            stream_id="test_slurry",
            location="test",
            mass_flow_kg_s=10.0,
            temperature_K=298.15,
            pressure_Pa=101325,
            composition={"solids": 0.10, "water": 0.90},
            phase="slurry",
            bulk_density_kg_m3=1050.0
        )
        
        # Test low flow rate
        low_flow_config = PumpConfig(
            flow_rate_m3_s=0.01,
            discharge_head_m=20.0,
            efficiency=0.70
        )
        
        low_flow_result = design_slurry_pump(slurry_stream, low_flow_config)
        
        # Test high flow rate
        high_flow_config = PumpConfig(
            flow_rate_m3_s=0.10,
            discharge_head_m=20.0,
            efficiency=0.70
        )
        
        high_flow_result = design_slurry_pump(slurry_stream, high_flow_config)
        
        # Higher flow rate should require more power
        self.assertGreater(
            high_flow_result['pump_specs']['hydraulic_power_kW'],
            low_flow_result['pump_specs']['hydraulic_power_kW']
        )
        
        # Higher flow rate should require larger motor
        self.assertGreaterEqual(
            high_flow_result['pump_specs']['selected_motor_kW'],
            low_flow_result['pump_specs']['selected_motor_kW']
        )
    
    def test_different_efficiencies(self):
        """Test pump design with different efficiencies."""
        # Create test slurry stream
        slurry_stream = Stream(
            stream_id="test_slurry",
            location="test",
            mass_flow_kg_s=10.0,
            temperature_K=298.15,
            pressure_Pa=101325,
            composition={"solids": 0.10, "water": 0.90},
            phase="slurry",
            bulk_density_kg_m3=1050.0
        )
        
        # Test low efficiency
        low_efficiency_config = PumpConfig(
            flow_rate_m3_s=0.05,
            discharge_head_m=20.0,
            efficiency=0.60  # Lower efficiency
        )
        
        low_efficiency_result = design_slurry_pump(slurry_stream, low_efficiency_config)
        
        # Test high efficiency
        high_efficiency_config = PumpConfig(
            flow_rate_m3_s=0.05,
            discharge_head_m=20.0,
            efficiency=0.80  # Higher efficiency
        )
        
        high_efficiency_result = design_slurry_pump(slurry_stream, high_efficiency_config)
        
        # Lower efficiency should require more power
        self.assertGreater(
            low_efficiency_result['pump_specs']['shaft_power_kW'],
            high_efficiency_result['pump_specs']['shaft_power_kW']
        )
    
    def test_different_pipe_diameters(self):
        """Test pump design with different pipe diameters."""
        # Create test slurry stream
        slurry_stream = Stream(
            stream_id="test_slurry",
            location="test",
            mass_flow_kg_s=10.0,
            temperature_K=298.15,
            pressure_Pa=101325,
            composition={"solids": 0.10, "water": 0.90},
            phase="slurry",
            bulk_density_kg_m3=1050.0
        )
        
        # Test small pipe diameter
        small_pipe_config = PumpConfig(
            flow_rate_m3_s=0.05,
            discharge_head_m=20.0,
            efficiency=0.70,
            suction_pipe_diameter_m=0.10,  # Smaller pipe
            discharge_pipe_diameter_m=0.10
        )
        
        small_pipe_result = design_slurry_pump(slurry_stream, small_pipe_config)
        
        # Test large pipe diameter
        large_pipe_config = PumpConfig(
            flow_rate_m3_s=0.05,
            discharge_head_m=20.0,
            efficiency=0.70,
            suction_pipe_diameter_m=0.20,  # Larger pipe
            discharge_pipe_diameter_m=0.20
        )
        
        large_pipe_result = design_slurry_pump(slurry_stream, large_pipe_config)
        
        # Smaller pipe should have higher friction losses
        self.assertGreater(
            small_pipe_result['pump_specs']['total_dynamic_head_m'],
            large_pipe_result['pump_specs']['total_dynamic_head_m']
        )
        
        # Smaller pipe should require more power
        self.assertGreater(
            small_pipe_result['pump_specs']['hydraulic_power_kW'],
            large_pipe_result['pump_specs']['hydraulic_power_kW']
        )
    
    def test_debug_print(self):
        """Debug test to see actual values."""
        # Create test slurry stream
        slurry_stream = Stream(
            stream_id="test_slurry",
            location="test",
            mass_flow_kg_s=10.0,
            temperature_K=298.15,
            pressure_Pa=101325,
            composition={"solids": 0.10, "water": 0.90},
            phase="slurry",
            bulk_density_kg_m3=1050.0
        )
        
        # Create test pump config
        pump_config = PumpConfig(
            flow_rate_m3_s=0.05,
            discharge_head_m=20.0,
            efficiency=0.70
        )
        
        # Design pump
        result = design_slurry_pump(slurry_stream, pump_config)
        
        # Print the actual values for debugging
        print(f"\nDebug - Pump Results:")
        print(f"Pump Type: {result['pump_specs']['pump_type']}")
        print(f"Impeller Type: {result['pump_specs']['impeller_type']}")
        print(f"Flow Rate: {result['pump_specs']['flow_rate_m3_hr']:.1f} m³/hr")
        print(f"Design Head: {result['pump_specs']['design_head_m']:.1f} m")
        print(f"Total Dynamic Head: {result['pump_specs']['total_dynamic_head_m']:.1f} m")
        print(f"Hydraulic Power: {result['pump_specs']['hydraulic_power_kW']:.2f} kW")
        print(f"Shaft Power: {result['pump_specs']['shaft_power_kW']:.2f} kW")
        print(f"Motor Power: {result['pump_specs']['motor_power_kW']:.2f} kW")
        print(f"Selected Motor: {result['pump_specs']['selected_motor_kW']:.2f} kW")
        print(f"Efficiency: {result['pump_specs']['efficiency']:.1%}")
        
        # Just check that we get reasonable values
        self.assertGreater(result['pump_specs']['flow_rate_m3_s'], 0)
        self.assertGreater(result['pump_specs']['design_head_m'], 0)
        self.assertGreater(result['pump_specs']['hydraulic_power_kW'], 0)
        self.assertGreater(result['pump_specs']['shaft_power_kW'], 0)
        self.assertGreater(result['pump_specs']['motor_power_kW'], 0)

if __name__ == '__main__':
    unittest.main()