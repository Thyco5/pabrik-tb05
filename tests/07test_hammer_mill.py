# tests/07test_hammer_mill.py

import unittest
import math
from unit_operations.hammer_mill_model import (
    design_hammer_mill,
    simulate_hammer_mill,
    Stream,
    HammerMillConfig
)

class TestHammerMill(unittest.TestCase):
    """Test cases for hammer mill model."""
    
    def setUp(self):
        """Set up test fixtures before each test method."""
        self.test_stream = Stream(
            stream_id="test_stover",
            location="test_inlet",
            mass_flow_kg_s=4.0,
            temperature_K=383.15, # 110°C
            pressure_Pa=101325,
            composition={"solids": 0.90, "water": 0.10},
            phase="solid",
            bulk_density_kg_m3=100.0,
            particle_size_p80_um=25000.0
        )
        
        self.test_config = HammerMillConfig()
    
    def test_design_basic(self):
        """Test basic hammer mill design."""
        result = design_hammer_mill(self.test_stream, self.test_config)
        
        # Check that we got a result
        self.assertIsNotNone(result)
        self.assertIn('equipment_specs', result)
        self.assertIn('shaft_power_kw', result['equipment_specs']['calculated_values'])
        self.assertIn('selected_motor_hp', result['equipment_specs']['motor_selection'])
        
        # Check that motor is selected correctly
        required_hp = result['equipment_specs']['calculated_values']['required_motor_power_hp']
        selected_hp = result['equipment_specs']['motor_selection']['selected_motor_hp']
        self.assertGreaterEqual(selected_hp, required_hp)
        
        # Check motor utilization is reasonable
        utilization = result['equipment_specs']['motor_selection']['motor_utilization_percent']
        self.assertGreater(utilization, 50)
        self.assertLessEqual(utilization, 100)
    
    def test_simulation_mass_balance(self):
        """Test that simulation maintains mass balance."""
        design_result = design_hammer_mill(self.test_stream, self.test_config)
        sim_result = simulate_hammer_mill(self.test_stream, design_result['equipment_specs'], self.test_config)
        
        # Check mass balance
        mass_in = sim_result['performance_metrics']['mass_balance_in_kg_s']
        mass_out = sim_result['performance_metrics']['mass_balance_out_kg_s']
        self.assertAlmostEqual(mass_in, mass_out, places=4)
        
        # Check that particle size was updated
        self.assertEqual(sim_result['output_stream'].particle_size_p80_um, self.test_config.product_size_p80_um)
    
    def test_simulation_heat_balance(self):
        """Test that simulation produces reasonable temperature changes."""
        design_result = design_hammer_mill(self.test_stream, self.test_config)
        sim_result = simulate_hammer_mill(self.test_stream, design_result['equipment_specs'], self.test_config)
        
        # Check that temperatures are reasonable
        T_in = self.test_stream.temperature_K
        T_out = sim_result['output_stream'].temperature_K
        T_exhaust = sim_result['exhaust_gas_stream'].temperature_K
        
        # Solids should heat up (allowing for some heat loss)
        self.assertGreater(T_out, T_in - 20)  # Allow for some cooling, but not too much
        
        # Exhaust gas should be hotter than ambient
        self.assertGreater(T_exhaust, self.test_config.ambient_temp_K)
        
        # Temperatures should not be astronomically high
        self.assertLess(T_out, 500) # < 227°C
        self.assertLess(T_exhaust, 500) # < 227°C
    
    def test_power_calculation(self):
        """Test that power calculations are consistent."""
        result = design_hammer_mill(self.test_stream, self.test_config)
        specs = result['equipment_specs']
        
        # Check relationship between shaft power and motor power
        p_shaft = specs['calculated_values']['shaft_power_kw']
        p_motor_req = specs['calculated_values']['required_motor_power_kw']
        expected_p_motor = p_shaft / self.test_config.transmission_efficiency
        self.assertAlmostEqual(p_motor_req, expected_p_motor, places=2)
    
    def test_invalid_input(self):
        """Test handling of invalid inputs."""
        # Invalid mass flow
        invalid_stream = Stream(
            stream_id="invalid_stover",
            location="test_inlet",
            mass_flow_kg_s=-1.0,
            temperature_K=298.15,
            pressure_Pa=101325,
            composition={"solids": 0.90, "water": 0.10},
            phase="solid"
        )
        with self.assertRaises(ValueError):
            design_hammer_mill(invalid_stream, self.test_config)
            
        # Invalid particle sizes
        invalid_config = HammerMillConfig(feed_size_f80_um=1000, product_size_p80_um=2000)
        with self.assertRaises(ValueError):
            design_hammer_mill(self.test_stream, invalid_config)

if __name__ == '__main__':
    unittest.main()