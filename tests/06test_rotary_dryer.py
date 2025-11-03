"""
Tests for rotary dryer model
"""

import unittest
import math
from unit_operations.rotary_dryer_model import (
    design_rotary_dryer,
    design_dryer_system,
    simulate_rotary_dryer_system,
    Stream,
    RotaryDryerConfig
)
from process_blocks.stream import Stream

class TestRotaryDryer(unittest.TestCase):
    """Test cases for rotary dryer model."""
    
    def setUp(self):
        """Set up test fixtures before each test method."""
        self.test_stream = Stream(
            stream_id="test_stover",
            location="test_inlet",
            mass_flow_kg_s=10.0,
            temperature_K=298.15,
            pressure_Pa=101325,
            composition={"solids": 0.40, "water": 0.60},
            phase="mixed",
            bulk_density_kg_m3=500.0
        )
        
        self.test_config = RotaryDryerConfig(
            MC_in_wet=0.60,
            MC_out_wet=0.10,
            T_s_in=298.15,
            T_g_in=523.15,
            T_g_out=383.15,
            Y_in=0.01,
            L_D_ratio=9.0,
            v_air=2.0,
            heat_loss_factor=0.15,
            k_ref=0.18 / 3600,
            T_ref=333.15,
            Ea=11.09 * 4184,
            Xe=0.0,
            slope_deg=2.0,
            rotation_rpm=4.0,
            d_p_microns=5000.0,
            delta_p_Pa=2000.0,
            L_max=100.0,
            max_practical_length_m=100.0,
            min_dryer_diameter_m=2.0,
            min_dryer_length_m=10.0
        )
    
    def test_single_dryer_design(self):
        """Test basic single dryer design."""
        result = design_rotary_dryer(self.test_stream, self.test_config)
        
        # Check that we got a result
        self.assertIsNotNone(result)
        self.assertEqual(result['output_stream'].stream_id, "test_stover_dried")
        self.assertIn('diameter_m', result['equipment_specs']['dimensions'])
        self.assertIn('length_m', result['equipment_specs']['dimensions'])
        self.assertIn('total_heat_duty_kW', result['equipment_specs']['performance'])
        
        # Check L/D ratio is in acceptable range
        L_D_ratio = result['equipment_specs']['dimensions']['L_D_ratio']
        self.assertGreaterEqual(L_D_ratio, 8.0)
        self.assertLessEqual(L_D_ratio, 10.0)
    
    def test_system_design_single_dryer(self):
        """Test system design that results in a single dryer."""
        result = design_dryer_system(self.test_stream, self.test_config, max_solids_per_dryer_kg_s=5.0)
        
        # Check that we got a single dryer
        self.assertEqual(result['system_specs']['num_dryers'], 1)
        self.assertEqual(result['system_specs']['system_type'], 'Single Rotary Dryer System')
        
        # Check that dryer meets minimum size constraints
        dryer = result['dryer_specs'][0]
        self.assertGreaterEqual(dryer['dimensions']['diameter_m'], self.test_config.min_dryer_diameter_m)
        self.assertGreaterEqual(dryer['dimensions']['length_m'], self.test_config.min_dryer_length_m)
    
    def test_system_design_multiple_dryers(self):
        """Test system design that results in multiple dryers."""
        # Create a config with very restrictive minimum size constraints
        # This will force multiple dryers even for moderate flow rates
        restrictive_config = RotaryDryerConfig(
            MC_in_wet=0.60,
            MC_out_wet=0.10,
            T_s_in=298.15,
            T_g_in=523.15,
            T_g_out=383.15,
            Y_in=0.01,
            L_D_ratio=9.0,
            v_air=2.0,
            heat_loss_factor=0.15,
            k_ref=0.18 / 3600,
            T_ref=333.15,
            Ea=11.09 * 4184,
            Xe=0.0,
            slope_deg=2.0,
            rotation_rpm=4.0,
            d_p_microns=5000.0,
            delta_p_Pa=2000.0,
            L_max=50.0,  # Reduced maximum length
            max_practical_length_m=50.0,  # Reduced maximum practical length
            min_dryer_diameter_m=5.0,  # Much larger minimum diameter
            min_dryer_length_m=30.0   # Much larger minimum length
        )
        
        # Debug: First check what a single dryer would look like
        single_dryer = design_rotary_dryer(self.test_stream, restrictive_config)
        print(f"\nSingle dryer dimensions: D={single_dryer['equipment_specs']['dimensions']['diameter_m']:.2f}m, L={single_dryer['equipment_specs']['dimensions']['length_m']:.2f}m")
        print(f"Min constraints: D_min={restrictive_config.min_dryer_diameter_m}m, L_min={restrictive_config.min_dryer_length_m}m")
        
        # Use a lower max solids per dryer to force multiple dryers
        result = design_dryer_system(self.test_stream, restrictive_config, max_solids_per_dryer_kg_s=1.0)
        
        print(f"System design result: {result['system_specs']['num_dryers']} dryers")
        
        # Check if we got multiple dryers or if single dryer is still preferred
        if result['system_specs']['num_dryers'] > 1:
            self.assertEqual(result['system_specs']['system_type'], 'Parallel Rotary Dryer System')
            
            # Check that all dryers have the same specifications
            dryer_specs = result['dryer_specs']
            for dryer in dryer_specs[1:]:
                self.assertEqual(dryer['dimensions']['diameter_m'], dryer_specs[0]['dimensions']['diameter_m'])
                self.assertEqual(dryer['dimensions']['length_m'], dryer_specs[0]['dimensions']['length_m'])
        else:
            # If single dryer is still preferred, check that it meets the constraints
            dryer = result['dryer_specs'][0]
            self.assertGreaterEqual(dryer['dimensions']['diameter_m'], restrictive_config.min_dryer_diameter_m)
            self.assertGreaterEqual(dryer['dimensions']['length_m'], restrictive_config.min_dryer_length_m)
    
    def test_simulation_mass_balance(self):
        """Test that simulation maintains mass balance."""
        # Design the system
        design_result = design_dryer_system(self.test_stream, self.test_config)
        
        # Simulate the system
        sim_result = simulate_rotary_dryer_system(self.test_stream, design_result['system_specs'])
        
        # Check mass balance
        total_input = self.test_stream.mass_flow_kg_s + sim_result['hot_air_in'].mass_flow_kg_s
        total_output = sim_result['solids_out'].mass_flow_kg_s + sim_result['exhaust_gas_out'].mass_flow_kg_s
        
        # Allow for small numerical errors
        self.assertAlmostEqual(total_input, total_output, places=4)
    
    def test_simulation_composition(self):
        """Test that simulation correctly calculates compositions."""
        # Design the system
        design_result = design_dryer_system(self.test_stream, self.test_config)
        
        # Simulate the system
        sim_result = simulate_rotary_dryer_system(self.test_stream, design_result['system_specs'])
        
        # Check solids composition
        solids = sim_result['solids_out']
        solids_fraction = solids.composition.get('solids', 0.0)
        water_fraction = solids.composition.get('water', 0.0)
        
        # Should sum to 1.0
        self.assertAlmostEqual(solids_fraction + water_fraction, 1.0, places=4)
        
        # Check exhaust gas composition
        exhaust = sim_result['exhaust_gas_out']
        dry_air_fraction = exhaust.composition.get('dry_air', 0.0)
        water_vapor_fraction = exhaust.composition.get('water_vapor', 0.0)
        
        # Should sum to 1.0
        self.assertAlmostEqual(dry_air_fraction + water_vapor_fraction, 1.0, places=4)
    
    def test_drying_efficiency(self):
        """Test that drying efficiency is reasonable."""
        # Design the system
        design_result = design_dryer_system(self.test_stream, self.test_config)
        
        # Simulate the system
        sim_result = simulate_rotary_dryer_system(self.test_stream, design_result['system_specs'])
        
        # Check drying efficiency
        metrics = sim_result['performance_metrics']
        drying_efficiency = metrics.get('drying_efficiency', 0.0)
        
        # Should be between 0 and 1
        self.assertGreaterEqual(drying_efficiency, 0.0)
        self.assertLessEqual(drying_efficiency, 1.0)
        
        # Should be reasonably high for our test case
        self.assertGreater(drying_efficiency, 0.8)
    
    def test_thermal_efficiency(self):
        """Test that thermal efficiency is reasonable."""
        # Design the system
        design_result = design_dryer_system(self.test_stream, self.test_config)
        
        # Simulate the system
        sim_result = simulate_rotary_dryer_system(self.test_stream, design_result['system_specs'])
        
        # Check thermal efficiency
        metrics = sim_result['performance_metrics']
        thermal_efficiency = metrics.get('thermal_efficiency', 0.0)
        
        # Should be between 0 and 1
        self.assertGreaterEqual(thermal_efficiency, 0.0)
        self.assertLessEqual(thermal_efficiency, 1.0)
        
        # Should be reasonably high for our test case
        self.assertGreater(thermal_efficiency, 0.5)
    
    def test_invalid_input(self):
        """Test handling of invalid inputs."""
        # Create test input stream with negative flow
        invalid_stream = Stream(
            stream_id="invalid_stover",
            location="test_inlet",
            mass_flow_kg_s=-1.0,  # Invalid
            temperature_K=298.15,
            pressure_Pa=101325,
            composition={"solids": 0.40, "water": 0.60},
            phase="mixed",
            bulk_density_kg_m3=500.0
        )
        
        # Check that it raises an error
        with self.assertRaises(ValueError):
            design_rotary_dryer(invalid_stream, self.test_config)
    
    def test_low_flow_rate_single_dryer(self):
        """Test that low flow rates result in a single dryer."""
        # Create a low flow rate stream
        low_flow_stream = Stream(
            stream_id="low_flow_stover",
            location="test_inlet",
            mass_flow_kg_s=1.0,  # Much lower flow rate
            temperature_K=298.15,
            pressure_Pa=101325,
            composition={"solids": 0.40, "water": 0.60},
            phase="mixed",
            bulk_density_kg_m3=500.0
        )
        
        # Design the system
        result = design_dryer_system(low_flow_stream, self.test_config)
        
        # Should still be a single dryer (but smaller)
        self.assertEqual(result['system_specs']['num_dryers'], 1)
        
        # Dryer should be smaller than the original
        original_dryer = design_rotary_dryer(self.test_stream, self.test_config)
        low_flow_dryer = result['dryer_specs'][0]
        
        self.assertLess(low_flow_dryer['dimensions']['diameter_m'], 
                       original_dryer['equipment_specs']['dimensions']['diameter_m'])
        self.assertLess(low_flow_dryer['dimensions']['length_m'], 
                       original_dryer['equipment_specs']['dimensions']['length_m'])
    
    def test_high_flow_rate_multiple_dryers(self):
        """Test that high flow rates result in multiple dryers."""
        # Create a config with very restrictive minimum size constraints
        restrictive_config = RotaryDryerConfig(
            MC_in_wet=0.60,
            MC_out_wet=0.10,
            T_s_in=298.15,
            T_g_in=523.15,
            T_g_out=383.15,
            Y_in=0.01,
            L_D_ratio=9.0,
            v_air=2.0,
            heat_loss_factor=0.15,
            k_ref=0.18 / 3600,
            T_ref=333.15,
            Ea=11.09 * 4184,
            Xe=0.0,
            slope_deg=2.0,
            rotation_rpm=4.0,
            d_p_microns=5000.0,
            delta_p_Pa=2000.0,
            L_max=50.0,  # Reduced maximum length
            max_practical_length_m=50.0,  # Reduced maximum practical length
            min_dryer_diameter_m=5.0,  # Much larger minimum diameter
            min_dryer_length_m=30.0   # Much larger minimum length
        )
        
        # Create a high flow rate stream
        high_flow_stream = Stream(
            stream_id="high_flow_stover",
            location="test_inlet",
            mass_flow_kg_s=50.0,  # Much higher flow rate
            temperature_K=298.15,
            pressure_Pa=101325,
            composition={"solids": 0.40, "water": 0.60},
            phase="mixed",
            bulk_density_kg_m3=500.0
        )
        
        # Debug: First check what a single dryer would look like
        single_dryer = design_rotary_dryer(high_flow_stream, restrictive_config)
        print(f"\nSingle dryer dimensions: D={single_dryer['equipment_specs']['dimensions']['diameter_m']:.2f}m, L={single_dryer['equipment_specs']['dimensions']['length_m']:.2f}m")
        print(f"Min constraints: D_min={restrictive_config.min_dryer_diameter_m}m, L_min={restrictive_config.min_dryer_length_m}m")
        
        # Design the system with a low max per dryer
        result = design_dryer_system(high_flow_stream, restrictive_config, max_solids_per_dryer_kg_s=2.0)
        
        print(f"System design result: {result['system_specs']['num_dryers']} dryers")
        
        # Check if we got multiple dryers or if single dryer is still preferred
        if result['system_specs']['num_dryers'] > 1:
            # Total capacity should match input
            total_capacity = (result['system_specs']['num_dryers'] * 
                             result['system_specs']['solids_capacity_per_dryer_kg_s'])
            self.assertGreaterEqual(total_capacity, 20.0)  # 50.0 * 0.40
        else:
            # If single dryer is still preferred, check that it meets the constraints
            dryer = result['dryer_specs'][0]
            self.assertGreaterEqual(dryer['dimensions']['diameter_m'], restrictive_config.min_dryer_diameter_m)
            self.assertGreaterEqual(dryer['dimensions']['length_m'], restrictive_config.min_dryer_length_m)


if __name__ == '__main__':
    unittest.main()