# tests/13test_blower_model.py
"""
Tests for blower model
"""

import unittest
from unit_operations.blower_model import (
    design_aeration_blower,
    BlowerConfig,
    calculate_air_flow_rate,
    calculate_pressure_drop,
    calculate_blower_power,
    select_blower_type
)
from process_blocks.stream import Stream

class TestBlowerModel(unittest.TestCase):
    """Test cases for blower model."""
    
    def test_blower_type_selection(self):
        """Test blower type selection logic."""
        result = select_blower_type()
        
        # Check results
        self.assertEqual(result['blower_type'], "Positive Displacement Blower")
        self.assertEqual(result['specific_type'], "Rotary Lobe or Rotary Screw")
        self.assertEqual(result['efficiency_range'], "70-85%")
        self.assertEqual(result['flow_characteristics'], "Nearly constant flow rate")
        
        # Check selection rationale
        self.assertIn('selection_reason', result)
        self.assertIn('efficiency_reason', result)
        self.assertIn('flow_reason', result)
    
    def test_air_flow_rate_calculation(self):
        """Test air flow rate calculation."""
        # Create test blower config
        blower_config = BlowerConfig(
            superficial_gas_velocity=0.01,  # m/s
            reactor_diameter_m=4.0,  # m
            inlet_temperature_K=298.15  # K
        )
        
        # Calculate flow rate
        result = calculate_air_flow_rate(blower_config)
        
        # Check results
        self.assertIn('volumetric_flow_m3_s', result)
        self.assertIn('volumetric_flow_m3_hr', result)
        self.assertIn('mass_flow_kg_s', result)
        self.assertIn('inlet_density_kg_m3', result)
        
        # Check that volumetric flow is positive
        self.assertGreater(result['volumetric_flow_m3_s'], 0)
        
        # Check that hourly flow is 3600 times the second flow
        self.assertAlmostEqual(result['volumetric_flow_m3_hr'], 
                              result['volumetric_flow_m3_s'] * 3600, places=6)
        
        # Check that mass flow is positive
        self.assertGreater(result['mass_flow_kg_s'], 0)
        
        # Check that inlet density is reasonable for air at room temperature
        self.assertAlmostEqual(result['inlet_density_kg_m3'], 1.184, places=2)
    
    def test_pressure_drop_calculation(self):
        """Test pressure drop calculation."""
        # Create test reactor dimensions
        reactor_dimensions = {
            'height_m': 14.0,  # m
            'fill_percentage': 0.8  # 80% filled
        }
        
        # Create test slurry properties
        slurry_props = {
            'rho_slurry': 1050.0  # kg/m³
        }
        
        # Test with packed bed pressure drop
        packed_bed_pressure_drop_Pa = 10000  # Pa
        
        # Calculate pressure drop
        result = calculate_pressure_drop(reactor_dimensions, slurry_props, packed_bed_pressure_drop_Pa)
        
        # Check results
        self.assertIn('static_head_Pa', result)
        self.assertIn('bed_pressure_drop_Pa', result)
        self.assertIn('total_pressure_drop_Pa', result)
        self.assertIn('required_discharge_pressure_Pa', result)
        
        # Check that static head is positive
        self.assertGreater(result['static_head_Pa'], 0)
        
        # Check that bed pressure drop matches input
        self.assertEqual(result['bed_pressure_drop_Pa'], packed_bed_pressure_drop_Pa)
        
        # Check that total pressure drop is sum of static head and bed pressure drop
        self.assertAlmostEqual(result['total_pressure_drop_Pa'], 
                              result['static_head_Pa'] + result['bed_pressure_drop_Pa'], places=6)
        
        # Check that required discharge pressure is atmospheric plus total pressure drop
        self.assertAlmostEqual(result['required_discharge_pressure_Pa'], 
                              101325 + result['total_pressure_drop_Pa'], places=6)
    
    def test_blower_power_calculation(self):
        """Test blower power calculation."""
        # Create test blower config
        blower_config = BlowerConfig(
            efficiency=0.75
        )
        
        # Create test flow calculation
        flow_calc = {
            'volumetric_flow_m3_s': 0.125
        }
        
        # Create test pressure calculation
        pressure_calc = {
            'required_discharge_pressure_Pa': 150000
        }
        
        # Calculate blower power
        result = calculate_blower_power(blower_config, flow_calc, pressure_calc)
        
        # Check results
        self.assertIn('inlet_pressure_Pa', result)
        self.assertIn('outlet_pressure_Pa', result)
        self.assertIn('compression_ratio', result)
        self.assertIn('isentropic_power_W', result)
        self.assertIn('shaft_power_W', result)
        self.assertIn('shaft_power_kW', result)
        self.assertIn('selected_motor_kW', result)
        self.assertIn('efficiency', result)
        
        # Check that inlet pressure is atmospheric
        self.assertEqual(result['inlet_pressure_Pa'], 101325)
        
        # Check that outlet pressure matches input
        self.assertEqual(result['outlet_pressure_Pa'], pressure_calc['required_discharge_pressure_Pa'])
        
        # Check that compression ratio is greater than 1
        self.assertGreater(result['compression_ratio'], 1.0)
        
        # Check that shaft power is greater than isentropic power
        self.assertGreater(result['shaft_power_W'], result['isentropic_power_W'])
        
        # Check that shaft power in kW is shaft power in W divided by 1000
        self.assertAlmostEqual(result['shaft_power_kW'], 
                              result['shaft_power_W'] / 1000, places=6)
        
        # Check that selected motor is a standard size
        standard_sizes = [
            0.37, 0.56, 0.75, 1.12, 1.49, 2.24, 3.73, 5.60, 7.46, 11.19,
            14.92, 18.65, 22.38, 29.84, 37.30, 44.76, 55.95, 74.60, 93.25,
            111.9, 149.2, 186.5, 223.8, 298.4, 373.0, 447.6, 559.5, 596.8
        ]
        self.assertIn(result['selected_motor_kW'], standard_sizes)
        
        # Check that selected motor is greater than or equal to shaft power
        self.assertGreaterEqual(result['selected_motor_kW'], result['shaft_power_kW'])
    
    def test_complete_design(self):
        """Test complete blower design process."""
        # Create test reactor dimensions
        reactor_dimensions = {
            'diameter_m': 4.0,  # m
            'height_m': 14.0,  # m
            'fill_percentage': 0.8  # 80% filled
        }
        
        # Create test slurry properties
        slurry_props = {
            'rho_slurry': 1050.0  # kg/m³
        }
        
        # Test with pressure drop from reactor
        pressure_drop_from_reactor = 10000  # Pa
        
        # Create blower configuration
        blower_config = BlowerConfig(
            superficial_gas_velocity=0.01,  # m/s
            reactor_diameter_m=reactor_dimensions['diameter_m'],
            efficiency=0.75
        )
        
        # Design blower
        result = design_aeration_blower(reactor_dimensions, slurry_props, 
                                       pressure_drop_from_reactor, blower_config)
        
        # Check results
        self.assertIn('blower_specs', result)
        self.assertIn('performance_metrics', result)
        self.assertIn('warnings', result)
        
        # Check blower specs
        blower_specs = result['blower_specs']
        self.assertIn('blower_type', blower_specs)
        self.assertIn('specific_type', blower_specs)
        self.assertIn('flow_rate_m3_s', blower_specs)
        self.assertIn('flow_rate_m3_hr', blower_specs)
        self.assertIn('mass_flow_kg_s', blower_specs)
        self.assertIn('inlet_pressure_Pa', blower_specs)
        self.assertIn('outlet_pressure_Pa', blower_specs)
        self.assertIn('compression_ratio', blower_specs)
        self.assertIn('pressure_drop_Pa', blower_specs)
        self.assertIn('isentropic_power_kW', blower_specs)
        self.assertIn('shaft_power_kW', blower_specs)
        self.assertIn('selected_motor_kW', blower_specs)
        self.assertIn('efficiency', blower_specs)
        self.assertIn('superficial_velocity_m_s', blower_specs)
        self.assertIn('selection_rationale', blower_specs)
        
        # Check performance metrics
        performance_metrics = result['performance_metrics']
        self.assertIn('flow_stability', performance_metrics)
        self.assertIn('pressure_capability', performance_metrics)
        self.assertIn('energy_efficiency', performance_metrics)
    
    def test_different_reactor_diameters(self):
        """Test blower design with different reactor diameters."""
        # Create test reactor dimensions
        small_reactor = {
            'diameter_m': 2.0,  # m
            'height_m': 14.0,  # m
            'fill_percentage': 0.8  # 80% filled
        }
        
        large_reactor = {
            'diameter_m': 6.0,  # m
            'height_m': 14.0,  # m
            'fill_percentage': 0.8  # 80% filled
        }
        
        # Create test slurry properties
        slurry_props = {
            'rho_slurry': 1050.0  # kg/m³
        }
        
        # Test with pressure drop from reactor
        pressure_drop_from_reactor = 10000  # Pa
        
        # Create blower configurations
        small_blower_config = BlowerConfig(
            superficial_gas_velocity=0.01,  # m/s
            reactor_diameter_m=small_reactor['diameter_m'],
            efficiency=0.75
        )
        
        large_blower_config = BlowerConfig(
            superficial_gas_velocity=0.01,  # m/s
            reactor_diameter_m=large_reactor['diameter_m'],
            efficiency=0.75
        )
        
        # Design blowers
        small_result = design_aeration_blower(small_reactor, slurry_props, 
                                             pressure_drop_from_reactor, small_blower_config)
        
        large_result = design_aeration_blower(large_reactor, slurry_props, 
                                             pressure_drop_from_reactor, large_blower_config)
        
        # Larger reactor should have higher flow rate
        self.assertGreater(
            large_result['blower_specs']['flow_rate_m3_s'],
            small_result['blower_specs']['flow_rate_m3_s']
        )
        
        # Larger reactor should require more power
        self.assertGreater(
            large_result['blower_specs']['shaft_power_kW'],
            small_result['blower_specs']['shaft_power_kW']
        )
    
    def test_different_superficial_velocities(self):
        """Test blower design with different superficial velocities."""
        # Create test reactor dimensions
        reactor_dimensions = {
            'diameter_m': 4.0,  # m
            'height_m': 14.0,  # m
            'fill_percentage': 0.8  # 80% filled
        }
        
        # Create test slurry properties
        slurry_props = {
            'rho_slurry': 1050.0  # kg/m³
        }
        
        # Test with pressure drop from reactor
        pressure_drop_from_reactor = 10000  # Pa
        
        # Create blower configurations
        low_velocity_config = BlowerConfig(
            superficial_gas_velocity=0.005,  # m/s (lower)
            reactor_diameter_m=reactor_dimensions['diameter_m'],
            efficiency=0.75
        )
        
        high_velocity_config = BlowerConfig(
            superficial_gas_velocity=0.02,  # m/s (higher)
            reactor_diameter_m=reactor_dimensions['diameter_m'],
            efficiency=0.75
        )
        
        # Design blowers
        low_velocity_result = design_aeration_blower(reactor_dimensions, slurry_props, 
                                                    pressure_drop_from_reactor, low_velocity_config)
        
        high_velocity_result = design_aeration_blower(reactor_dimensions, slurry_props, 
                                                     pressure_drop_from_reactor, high_velocity_config)
        
        # Higher velocity should have higher flow rate
        self.assertGreater(
            high_velocity_result['blower_specs']['flow_rate_m3_s'],
            low_velocity_result['blower_specs']['flow_rate_m3_s']
        )
        
        # Higher velocity should require more power
        self.assertGreater(
            high_velocity_result['blower_specs']['shaft_power_kW'],
            low_velocity_result['blower_specs']['shaft_power_kW']
        )
    
    def test_different_pressure_drops(self):
        """Test blower design with different pressure drops."""
        # Create test reactor dimensions
        reactor_dimensions = {
            'diameter_m': 4.0,  # m
            'height_m': 14.0,  # m
            'fill_percentage': 0.8  # 80% filled
        }
        
        # Create test slurry properties
        slurry_props = {
            'rho_slurry': 1050.0  # kg/m³
        }
        
        # Test with different pressure drops from reactor
        low_pressure_drop = 5000  # Pa
        high_pressure_drop = 20000  # Pa
        
        # Create blower configuration
        blower_config = BlowerConfig(
            superficial_gas_velocity=0.01,  # m/s
            reactor_diameter_m=reactor_dimensions['diameter_m'],
            efficiency=0.75
        )
        
        # Design blowers
        low_pressure_result = design_aeration_blower(reactor_dimensions, slurry_props, 
                                                    low_pressure_drop, blower_config)
        
        high_pressure_result = design_aeration_blower(reactor_dimensions, slurry_props, 
                                                     high_pressure_drop, blower_config)
        
        # Higher pressure drop should have higher outlet pressure
        self.assertGreater(
            high_pressure_result['blower_specs']['outlet_pressure_Pa'],
            low_pressure_result['blower_specs']['outlet_pressure_Pa']
        )
        
        # Higher pressure drop should have higher compression ratio
        self.assertGreater(
            high_pressure_result['blower_specs']['compression_ratio'],
            low_pressure_result['blower_specs']['compression_ratio']
        )
        
        # Higher pressure drop should require more power
        self.assertGreater(
            high_pressure_result['blower_specs']['shaft_power_kW'],
            low_pressure_result['blower_specs']['shaft_power_kW']
        )
    
    def test_different_efficiencies(self):
        """Test blower design with different efficiencies."""
        # Create test reactor dimensions
        reactor_dimensions = {
            'diameter_m': 4.0,  # m
            'height_m': 14.0,  # m
            'fill_percentage': 0.8  # 80% filled
        }
        
        # Create test slurry properties
        slurry_props = {
            'rho_slurry': 1050.0  # kg/m³
        }
        
        # Test with pressure drop from reactor
        pressure_drop_from_reactor = 10000  # Pa
        
        # Create blower configurations
        low_efficiency_config = BlowerConfig(
            superficial_gas_velocity=0.01,  # m/s
            reactor_diameter_m=reactor_dimensions['diameter_m'],
            efficiency=0.65  # Lower efficiency
        )
        
        high_efficiency_config = BlowerConfig(
            superficial_gas_velocity=0.01,  # m/s
            reactor_diameter_m=reactor_dimensions['diameter_m'],
            efficiency=0.85  # Higher efficiency
        )
        
        # Design blowers
        low_efficiency_result = design_aeration_blower(reactor_dimensions, slurry_props, 
                                                       pressure_drop_from_reactor, low_efficiency_config)
        
        high_efficiency_result = design_aeration_blower(reactor_dimensions, slurry_props, 
                                                        pressure_drop_from_reactor, high_efficiency_config)
        
        # Lower efficiency should require more shaft power
        self.assertGreater(
            low_efficiency_result['blower_specs']['shaft_power_kW'],
            high_efficiency_result['blower_specs']['shaft_power_kW']
        )
    
    def test_debug_print(self):
        """Debug test to see actual values."""
        # Create test reactor dimensions
        reactor_dimensions = {
            'diameter_m': 4.0,  # m
            'height_m': 14.0,  # m
            'fill_percentage': 0.8  # 80% filled
        }
        
        # Create test slurry properties
        slurry_props = {
            'rho_slurry': 1050.0  # kg/m³
        }
        
        # Test with pressure drop from reactor
        pressure_drop_from_reactor = 10000  # Pa
        
        # Create blower configuration
        blower_config = BlowerConfig(
            superficial_gas_velocity=0.01,  # m/s
            reactor_diameter_m=reactor_dimensions['diameter_m'],
            efficiency=0.75
        )
        
        # Design blower
        result = design_aeration_blower(reactor_dimensions, slurry_props, 
                                       pressure_drop_from_reactor, blower_config)
        
        # Print the actual values for debugging
        print(f"\nDebug - Blower Results:")
        print(f"Blower Type: {result['blower_specs']['blower_type']}")
        print(f"Specific Type: {result['blower_specs']['specific_type']}")
        print(f"Flow Rate: {result['blower_specs']['flow_rate_m3_hr']:.1f} m³/hr")
        print(f"Mass Flow: {result['blower_specs']['mass_flow_kg_s']:.3f} kg/s")
        print(f"Inlet Pressure: {result['blower_specs']['inlet_pressure_Pa']:.0f} Pa")
        print(f"Outlet Pressure: {result['blower_specs']['outlet_pressure_Pa']:.0f} Pa")
        print(f"Compression Ratio: {result['blower_specs']['compression_ratio']:.2f}")
        print(f"Pressure Drop: {result['blower_specs']['pressure_drop_Pa']:.0f} Pa")
        print(f"Isentropic Power: {result['blower_specs']['isentropic_power_kW']:.2f} kW")
        print(f"Shaft Power: {result['blower_specs']['shaft_power_kW']:.2f} kW")
        print(f"Selected Motor: {result['blower_specs']['selected_motor_kW']:.2f} kW")
        print(f"Efficiency: {result['blower_specs']['efficiency']:.1%}")
        print(f"Superficial Velocity: {result['blower_specs']['superficial_velocity_m_s']:.3f} m/s")
        
        # Just check that we get reasonable values
        self.assertGreater(result['blower_specs']['flow_rate_m3_s'], 0)
        self.assertGreater(result['blower_specs']['compression_ratio'], 1.0)
        self.assertGreater(result['blower_specs']['isentropic_power_kW'], 0)
        self.assertGreater(result['blower_specs']['shaft_power_kW'], 0)
        self.assertGreater(result['blower_specs']['selected_motor_kW'], 0)

if __name__ == '__main__':
    unittest.main()