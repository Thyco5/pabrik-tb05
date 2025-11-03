"""
Test script for Granular Activated Carbon (GAC) Column Model using unittest

This script tests the functionality of the GAC column model in unit_operations/gac_model.py
to ensure it correctly performs mass balance, sizing, and hydraulic calculations.

References:
1. Simaratanamongkol, T. (2010). "Decolorization of melanoidin by activated carbon 
   obtained from bagasse bottom ash." Journal of Food Engineering, 99(2), 198-204.
2. AlHelal, A. (2010). "Diffusion kinetics of furfural adsorption onto activated carbon." 
   Iraqi Journal of Chemical and Petroleum Engineering, 11(2), 23-30.
3. Hu, X. (2021). "Adsorption of 5-hydroxymethylfurfural, levulinic acid, formic acid, 
   and glucose using polymeric resins modified with different functional groups." 
   ACS Omega, 6(23), 15088-15098.
"""

import unittest
import sys
import os
import warnings

# Add the parent directory to the path to import modules
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.insert(0, parent_dir)

from unit_operations.gac_model import design_gac_column, GACConfig
from process_blocks.stream import Stream


class TestGACModel(unittest.TestCase):
    """Test class for GAC column model using unittest."""
    
    def setUp(self):
        """Set up test fixtures before each test method."""
        self.test_stream = Stream(
            stream_id="test_stream",
            location="test",
            mass_flow_kg_s=10.0,
            temperature_K=333.15,
            pressure_Pa=101325,
            composition={
                "d_allulose": 0.50,
                "water": 0.45,
                "melanoidin": 0.03,
                "hmf": 0.01,
                "furfural": 0.01
            },
            phase="liquid",
            bulk_density_kg_m3=1050.0
        )
    
    def test_default_configuration(self):
        """Test GAC column design with default configuration."""
        # Test with default configuration
        result = design_gac_column(self.test_stream)
        
        # Verify the result structure
        self.assertIn('output_stream', result)
        self.assertIn('waste_stream', result)
        self.assertIn('equipment_specs', result)
        self.assertIn('warnings', result)
        
        # Verify equipment specifications
        specs = result['equipment_specs']
        self.assertEqual(specs['type'], 'Granular Activated Carbon (GAC) Column')
        self.assertEqual(specs['function'], 'Color Removal')
        self.assertEqual(specs['cycle_time_h'], 24.0)  # Default value
        self.assertEqual(specs['target_removal_efficiency'], 0.95)  # Default value
        
        # Verify physical dimensions are reasonable
        self.assertGreater(specs['column_diameter_m'], 0)
        self.assertGreater(specs['bed_height_m'], 0)
        self.assertGreater(specs['bed_volume_m3'], 0)
        self.assertGreater(specs['gac_mass_kg'], 0)
        
        # Verify mass balance
        self.assertEqual(result['output_stream'].mass_flow_kg_s, self.test_stream.mass_flow_kg_s)
        self.assertGreater(result['waste_stream'].mass_flow_kg_s, 0)
        
        # Verify color components are identified
        self.assertIn('melanoidin', specs['color_components'])
        self.assertIn('hmf', specs['color_components'])
        self.assertIn('furfural', specs['color_components'])
        
        # Verify BDST parameters
        self.assertIn('bdst_bed_height_m', specs)
        self.assertIn('t_intercept_h', specs)
        self.assertIn('C0_mg_L', specs)
        self.assertIn('CB_mg_L', specs)
        
        print("✓ Default configuration test passed!")
    
    def test_custom_configuration(self):
        """Test GAC column design with custom configuration."""
        # Create a test stream with color components
        test_stream = Stream(
            stream_id="d_allulose_feed",
            location="pretreatment_outlet",
            mass_flow_kg_s=5.0,  # kg/s
            temperature_K=323.15,  # 50°C
            pressure_Pa=101325,
            composition={
                "d_allulose": 0.60,  # 60% D-Allulose
                "water": 0.35,       # 35% water
                "melanoidin": 0.04,  # 4% melanoidin (color)
                "hmf": 0.005,        # 0.5% HMF (color)
                "furfural": 0.005    # 0.5% furfural (color)
            },
            phase="liquid",
            bulk_density_kg_m3=1050.0  # kg/m³
        )
        
        # Create custom configuration
        custom_config = GACConfig(
            cycle_time_h=48.0,  # 48 hours
            target_removal_efficiency=0.90,  # 90% removal
            ld_ratio=4.0,
            superficial_velocity_m_s=0.003,  # Higher velocity
            q_max_mg_g=50.0,  # Higher capacity
            k_r_L_mg_h=8.0  # Higher rate constant
        )
        
        # Test with custom configuration
        result = design_gac_column(test_stream, custom_config)
        
        # Verify the custom values are used
        specs = result['equipment_specs']
        self.assertEqual(specs['cycle_time_h'], 48.0)
        self.assertEqual(specs['target_removal_efficiency'], 0.90)
        self.assertEqual(specs['superficial_velocity_m_s'], 0.003)
        self.assertEqual(specs['q_max_mg_g'], 50.0)
        self.assertEqual(specs['k_r_L_mg_h'], 8.0)
        
        # Verify mass balance with custom removal efficiency
        output_composition = result['output_stream'].composition
        waste_composition = result['waste_stream'].composition
        
        for component in ['melanoidin', 'hmf', 'furfural']:
            if component in test_stream.composition:
                # Output should have less of each color component
                self.assertLess(output_composition[component], test_stream.composition[component])
                # Waste should have the removed portion
                self.assertGreater(waste_composition[component], 0)
        
        print("✓ Custom configuration test passed!")
    
    def test_mass_balance_conservation(self):
        """Test that mass is conserved in the process."""
        result = design_gac_column(self.test_stream)
        
        # Total mass flow should be conserved
        self.assertAlmostEqual(
            result['output_stream'].mass_flow_kg_s, 
            self.test_stream.mass_flow_kg_s, 
            places=6
        )
        
        # Check mass balance for each component
        for component, inlet_fraction in self.test_stream.composition.items():
            inlet_mass_flow = self.test_stream.mass_flow_kg_s * inlet_fraction
            
            # Get outlet and waste fractions
            outlet_fraction = result['output_stream'].composition.get(component, 0)
            waste_fraction = result['waste_stream'].composition.get(component, 0)
            
            # Calculate outlet and waste mass flows
            outlet_mass_flow = result['output_stream'].mass_flow_kg_s * outlet_fraction
            waste_mass_flow = result['waste_stream'].mass_flow_kg_s * waste_fraction
            
            # Check mass balance for this component
            # For color components, some mass should be in waste
            if component in ['melanoidin', 'hmf', 'furfural']:
                # Color components should have some waste
                self.assertGreater(waste_mass_flow, 0)
                # Outlet should have less than inlet
                self.assertLess(outlet_mass_flow, inlet_mass_flow)
                
                # For color components, check that the correct amount was removed
                expected_removed = inlet_mass_flow * 0.95  # 95% removal
                self.assertAlmostEqual(waste_mass_flow, expected_removed, places=4)
            else:
                # Non-color components should have no waste
                self.assertEqual(waste_mass_flow, 0)
                # Outlet should equal inlet
                self.assertAlmostEqual(outlet_mass_flow, inlet_mass_flow, places=6)
        
        print("✓ Mass balance conservation test passed!")
    
    def test_bdst_model(self):
        """Test the BDST model calculations."""
        result = design_gac_column(self.test_stream)
        specs = result['equipment_specs']
        
        # Verify BDST parameters are reasonable
        self.assertGreater(specs['bdst_bed_height_m'], 0)
        self.assertGreaterEqual(specs['t_intercept_h'], 0)  # Should be non-negative
        self.assertGreater(specs['C0_mg_L'], 0)  # Inlet concentration should be positive
        self.assertGreater(specs['CB_mg_L'], 0)  # Breakpoint concentration should be positive
        self.assertLess(specs['CB_mg_L'], specs['C0_mg_L'])  # Breakpoint should be less than inlet
        
        # Verify the relationship between C0 and CB matches the removal efficiency
        expected_CB = specs['C0_mg_L'] * (1 - specs['target_removal_efficiency'])
        self.assertAlmostEqual(specs['CB_mg_L'], expected_CB, places=6)
        
        print("✓ BDST model test passed!")
    
    def test_error_handling(self):
        """Test error handling for invalid inputs."""
        # Test with negative mass flow rate
        with self.assertRaises(ValueError):
            invalid_stream = Stream(
                stream_id="invalid",
                location="test",
                mass_flow_kg_s=-1.0,  # Invalid negative flow
                temperature_K=333.15,
                pressure_Pa=101325,
                composition={"water": 1.0},
                phase="liquid",
                bulk_density_kg_m3=1000.0
            )
            design_gac_column(invalid_stream)
        
        # Test with temperature below freezing
        with self.assertRaises(ValueError):
            invalid_stream = Stream(
                stream_id="invalid",
                location="test",
                mass_flow_kg_s=10.0,
                temperature_K=273.15 - 10,  # Below freezing
                pressure_Pa=101325,
                composition={"water": 1.0},
                phase="liquid",
                bulk_density_kg_m3=1000.0
            )
            design_gac_column(invalid_stream)
        
        print("✓ Error handling test passed!")


def run_tests():
    """Run all tests and print results."""
    print("Running GAC Column Model Tests")
    print("=" * 50)
    
    # Create test suite
    suite = unittest.TestLoader().loadTestsFromTestCase(TestGACModel)
    
    # Run tests with detailed output
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    # Print summary
    print("\n" + "=" * 50)
    if result.wasSuccessful():
        print("✅ All tests passed successfully!")
    else:
        print(f"❌ {len(result.failures)} test(s) failed, {len(result.errors)} error(s)")
        for test, error in result.failures + result.errors:
            print(f"   - {test}: {error}")
    
    return result.wasSuccessful()


if __name__ == "__main__":
    success = run_tests()
    sys.exit(0 if success else 1)