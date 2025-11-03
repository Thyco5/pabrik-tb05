# tests/11test_mechanical_design.py
"""
Tests for mechanical design module
"""

import unittest
from unit_operations.mechanical_design import (
    design_mechanical_components,
    VesselDimensions,
    SupportConfig,
    select_support_type,
    design_leg_supports,
    design_skirt_support,
    design_nozzle_schedule  # Add this import
)
from process_blocks.stream import Stream

class TestMechanicalDesign(unittest.TestCase):
    """Test cases for mechanical design model."""
    
    def test_support_type_selection(self):
        """Test support type selection logic."""
        # Test small vessel - should select leg supports
        # Fixed: Reduced diameter to ensure volume < 3.8 m³
        small_vessel = VesselDimensions(
            diameter_m=1.0,  # Reduced from 2.0 to 1.0
            height_m=3.0,    # Reduced from 5.0 to 3.0
            wall_thickness_m=0.01,
            top_head_thickness_m=0.012,
            bottom_thickness_m=0.015,
            operating_weight_kg=5000,
            design_pressure_Pa=200000,
            material_allowable_stress_Pa=115e6,
            joint_efficiency=0.85
        )
        
        result = select_support_type(small_vessel)
        self.assertEqual(result['support_type'], "Leg Supports")
        
        # Test large vessel - should select skirt support
        large_vessel = VesselDimensions(
            diameter_m=4.0,
            height_m=14.0,
            wall_thickness_m=0.025,
            top_head_thickness_m=0.030,
            bottom_thickness_m=0.035,
            operating_weight_kg=150000,
            design_pressure_Pa=200000,
            material_allowable_stress_Pa=115e6,
            joint_efficiency=0.85
        )
        
        result = select_support_type(large_vessel)
        self.assertEqual(result['support_type'], "Skirt Support")
    
    def test_leg_support_design(self):
        """Test leg support design calculations."""
        # Create test vessel
        vessel = VesselDimensions(
            diameter_m=1.0,
            height_m=3.0,
            wall_thickness_m=0.01,
            top_head_thickness_m=0.012,
            bottom_thickness_m=0.015,
            operating_weight_kg=5000,
            design_pressure_Pa=200000,
            material_allowable_stress_Pa=115e6,
            joint_efficiency=0.85
        )
        
        # Design leg supports
        result = design_leg_supports(vessel)
        
        # Check results
        self.assertEqual(result['support_type'], 'Leg Supports')
        self.assertGreater(result['required_leg_area_m2'], 0)
        self.assertGreater(result['max_axial_load_N'], 0)
    
    def test_skirt_support_design(self):
        """Test skirt support design calculations."""
        # Create test vessel
        vessel = VesselDimensions(
            diameter_m=4.0,
            height_m=14.0,
            wall_thickness_m=0.025,
            top_head_thickness_m=0.030,
            bottom_thickness_m=0.035,
            operating_weight_kg=150000,
            design_pressure_Pa=200000,
            material_allowable_stress_Pa=115e6,
            joint_efficiency=0.85
        )
        
        # Create support config
        config = SupportConfig()
        
        # Design skirt support
        result = design_skirt_support(vessel, config)
        
        # Check results
        self.assertEqual(result['support_type'], 'Skirt Support')
        self.assertEqual(result['skirt_height_m'], 2.0)  # Should be our fixed value
        self.assertGreater(result['skirt_thickness_m'], 0)
        self.assertGreater(result['anchor_bolts']['num_bolts'], 0)
    
    def test_nozzle_design(self):
        """Test nozzle design calculations."""
        # Create test vessel
        vessel = VesselDimensions(
            diameter_m=4.0,
            height_m=14.0,
            wall_thickness_m=0.025,
            top_head_thickness_m=0.030,
            bottom_thickness_m=0.035,
            operating_weight_kg=150000,
            design_pressure_Pa=200000,
            material_allowable_stress_Pa=115e6,
            joint_efficiency=0.85
        )
        
        # Design nozzles
        result = design_nozzle_schedule(vessel, 0.01, 0.05)
        
        # Check results
        self.assertIn('manway', result)
        self.assertIn('liquid_inlet', result)
        self.assertIn('liquid_outlet', result)
        self.assertIn('air_inlet', result)
        self.assertIn('gas_outlet', result)
        self.assertIn('pressure_relief', result)
        
        # Check that inlet sizes are based on flow rates
        self.assertGreater(result['liquid_inlet']['size_mm'], 0)
        self.assertGreater(result['air_inlet']['size_mm'], 0)
    
    def test_complete_design(self):
        """Test complete mechanical design process."""
        # Create test vessel
        vessel = VesselDimensions(
            diameter_m=4.0,
            height_m=14.0,
            wall_thickness_m=0.025,
            top_head_thickness_m=0.030,
            bottom_thickness_m=0.035,
            operating_weight_kg=150000,
            design_pressure_Pa=200000,
            material_allowable_stress_Pa=115e6,
            joint_efficiency=0.85
        )
        
        # Create support config
        config = SupportConfig()
        
        # Design complete mechanical system
        result = design_mechanical_components(vessel, 0.01, 0.05, config)
        
        # Check results
        self.assertIn('support_selection', result)
        self.assertIn('support_design', result)
        self.assertIn('nozzle_schedule', result)
        self.assertIn('lug_stresses', result)
        self.assertIn('vessel_dimensions', result)
        
        # Check integration
        self.assertEqual(result['support_selection']['support_type'], 
                        result['support_design']['support_type'])

if __name__ == '__main__':
    unittest.main()