# tests/08test_corn_stover.py

import unittest
import math
from unit_operations.corn_stover_model import (
    generate_corn_stover_stream,
    CornStoverConfig,
    Stream
)

class TestCornStover(unittest.TestCase):
    """Test cases for corn stover model."""
    
    def setUp(self):
        """Set up test fixtures before each test method."""
        self.test_config = CornStoverConfig(
            mass_flow_kg_s=1.0,
            moisture_content_percent=10.0,
            temperature_K=298.15,
            pressure_Pa=101325,
            particle_size_p80_um=2000.0
        )
    
    def test_basic_generation(self):
        """Test basic corn stover stream generation."""
        result = generate_corn_stover_stream(self.test_config)
        
        # Check that we got a result
        self.assertIsNotNone(result)
        self.assertIn('output_stream', result)
        self.assertIn('corn_stover_specs', result)
        
        # Check stream properties
        stream = result['output_stream']
        self.assertEqual(stream.stream_id, "corn_stover_input")
        self.assertEqual(stream.location, "plant_input")
        self.assertEqual(stream.mass_flow_kg_s, 1.0)
        self.assertEqual(stream.temperature_K, 298.15)
        self.assertEqual(stream.pressure_Pa, 101325)
        self.assertEqual(stream.phase, "mixed")
        self.assertEqual(stream.bulk_density_kg_m3, 60.0)
        self.assertEqual(stream.particle_size_p80_um, 2000.0)
    
    def test_mass_balance(self):
        """Test that mass balance is maintained."""
        result = generate_corn_stover_stream(self.test_config)
        stream = result['output_stream']
        
        # Check that composition sums to 1.0
        total_composition = sum(stream.composition.values())
        self.assertAlmostEqual(total_composition, 1.0, places=4)
        
        # Check that moisture content is correct
        self.assertAlmostEqual(stream.composition['moisture'], 0.10, places=4)
        
        # Check that dry mass flow is correct
        specs = result['corn_stover_specs']
        expected_dry_mass = 1.0 * (1 - 0.10)  # 90% of total
        self.assertAlmostEqual(specs['dry_mass_flow_kg_s'], expected_dry_mass, places=4)
        
        # Check that moisture mass flow is correct
        expected_moisture_mass = 1.0 * 0.10  # 10% of total
        self.assertAlmostEqual(specs['moisture_mass_flow_kg_s'], expected_moisture_mass, places=4)
    
    def test_composition_values(self):
        """Test that composition values are correct."""
        result = generate_corn_stover_stream(self.test_config)
        specs = result['corn_stover_specs']
        
        # Check dry basis composition
        dry_comp = specs['dry_basis_composition']
        self.assertAlmostEqual(dry_comp['glucan'], 0.4021, places=4)
        self.assertAlmostEqual(dry_comp['xylan'], 0.2228, places=4)
        self.assertAlmostEqual(dry_comp['lignin'], 0.1993, places=4)
        self.assertAlmostEqual(dry_comp['protein'], 0.0600, places=4)
        self.assertAlmostEqual(dry_comp['ash'], 0.0750, places=4)
        self.assertAlmostEqual(dry_comp['acetyl_groups'], 0.0300, places=4)
        self.assertAlmostEqual(dry_comp['extractives'], 0.0108, places=4)
        
        # Check that dry basis composition sums to 1.0
        total_dry = sum(dry_comp.values())
        self.assertAlmostEqual(total_dry, 1.0, delta=0.001)
        
        # Check ash composition (normalized to sum to 1.0)
        ash_comp = specs['ash_composition']
        # Since we normalize, the values might be slightly different
        # Use assertAlmostEqual with a delta tolerance
        self.assertAlmostEqual(ash_comp['Si'], 0.453, delta=0.001)
        self.assertAlmostEqual(ash_comp['K'], 0.239, delta=0.001)
        self.assertAlmostEqual(ash_comp['Ca'], 0.135, delta=0.001)
        self.assertAlmostEqual(ash_comp['Mg'], 0.031, delta=0.001)
        self.assertAlmostEqual(ash_comp['P'], 0.027, delta=0.001)
        self.assertAlmostEqual(ash_comp['S'], 0.012, delta=0.001)
        self.assertAlmostEqual(ash_comp['Other'], 0.104, delta=0.001)
        
        # Check that ash composition sums to 1.0 (after normalization)
        total_ash = sum(ash_comp.values())
        self.assertAlmostEqual(total_ash, 1.0, delta=0.001)
        
        # Check amino acid profile
        aa_profile = specs['amino_acid_profile']
        self.assertAlmostEqual(aa_profile['glutamic_acid'], 0.1665, places=4)
        self.assertAlmostEqual(aa_profile['alanine'], 0.1344, places=4)
        self.assertAlmostEqual(aa_profile['aspartic_acid'], 0.1044, places=4)
        self.assertAlmostEqual(aa_profile['lysine'], 0.0534, places=4)
        
        # Check that amino acid profile sums to 1.0
        total_aa = sum(aa_profile.values())
        self.assertAlmostEqual(total_aa, 1.0, delta=0.001)
    
    def test_degradation_products(self):
        """Test that degradation products are correctly defined."""
        result = generate_corn_stover_stream(self.test_config)
        specs = result['corn_stover_specs']
        
        # Check lignin degradation products
        lignin_products = specs['lignin_degradation_products']
        self.assertAlmostEqual(lignin_products['p_coumaric_acid'], 20.0, places=1)
        self.assertAlmostEqual(lignin_products['ferulic_acid'], 8.0, places=1)
        self.assertAlmostEqual(lignin_products['vanillin'], 0.5, places=1)
        self.assertAlmostEqual(lignin_products['syringaldehyde'], 0.5, places=1)
        self.assertAlmostEqual(lignin_products['other_organics'], 1.0, places=1)
        
        # Check carbohydrate degradation products
        carb_products = specs['carbohydrate_degradation_products']
        self.assertAlmostEqual(carb_products['acetic_acid'], 40.4, places=1)
        self.assertAlmostEqual(carb_products['lactic_acid'], 2.0, places=1)
        self.assertAlmostEqual(carb_products['saccharinic_acids'], 3.0, places=1)
        self.assertAlmostEqual(carb_products['furfural_hmf'], 0.1, places=1)
    
    def test_different_moisture_content(self):
        """Test with different moisture content."""
        # Test with 5% moisture
        config_5_percent = CornStoverConfig(
            mass_flow_kg_s=1.0,
            moisture_content_percent=5.0,
            temperature_K=298.15,
            pressure_Pa=101325,
            particle_size_p80_um=2000.0
        )
        
        result = generate_corn_stover_stream(config_5_percent)
        stream = result['output_stream']
        specs = result['corn_stover_specs']
        
        # Check moisture content
        self.assertAlmostEqual(stream.composition['moisture'], 0.05, places=4)
        
        # Check dry and moisture mass flows
        self.assertAlmostEqual(specs['dry_mass_flow_kg_s'], 0.95, places=4)
        self.assertAlmostEqual(specs['moisture_mass_flow_kg_s'], 0.05, places=4)
        
        # Test with 20% moisture
        config_20_percent = CornStoverConfig(
            mass_flow_kg_s=1.0,
            moisture_content_percent=20.0,
            temperature_K=298.15,
            pressure_Pa=101325,
            particle_size_p80_um=2000.0
        )
        
        result = generate_corn_stover_stream(config_20_percent)
        stream = result['output_stream']
        specs = result['corn_stover_specs']
        
        # Check moisture content
        self.assertAlmostEqual(stream.composition['moisture'], 0.20, places=4)
        
        # Check dry and moisture mass flows
        self.assertAlmostEqual(specs['dry_mass_flow_kg_s'], 0.80, places=4)
        self.assertAlmostEqual(specs['moisture_mass_flow_kg_s'], 0.20, places=4)
    
    def test_different_mass_flow(self):
        """Test with different mass flow rates."""
        # Test with 2.5 kg/s
        config_2_5 = CornStoverConfig(
            mass_flow_kg_s=2.5,
            moisture_content_percent=10.0,
            temperature_K=298.15,
            pressure_Pa=101325,
            particle_size_p80_um=2000.0
        )
        
        result = generate_corn_stover_stream(config_2_5)
        stream = result['output_stream']
        specs = result['corn_stover_specs']
        
        # Check mass flow
        self.assertEqual(stream.mass_flow_kg_s, 2.5)
        
        # Check dry and moisture mass flows
        self.assertAlmostEqual(specs['dry_mass_flow_kg_s'], 2.25, places=4)
        self.assertAlmostEqual(specs['moisture_mass_flow_kg_s'], 0.25, places=4)
    
    def test_default_values(self):
        """Test that default values are used when not specified."""
        # Test with None values to use defaults
        config_defaults = CornStoverConfig(
            mass_flow_kg_s=1.0,
            moisture_content_percent=None,  # Should use default 10%
            temperature_K=298.15,
            pressure_Pa=101325,
            particle_size_p80_um=None  # Should use default 2000
        )
        
        result = generate_corn_stover_stream(config_defaults)
        stream = result['output_stream']
        specs = result['corn_stover_specs']
        
        # Check that defaults were used
        self.assertEqual(stream.particle_size_p80_um, 2000.0)
        self.assertEqual(specs['moisture_content_percent'], 10.0)
        self.assertAlmostEqual(stream.composition['moisture'], 0.10, places=4)
    
    def test_feedstock_type(self):
        """Test feedstock type specification."""
        config_with_type = CornStoverConfig(
            mass_flow_kg_s=1.0,
            feedstock_type="default_corn_stover"
        )
        
        result = generate_corn_stover_stream(config_with_type)
        specs = result['corn_stover_specs']
        
        # Check that feedstock type is recorded
        self.assertEqual(specs['feedstock_type'], "default_corn_stover")
    
    def test_invalid_input(self):
        """Test handling of invalid inputs."""
        # Invalid mass flow
        invalid_config = CornStoverConfig(
            mass_flow_kg_s=-1.0,
            moisture_content_percent=10.0,
            temperature_K=298.15,
            pressure_Pa=101325,
            particle_size_p80_um=2000.0
        )
        
        with self.assertRaises(ValueError):
            generate_corn_stover_stream(invalid_config)
        
        # Invalid moisture content
        invalid_config = CornStoverConfig(
            mass_flow_kg_s=1.0,
            moisture_content_percent=110.0,  # > 100%
            temperature_K=298.15,
            pressure_Pa=101325,
            particle_size_p80_um=2000.0
        )
        
        with self.assertRaises(ValueError):
            generate_corn_stover_stream(invalid_config)
        
        # Invalid temperature
        invalid_config = CornStoverConfig(
            mass_flow_kg_s=1.0,
            moisture_content_percent=10.0,
            temperature_K=-10.0,  # Negative temperature
            pressure_Pa=101325,
            particle_size_p80_um=2000.0
        )
        
        with self.assertRaises(ValueError):
            generate_corn_stover_stream(invalid_config)
        
        # Invalid pressure
        invalid_config = CornStoverConfig(
            mass_flow_kg_s=1.0,
            moisture_content_percent=10.0,
            temperature_K=298.15,
            pressure_Pa=-101325,  # Negative pressure
            particle_size_p80_um=2000.0
        )
        
        with self.assertRaises(ValueError):
            generate_corn_stover_stream(invalid_config)
        
        # Invalid particle size
        invalid_config = CornStoverConfig(
            mass_flow_kg_s=1.0,
            moisture_content_percent=10.0,
            temperature_K=298.15,
            pressure_Pa=101325,
            particle_size_p80_um=-2000.0  # Negative particle size
        )
        
        with self.assertRaises(ValueError):
            generate_corn_stover_stream(invalid_config)
        
        # Invalid feedstock type
        invalid_config = CornStoverConfig(
            mass_flow_kg_s=1.0,
            feedstock_type="nonexistent_feedstock"
        )
        
        with self.assertRaises(ValueError):
            generate_corn_stover_stream(invalid_config)

if __name__ == '__main__':
    unittest.main()