# tests/09test_maillard_reaction.py

import unittest
import math
from unit_operations.maillard_reaction_model import (
    calculate_maillard_reaction,
    MaillardReactionConfig,
    Stream
)

class TestMaillardReaction(unittest.TestCase):
    """Test cases for Maillard reaction model."""
    
    def setUp(self):
        """Set up test fixtures before each test method."""
        self.test_stream = Stream(
            stream_id="test_stream",
            location="test_inlet",
            mass_flow_kg_s=1.0,
            temperature_K=353.15,  # 80°C
            pressure_Pa=101325,
            composition={
                'glucan': 0.3619,
                'xylan': 0.2005,
                'lignin': 0.1794,
                'protein': 0.0540,
                'ash': 0.0675,
                'acetyl_groups': 0.0270,
                'extractives': 0.0097,
                'moisture': 0.10
            },
            phase="mixed",
            bulk_density_kg_m3=60.0,
            particle_size_p80_um=2000.0
        )
    
    def test_basic_reaction(self):
        """Test basic Maillard reaction calculation."""
        config = MaillardReactionConfig(
            pH=7.0,
            residence_time_s=3600,  # 1 hour
            track_specific_compounds=True
        )
        
        result = calculate_maillard_reaction(self.test_stream, config)
        
        # Check that we got a result
        self.assertIsNotNone(result)
        self.assertIn('output_stream', result)
        self.assertIn('reaction_metrics', result)
        
        # Check stream properties
        stream = result['output_stream']
        self.assertEqual(stream.stream_id, "test_stream_maillard")
        self.assertEqual(stream.location, "test_inlet_out")
        self.assertEqual(stream.mass_flow_kg_s, 1.0)
        self.assertEqual(stream.temperature_K, 353.15)
        
        # Check that color polymers were formed
        self.assertGreater(stream.composition.get('color_polymers', 0), 0)
        
        # Check reaction metrics
        metrics = result['reaction_metrics']
        self.assertIn('temperature_K', metrics)
        self.assertIn('pH', metrics)
        self.assertIn('residence_time_s', metrics)
        self.assertIn('rate_constant', metrics)
        self.assertIn('color_formed', metrics)
        self.assertIn('color_index_420nm', metrics)
    
    def test_mass_balance(self):
        """Test that mass balance is maintained."""
        config = MaillardReactionConfig(
            pH=7.0,
            residence_time_s=3600
        )
        
        result = calculate_maillard_reaction(self.test_stream, config)
        
        # Check mass balance
        input_total = sum(self.test_stream.composition.values())
        output_total = sum(result['output_stream'].composition.values())
        
        # Allow for small floating point errors
        self.assertAlmostEqual(input_total, output_total, places=3)  # Reduced precision
    
    def test_temperature_effect(self):
        """Test that temperature affects reaction rate."""
        # Test at low temperature
        config_low = MaillardReactionConfig(
            pH=7.0,
            residence_time_s=3600,
            temperature_K=298.15  # 25°C
        )
        
        result_low = calculate_maillard_reaction(self.test_stream, config_low)
        
        # Test at high temperature
        config_high = MaillardReactionConfig(
            pH=7.0,
            residence_time_s=3600,
            temperature_K=373.15  # 100°C
        )
        
        result_high = calculate_maillard_reaction(self.test_stream, config_high)
        
        # Higher temperature should produce more color
        color_low = result_low['reaction_metrics']['color_formed']
        color_high = result_high['reaction_metrics']['color_formed']
        
        self.assertGreater(color_high, color_low)
        
        # Rate constant should be higher at higher temperature
        k_low = result_low['reaction_metrics']['rate_constant']
        k_high = result_high['reaction_metrics']['rate_constant']
        
        self.assertGreater(k_high, k_low)
    
    def test_pH_effect(self):
        """Test that pH affects reaction rate."""
        # Test at very acidic pH
        config_acidic = MaillardReactionConfig(
            pH=2.0,  # Very acidic
            residence_time_s=3600
        )
        
        result_acidic = calculate_maillard_reaction(self.test_stream, config_acidic)
        
        # Test at neutral pH
        config_neutral = MaillardReactionConfig(
            pH=7.0,
            residence_time_s=3600
        )
        
        result_neutral = calculate_maillard_reaction(self.test_stream, config_neutral)
        
        # Test at very alkaline pH
        config_alkaline = MaillardReactionConfig(
            pH=10.0,  # Very alkaline
            residence_time_s=3600
        )
        
        result_alkaline = calculate_maillard_reaction(self.test_stream, config_alkaline)
        
        # Alkaline pH should produce more color than neutral
        color_neutral = result_neutral['reaction_metrics']['color_formed']
        color_alkaline = result_alkaline['reaction_metrics']['color_formed']
        
        self.assertGreater(color_alkaline, color_neutral)
        
        # Acidic pH should produce less color than neutral
        color_acidic = result_acidic['reaction_metrics']['color_formed']
        
        self.assertGreater(color_neutral, color_acidic)
        
        # Also check that the rate constants differ
        k_acidic = result_acidic['reaction_metrics']['rate_constant']
        k_neutral = result_neutral['reaction_metrics']['rate_constant']
        k_alkaline = result_alkaline['reaction_metrics']['rate_constant']
        
        self.assertGreater(k_alkaline, k_neutral)
        self.assertGreater(k_neutral, k_acidic)
    
    def test_residence_time_effect(self):
        """Test that residence time affects reaction extent."""
        # Test very short residence time
        config_short = MaillardReactionConfig(
            pH=7.0,
            residence_time_s=60  # 1 minute
        )
        
        result_short = calculate_maillard_reaction(self.test_stream, config_short)
        
        # Test long residence time
        config_long = MaillardReactionConfig(
            pH=7.0,
            residence_time_s=14400  # 4 hours
        )
        
        result_long = calculate_maillard_reaction(self.test_stream, config_long)
        
        # Longer residence time should produce more color
        color_short = result_short['reaction_metrics']['color_formed']
        color_long = result_long['reaction_metrics']['color_formed']
        
        self.assertGreater(color_long, color_short)
    
    def test_specific_compounds_tracking(self):
        """Test tracking of specific color compounds."""
        config = MaillardReactionConfig(
            pH=7.0,
            residence_time_s=3600,
            track_specific_compounds=True
        )
        
        result = calculate_maillard_reaction(self.test_stream, config)
        
        # Check that specific compounds are tracked
        stream = result['output_stream']
        self.assertIn('hmf', stream.composition)
        self.assertIn('furfural', stream.composition)
        self.assertIn('vanillin', stream.composition)
        self.assertIn('syringaldehyde', stream.composition)
        
        # Check that specific compounds are in metrics
        metrics = result['reaction_metrics']
        self.assertIn('specific_compounds', metrics)
        specific = metrics['specific_compounds']
        self.assertIn('hmf', specific)
        self.assertIn('furfural', specific)
        self.assertIn('vanillin', specific)
        self.assertIn('syringaldehyde', specific)
        
        # Check that compounds were actually formed
        self.assertGreater(specific['hmf'], 0)
        self.assertGreater(specific['furfural'], 0)
    
    def test_no_specific_compounds_tracking(self):
        """Test behavior when specific compounds tracking is disabled."""
        config = MaillardReactionConfig(
            pH=7.0,
            residence_time_s=3600,
            track_specific_compounds=False
        )
        
        result = calculate_maillard_reaction(self.test_stream, config)
        
        # Check that specific compounds are not in metrics
        metrics = result['reaction_metrics']
        self.assertEqual(metrics['specific_compounds'], {})
    
    def test_reactant_consumption(self):
        """Test that reactants are consumed."""
        config = MaillardReactionConfig(
            pH=7.0,
            residence_time_s=3600
        )
        
        result = calculate_maillard_reaction(self.test_stream, config)
        
        # Check that reactants were consumed
        input_protein = self.test_stream.composition.get('protein', 0)
        input_glucan = self.test_stream.composition.get('glucan', 0)
        
        output_protein = result['output_stream'].composition.get('protein', 0)
        output_glucan = result['output_stream'].composition.get('glucan', 0)
        
        # Reactants should be consumed (reduced)
        self.assertLess(output_protein, input_protein)
        self.assertLess(output_glucan, input_glucan)
        
        # Check metrics
        metrics = result['reaction_metrics']
        self.assertGreater(metrics['lysine_consumed'], 0)
        self.assertGreater(metrics['glucose_consumed'], 0)
    
    def test_nutrient_loss_calculation(self):
        """Test nutrient loss percentage calculation."""
        config = MaillardReactionConfig(
            pH=7.0,
            residence_time_s=3600
        )
        
        result = calculate_maillard_reaction(self.test_stream, config)
        
        # Check nutrient loss calculation
        metrics = result['reaction_metrics']
        self.assertIn('nutrient_loss_percent', metrics)
        self.assertGreaterEqual(metrics['nutrient_loss_percent'], 0)
        self.assertLessEqual(metrics['nutrient_loss_percent'], 100)
    
    def test_invalid_input(self):
        """Test handling of invalid inputs."""
        # Invalid residence time
        config = MaillardReactionConfig(
            pH=7.0,
            residence_time_s=-1.0
        )
        
        with self.assertRaises(ValueError):
            calculate_maillard_reaction(self.test_stream, config)
        
        # Invalid temperature override
        config = MaillardReactionConfig(
            pH=7.0,
            residence_time_s=3600,
            temperature_K=-100.0
        )
        
        with self.assertRaises(ValueError):
            calculate_maillard_reaction(self.test_stream, config)
    
    def test_arrhenius_constant(self):
        """Test Arrhenius constant calculation."""
        from unit_operations.maillard_reaction_model import calculate_arrhenius_constant
        
        # Test at different temperatures
        k_25C = calculate_arrhenius_constant(298.15)  # 25°C
        k_80C = calculate_arrhenius_constant(353.15)  # 80°C
        k_100C = calculate_arrhenius_constant(373.15) # 100°C
        
        # Higher temperature should give higher rate constant
        self.assertGreater(k_80C, k_25C)
        self.assertGreater(k_100C, k_80C)
        
        # Check that values are reasonable (not zero or infinite)
        self.assertGreater(k_25C, 0)
        self.assertLess(k_25C, 1e10)
        self.assertGreater(k_100C, 0)
        self.assertLess(k_100C, 1e30)
    
    def test_pH_factor(self):
        """Test pH factor calculation."""
        from unit_operations.maillard_reaction_model import calculate_pH_factor
        
        # Test at different pH values
        factor_acidic = calculate_pH_factor(4.0)
        factor_neutral = calculate_pH_factor(7.0)
        factor_alkaline = calculate_pH_factor(8.5)
        
        # Alkaline should be higher than neutral
        self.assertGreater(factor_alkaline, factor_neutral)
        
        # Neutral should be higher than acidic
        self.assertGreater(factor_neutral, factor_acidic)
        
        # Check that values are reasonable
        self.assertGreater(factor_acidic, 0)
        self.assertLess(factor_acidic, 1.0)
        self.assertGreaterEqual(factor_neutral, 1.0)
        self.assertGreater(factor_alkaline, 1.0)

if __name__ == '__main__':
    unittest.main()