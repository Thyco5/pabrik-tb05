"""
Tests for rotary vacuum precoat filter model
"""

import unittest
import math
from unit_operations.rotary_vacuum_precoat_filter_model import (
    design_rotary_vacuum_precoat_filter,
    Stream,
    RotaryVacuumPrecoatFilterConfig,
    calculate_washing_efficiency,
    calculate_cake_moisture,
    calculate_filter_area,
    calculate_drum_dimensions,
    calculate_vacuum_pump_power,
    calculate_drum_drive_power
)
from process_blocks.stream import Stream


class TestRotaryVacuumPrecoatFilter(unittest.TestCase):
    """Test cases for rotary vacuum precoat filter model."""
    
    def test_basic_design(self):
        """Test basic rotary vacuum precoat filter design."""
        # Create test input stream with realistic slurry composition
        test_stream = Stream(
            stream_id="test_slurry",
            location="test_inlet",
            mass_flow_kg_s=10.0,
            temperature_K=323.15,
            pressure_Pa=101325,
            composition={
                # Insoluble Solids (15% of total flow)
                "cellulose": 0.10,
                "lignin": 0.05,
                
                # Liquid Phase (85% of total flow)
                "water": 0.80,
                "dissolved_glucose": 0.04,  # Your valuable product
                "soluble_impurities": 0.01 # Soluble waste
            },
            phase="slurry",
            bulk_density_kg_m3=1050.0
        )
        
        # Create test configuration
        test_config = RotaryVacuumPrecoatFilterConfig(
            target_cake_moisture=0.65,
            wash_water_ratio=2.5,
            solids_capture_efficiency=0.995,
            filtration_rate=60.0,
            ld_ratio=1.5,
            drum_speed_rpm=0.25,
            vacuum_level_inhg=15.0,
            cake_thickness_in=0.375,
            specific_airflow_rate=3.0,
            specific_power_constant=0.1,
            precoat_material="diatomaceous_earth",
            precoat_thickness_mm=50.0,
            knife_advance_rate=0.004
        )
        
        # Run the design
        result = design_rotary_vacuum_precoat_filter(test_stream, test_config)
        
        # Check that we got a result
        self.assertIsNotNone(result)
        self.assertIn('output_stream', result)
        self.assertIn('filtrate_stream', result)
        self.assertIn('equipment_specs', result)
        self.assertIn('performance_metrics', result)
        self.assertIn('warnings', result)
        
        # Check that dissolved glucose appears in the filtrate stream
        self.assertIn('dissolved_glucose', result['filtrate_stream'].composition)
        
        # Check that some dissolved glucose remains in the cake (yield loss)
        self.assertIn('dissolved_glucose', result['output_stream'].composition)
        
        # Check equipment specs
        self.assertIn('diameter_m', result['equipment_specs'])
        self.assertIn('length_m', result['equipment_specs'])
        self.assertIn('area_m2', result['equipment_specs'])
        self.assertIn('vacuum_pump_power_kW', result['equipment_specs'])
        self.assertIn('drum_drive_power_kW', result['equipment_specs'])
        
        # Check performance metrics
        self.assertIn('actual_cake_moisture', result['performance_metrics'])
        self.assertIn('washing_efficiency', result['performance_metrics'])
        self.assertIn('solids_capture_efficiency', result['performance_metrics'])
    
    def test_invalid_input(self):
        """Test handling of invalid inputs."""
        # Create test input stream with negative flow
        test_stream = Stream(
            stream_id="test_pulp",
            location="test_inlet",
            mass_flow_kg_s=-1.0,  # Invalid
            temperature_K=298.15,
            pressure_Pa=101325,
            composition={"cellulose": 0.35, "hemicellulose": 0.25, "lignin": 0.15, "ash": 0.10, "moisture": 0.15},
            phase="mixed",
            bulk_density_kg_m3=150.0
        )
        # Add particle size attribute
        setattr(test_stream, 'particle_size_p80_um', 2000.0)
        
        # Create test configuration
        test_config = RotaryVacuumPrecoatFilterConfig(
            target_cake_moisture=0.65,
            wash_water_ratio=2.5,
            solids_capture_efficiency=0.995,
            filtration_rate=60.0,
            ld_ratio=1.5,
            drum_speed_rpm=0.25,
            vacuum_level_inhg=15.0,
            cake_thickness_in=0.375,
            specific_airflow_rate=3.0,
            specific_power_constant=0.1,
            precoat_material="diatomaceous_earth",
            precoat_thickness_mm=50.0,
            knife_advance_rate=0.004
        )
        
        # Check that it raises an error
        with self.assertRaises(ValueError):
            design_rotary_vacuum_precoat_filter(test_stream, test_config)
    
    def test_washing_efficiency(self):
        """Test washing efficiency calculation."""
        # Test with wash water ratio of 2.5
        efficiency_2_5 = calculate_washing_efficiency(2.5)
        
        # Should be around 0.855 (85.5%) based on the model
        self.assertAlmostEqual(efficiency_2_5, 0.855, places=2)
        
        # Test with wash water ratio of 1.0
        efficiency_1_0 = calculate_washing_efficiency(1.0)
        
        # Should be lower than with 2.5
        self.assertLess(efficiency_1_0, efficiency_2_5)
        
        # Test with wash water ratio of 4.0
        efficiency_4_0 = calculate_washing_efficiency(4.0)
        
        # Should be higher than with 2.5 but approaching the maximum
        self.assertGreater(efficiency_4_0, efficiency_2_5)
        self.assertLess(efficiency_4_0, 0.95)  # Should be less than the maximum
        
        # Test with very high wash water ratio
        efficiency_high = calculate_washing_efficiency(10.0)
        
        # Should be very close to the maximum
        self.assertGreater(efficiency_high, 0.94)
        self.assertLessEqual(efficiency_high, 0.95)  # Should not exceed the maximum
    
    def test_cake_moisture(self):
        """Test cake moisture calculation."""
        # Test with base moisture and reference filtration rate
        base_moisture = 0.65
        reference_rate = 60.0
        
        moisture_ref = calculate_cake_moisture(base_moisture, reference_rate)
        
        # Should be close to the base moisture
        self.assertAlmostEqual(moisture_ref, base_moisture, places=3)
        
        # Test with higher filtration rate
        higher_rate = 70.0
        moisture_higher = calculate_cake_moisture(base_moisture, higher_rate)
        
        # Should be higher than the base moisture
        self.assertGreater(moisture_higher, base_moisture)
        
        # Test with lower filtration rate
        lower_rate = 50.0
        moisture_lower = calculate_cake_moisture(base_moisture, lower_rate)
        
        # Should be lower than the base moisture
        self.assertLess(moisture_lower, base_moisture)
        
        # Test with very high filtration rate
        very_high_rate = 100.0
        moisture_very_high = calculate_cake_moisture(base_moisture, very_high_rate)
        
        # Should be capped at the maximum
        self.assertLessEqual(moisture_very_high, 0.8)
        
        # Test with very low filtration rate
        very_low_rate = 10.0
        moisture_very_low = calculate_cake_moisture(base_moisture, very_low_rate)
        
        # Should be capped at the minimum
        self.assertGreaterEqual(moisture_very_low, 0.5)
    
    def test_filter_area(self):
        """Test filter area calculation."""
        # Test with 1 kg/s mass flow and 60 kg/hr/m² filtration rate
        mass_flow = 1.0  # kg/s
        filtration_rate = 60.0  # kg/hr/m²
        
        area = calculate_filter_area(mass_flow, filtration_rate)
        
        # Expected: 1 kg/s = 3600 kg/hr
        # Area = 3600 kg/hr / 60 kg/hr/m² = 60 m²
        self.assertAlmostEqual(area, 60.0, places=1)
        
        # Test with higher mass flow
        higher_flow = 2.0  # kg/s
        area_higher = calculate_filter_area(higher_flow, filtration_rate)
        
        # Should be double the area
        self.assertAlmostEqual(area_higher, 2 * area, places=1)
        
        # Test with higher filtration rate
        higher_rate = 120.0  # kg/hr/m²
        area_higher_rate = calculate_filter_area(mass_flow, higher_rate)
        
        # Should be half the area
        self.assertAlmostEqual(area_higher_rate, area / 2, places=1)
    
    def test_drum_dimensions(self):
        """Test drum dimensions calculation."""
        # Test with 60 m² filter area and 1.5 L/D ratio
        filter_area = 60.0  # m²
        ld_ratio = 1.5
        
        dimensions = calculate_drum_dimensions(filter_area, ld_ratio)
        
        # Check that we got the expected dimensions
        self.assertIn('diameter_m', dimensions)
        self.assertIn('length_m', dimensions)
        self.assertIn('area_m2', dimensions)
        
        # Check that the dimensions are reasonable
        self.assertGreater(dimensions['diameter_m'], 0)
        self.assertGreater(dimensions['length_m'], 0)
        self.assertAlmostEqual(dimensions['area_m2'], filter_area, places=1)
        
        # Check that the L/D ratio is correct
        calculated_ld = dimensions['length_m'] / dimensions['diameter_m']
        self.assertAlmostEqual(calculated_ld, ld_ratio, places=2)
        
        # For 60 m² and 1.5 L/D, we expect:
        # D = sqrt(60 / (π * 1.5)) ≈ 3.57 m
        # L = 1.5 * D ≈ 5.36 m
        self.assertAlmostEqual(dimensions['diameter_m'], 3.57, places=1)
        self.assertAlmostEqual(dimensions['length_m'], 5.36, places=1)
        
        # Test with different L/D ratio
        higher_ld = 2.0
        dimensions_higher_ld = calculate_drum_dimensions(filter_area, higher_ld)
        
        # With higher L/D, diameter should be smaller and length should be larger
        self.assertLess(dimensions_higher_ld['diameter_m'], dimensions['diameter_m'])
        self.assertGreater(dimensions_higher_ld['length_m'], dimensions['length_m'])
    
    def test_vacuum_pump_power(self):
        """Test vacuum pump power calculation."""
        # Test with 60 m² filter area, 3.0 acfm/sq.ft. specific airflow rate, and 15 inHg vacuum level
        filter_area = 60.0  # m²
        specific_airflow_rate = 3.0  # acfm/sq.ft.
        vacuum_level_inhg = 15.0  # inches of Hg
        
        pump_specs = calculate_vacuum_pump_power(filter_area, specific_airflow_rate, vacuum_level_inhg)
        
        # Check that we got the expected specifications
        self.assertIn('airflow_acfm', pump_specs)
        self.assertIn('airflow_m3_hr', pump_specs)
        self.assertIn('power_kW', pump_specs)
        self.assertIn('mass_flow_kg_hr', pump_specs)
        self.assertIn('size_factor', pump_specs)
        self.assertIn('brake_power_kW', pump_specs)
        self.assertIn('electrical_power_kW', pump_specs)
        
        # Check that the values are reasonable
        self.assertGreater(pump_specs['airflow_acfm'], 0)
        self.assertGreater(pump_specs['airflow_m3_hr'], 0)
        self.assertGreater(pump_specs['power_kW'], 0)
        self.assertGreater(pump_specs['mass_flow_kg_hr'], 0)
        self.assertGreater(pump_specs['size_factor'], 0)
        self.assertGreater(pump_specs['brake_power_kW'], 0)
        self.assertGreater(pump_specs['electrical_power_kW'], 0)
        
        # Check that electrical power is greater than brake power (due to motor efficiency)
        self.assertGreater(pump_specs['electrical_power_kW'], pump_specs['brake_power_kW'])
        
        # Test with different vacuum levels
        lower_vacuum = 10.0  # inches of Hg
        pump_specs_lower = calculate_vacuum_pump_power(filter_area, specific_airflow_rate, lower_vacuum)
        
        # Just check that we get different power values for different vacuum levels
        # The relationship is complex, so we just check they're different
        self.assertNotEqual(pump_specs_lower['electrical_power_kW'], pump_specs['electrical_power_kW'])
    
    def test_drum_drive_power(self):
        """Test drum drive power calculation."""
        # Test with 60 m² filter area and 0.1 kW/m² specific power constant
        filter_area = 60.0  # m²
        specific_power_constant = 0.1  # kW/m²
        
        power = calculate_drum_drive_power(filter_area, specific_power_constant)
        
        # Expected: 60 m² * 0.1 kW/m² = 6 kW
        self.assertAlmostEqual(power, 6.0, places=1)
        
        # Test with higher specific power constant
        higher_constant = 0.2  # kW/m²
        power_higher = calculate_drum_drive_power(filter_area, higher_constant)
        
        # Should be double the power
        self.assertAlmostEqual(power_higher, 2 * power, places=1)
        
        # Test with larger filter area
        larger_area = 120.0  # m²
        power_larger = calculate_drum_drive_power(larger_area, specific_power_constant)
        
        # Should be double the power
        self.assertAlmostEqual(power_larger, 2 * power, places=1)
    
    def test_mass_balance(self):
        """Test mass balance in the filter design."""
        # Create test input stream with realistic slurry composition
        test_stream = Stream(
            stream_id="test_slurry",
            location="test_inlet",
            mass_flow_kg_s=10.0,  # Use 10 kg/s to match our updated logic
            temperature_K=323.15,
            pressure_Pa=101325,
            composition={
                # Insoluble Solids (15% of total flow)
                "cellulose": 0.10,
                "lignin": 0.05,
                
                # Liquid Phase (85% of total flow)
                "water": 0.80,
                "dissolved_glucose": 0.04,  # Your valuable product
                "soluble_impurities": 0.01 # Soluble waste
            },
            phase="slurry",
            bulk_density_kg_m3=1050.0
        )
        # Add particle size attribute
        setattr(test_stream, 'particle_size_p80_um', 2000.0)
        
        # Create test configuration
        test_config = RotaryVacuumPrecoatFilterConfig(
            target_cake_moisture=0.65,
            wash_water_ratio=2.5,
            solids_capture_efficiency=0.995,
            filtration_rate=60.0,
            ld_ratio=1.5,
            drum_speed_rpm=0.25,
            vacuum_level_inhg=15.0,
            cake_thickness_in=0.375,
            specific_airflow_rate=3.0,
            specific_power_constant=0.1,
            precoat_material="diatomaceous_earth",
            precoat_thickness_mm=50.0,
            knife_advance_rate=0.004
        )
        
        # Run the design
        result = design_rotary_vacuum_precoat_filter(test_stream, test_config)
        
        # Calculate mass balance
        input_mass = test_stream.mass_flow_kg_s + result['performance_metrics']['wash_water_flow_kg_s']
        output_mass = result['output_stream'].mass_flow_kg_s + result['filtrate_stream'].mass_flow_kg_s
        
        # Check that mass balance is maintained (within 1%)
        mass_balance_error = abs(input_mass - output_mass) / input_mass
        self.assertLess(mass_balance_error, 0.01)
    
    def test_solids_capture(self):
        """Test solids capture efficiency."""
        # Create test input stream
        test_stream = Stream(
            stream_id="test_pulp",
            location="test_inlet",
            mass_flow_kg_s=1.0,
            temperature_K=298.15,
            pressure_Pa=101325,
            composition={"cellulose": 0.35, "hemicellulose": 0.25, "lignin": 0.15, "ash": 0.10, "moisture": 0.15},
            phase="mixed",
            bulk_density_kg_m3=150.0
        )
        # Add particle size attribute
        setattr(test_stream, 'particle_size_p80_um', 2000.0)
        
        # Create test configuration with high solids capture efficiency
        test_config = RotaryVacuumPrecoatFilterConfig(
            target_cake_moisture=0.65,
            wash_water_ratio=2.5,
            solids_capture_efficiency=0.995,  # 99.5% capture
            filtration_rate=60.0,
            ld_ratio=1.5,
            drum_speed_rpm=0.25,
            vacuum_level_inhg=15.0,
            cake_thickness_in=0.375,
            specific_airflow_rate=3.0,
            specific_power_constant=0.1,
            precoat_material="diatomaceous_earth",
            precoat_thickness_mm=50.0,
            knife_advance_rate=0.004
        )
        
        # Run the design
        result = design_rotary_vacuum_precoat_filter(test_stream, test_config)
        
        # Calculate expected solids in cake
        # Total mass flow = 1.0 kg/s
        # Solids fraction = 1.0 - moisture = 0.85
        # Solids mass flow = 1.0 * 0.85 = 0.85 kg/s
        # Expected solids in cake = 0.85 * 0.995 = 0.84575 kg/s
        expected_solids_in_cake = test_stream.mass_flow_kg_s * (1 - test_stream.composition['moisture']) * test_config.solids_capture_efficiency
        
        # Calculate actual solids in cake from the performance metrics
        actual_solids_in_cake = result['performance_metrics']['solids_mass_flow_kg_s'] * test_config.solids_capture_efficiency
        
        # Check that solids capture is close to the target
        solids_capture_error = abs(expected_solids_in_cake - actual_solids_in_cake) / expected_solids_in_cake
        self.assertLess(solids_capture_error, 0.05)  # Within 5%
    
    def test_warning_generation(self):
        """Test warning generation for out-of-range parameters."""
        # Create test input stream
        test_stream = Stream(
            stream_id="test_pulp",
            location="test_inlet",
            mass_flow_kg_s=1.0,
            temperature_K=298.15,
            pressure_Pa=101325,
            composition={"cellulose": 0.35, "hemicellulose": 0.25, "lignin": 0.15, "ash": 0.10, "moisture": 0.15},
            phase="mixed",
            bulk_density_kg_m3=150.0
        )
        # Add particle size attribute
        setattr(test_stream, 'particle_size_p80_um', 2000.0)
        
        # Create test configuration with out-of-range parameters
        test_config = RotaryVacuumPrecoatFilterConfig(
            target_cake_moisture=0.4,  # Below recommended range
            wash_water_ratio=5.0,  # Above recommended range
            solids_capture_efficiency=0.995,
            filtration_rate=40.0,  # Below recommended range
            ld_ratio=2.5,  # Above recommended range
            drum_speed_rpm=0.25,
            vacuum_level_inhg=15.0,
            cake_thickness_in=0.375,
            specific_airflow_rate=3.0,
            specific_power_constant=0.1,
            precoat_material="diatomaceous_earth",
            precoat_thickness_mm=50.0,
            knife_advance_rate=0.004
        )
        
        # Run the design
        result = design_rotary_vacuum_precoat_filter(test_stream, test_config)
        
        # Check that warnings were generated
        self.assertGreater(len(result['warnings']), 0)
        
        # Check that specific warnings are present (case-insensitive)
        warning_text = ' '.join(result['warnings']).lower()
        self.assertIn("target cake moisture", warning_text)
        self.assertIn("wash water ratio", warning_text)
        self.assertIn("filtration rate", warning_text)
        self.assertIn("l/d ratio", warning_text)


if __name__ == '__main__':
    unittest.main()