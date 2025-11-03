"""
Tests for rotary drum washer simulation
"""

import unittest
from unit_operations.rotary_drum_washer_model import (
    design_rotary_washer,
    simulate_rotary_washer,
    Stream,
    RotaryDrumWasherConfig
)
from process_blocks.stream import Stream


class TestRotaryDrumWasherSimulation(unittest.TestCase):
    """Test cases for rotary drum washer simulation."""
    
    def test_basic_simulation(self):
        """Test basic rotary drum washer simulation."""
        # Create test inlet stream for solids
        solids_stream = Stream(
            stream_id="corn_stover_01",
            location="pretreatment_inlet",
            mass_flow_kg_s=1.0,  # 1 kg/s of dry corn stover
            temperature_K=298.15,  # 25°C
            pressure_Pa=101325,  # Atmospheric pressure
            composition={"cellulose": 0.35, "hemicellulose": 0.25, "lignin": 0.15, "ash": 0.10, "moisture": 0.15},
            phase="solid",
            bulk_density_kg_m3=150.0  # Typical bulk density for corn stover
        )
        
        # Create test inlet stream for water
        water_stream = Stream(
            stream_id="wash_water_01",
            location="pretreatment_inlet",
            mass_flow_kg_s=5.0,  # 5 kg/s of water (5:1 ratio)
            temperature_K=363.15,  # 90°C
            pressure_Pa=101325,  # Atmospheric pressure
            composition={"water": 1.0},
            phase="liquid",
            bulk_density_kg_m3=1000.0  # Water density
        )
        
        # Create a test configuration
        test_config = RotaryDrumWasherConfig(
            residence_time_min=20.0,
            water_to_solids_ratio=5.0,
            rotational_speed_rpm=4.0,
            drum_slope_deg=2.0,
            fill_factor=0.15,
            residence_time_constant=1.77,
            drive_efficiency=0.90,
            service_factor=1.25
        )
        
        # Run the design
        design_result = design_rotary_washer(solids_stream, test_config)
        
        # Run the simulation
        result = simulate_rotary_washer(solids_stream, water_stream, design_result['equipment_specs'])
        
        # Check that we got a result
        self.assertIsNotNone(result)
        self.assertIn('washed_solids_out', result)
        self.assertIn('wastewater_out', result)
        self.assertIn('performance_metrics', result)
        
        # Check that output streams have the expected properties
        self.assertEqual(result['washed_solids_out'].stream_id, "corn_stover_01_washed")
        self.assertEqual(result['wastewater_out'].stream_id, "wash_water_01_used")
        
        # Check isothermal assumption
        self.assertEqual(result['washed_solids_out'].temperature_K, water_stream.temperature_K)
        self.assertEqual(result['wastewater_out'].temperature_K, water_stream.temperature_K)
    
    def test_mass_balance(self):
        """Test that mass balance is maintained in the simulation."""
        # Create test inlet stream for solids
        solids_stream = Stream(
            stream_id="corn_stover_01",
            location="pretreatment_inlet",
            mass_flow_kg_s=1.0,
            temperature_K=298.15,
            pressure_Pa=101325,
            composition={"cellulose": 0.35, "hemicellulose": 0.25, "lignin": 0.15, "ash": 0.10, "moisture": 0.15},
            phase="solid",
            bulk_density_kg_m3=150.0
        )
        
        # Create test inlet stream for water
        water_stream = Stream(
            stream_id="wash_water_01",
            location="pretreatment_inlet",
            mass_flow_kg_s=5.0,
            temperature_K=363.15,
            pressure_Pa=101325,
            composition={"water": 1.0},
            phase="liquid",
            bulk_density_kg_m3=1000.0
        )
        
        # Create a test configuration
        test_config = RotaryDrumWasherConfig(
            residence_time_min=20.0,
            water_to_solids_ratio=5.0,
            rotational_speed_rpm=4.0,
            drum_slope_deg=2.0,
            fill_factor=0.15,
            residence_time_constant=1.77,
            drive_efficiency=0.90,
            service_factor=1.25
        )
        
        # Run the design
        design_result = design_rotary_washer(solids_stream, test_config)
        
        # Run the simulation
        result = simulate_rotary_washer(solids_stream, water_stream, design_result['equipment_specs'])
        
        # Check mass balance
        total_input_mass = solids_stream.mass_flow_kg_s + water_stream.mass_flow_kg_s
        total_output_mass = result['washed_solids_out'].mass_flow_kg_s + result['wastewater_out'].mass_flow_kg_s
        
        # Allow for small numerical errors
        self.assertAlmostEqual(total_input_mass, total_output_mass, places=4)
    
    def test_ash_removal(self):
        """Test that ash is properly removed from solids."""
        # Create test inlet stream for solids with ash
        solids_stream = Stream(
            stream_id="corn_stover_01",
            location="pretreatment_inlet",
            mass_flow_kg_s=1.0,
            temperature_K=298.15,
            pressure_Pa=101325,
            composition={"cellulose": 0.35, "hemicellulose": 0.25, "lignin": 0.15, "ash": 0.10, "moisture": 0.15},
            phase="solid",
            bulk_density_kg_m3=150.0
        )
        
        # Create test inlet stream for water
        water_stream = Stream(
            stream_id="wash_water_01",
            location="pretreatment_inlet",
            mass_flow_kg_s=5.0,
            temperature_K=363.15,
            pressure_Pa=101325,
            composition={"water": 1.0},
            phase="liquid",
            bulk_density_kg_m3=1000.0
        )
        
        # Create a test configuration
        test_config = RotaryDrumWasherConfig(
            residence_time_min=20.0,
            water_to_solids_ratio=5.0,
            rotational_speed_rpm=4.0,
            drum_slope_deg=2.0,
            fill_factor=0.15,
            residence_time_constant=1.77,
            drive_efficiency=0.90,
            service_factor=1.25
        )
        
        # Run the design
        design_result = design_rotary_washer(solids_stream, test_config)
        
        # Run the simulation
        result = simulate_rotary_washer(solids_stream, water_stream, design_result['equipment_specs'])
        
        # Check ash removal
        initial_ash_mass = solids_stream.mass_flow_kg_s * solids_stream.composition['ash']
        ash_in_solids = result['washed_solids_out'].mass_flow_kg_s * result['washed_solids_out'].composition.get('ash', 0.0)
        ash_in_wastewater = result['wastewater_out'].mass_flow_kg_s * result['wastewater_out'].composition.get('ash', 0.0)
        
        # Check that ash is split between streams
        self.assertAlmostEqual(initial_ash_mass, ash_in_solids + ash_in_wastewater, places=4)
        
        # Check that approximately 40% of ash is removed
        ash_removal_efficiency = result['performance_metrics']['ash_removal_efficiency']
        self.assertAlmostEqual(ash_removal_efficiency, 0.4, places=2)
    
    def test_water_balance(self):
        """Test that water is properly distributed between streams."""
        # Create test inlet stream for solids
        solids_stream = Stream(
            stream_id="corn_stover_01",
            location="pretreatment_inlet",
            mass_flow_kg_s=1.0,
            temperature_K=298.15,
            pressure_Pa=101325,
            composition={"cellulose": 0.35, "hemicellulose": 0.25, "lignin": 0.15, "ash": 0.10, "moisture": 0.15},
            phase="solid",
            bulk_density_kg_m3=150.0
        )
        
        # Create test inlet stream for water
        water_stream = Stream(
            stream_id="wash_water_01",
            location="pretreatment_inlet",
            mass_flow_kg_s=5.0,
            temperature_K=363.15,
            pressure_Pa=101325,
            composition={"water": 1.0},
            phase="liquid",
            bulk_density_kg_m3=1000.0
        )
        
        # Create a test configuration
        test_config = RotaryDrumWasherConfig(
            residence_time_min=20.0,
            water_to_solids_ratio=5.0,
            rotational_speed_rpm=4.0,
            drum_slope_deg=2.0,
            fill_factor=0.15,
            residence_time_constant=1.77,
            drive_efficiency=0.90,
            service_factor=1.25
        )
        
        # Run the design
        design_result = design_rotary_washer(solids_stream, test_config)
        
        # Run the simulation
        result = simulate_rotary_washer(solids_stream, water_stream, design_result['equipment_specs'])
        
        # Check water balance
        water_from_solids = solids_stream.mass_flow_kg_s * solids_stream.composition['moisture']
        water_from_input = water_stream.mass_flow_kg_s
        total_water_in = water_from_solids + water_from_input
        
        water_in_solids = result['washed_solids_out'].mass_flow_kg_s * result['washed_solids_out'].composition.get('moisture', 0.0)
        water_in_wastewater = result['wastewater_out'].mass_flow_kg_s * result['wastewater_out'].composition.get('water', 0.0)
        total_water_out = water_in_solids + water_in_wastewater
        
        # Check that water is conserved
        self.assertAlmostEqual(total_water_in, total_water_out, places=4)
        
        # Check that water absorption is correct (2 kg water per kg dry biomass)
        dry_biomass = solids_stream.mass_flow_kg_s * (1 - solids_stream.composition['moisture'])
        expected_water_absorbed = dry_biomass * 2.0
        actual_water_absorbed = result['performance_metrics']['water_absorbed_kg_s']
        
        self.assertAlmostEqual(expected_water_absorbed, actual_water_absorbed, places=4)
    
    def test_invalid_input(self):
        """Test handling of invalid inputs."""
        # Create test inlet stream for solids with negative flow
        solids_stream = Stream(
            stream_id="corn_stover_01",
            location="pretreatment_inlet",
            mass_flow_kg_s=-1.0,  # Invalid
            temperature_K=298.15,
            pressure_Pa=101325,
            composition={"cellulose": 0.35, "hemicellulose": 0.25, "lignin": 0.15, "ash": 0.10, "moisture": 0.15},
            phase="solid",
            bulk_density_kg_m3=150.0
        )
        
        # Create test inlet stream for water
        water_stream = Stream(
            stream_id="wash_water_01",
            location="pretreatment_inlet",
            mass_flow_kg_s=5.0,
            temperature_K=363.15,
            pressure_Pa=101325,
            composition={"water": 1.0},
            phase="liquid",
            bulk_density_kg_m3=1000.0
        )
        
        # Create dummy equipment specs
        equipment_specs = {
            'type': 'Rotary Drum Washer',
            'diameter_m': 3.56,
            'length_m': 5.62,
            'ld_ratio': 1.58,
            'volume_m3': 55.92,
            'rotational_speed_rpm': 4.0,
            'drum_slope_deg': 2.0,
            'fill_factor': 0.15,
            'residence_time_min': 20.0,
            'water_to_solids_ratio': 5.0,
            'motor_power_kW': 73.14,
            'torque_Nm': 125719.64,
            'holdup_mass_kg': 7200.0
        }
        
        # Check that it raises an error
        with self.assertRaises(ValueError):
            simulate_rotary_washer(solids_stream, water_stream, equipment_specs)


if __name__ == '__main__':
    unittest.main()