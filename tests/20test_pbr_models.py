# tests/20test_pbr_models.py

"""
Tests for packed bed reactor models
"""

import unittest
import numpy as np
from process_blocks.stream import Stream
from unit_operations.pbr_gi_model import simulate_gi_pbr, GIPBRConfig
from unit_operations.pbr_dae_model import simulate_dae_pbr, DAEPBRConfig

class TestPBRModels(unittest.TestCase):
    """Test cases for packed bed reactor models."""
    
    def setUp(self):
        """Set up test fixtures before each test method."""
        # Create test input stream for GI reactor
        self.gi_input_stream = Stream(
            stream_id="test_gi_input",
            location="test",
            mass_flow_kg_s=1.0,
            temperature_K=333.15,  # 60°C
            pressure_Pa=101325.0,
            composition={
                'water': 0.9,
                'glucose': 0.1,
                'fructose': 0.0
            },
            phase="liquid",
            bulk_density_kg_m3=1000.0,
            particle_size_p80_um=0.0
        )
        
        # Create test input stream for DAE reactor
        self.dae_input_stream = Stream(
            stream_id="test_dae_input",
            location="test",
            mass_flow_kg_s=1.0,
            temperature_K=333.15,  # 60°C
            pressure_Pa=101325.0,
            composition={
                'water': 0.9,
                'fructose': 0.1,
                'allulose': 0.0
            },
            phase="liquid",
            bulk_density_kg_m3=1000.0,
            particle_size_p80_um=0.0
        )
        
        # Create test GI reactor configuration
        self.gi_config = GIPBRConfig(
            operating_temperature_K=333.15,  # 60°C
            operating_pressure_Pa=101325.0,
            particle_diameter_m=0.003,  # 3 mm
            catalyst_bulk_density_kg_m3=800.0,
            bed_porosity=0.4,
            L_D_ratio=4.0,
            De=5.1e-10,  # m²/s
            target_conversion=0.45,  # 45% conversion
            solver_method='RK45',
            solver_rtol=1e-6,
            solver_atol=1e-9,
            enzyme_loading_mg_g=10.0,
            Vmax_umol_min_mg_protein=40.51,
            Km_mM=100.0,
            K_eq=1.0,
            Ed_J_mol=170000.0,
            kd_ref_d=0.1,
            T_ref_K=353.15,
            time_on_stream_days=30.0
        )
        
        # Create test DAE reactor configuration
        self.dae_config = DAEPBRConfig(
            operating_temperature_K=333.15,  # 60°C
            operating_pressure_Pa=101325.0,
            particle_diameter_m=0.00075,  # 0.75 mm
            catalyst_bulk_density_kg_m3=700.0,
            bed_porosity=0.4,
            L_D_ratio=15.0,
            De=5.1e-10,  # m²/s
            target_conversion=0.30,  # 30% conversion
            solver_method='RK45',
            solver_rtol=1e-6,
            solver_atol=1e-9,
            k_effective_kmol_m3_s=0.00899,
            K1_kmol_m3=0.2609,
            campaign_length_days=150.0
        )
    
    def test_gi_basic_design(self):
        """Test basic GI reactor design."""
        # Run the simulation
        result = simulate_gi_pbr(self.gi_input_stream, self.gi_config)
        
        # Check that we got a result
        self.assertIsNotNone(result)
        self.assertIn('output_stream', result)
        self.assertIn('equipment_specs', result)
        self.assertIn('performance_metrics', result)
        
        # Check output stream
        self.assertEqual(result['output_stream'].stream_id, "gi_pbr_output")
        self.assertEqual(result['output_stream'].location, "after_gi_pbr")
        self.assertEqual(result['output_stream'].phase, "liquid")
        
        # Check equipment specs
        self.assertIn('catalyst_weight_kg', result['equipment_specs'])
        self.assertIn('reactor_volume_m3', result['equipment_specs'])
        self.assertIn('reactor_diameter_m', result['equipment_specs'])
        self.assertIn('reactor_height_m', result['equipment_specs'])
        self.assertIn('LHSV_hr', result['equipment_specs'])
        
        # Check performance metrics
        self.assertIn('glucose_conversion', result['performance_metrics'])
        self.assertIn('final_glucose_conc_mol_m3', result['performance_metrics'])
        self.assertIn('final_fructose_conc_mol_m3', result['performance_metrics'])
        
        # Check that conversion is close to target
        self.assertAlmostEqual(
            result['performance_metrics']['glucose_conversion'], 
            self.gi_config.target_conversion, 
            delta=0.01
        )
        
        # Check that catalyst weight is positive
        self.assertGreater(result['equipment_specs']['catalyst_weight_kg'], 0)
        
        # Check that reactor dimensions are reasonable
        self.assertGreater(result['equipment_specs']['reactor_diameter_m'], 0)
        self.assertGreater(result['equipment_specs']['reactor_height_m'], 0)
        self.assertAlmostEqual(
            result['equipment_specs']['reactor_height_m'] / result['equipment_specs']['reactor_diameter_m'],
            self.gi_config.L_D_ratio,
            delta=0.1
        )
    
    def test_dae_basic_design(self):
        """Test basic DAE reactor design."""
        # Run the simulation
        result = simulate_dae_pbr(self.dae_input_stream, self.dae_config)
        
        # Check that we got a result
        self.assertIsNotNone(result)
        self.assertIn('output_stream', result)
        self.assertIn('equipment_specs', result)
        self.assertIn('performance_metrics', result)
        
        # Check output stream
        self.assertEqual(result['output_stream'].stream_id, "dae_pbr_output")
        self.assertEqual(result['output_stream'].location, "after_dae_pbr")
        self.assertEqual(result['output_stream'].phase, "liquid")
        
        # Check equipment specs
        self.assertIn('catalyst_weight_kg', result['equipment_specs'])
        self.assertIn('reactor_volume_m3', result['equipment_specs'])
        self.assertIn('reactor_diameter_m', result['equipment_specs'])
        self.assertIn('reactor_height_m', result['equipment_specs'])
        self.assertIn('LHSV_hr', result['equipment_specs'])
        
        # Check performance metrics
        self.assertIn('fructose_conversion', result['performance_metrics'])
        self.assertIn('allulose_yield', result['performance_metrics'])
        self.assertIn('final_fructose_conc_mol_m3', result['performance_metrics'])
        self.assertIn('final_allulose_conc_mol_m3', result['performance_metrics'])
        
        # Check that conversion is close to target
        self.assertAlmostEqual(
            result['performance_metrics']['fructose_conversion'], 
            self.dae_config.target_conversion, 
            delta=0.01
        )
        
        # Check that catalyst weight is positive
        self.assertGreater(result['equipment_specs']['catalyst_weight_kg'], 0)
        
        # Check that reactor dimensions are reasonable
        self.assertGreater(result['equipment_specs']['reactor_diameter_m'], 0)
        self.assertGreater(result['equipment_specs']['reactor_height_m'], 0)
        self.assertAlmostEqual(
            result['equipment_specs']['reactor_height_m'] / result['equipment_specs']['reactor_diameter_m'],
            self.dae_config.L_D_ratio,
            delta=0.1
        )
    
    def test_gi_mass_balance(self):
        """Test mass balance for GI reactor."""
        # Run the simulation
        result = simulate_gi_pbr(self.gi_input_stream, self.gi_config)

        # Get input and output streams
        input_stream = self.gi_input_stream
        output_stream = result['output_stream']
        perf_metrics = result['performance_metrics']

        # Get the achieved conversion from the simulation
        achieved_conversion = perf_metrics['glucose_conversion']

        # Calculate expected mass flows based on conversion and input stream
        input_glucose_mass_flow = input_stream.mass_flow_kg_s * input_stream.composition.get('glucose', 0.0)
        input_water_mass_flow = input_stream.mass_flow_kg_s * input_stream.composition.get('water', 0.0)
        # For 1:1 reaction A -> B, moles are conserved, so mass of sugars is conserved
        # Mass of unreacted Glucose out
        expected_glucose_mass_flow_out = input_glucose_mass_flow * (1 - achieved_conversion)
        # Mass of Fructose formed out
        expected_fructose_mass_flow_out = input_glucose_mass_flow * achieved_conversion
        # Mass of water is conserved
        expected_water_mass_flow_out = input_water_mass_flow

        # Calculate total expected mass flow out (should equal input)
        expected_total_mass_flow_out = expected_water_mass_flow_out + expected_glucose_mass_flow_out + expected_fructose_mass_flow_out

        # Check total mass balance
        self.assertAlmostEqual(
            input_stream.mass_flow_kg_s,
            output_stream.mass_flow_kg_s, # This checks the stream mass flow property
            delta=0.001 * input_stream.mass_flow_kg_s
        )
        # Also check calculated total
        self.assertAlmostEqual(
            input_stream.mass_flow_kg_s,
            expected_total_mass_flow_out,
            delta=1e-6 # Very small numerical error expected
        )

        # Check component mass balances against calculated expectations
        # Allow small numerical error (e.g., due to ODE solver precision)
        tolerance = 1e-6 # Absolute tolerance for mass flow balance

        # Get actual output mass flows
        actual_glucose_mass_flow = output_stream.mass_flow_kg_s * output_stream.composition.get('glucose', 0.0)
        actual_fructose_mass_flow = output_stream.mass_flow_kg_s * output_stream.composition.get('fructose', 0.0)
        actual_water_mass_flow = output_stream.mass_flow_kg_s * output_stream.composition.get('water', 0.0)

        # Compare calculated expected vs actual output mass flows
        self.assertAlmostEqual(expected_glucose_mass_flow_out, actual_glucose_mass_flow, delta=tolerance)
        self.assertAlmostEqual(expected_fructose_mass_flow_out, actual_fructose_mass_flow, delta=tolerance)
        self.assertAlmostEqual(expected_water_mass_flow_out, actual_water_mass_flow, delta=tolerance)

    
    def test_dae_mass_balance(self):
        """Test mass balance for DAE reactor."""
        # Run the simulation
        result = simulate_dae_pbr(self.dae_input_stream, self.dae_config)

        # Get input and output streams
        input_stream = self.dae_input_stream
        output_stream = result['output_stream']
        perf_metrics = result['performance_metrics']

        # Get the achieved conversion from the simulation
        achieved_conversion = perf_metrics['fructose_conversion']

        # Calculate expected mass flows based on conversion and input stream
        input_fructose_mass_flow = input_stream.mass_flow_kg_s * input_stream.composition.get('fructose', 0.0)
        input_water_mass_flow = input_stream.mass_flow_kg_s * input_stream.composition.get('water', 0.0)
        # For 1:1 reaction A -> B, moles are conserved, so mass of sugars is conserved
        # Mass of unreacted Fructose out
        expected_fructose_mass_flow_out = input_fructose_mass_flow * (1 - achieved_conversion)
        # Mass of Allulose formed out
        expected_allulose_mass_flow_out = input_fructose_mass_flow * achieved_conversion
        # Mass of water is conserved
        expected_water_mass_flow_out = input_water_mass_flow

        # Calculate total expected mass flow out (should equal input)
        expected_total_mass_flow_out = expected_water_mass_flow_out + expected_fructose_mass_flow_out + expected_allulose_mass_flow_out

        # Check total mass balance
        self.assertAlmostEqual(
            input_stream.mass_flow_kg_s,
            output_stream.mass_flow_kg_s, # This checks the stream mass flow property
            delta=0.001 * input_stream.mass_flow_kg_s
        )
        # Also check calculated total
        self.assertAlmostEqual(
            input_stream.mass_flow_kg_s,
            expected_total_mass_flow_out,
            delta=1e-6 # Very small numerical error expected
        )

        # Check component mass balances against calculated expectations
        # Allow small numerical error (e.g., due to ODE solver precision)
        tolerance = 1e-6 # Absolute tolerance for mass flow balance

        # Get actual output mass flows
        actual_fructose_mass_flow = output_stream.mass_flow_kg_s * output_stream.composition.get('fructose', 0.0)
        actual_allulose_mass_flow = output_stream.mass_flow_kg_s * output_stream.composition.get('allulose', 0.0)
        actual_water_mass_flow = output_stream.mass_flow_kg_s * output_stream.composition.get('water', 0.0)

        # Compare calculated expected vs actual output mass flows
        self.assertAlmostEqual(expected_fructose_mass_flow_out, actual_fructose_mass_flow, delta=tolerance)
        self.assertAlmostEqual(expected_allulose_mass_flow_out, actual_allulose_mass_flow, delta=tolerance)
        self.assertAlmostEqual(expected_water_mass_flow_out, actual_water_mass_flow, delta=tolerance)

    
    def test_gi_invalid_input(self):
        """Test handling of invalid inputs for GI reactor."""
        # Create test input stream with no glucose
        invalid_stream = Stream(
            stream_id="test_invalid",
            location="test",
            mass_flow_kg_s=1.0,
            temperature_K=333.15,
            pressure_Pa=101325.0,
            composition={
                'water': 1.0,
                'glucose': 0.0,  # No glucose
                'fructose': 0.0
            },
            phase="liquid",
            bulk_density_kg_m3=1000.0,
            particle_size_p80_um=0.0
        )

        # Run the simulation (should not raise ValueError)
        result = simulate_gi_pbr(invalid_stream, self.gi_config)

        # Check that the fallback model was returned
        # This could involve checking for default values or an 'error' key in the output
        # The exact check depends on how your fallback model is structured
        # Example checks:
        self.assertEqual(result['equipment_specs']['catalyst_weight_kg'], 1000.0) # Check for default large weight
        # OR, if your fallback adds an 'error' key:
        # self.assertIn('error', result['performance_metrics']) # Or equipment_specs, depending on your code
        # OR, check default conversion:
        # self.assertAlmostEqual(result['performance_metrics']['glucose_conversion'], 0.5, delta=0.01) # Or whatever default is used


    def test_dae_invalid_input(self):
        """Test handling of invalid inputs for DAE reactor."""
        # Create test input stream with no fructose
        invalid_stream = Stream(
            stream_id="test_invalid",
            location="test",
            mass_flow_kg_s=1.0,
            temperature_K=333.15,
            pressure_Pa=101325.0,
            composition={
                'water': 1.0,
                'fructose': 0.0,  # No fructose
                'allulose': 0.0
            },
            phase="liquid",
            bulk_density_kg_m3=1000.0,
            particle_size_p80_um=0.0
        )

        # Run the simulation (should not raise ValueError)
        result = simulate_dae_pbr(invalid_stream, self.dae_config)

        # Check that the fallback model was returned
        # Example checks:
        self.assertEqual(result['equipment_specs']['catalyst_weight_kg'], 1000.0) # Check for default large weight
        # OR, if your fallback adds an 'error' key:
        # self.assertIn('error', result['performance_metrics']) # Or equipment_specs, depending on your code
        # OR, check default conversion:
        # self.assertAlmostEqual(result['performance_metrics']['fructose_conversion'], 0.3, delta=0.01) # Or whatever default is used

    
    def test_gi_particle_size_effect(self):
        """Test effect of particle size on catalyst weight for GI reactor."""
        # Test with different particle sizes
        particle_sizes = [0.001, 0.003, 0.005]  # meters
        catalyst_weights = []
        
        for dp in particle_sizes:
            config = self.gi_config
            config.particle_diameter_m = dp
            result = simulate_gi_pbr(self.gi_input_stream, config)
            catalyst_weights.append(result['equipment_specs']['catalyst_weight_kg'])
        
        # Check that smaller particles require less catalyst
        self.assertLess(catalyst_weights[0], catalyst_weights[1])
        self.assertLess(catalyst_weights[1], catalyst_weights[2])
    
    def test_gi_target_conversion_effect(self):
        """Test effect of target conversion on catalyst weight for GI reactor."""
        # Test with different target conversions
        target_conversions = [0.3, 0.45, 0.6]
        catalyst_weights = []
        
        for target in target_conversions:
            config = self.gi_config
            config.target_conversion = target
            result = simulate_gi_pbr(self.gi_input_stream, config)
            catalyst_weights.append(result['equipment_specs']['catalyst_weight_kg'])
        
        # Check that higher conversion requires more catalyst
        self.assertLess(catalyst_weights[0], catalyst_weights[1])
        self.assertLess(catalyst_weights[1], catalyst_weights[2])
    
    def test_dae_target_conversion_effect(self):
        """Test effect of target conversion on catalyst weight for DAE reactor."""
        # Test with different target conversions
        target_conversions = [0.2, 0.3, 0.4]
        catalyst_weights = []
        
        for target in target_conversions:
            config = self.dae_config
            config.target_conversion = target
            result = simulate_dae_pbr(self.dae_input_stream, config)
            catalyst_weights.append(result['equipment_specs']['catalyst_weight_kg'])
        
        # Check that higher conversion requires more catalyst
        self.assertLess(catalyst_weights[0], catalyst_weights[1])
        self.assertLess(catalyst_weights[1], catalyst_weights[2])
    
    def test_gi_solver_methods(self):
        """Test different solver methods for GI reactor."""
        # Test with different solver methods
        solvers = ['RK45', 'BDF', 'LSODA']
        results = []
        
        for solver in solvers:
            config = self.gi_config
            config.solver_method = solver
            result = simulate_gi_pbr(self.gi_input_stream, config)
            results.append(result)
        
        # Check that all solvers give similar results
        for i in range(1, len(solvers)):
            self.assertAlmostEqual(
                results[0]['performance_metrics']['glucose_conversion'],
                results[i]['performance_metrics']['glucose_conversion'],
                delta=0.01
            )
    
    def test_dae_solver_methods(self):
        """Test different solver methods for DAE reactor."""
        # Test with different solver methods
        solvers = ['RK45', 'BDF', 'LSODA']
        results = []
        
        for solver in solvers:
            config = self.dae_config
            config.solver_method = solver
            result = simulate_dae_pbr(self.dae_input_stream, config)
            results.append(result)
        
        # Check that all solvers give similar results
        for i in range(1, len(solvers)):
            self.assertAlmostEqual(
                results[0]['performance_metrics']['fructose_conversion'],
                results[i]['performance_metrics']['fructose_conversion'],
                delta=0.01
            )


if __name__ == '__main__':
    unittest.main()