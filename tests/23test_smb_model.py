# tests/23test_smb_model.py
"""
Test script for Simulated Moving Bed (SMB) Chromatography Model

This test suite validates the SMB model functionality, including:
- Basic design calculations
- Mass balance verification
- Triangle Theory constraints
- Pump sizing based on pressure drop
- Ideal separation assumptions
- Error handling for invalid inputs

References:
1. Imamoglu, E. (Year). "Simulated moving bed chromatography for application in bioseparation."
2. Long, M. (2009). "Separation of D-psicose and D-fructose using simulated moving bed chromatography."
"""

import pytest
import math
from dataclasses import dataclass
from typing import Dict, Any

# Import the SMB model and dependencies
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from unit_operations.smb_model import design_smb_system, SMBConfig, calculate_m_values, calculate_flow_rates
from process_blocks.stream import Stream


class TestSMBModel:
    """Test suite for SMB model functionality."""
    
    @pytest.fixture
    def standard_feed_stream(self):
        """Create a standard feed stream for testing."""
        return Stream(
            stream_id="test_feed",
            location="test",
            mass_flow_kg_s=1.0,
            temperature_K=333.15,  # 60°C
            pressure_Pa=101325,
            composition={
                "Glucose": 0.33,
                "Fructose": 0.33,
                "Allulose": 0.34
            },
            phase="liquid",
            bulk_density_kg_m3=1065.0
        )
    
    @pytest.fixture
    def standard_config(self):
        """Create a standard SMB configuration for testing."""
        return SMBConfig(
            feed_flow_rate_m3_s=0.001,
            feed_concentration_ww=20.0,
            operating_temp_C=60.0,
            operating_pressure_bar=5.0,
            beta_1=1.1,
            beta_2=1.1,
            beta_3=1.1,
            beta_4=1.1,
            switching_time_min=5.0,
            column_L_D_ratio=1.0
        )
    
    def test_basic_smb_design(self, standard_feed_stream, standard_config):
        """Test basic SMB design functionality."""
        result = design_smb_system(standard_feed_stream, standard_config)
        
        # Check that result contains all required keys
        assert "output_streams" in result
        assert "equipment_specs" in result
        assert "performance_metrics" in result
        assert "warnings" in result
        
        # Check output streams
        assert "extract" in result["output_streams"]
        assert "raffinate" in result["output_streams"]
        
        # Check equipment specs
        specs = result["equipment_specs"]
        assert specs["type"] == "Simulated Moving Bed (SMB) Chromatography"
        assert specs["total_columns"] == 8
        assert specs["zone_config"] == [2, 2, 2, 2]
        assert specs["column_L_D_ratio"] == 1.0
        assert specs["operating_temp_C"] == 60.0
        
        # Check performance metrics
        metrics = result["performance_metrics"]
        assert "productivity_kg_day" in metrics
        assert "eluent_consumption_m3_day" in metrics
        assert "allulose_purity_percent" in metrics
        assert "allulose_recovery_percent" in metrics
    
    def test_mass_balance(self, standard_feed_stream, standard_config):
        """Test that mass balance is maintained."""
        result = design_smb_system(standard_feed_stream, standard_config)
        
        # Get input and output streams
        feed = standard_feed_stream
        extract = result["output_streams"]["extract"]
        raffinate = result["output_streams"]["raffinate"]
        
        # Check total mass balance (within 1% tolerance)
        total_out = extract.mass_flow_kg_s + raffinate.mass_flow_kg_s
        assert abs(total_out - feed.mass_flow_kg_s) / feed.mass_flow_kg_s < 0.01
        
        # Check component mass balances
        for component in feed.composition:
            feed_component = feed.mass_flow_kg_s * feed.composition[component]
            extract_component = extract.mass_flow_kg_s * extract.composition.get(component, 0)       
            raffinate_component = raffinate.mass_flow_kg_s * raffinate.composition.get(component, 0) 
            total_component = extract_component + raffinate_component
            
            assert abs(total_component - feed_component) / feed_component < 0.01
    
    def test_ideal_separation(self, standard_feed_stream, standard_config):
        """Test that ideal separation is achieved (100% purity)."""
        result = design_smb_system(standard_feed_stream, standard_config)
        
        extract = result["output_streams"]["extract"]
        raffinate = result["output_streams"]["raffinate"]
        
        # Extract should contain only Allulose
        assert extract.composition["Allulose"] == 1.0
        assert extract.composition["Fructose"] == 0.0
        assert extract.composition["Glucose"] == 0.0
        
        # Raffinate should contain no Allulose
        assert raffinate.composition["Allulose"] == 0.0
        assert raffinate.composition["Fructose"] > 0.0
        assert raffinate.composition["Glucose"] > 0.0
        
        # Check that raffinate composition sums to 1
        assert abs(sum(raffinate.composition.values()) - 1.0) < 1e-6
    
    def test_triangle_theory_constraints(self, standard_config):
        """Test that Triangle Theory constraints are satisfied."""
        henry_constants = {
            "Glucose": 0.334,
            "Fructose": 0.545,
            "Allulose": 1.337
        }
        
        safety_factors = {
            "beta_1": standard_config.beta_1,
            "beta_2": standard_config.beta_2,
            "beta_3": standard_config.beta_3,
            "beta_4": standard_config.beta_4
        }
        
        m_values = calculate_m_values(henry_constants, safety_factors)
        
        H_A = henry_constants["Allulose"]  # Most retained
        H_B = henry_constants["Glucose"]   # Least retained
        
        # Check Triangle Theory constraints
        assert m_values["m1"] > H_A, f"m1 ({m_values['m1']}) should be > H_A ({H_A})"
        assert H_B < m_values["m2"] < H_A, f"m2 ({m_values['m2']}) should be between H_B ({H_B}) and H_A ({H_A})"
        assert H_B < m_values["m3"] < H_A, f"m3 ({m_values['m3']}) should be between H_B ({H_B}) and H_A ({H_A})"
        assert m_values["m4"] < H_B, f"m4 ({m_values['m4']}) should be < H_B ({H_B})"
    
    def test_flow_rate_calculations(self, standard_config):
        """Test flow rate calculations."""
        feed_flow = 0.001  # m³/s
        
        henry_constants = {
            "Glucose": 0.334,
            "Fructose": 0.545,
            "Allulose": 1.337
        }
        
        safety_factors = {
            "beta_1": standard_config.beta_1,
            "beta_2": standard_config.beta_2,
            "beta_3": standard_config.beta_3,
            "beta_4": standard_config.beta_4
        }
        
        m_values = calculate_m_values(henry_constants, safety_factors)
        flow_rates = calculate_flow_rates(feed_flow, m_values)
        
        # Check that all flow rates are positive
        for key, value in flow_rates.items():
            if key != "Q_Extract":  # Q_Extract is negative in the calculation but made positive for reporting
                assert value > 0, f"Flow rate {key} should be positive"
        
        # Check mass balance of flows
        # Q_Eluent + Q_Feed = Q_Extract + Q_Raffinate
        left_side = flow_rates["Q_Eluent"] + feed_flow
        right_side = flow_rates["Q_Extract"] + flow_rates["Q_Raffinate"]
        assert abs(left_side - right_side) / left_side < 0.01
    
    def test_pump_sizing_with_pressure_drop(self, standard_feed_stream, standard_config):
        """Test that pump sizing is based on calculated pressure drop."""
        result = design_smb_system(standard_feed_stream, standard_config)
        
        specs = result["equipment_specs"]
        
        # Check that pressure drop was calculated
        assert "pressure_drop_bar" in specs
        assert specs["pressure_drop_bar"] > 0
        
        # Check that pump specs exist
        assert "pump_specs" in specs
        assert "eluent" in specs["pump_specs"]
        
        # Check that pump has required parameters
        pump = specs["pump_specs"]["eluent"]
        assert "pump_specs" in pump
        assert pump["pump_specs"]["type"] is not None
    
    def test_column_sizing_with_switching_time(self, standard_feed_stream, standard_config):
        """Test that column sizing is based on switching time."""
        result = design_smb_system(standard_feed_stream, standard_config)
        
        specs = result["equipment_specs"]
        
        # Check that switching time is properly set
        assert specs["switching_time_min"] == standard_config.switching_time_min
        
        # Check that column dimensions are reasonable
        assert specs["column_diameter_m"] > 0
        assert specs["column_length_m"] > 0
        assert specs["column_L_D_ratio"] == standard_config.column_L_D_ratio
        
        # Check that total resin volume is reasonable
        assert specs["total_resin_volume_m3"] > 0
        
        # Verify the TMB relationship: Q_s = V_col * (1 - ε) / t*
        flow_rates = specs["flow_rates"]
        column_volume = specs["total_resin_volume_m3"] / specs["total_columns"]
        switching_time_s = specs["switching_time_min"] * 60
        
        # Using typical bed porosity
        epsilon = 0.372
        calculated_Q_s = column_volume * (1 - epsilon) / switching_time_s
        
        assert abs(calculated_Q_s - flow_rates["Q_s"]) / flow_rates["Q_s"] < 0.01
    
    def test_error_handling_invalid_feed_flow(self, standard_config):
        """Test error handling for invalid feed flow rate."""
        invalid_stream = Stream(
            stream_id="invalid_feed",
            location="test",
            mass_flow_kg_s=-1.0,  # Invalid negative flow
            temperature_K=333.15,
            pressure_Pa=101325,
            composition={"Glucose": 0.33, "Fructose": 0.33, "Allulose": 0.34}
        )
        
        with pytest.raises(ValueError, match="Invalid mass flow rate"):
            design_smb_system(invalid_stream, standard_config)
    
    def test_error_handling_zero_feed_flow(self, standard_config):
        """Test error handling for zero feed flow rate."""
        invalid_stream = Stream(
            stream_id="zero_feed",
            location="test",
            mass_flow_kg_s=0.0,  # Zero flow
            temperature_K=333.15,
            pressure_Pa=101325,
            composition={"Glucose": 0.33, "Fructose": 0.33, "Allulose": 0.34}
        )
        
        with pytest.raises(ValueError, match="Invalid mass flow rate"):
            design_smb_system(invalid_stream, standard_config)
    
    def test_different_switching_times(self, standard_feed_stream):
        """Test effect of different switching times on column sizing."""
        # Test with shorter switching time (higher productivity)
        config_fast = SMBConfig(
            feed_flow_rate_m3_s=0.001,
            feed_concentration_ww=20.0,
            operating_temp_C=60.0,
            switching_time_min=2.0,  # Faster switching
            column_L_D_ratio=1.0
        )
        
        result_fast = design_smb_system(standard_feed_stream, config_fast)
        
        # Test with longer switching time (lower productivity)
        config_slow = SMBConfig(
            feed_flow_rate_m3_s=0.001,
            feed_concentration_ww=20.0,
            operating_temp_C=60.0,
            switching_time_min=10.0,  # Slower switching
            column_L_D_ratio=1.0
        )
        
        result_slow = design_smb_system(standard_feed_stream, config_slow)
        
        # Faster switching should require smaller columns
        assert result_fast["equipment_specs"]["total_resin_volume_m3"] < result_slow["equipment_specs"]["total_resin_volume_m3"]
    
    def test_different_feed_compositions(self, standard_config):
        """Test with different feed compositions."""
        # Test with high Allulose content
        feed_high_allulose = Stream(
            stream_id="high_allulose",
            location="test",
            mass_flow_kg_s=1.0,
            temperature_K=333.15,
            pressure_Pa=101325,
            composition={"Glucose": 0.1, "Fructose": 0.1, "Allulose": 0.8}
        )
        
        result_high = design_smb_system(feed_high_allulose, standard_config)
        
        # Test with low Allulose content
        feed_low_allulose = Stream(
            stream_id="low_allulose",
            location="test",
            mass_flow_kg_s=1.0,
            temperature_K=333.15,
            pressure_Pa=101325,
            composition={"Glucose": 0.45, "Fructose": 0.45, "Allulose": 0.1}
        )
        
        result_low = design_smb_system(feed_low_allulose, standard_config)
        
        # Both should maintain mass balance
        for result in [result_high, result_low]:
            extract = result["output_streams"]["extract"]
            raffinate = result["output_streams"]["raffinate"]
            total_out = extract.mass_flow_kg_s + raffinate.mass_flow_kg_s
            assert abs(total_out - 1.0) / 1.0 < 0.01
    
    def test_performance_metrics_calculation(self, standard_feed_stream, standard_config):
        """Test performance metrics calculations."""
        result = design_smb_system(standard_feed_stream, standard_config)
        
        metrics = result["performance_metrics"]
        
        # Check that all metrics are positive
        assert metrics["productivity_kg_day"] > 0
        assert metrics["eluent_consumption_m3_day"] > 0
        assert metrics["allulose_purity_percent"] > 0
        assert metrics["allulose_recovery_percent"] > 0
        
        # For ideal separation, purity should be 100%
        assert metrics["allulose_purity_percent"] == 100.0
        
        # For ideal separation, recovery should be 100%
        assert metrics["allulose_recovery_percent"] == 100.0
        
        # Check productivity calculation
        extract = result["output_streams"]["extract"]
        expected_productivity = extract.mass_flow_kg_s * extract.composition["Allulose"] * 86400
        assert abs(metrics["productivity_kg_day"] - expected_productivity) < 0.01
    
    def test_design_rationale_documentation(self, standard_feed_stream, standard_config):
        """Test that design rationale is properly documented."""
        result = design_smb_system(standard_feed_stream, standard_config)
        
        specs = result["equipment_specs"]
        
        # Check that design rationale exists
        assert "design_rationale" in specs
        
        rationale = specs["design_rationale"]
        
        # Check key rationale points
        assert "resin_selection" in rationale
        assert "operating_temperature" in rationale
        assert "column_configuration" in rationale
        assert "L/D_ratio" in rationale
        assert "m_values" in rationale
        assert "switching_time" in rationale
        assert "ideal_separation" in rationale
        
        # Check that ideal separation assumption is documented
        assert "ideal separation" in rationale["ideal_separation"].lower()
        assert "100%" in rationale["ideal_separation"]


def run_integration_test():
    """Run a comprehensive integration test."""
    print("\n" + "="*60)
    print("SMB MODEL INTEGRATION TEST")
    print("="*60)
    
    # Create test feed stream
    feed_stream = Stream(
        stream_id="integration_test_feed",
        location="test",
        mass_flow_kg_s=2.5,  # 2.5 kg/s
        temperature_K=333.15,  # 60°C
        pressure_Pa=101325,
        composition={
            "Glucose": 0.30,
            "Fructose": 0.35,
            "Allulose": 0.35
        },
        phase="liquid",
        bulk_density_kg_m3=1065.0
    )
    
    # Create test configuration
    config = SMBConfig(
        feed_flow_rate_m3_s=0.0025,
        feed_concentration_ww=25.0,
        operating_temp_C=60.0,
        operating_pressure_bar=6.0,
        beta_1=1.15,
        beta_2=1.15,
        beta_3=1.15,
        beta_4=1.15,
        switching_time_min=4.0,
        column_L_D_ratio=1.0
    )
    
    # Run the design
    print("\nRunning SMB design...")
    result = design_smb_system(feed_stream, config)
    
    # Print results
    print("\nDesign Results:")
    print("-" * 40)
    
    specs = result["equipment_specs"]
    print(f"System Type: {specs['type']}")
    print(f"Total Columns: {specs['total_columns']}")
    print(f"Column Diameter: {specs['column_diameter_m']:.3f} m")
    print(f"Column Length: {specs['column_length_m']:.3f} m")
    print(f"Total Resin Volume: {specs['total_resin_volume_m3']:.3f} m³")
    print(f"Switching Time: {specs['switching_time_min']:.1f} min")
    print(f"Pressure Drop: {specs['pressure_drop_bar']:.2f} bar")
    
    print("\nFlow Rates:")
    flow_rates = specs["flow_rates"]
    print(f"  Feed: {feed_stream.mass_flow_kg_s:.3f} kg/s")
    print(f"  Eluent: {flow_rates['Q_Eluent']:.6f} m³/s")
    print(f"  Extract: {flow_rates['Q_Extract']:.6f} m³/s")
    print(f"  Raffinate: {flow_rates['Q_Raffinate']:.6f} m³/s")
    
    print("\nPerformance:")
    metrics = result["performance_metrics"]
    print(f"  Allulose Productivity: {metrics['productivity_kg_day']:.2f} kg/day")
    print(f"  Eluent Consumption: {metrics['eluent_consumption_m3_day']:.2f} m³/day")
    print(f"  Allulose Purity: {metrics['allulose_purity_percent']:.1f}%")
    print(f"  Allulose Recovery: {metrics['allulose_recovery_percent']:.1f}%")
    
    # Verify mass balance
    extract = result["output_streams"]["extract"]
    raffinate = result["output_streams"]["raffinate"]
    total_out = extract.mass_flow_kg_s + raffinate.mass_flow_kg_s
    mass_balance_error = abs(total_out - feed_stream.mass_flow_kg_s) / feed_stream.mass_flow_kg_s * 100
    
    print(f"\nMass Balance Error: {mass_balance_error:.2f}%")
    
    # Check Triangle Theory constraints
    m_values = specs["m_values"]
    H_A = specs["henry_constants"]["Allulose"]
    H_B = specs["henry_constants"]["Glucose"]
    
    print("\nTriangle Theory Check:")
    print(f"  H_A (Allulose): {H_A:.3f}")
    print(f"  H_B (Glucose): {H_B:.3f}")
    print(f"  m1 > H_A: {m_values['m1']:.3f} > {H_A:.3f} = {m_values['m1'] > H_A}")
    print(f"  H_B < m2 < H_A: {H_B:.3f} < {m_values['m2']:.3f} < {H_A:.3f} = {H_B < m_values['m2'] < H_A}")
    print(f"  H_B < m3 < H_A: {H_B:.3f} < {m_values['m3']:.3f} < {H_A:.3f} = {H_B < m_values['m3'] < H_A}")
    print(f"  m4 < H_B: {m_values['m4']:.3f} < {H_B:.3f} = {m_values['m4'] < H_B}")
    
    # Overall test result
    test_passed = (
        mass_balance_error < 1.0 and
        metrics["allulose_purity_percent"] == 100.0 and
        metrics["allulose_recovery_percent"] == 100.0 and
        m_values["m1"] > H_A and
        H_B < m_values["m2"] < H_A and
        H_B < m_values["m3"] < H_A and
        m_values["m4"] < H_B
    )
    
    print("\n" + "="*60)
    if test_passed:
        print("INTEGRATION TEST: PASSED ✓")
    else:
        print("INTEGRATION TEST: FAILED ✗")
    print("="*60)
    
    return test_passed


if __name__ == "__main__":
    # Run the integration test
    success = run_integration_test()
    
    # Exit with appropriate code
    sys.exit(0 if success else 1)