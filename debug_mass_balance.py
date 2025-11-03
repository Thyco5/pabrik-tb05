# debug_mass_balance.py

from process_blocks.stream import Stream
from unit_operations.pbr_gi_model import simulate_gi_pbr, GIPBRConfig
from unit_operations.pbr_dae_model import simulate_dae_pbr, DAEPBRConfig

def debug_gi_mass_balance():
    print("=== DEBUGGING GI MASS BALANCE ===")
    # Create test input stream for GI reactor
    gi_input_stream = Stream(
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

    # Create test GI reactor configuration
    gi_config = GIPBRConfig(
        operating_temperature_K=333.15,  # 60°C
        operating_pressure_Pa=101325.0,
        particle_diameter_m=0.003,  # 3 mm
        catalyst_bulk_density_kg_m3=800.0,
        bed_porosity=0.4,
        L_D_ratio=4.0,
        De=5.1e-10,  # m²/s
        target_conversion=0.45,  # 45% conversion
        solver_method='LSODA', # Use stiff solver
        solver_rtol=1e-4, # Relaxed tolerance for root finding
        solver_atol=1e-6,
        enzyme_loading_mg_g=10.0,
        Vmax_umol_min_mg_protein=40.51,
        Km_mM=100.0,
        K_eq=1.0,
        Ed_J_mol=170000.0,
        kd_ref_d=0.1,
        T_ref_K=353.15,
        time_on_stream_days=30.0
    )

    # Run the simulation
    result = simulate_gi_pbr(gi_input_stream, gi_config)

    # Get input and output streams
    input_stream = gi_input_stream
    output_stream = result['output_stream']
    perf_metrics = result['performance_metrics']

    print(f"Input Stream Mass Flow: {input_stream.mass_flow_kg_s} kg/s")
    print(f"Input Stream Composition: {input_stream.composition}")
    print(f"Input Water Mass: {input_stream.mass_flow_kg_s * input_stream.composition.get('water', 0.0)} kg/s")
    print(f"Input Glucose Mass: {input_stream.mass_flow_kg_s * input_stream.composition.get('glucose', 0.0)} kg/s")
    print(f"Input Fructose Mass: {input_stream.mass_flow_kg_s * input_stream.composition.get('fructose', 0.0)} kg/s")
    print(f"---")
    print(f"Final Conversion (GI): {perf_metrics['glucose_conversion']}")
    print(f"---")
    print(f"Output Stream Mass Flow: {output_stream.mass_flow_kg_s} kg/s")
    print(f"Output Stream Composition: {output_stream.composition}")
    print(f"Output Water Mass: {output_stream.mass_flow_kg_s * output_stream.composition.get('water', 0.0)} kg/s")
    print(f"Output Glucose Mass: {output_stream.mass_flow_kg_s * output_stream.composition.get('glucose', 0.0)} kg/s")
    print(f"Output Fructose Mass: {output_stream.mass_flow_kg_s * output_stream.composition.get('fructose', 0.0)} kg/s")
    print(f"Output Total Sugar Mass (Glu+Fru): {output_stream.mass_flow_kg_s * output_stream.composition.get('glucose', 0.0) + output_stream.mass_flow_kg_s * output_stream.composition.get('fructose', 0.0)} kg/s")
    print(f"Output Total Mass (Water + Sugar): {output_stream.mass_flow_kg_s * output_stream.composition.get('water', 0.0) + (output_stream.mass_flow_kg_s * output_stream.composition.get('glucose', 0.0) + output_stream.mass_flow_kg_s * output_stream.composition.get('fructose', 0.0))} kg/s")
    print(f"---")
    print(f"Mass Balance Error (Input - Output Water): {input_stream.mass_flow_kg_s * input_stream.composition.get('water', 0.0) - output_stream.mass_flow_kg_s * output_stream.composition.get('water', 0.0)} kg/s")
    print(f"Mass Balance Error (Input Glucose - Output Glucose): {input_stream.mass_flow_kg_s * input_stream.composition.get('glucose', 0.0) - output_stream.mass_flow_kg_s * output_stream.composition.get('glucose', 0.0)} kg/s")
    print(f"Mass Balance Error (Input - Output Total): {input_stream.mass_flow_kg_s - output_stream.mass_flow_kg_s} kg/s")
    print("\n")

def debug_dae_mass_balance():
    print("=== DEBUGGING DAE MASS BALANCE ===")
    # Create test input stream for DAE reactor
    dae_input_stream = Stream(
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

    # Create test DAE reactor configuration
    dae_config = DAEPBRConfig(
        operating_temperature_K=333.15,  # 60°C
        operating_pressure_Pa=101325.0,
        particle_diameter_m=0.00075,  # 0.75 mm
        catalyst_bulk_density_kg_m3=700.0,
        bed_porosity=0.4,
        L_D_ratio=15.0,
        De=5.1e-10,  # m²/s
        target_conversion=0.30,  # 30% conversion
        solver_method='LSODA', # Use stiff solver
        solver_rtol=1e-4, # Relaxed tolerance for root finding
        solver_atol=1e-6,
        k_effective_kmol_m3_s=0.00899,
        K1_kmol_m3=0.2609,
        campaign_length_days=150.0
    )

    # Run the simulation
    result = simulate_dae_pbr(dae_input_stream, dae_config)

    # Get input and output streams
    input_stream = dae_input_stream
    output_stream = result['output_stream']
    perf_metrics = result['performance_metrics']

    print(f"Input Stream Mass Flow: {input_stream.mass_flow_kg_s} kg/s")
    print(f"Input Stream Composition: {input_stream.composition}")
    print(f"Input Water Mass: {input_stream.mass_flow_kg_s * input_stream.composition.get('water', 0.0)} kg/s")
    print(f"Input Fructose Mass: {input_stream.mass_flow_kg_s * input_stream.composition.get('fructose', 0.0)} kg/s")
    print(f"Input Allulose Mass: {input_stream.mass_flow_kg_s * input_stream.composition.get('allulose', 0.0)} kg/s")
    print(f"---")
    print(f"Final Conversion (DAE): {perf_metrics['fructose_conversion']}")
    print(f"---")
    print(f"Output Stream Mass Flow: {output_stream.mass_flow_kg_s} kg/s")
    print(f"Output Stream Composition: {output_stream.composition}")
    print(f"Output Water Mass: {output_stream.mass_flow_kg_s * output_stream.composition.get('water', 0.0)} kg/s")
    print(f"Output Fructose Mass: {output_stream.mass_flow_kg_s * output_stream.composition.get('fructose', 0.0)} kg/s")
    print(f"Output Allulose Mass: {output_stream.mass_flow_kg_s * output_stream.composition.get('allulose', 0.0)} kg/s")
    print(f"Output Total Sugar Mass (Fru+Allu): {output_stream.mass_flow_kg_s * output_stream.composition.get('fructose', 0.0) + output_stream.mass_flow_kg_s * output_stream.composition.get('allulose', 0.0)} kg/s")
    print(f"Output Total Mass (Water + Sugar): {output_stream.mass_flow_kg_s * output_stream.composition.get('water', 0.0) + (output_stream.mass_flow_kg_s * output_stream.composition.get('fructose', 0.0) + output_stream.mass_flow_kg_s * output_stream.composition.get('allulose', 0.0))} kg/s")
    print(f"---")
    print(f"Mass Balance Error (Input - Output Water): {input_stream.mass_flow_kg_s * input_stream.composition.get('water', 0.0) - output_stream.mass_flow_kg_s * output_stream.composition.get('water', 0.0)} kg/s")
    print(f"Mass Balance Error (Input Fructose - Output Fructose): {input_stream.mass_flow_kg_s * input_stream.composition.get('fructose', 0.0) - output_stream.mass_flow_kg_s * output_stream.composition.get('fructose', 0.0)} kg/s")
    print(f"Mass Balance Error (Input - Output Total): {input_stream.mass_flow_kg_s - output_stream.mass_flow_kg_s} kg/s")
    print("\n")

if __name__ == "__main__":
    debug_gi_mass_balance()
    debug_dae_mass_balance()
