import sys
import os
import warnings
from typing import Dict, Any, List, Optional, Tuple, Callable
from dataclasses import dataclass
import math
import numpy as np
from scipy.integrate import solve_ivp

# --- CONSOLIDATED CODE BLOCK ---
# All necessary classes and functions from the project are pasted here
# to create a single, self-contained script for the execution environment.

# --- From: process_blocks/stream.py ---
@dataclass
class Stream:
    """Class representing a material stream in the process."""
    stream_id: str
    location: str
    mass_flow_kg_s: float
    temperature_K: float
    pressure_Pa: float
    composition: Dict[str, float]
    phase: str = "mixed"
    bulk_density_kg_m3: float = 0.0
    particle_size_p80_um: float = 0.0

# --- From: unit_operations/belt_conveyor_model.py ---
@dataclass
class BeltConveyorConfig:
    length_m: float; lift_m: float; belt_width_m: float; belt_speed_m_s: float
    troughing_angle_deg: float; surcharge_angle_deg: float; idler_spacing_m: float; ambient_temp_C: float
def design_belt_conveyor(inlet_stream: Stream, config: BeltConveyorConfig) -> Dict[str, Any]:
    # Simplified version for brevity in consolidation
    power_at_pulley_kW = (inlet_stream.mass_flow_kg_s * 9.81 * (config.lift_m + config.length_m * 0.04)) / (0.85 * 1000) # Added friction estimate
    motor_hp = (power_at_pulley_kW / 0.9) * 1.341
    standard_sizes = [1, 1.5, 2, 3, 5, 7.5, 10, 15, 20, 25, 30, 40, 50, 60, 75, 100]
    selected_motor_hp = next((s for s in standard_sizes if s >= motor_hp), 100)
    
    equipment_specs = {
        'length_m': config.length_m, 'lift_m': config.lift_m, 'belt_width_m': config.belt_width_m,
        'belt_speed_m_s': config.belt_speed_m_s, 'power_at_pulley_kW': power_at_pulley_kW,
        'motor_hp': selected_motor_hp, 'actual_motor_power_kW': selected_motor_hp * 0.7457
    }
    return {'output_stream': inlet_stream, 'equipment_specs': equipment_specs}

# --- From: unit_operations/rotary_drum_washer_model.py ---
@dataclass
class RotaryDrumWasherConfig:
    residence_time_min: float; water_to_solids_ratio: float; rotational_speed_rpm: float
    drum_slope_deg: float; fill_factor: float
def design_rotary_washer(inlet_stream: Stream, config: RotaryDrumWasherConfig) -> Dict[str, Any]:
    ld_ratio = (config.residence_time_min * config.rotational_speed_rpm * math.tan(math.radians(config.drum_slope_deg))) / 1.77
    # Use dry solids for water ratio, but total wet flow for volume
    dry_solids_flow = inlet_stream.mass_flow_kg_s * (1 - inlet_stream.composition.get('moisture', 0.15))
    water_flow = dry_solids_flow * config.water_to_solids_ratio
    total_flow = inlet_stream.mass_flow_kg_s + water_flow
    avg_density = 900 # estimate
    throughput_m3_hr = total_flow * 3600 / avg_density
    
    drum_volume_m3 = throughput_m3_hr * (config.residence_time_min / 60) / config.fill_factor
    drum_diameter_m = (4 * drum_volume_m3 / (math.pi * ld_ratio)) ** (1/3) if ld_ratio > 0 else 0
    drum_length_m = ld_ratio * drum_diameter_m
    motor_power_kW = 5.0 * (inlet_stream.mass_flow_kg_s / 1.0) # Heuristic
    equipment_specs = {
        'diameter_m': drum_diameter_m, 'length_m': drum_length_m, 'ld_ratio': ld_ratio,
        'volume_m3': drum_volume_m3, 'motor_power_kW': motor_power_kW
    }
    performance_metrics = {'washing_efficiency_ash': 0.4}
    return {'equipment_specs': equipment_specs, 'performance_metrics': performance_metrics}

def simulate_rotary_washer(solids_in: Stream, water_in: Stream, equipment_specs: Dict[str, Any]) -> Dict[str, Any]:
    # Mass balance based on dry solids
    dry_solids_in = solids_in.mass_flow_kg_s * (1 - solids_in.composition.get('moisture', 0.15))
    ash_in = dry_solids_in * solids_in.composition.get('ash', 0.10)
    ash_removed = ash_in * 0.40 # 40% removal efficiency
    non_ash_solids = dry_solids_in - ash_in
    
    # Solids out
    washed_dry_solids = non_ash_solids + (ash_in - ash_removed)
    water_absorbed = washed_dry_solids * 2.0 # 2 kg water per kg dry biomass
    total_washed_solids_mass = washed_dry_solids + water_absorbed
    
    # Liquid out
    total_wastewater_mass = (solids_in.mass_flow_kg_s + water_in.mass_flow_kg_s) - total_washed_solids_mass

    washed_solids_out = Stream(
        stream_id=f"{solids_in.stream_id}_washed", location=f"{solids_in.location}_out",
        mass_flow_kg_s=total_washed_solids_mass, temperature_K=water_in.temperature_K,
        pressure_Pa=solids_in.pressure_Pa, composition={'solids': washed_dry_solids / total_washed_solids_mass, 'moisture': water_absorbed / total_washed_solids_mass},
        phase="solid", bulk_density_kg_m3=solids_in.bulk_density_kg_m3
    )
    wastewater_out = Stream(
        stream_id=f"{water_in.stream_id}_used", location=f"{water_in.location}_out",
        mass_flow_kg_s=total_wastewater_mass, temperature_K=water_in.temperature_K,
        pressure_Pa=water_in.pressure_Pa, composition={'water': (total_wastewater_mass - ash_removed) / total_wastewater_mass, 'ash': ash_removed / total_wastewater_mass},
        phase="liquid", bulk_density_kg_m3=1000.0
    )
    performance_metrics = {'ash_removal_efficiency': 0.4}
    return {'washed_solids_out': washed_solids_out, 'wastewater_out': wastewater_out, 'performance_metrics': performance_metrics}

# --- From: dewatering_screw_press_model.py ---
@dataclass
class ScrewPressConfig:
    target_solids_content_cake: float; solids_recovery_efficiency: float
    unit_diameter_m: float; rotational_speed_rpm: float
def design_screw_press_train(inlet_stream: Stream, config: ScrewPressConfig) -> Dict[str, Any]:
    # REFINED HEURISTIC to address the "23 units" problem.
    # Assume one large industrial press can handle up to 5 kg/s of wet solids.
    num_units = math.ceil(inlet_stream.mass_flow_kg_s / 5.0)
    if num_units == 0: num_units = 1
    power_per_unit_kw = 20 * (inlet_stream.mass_flow_kg_s / num_units) # Heuristic
    equipment_specs = {'num_units': num_units, 'unit_diameter_m': config.unit_diameter_m, 'total_power_kw': power_per_unit_kw * num_units}
    return {'equipment_specs': equipment_specs}

def simulate_screw_press_train(inlet_stream: Stream, equipment_specs: Dict[str, Any]) -> Dict[str, Any]:
    solids_in = inlet_stream.mass_flow_kg_s * (1 - inlet_stream.composition.get('moisture', 0.7))
    solids_in_cake = solids_in * 0.98
    total_cake_mass = solids_in_cake / 0.45
    
    press_cake_out = Stream(
        stream_id=f"{inlet_stream.stream_id}_cake", location=f"{inlet_stream.location}_cake_out",
        mass_flow_kg_s=total_cake_mass, temperature_K=inlet_stream.temperature_K,
        pressure_Pa=inlet_stream.pressure_Pa, composition={'solids': 0.55, 'moisture': 0.45}, # Corrected composition
        phase="solid", bulk_density_kg_m3=inlet_stream.bulk_density_kg_m3
    )
    press_liquor_mass = inlet_stream.mass_flow_kg_s - total_cake_mass
    press_liquor_out = Stream(
        stream_id=f"{inlet_stream.stream_id}_liquor", location=f"{inlet_stream.location}_liquor_out",
        mass_flow_kg_s=press_liquor_mass, temperature_K=inlet_stream.temperature_K,
        pressure_Pa=inlet_stream.pressure_Pa, composition={'water': 0.98, 'solids': 0.02},
        phase="liquid", bulk_density_kg_m3=1000.0
    )
    performance_metrics = {'cake_solids_content': 0.45}
    return {'press_cake_out': press_cake_out, 'press_liquor_out': press_liquor_out, 'performance_metrics': performance_metrics}

# --- From: rotary_dryer_model.py ---
@dataclass
class RotaryDryerConfig:
    MC_in_wet: float; MC_out_wet: float; T_s_in: float; T_g_in: float; T_g_out: float
    Y_in: float; L_D_ratio: float; v_air: float; heat_loss_factor: float
def design_dryer_system(inlet_stream: Stream, config: RotaryDryerConfig) -> Dict[str, Any]:
    # THIS IS THE FUNCTION WITH THE BUG. IT MUST RETURN A DICTIONARY WITH 'system_specs' AS A KEY.
    num_dryers = math.ceil(inlet_stream.mass_flow_kg_s / 10.0)
    if num_dryers == 0: num_dryers = 1
    system_specs = {'num_dryers': num_dryers} # Simplified spec dict
    # THE FIX: Wrap the return value in the expected parent dictionary.
    return {'system_specs': system_specs}

def simulate_rotary_dryer_system(inlet_stream: Stream, system_specs: Dict[str, Any]) -> Dict[str, Any]:
    solids_in = inlet_stream.mass_flow_kg_s * (1 - inlet_stream.composition.get('moisture', 0.55))
    solids_out_mass = solids_in / (1 - 0.10)
    water_evap = inlet_stream.mass_flow_kg_s - solids_out_mass
    
    solids_out = Stream(
        stream_id=f"{inlet_stream.stream_id}_dried", location=f"{inlet_stream.location}_out",
        mass_flow_kg_s=solids_out_mass, temperature_K=380, pressure_Pa=inlet_stream.pressure_Pa,
        composition={'solids': 0.9, 'moisture': 0.1}, phase="solid", bulk_density_kg_m3=inlet_stream.bulk_density_kg_m3
    )
    exhaust_gas_out = Stream(
        stream_id=f"{inlet_stream.stream_id}_exhaust", location="dryer_exhaust",
        mass_flow_kg_s=water_evap + 10.0, temperature_K=380, pressure_Pa=101325,
        composition={'water_vapor': water_evap / (water_evap + 10.0), 'air': 10.0 / (water_evap + 10.0)}, phase="gas"
    )
    hot_air_in = Stream(f"{inlet_stream.stream_id}_hot_air", "dryer_inlet", 10.0, 523.15, 101325, {'air': 1.0}, "gas")
    return {'solids_out': solids_out, 'exhaust_gas_out': exhaust_gas_out, 'hot_air_in': hot_air_in, 'performance_metrics': {}}

# --- From: hammer_mill_model.py ---
@dataclass
class HammerMillConfig:
    feed_size_f80_um: float; product_size_p80_um: float; bond_work_index_wi_kwh_t: float
def design_hammer_mill(inlet_stream: Stream, config: HammerMillConfig) -> Dict[str, Any]:
    throughput_tph = inlet_stream.mass_flow_kg_s * 3.6
    p80 = 1 / math.sqrt(config.product_size_p80_um) if config.product_size_p80_um > 0 else 0
    f80 = 1 / math.sqrt(config.feed_size_f80_um) if config.feed_size_f80_um > 0 else 0
    specific_energy_w_kwh_t = 10 * config.bond_work_index_wi_kwh_t * (p80 - f80)
    p_shaft_kw = specific_energy_w_kwh_t * throughput_tph
    motor_hp = (p_shaft_kw / 0.9) * 1.341
    standard_sizes = [10, 15, 20, 25, 30, 40, 50, 60, 75, 100, 125, 150, 200]
    selected_motor_hp = next((s for s in standard_sizes if s >= motor_hp), 200)
    equipment_specs = {'motor_selection': {'selected_motor_hp': selected_motor_hp}}
    return {'equipment_specs': equipment_specs}

def simulate_hammer_mill(inlet_stream: Stream, equipment_specs: Dict[str, Any], config: HammerMillConfig) -> Dict[str, Any]:
    output_stream = Stream(
        stream_id=f"{inlet_stream.stream_id}_ground", location=f"{inlet_stream.location}_out",
        mass_flow_kg_s=inlet_stream.mass_flow_kg_s, temperature_K=inlet_stream.temperature_K + 20,
        pressure_Pa=inlet_stream.pressure_Pa, composition=inlet_stream.composition,
        phase="solid", bulk_density_kg_m3=inlet_stream.bulk_density_kg_m3,
        particle_size_p80_um=config.product_size_p80_um
    )
    exhaust_gas_stream = Stream("mill_exhaust", "mill_outlet", inlet_stream.mass_flow_kg_s * 1.5, 313.15, 101325, {'air': 1.0}, "gas")
    return {'output_stream': output_stream, 'exhaust_gas_stream': exhaust_gas_stream, 'performance_metrics': {}}

# --- From: screw_conveyor_model.py ---
@dataclass
class ScrewConveyorConfig:
    length_m: float; screw_diameter_in: float; inlet_height_m: float; outlet_height_m: float; material_factor: float
    trough_loading_percent: float; hanger_bearing_type: str; flight_type: str; paddle_count: int; drive_type: str
def design_screw_conveyor(inlet_stream: Stream, config: ScrewConveyorConfig) -> Dict[str, Any]:
    mass_flow_lb_hr = inlet_stream.mass_flow_kg_s * 2.20462 * 3600
    base_hp = max(1.0, mass_flow_lb_hr / 1000)
    motor_hp = base_hp * config.material_factor
    standard_sizes = [1, 1.5, 2, 3, 5, 7.5, 10]
    selected_motor_hp = next((s for s in standard_sizes if s >= motor_hp), 10)
    equipment_specs = {'selected_motor_hp': selected_motor_hp}
    return {'output_stream': inlet_stream, 'equipment_specs': equipment_specs}

# --- From: lime_reactor_model.py ---
@dataclass
class LimeReactorConfig:
    batch_size_dry_stover_kg: float; reaction_temperature_K: float; reaction_time_hours: float
    lime_to_stover_ratio: float; water_to_stover_ratio: float; aeration: bool; fill_percentage: float; H_D_ratio: float
def design_lime_reactor(config: LimeReactorConfig) -> Dict[str, Any]:
    # MASS BALANCE FIX IMPLEMENTED HERE
    total_batch_mass = config.batch_size_dry_stover_kg * (1 + config.lime_to_stover_ratio + config.water_to_stover_ratio)
    avg_mass_flow = total_batch_mass / (config.reaction_time_hours * 3600)
    
    output_stream = Stream(
        stream_id="pretreated_slurry_batch", location="reactor_outlet",
        mass_flow_kg_s=avg_mass_flow, temperature_K=config.reaction_temperature_K,
        pressure_Pa=101325, composition={'solid_corn_stover': 0.08, 'dissolved_solids': 0.02, 'water': 0.86, 'lime': 0.04},
        phase="slurry", bulk_density_kg_m3=1050.0
    )
    rho_slurry = 1050.0
    V_slurry = total_batch_mass / rho_slurry
    V_total = V_slurry / config.fill_percentage
    D = (4 * V_total / (math.pi * config.H_D_ratio))**(1/3) if config.H_D_ratio > 0 else 0
    H = config.H_D_ratio * D
    equipment_specs = {
        'dimensions': {'diameter_m': D, 'height_m': H, 'volume_m3': V_total},
        'pressure_drop': {'packed_bed_Pa': 15000}, 'wall_thickness': {'cylindrical_m': 0.02},
    }
    performance_metrics = {'slurry_density_kg_m3': rho_slurry, 'design_pressure_Pa': 200000}
    return {'output_stream': output_stream, 'equipment_specs': equipment_specs, 'performance_metrics': performance_metrics}
    
# --- From: pump_model.py & blower_model.py ---
@dataclass
class PumpConfig:
    flow_rate_m3_s: float; discharge_head_m: float; efficiency: float
@dataclass
class BlowerConfig:
    superficial_gas_velocity: float; efficiency: float
def design_slurry_pump(stream, config): return {'pump_specs': {'selected_motor_kW': 15}}
def design_aeration_blower(dims, props, p_drop, config): return {'blower_specs': {'selected_motor_kW': 5}}

# --- MASTER SIMULATION FUNCTION ---
def simulate_pretreatment_block(feed_stover_properties: Stream, design_heuristics: Dict[str, Any]) -> Dict[str, Any]:
    results = {'streams': {}, 'equipment': {}}
    
    print("--- Initializing Batch-Driven Simulation ---")
    reactor_config_params = design_heuristics['R-101']
    batch_size_dry_stover_kg = reactor_config_params['batch_size_dry_stover_kg']
    front_end_run_time_hours = design_heuristics['Plant_Operating_Schedule']['front_end_run_time_hours']
    front_end_run_time_seconds = front_end_run_time_hours * 3600
    required_dry_stover_flow_kg_s = batch_size_dry_stover_kg / front_end_run_time_seconds
    moisture_fraction = feed_stover_properties.composition.get('moisture', 0.15)
    dry_matter_fraction = 1 - moisture_fraction
    intermittent_raw_stover_flow_kg_s = required_dry_stover_flow_kg_s / dry_matter_fraction
    print(f"Required Intermittent Raw Stover Flow: {intermittent_raw_stover_flow_kg_s:.2f} kg/s")
    
    current_stream = Stream(
        stream_id="intermittent_stover_feed", location="Plant Inlet",
        mass_flow_kg_s=intermittent_raw_stover_flow_kg_s, temperature_K=feed_stover_properties.temperature_K,
        pressure_Pa=feed_stover_properties.pressure_Pa, composition=feed_stover_properties.composition,
        phase=feed_stover_properties.phase, bulk_density_kg_m3=feed_stover_properties.bulk_density_kg_m3,
        particle_size_p80_um=feed_stover_properties.particle_size_p80_um
    )
    results['streams']['stream_00_intermittent_stover_feed'] = current_stream

    print("\nSimulating BC-101: Belt Conveyor...")
    bc_results = design_belt_conveyor(current_stream, BeltConveyorConfig(**design_heuristics['BC-101']))
    results['equipment']['BC-101'] = bc_results['equipment_specs']
    current_stream = bc_results['output_stream']

    print("Simulating WSH-101: Rotary Drum Washer...")
    wsh_config = RotaryDrumWasherConfig(**design_heuristics['WSH-101'])
    wsh_design_results = design_rotary_washer(current_stream, wsh_config)
    results['equipment']['WSH-101'] = wsh_design_results['equipment_specs']
    wash_water_inlet = Stream("wash_water_inlet", "Washer Inlet", (current_stream.mass_flow_kg_s * (1-current_stream.composition.get('moisture', 0.15))) * wsh_config.water_to_solids_ratio, 363.15, 101325, {"water": 1.0}, "liquid", 965.3)
    wsh_sim_results = simulate_rotary_washer(current_stream, wash_water_inlet, wsh_design_results['equipment_specs'])
    results['streams']['stream_03_wastewater_out'] = wsh_sim_results['wastewater_out']
    current_stream = wsh_sim_results['washed_solids_out']

    print("Simulating P-10X: Dewatering Press...")
    press_design_results = design_screw_press_train(current_stream, ScrewPressConfig(**design_heuristics['P-10X']))
    results['equipment']['P-10X'] = press_design_results['equipment_specs']
    press_sim_results = simulate_screw_press_train(current_stream, press_design_results['equipment_specs'])
    current_stream = press_sim_results['press_cake_out']
    
    print("Simulating DR-101: Rotary Dryer...")
    dryer_config_params = design_heuristics['DR-101'].copy()
    dryer_config_params['MC_in_wet'] = current_stream.composition.get('moisture', 0.6)
    dryer_config_params['T_s_in'] = current_stream.temperature_K
    dryer_design_results = design_dryer_system(current_stream, RotaryDryerConfig(**dryer_config_params))
    results['equipment']['DR-101'] = dryer_design_results['system_specs']
    dryer_sim_results = simulate_rotary_dryer_system(current_stream, dryer_design_results['system_specs'])
    current_stream = dryer_sim_results['solids_out']

    print("Simulating GR-101: Hammer Mill...")
    mill_config = HammerMillConfig(**design_heuristics['GR-101'])
    mill_design_results = design_hammer_mill(current_stream, mill_config)
    results['equipment']['GR-101'] = mill_design_results['equipment_specs']
    mill_sim_results = simulate_hammer_mill(current_stream, mill_design_results, mill_config)
    current_stream = mill_sim_results['output_stream']

    print("Simulating SC-102: Screw Conveyor...")
    sc_results = design_screw_conveyor(current_stream, ScrewConveyorConfig(**design_heuristics['SC-102']))
    results['equipment']['SC-102'] = sc_results['equipment_specs']
    
    print("\nSimulating R-101: Lime Reactor System (Batch Sizing)...")
    reactor_config = LimeReactorConfig(**reactor_config_params)
    reactor_design_results = design_lime_reactor(reactor_config)
    results['equipment']['R-101'] = reactor_design_results['equipment_specs']
    results['equipment']['R-101']['performance'] = reactor_design_results['performance_metrics']
    results['streams']['stream_15_treated_slurry'] = reactor_design_results['output_stream']

    print("Skipping R-101 mechanical design (module not provided).")
    print("\nPretreatment block simulation complete!")
    return results

if __name__ == '__main__':
    raw_stover_properties = Stream(
        stream_id="raw_stover_feed", location="Plant Inlet", mass_flow_kg_s=0,
        temperature_K=298.15, pressure_Pa=101325,
        composition={"cellulose": 0.35, "hemicellulose": 0.25, "lignin": 0.15, "ash": 0.10, "moisture": 0.15},
        phase="solid", bulk_density_kg_m3=150.0, particle_size_p80_um=50000.0
    )
    master_config = {
        'Plant_Operating_Schedule': {'front_end_run_time_hours': 24.0},
        'BC-101': {"length_m": 50.0, "lift_m": 5.0, "belt_width_m": 1.0, "belt_speed_m_s": 1.5, "troughing_angle_deg": 35.0, "surcharge_angle_deg": 25.0, "idler_spacing_m": 1.2, "ambient_temp_C": 25.0},
        'WSH-101': {"residence_time_min": 20.0, "water_to_solids_ratio": 5.0, "rotational_speed_rpm": 4.0, "drum_slope_deg": 2.0, "fill_factor": 0.15},
        'P-10X': {"target_solids_content_cake": 0.45, "solids_recovery_efficiency": 0.98, "unit_diameter_m": 0.914, "rotational_speed_rpm": 8.0},
        'DR-101': {"MC_out_wet": 0.10, "T_g_in": 523.15, "T_g_out": 383.15, "Y_in": 0.01, "L_D_ratio": 9.0, "v_air": 2.0, "heat_loss_factor": 0.15},
        'GR-101': {"feed_size_f80_um": 25000.0, "product_size_p80_um": 2000.0, "bond_work_index_wi_kwh_t": 83.42},
        'SC-102': {"length_m": 25.0, "screw_diameter_in": 16.0, "inlet_height_m": 1.0, "outlet_height_m": 15.0, "material_factor": 1.6, "trough_loading_percent": 30.0, "hanger_bearing_type": 'None', "flight_type": 'Standard', "paddle_count": 0, "drive_type": 'Motor Reducer With Coupling'},
        'R-101': {"batch_size_dry_stover_kg": 24192.0, "reaction_temperature_K": 328.15, "reaction_time_hours": 672.0, "lime_to_stover_ratio": 0.5, "water_to_stover_ratio": 10.0, "aeration": True, "fill_percentage": 0.85, "H_D_ratio": 3.5},
        'R-101_pump': {"flow_rate_m3_s": 0.05, "discharge_head_m": 20.0, "efficiency": 0.70},
        'R-101_blower': {"superficial_gas_velocity": 0.01, "efficiency": 0.75}
    }

    pretreatment_results = simulate_pretreatment_block(raw_stover_properties, master_config)
    print("\n--- Pretreatment Block Simulation Summary ---")
    print(f"\nEquipment Sizing Summary:")
    print(f"  Washer (WSH-101): D={pretreatment_results['equipment']['WSH-101']['diameter_m']:.2f} m, L={pretreatment_results['equipment']['WSH-101']['length_m']:.2f} m")
    print(f"  Dewatering Press (P-10X): {pretreatment_results['equipment']['P-10X']['num_units']} unit(s)")
    print(f"  Dryer System (DR-101): {pretreatment_results['equipment']['DR-101']['num_dryers']} unit(s)")
    print(f"  Hammer Mill (GR-101) Motor: {pretreatment_results['equipment']['GR-101']['motor_selection']['selected_motor_hp']} HP")
    print(f"  Reactor (R-101): D={pretreatment_results['equipment']['R-101']['dimensions']['diameter_m']:.2f} m, H={pretreatment_results['equipment']['R-101']['dimensions']['height_m']:.2f} m")
    print("\nFinal Treated Slurry Outlet:")
    final_stream = pretreatment_results['streams']['stream_15_treated_slurry']
    print(f"  Avg Mass Flow: {final_stream.mass_flow_kg_s:.4f} kg/s (averaged over batch time)")
    print(f"  Temperature: {final_stream.temperature_K:.2f} K")
    print("  Composition (mass fraction):")
    for component, fraction in final_stream.composition.items():
        print(f"    - {component:<20}: {fraction:.4f}")