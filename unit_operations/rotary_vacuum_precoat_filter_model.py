"""
Rotary Vacuum Precoat Filter (RVPF) Model for D-Allulose Plant Simulation

This module implements the calculations for rotary vacuum precoat filter design,
including sizing, washing efficiency using the Displacement Ratio model, and power requirements.

References:
[1] Soares, J. et al. (2024). "Sustainability Contribution of using filter-cake and vinasse as a source of nutrients for sustainable agriculture: a review."
[2] Hibbert, J. (2006). "Rotary Drum Vacuum Filters for Production of Wallboard-Grade Gypsum."
[3] Pacheco, J. et al. (2006). "Operational evaluation of rotary drum vacuum filters for brownstock washing using basic filtration parameters."
[4] Gertenbach, D. (2009). "Scale-up issues from bench to pilot."
[5] Byrd, N. & Hurter, A. "Simplified Pulping Bleaching Process for Pith-Containing Nonwoods: Trials on Whole Corn Stalks."
[6] Huttunen, J. et al. (2017). "Specific energy consumption of cake dewatering with vacuum filters."
[7] Krauss-Maffei (2021). "Vacuum Drum Filter TSF Brochure."
[8] EP-Minerals. "Rotary Vacuum Precoat Filter Operation Guide."
[9] Singh, S.P. (1996). "Pulp Washing on Double Wire Presses." IPPTA Vol.-8, No.-3, September 1996.
"""

from dataclasses import dataclass
from typing import Dict, Any, Optional, List, Tuple
import math
import warnings
from process_blocks.stream import Stream


@dataclass
class RotaryVacuumPrecoatFilterConfig:
    """Configuration parameters for rotary vacuum precoat filter design."""
    # Process parameters
    target_cake_moisture: float = 0.65  # Target outlet cake moisture content (w/w)
    dilution_factor: float = 2.5  # Dilution factor (kg wash water/kg dry solids)
    stage_efficiency: float = 1.2  # Stage efficiency parameter for washing
    solids_capture_efficiency: float = 0.995  # Solids capture efficiency
    
    # Design parameters
    filtration_rate: float = 60.0  # Filtration rate (kg dry solids/hr/m²)
    ld_ratio: float = 1.5  # Length-to-diameter ratio
    
    # Operating parameters
    drum_speed_rpm: float = 0.25  # Drum speed (revolutions per minute)
    vacuum_level_inhg: float = 15.0  # Vacuum level (inches of Hg)
    cake_thickness_in: float = 0.375  # Cake thickness (inches)
    
    # Vacuum pump parameters
    specific_airflow_rate: float = 3.0  # Specific airflow rate (acfm/sq.ft.)
    
    # Drum drive parameters
    specific_power_constant: float = 0.1  # Specific power constant (kW/m²)
    
    # Precoat parameters
    precoat_material: str = "diatomaceous_earth"  # Precoat material
    precoat_thickness_mm: float = 50.0  # Precoat thickness (mm)
    knife_advance_rate: float = 0.004  # Knife advance rate (inches/revolution)


@dataclass
class RotaryVacuumPrecoatFilterResults:
    """Results from rotary vacuum precoat filter calculations."""
    output_stream: Stream
    filtrate_stream: Stream
    equipment_specs: Dict[str, Any]
    performance_metrics: Dict[str, Any]
    warnings: List[str]


def normalize_composition(composition: Dict[str, float]) -> Dict[str, float]:
    """
    Normalize composition fractions to ensure they sum to 1.0.
    
    Args:
        composition: Dictionary of component names and their mass fractions
        
    Returns:
        Normalized composition dictionary
    """
    total = sum(composition.values())
    if total <= 0:
        return composition
    
    normalized = {}
    for component, fraction in composition.items():
        normalized[component] = fraction / total
    
    return normalized


def categorize_components(composition: Dict[str, float], total_mass_flow: float) -> Tuple[List[Tuple[str, float]], List[Tuple[str, float]], List[Tuple[str, float]], float, float, float]:
    """
    Categorize components by phase based on naming conventions or known solid components.
    
    Args:
        composition: Dictionary of component names and their mass fractions
        total_mass_flow: Total mass flow rate (kg/s)
        
    Returns:
        Tuple containing:
        - List of solid components (name, fraction)
        - List of dissolved components (name, fraction)
        - List of water components (name, fraction)
        - Solid mass flow rate (kg/s)
        - Dissolved mass flow rate (kg/s)
        - Water mass flow rate (kg/s)
    """
    solid_components = []
    dissolved_components = []
    water_components = []
    
    # Known solid components list (for non-tagged components)
    known_solids = [
        'lignin', 'glucan', 'xylan', 'ash', 'protein', 'other', 
        'color_polymers', 'hmf', 'furfural', 
        'vanillin', 'syringaldehyde', 'acetyl'
    ]
    
    for component, fraction in composition.items():
        # Check for phase tags first
        if '(s)' in component or '_solid' in component:
            solid_components.append((component, fraction))
        elif 'water' in component.lower() or 'moisture' in component.lower():
            water_components.append((component, fraction))
        elif '(aq)' in component or '_liquid' in component:
            dissolved_components.append((component, fraction))
        else:
            # For non-tagged components, use the known solids list
            if component.lower() in known_solids:
                solid_components.append((component, fraction))
            else:
                dissolved_components.append((component, fraction))
    
    # Calculate mass flows for each category
    solid_flow = total_mass_flow * sum(frac for _, frac in solid_components)
    dissolved_flow = total_mass_flow * sum(frac for _, frac in dissolved_components)
    water_flow = total_mass_flow * sum(frac for _, frac in water_components)
    
    return solid_components, dissolved_components, water_components, solid_flow, dissolved_flow, water_flow


def calculate_displacement_ratio(dilution_factor: float, liquor_to_pulp_ratio: float, stage_efficiency: float) -> float:
    """
    Calculate the displacement ratio using Cullinan's equation.
    
    Formula: DR = 1 - exp{-E (1 + DF / L)}
    Where E is stage efficiency, DF is dilution factor, and L is liquor to pulp ratio
    
    Args:
        dilution_factor: Dilution factor (kg wash water/kg dry solids)
        liquor_to_pulp_ratio: Liquor to pulp ratio (kg liquor/kg dry solids)
        stage_efficiency: Stage efficiency parameter
        
    Returns:
        Displacement ratio (fraction)
        
    References:
    [9] Singh, S.P. (1996). "Pulp Washing on Double Wire Presses." IPPTA Vol.-8, No.-3, September 1996.
    """
    # Calculate displacement ratio using Cullinan's equation
    dr = 1 - math.exp(-stage_efficiency * (1 + dilution_factor / liquor_to_pulp_ratio))
    
    return dr


def calculate_cake_moisture(base_moisture: float, filtration_rate: float) -> float:
    """
    Calculate the outlet cake moisture content based on the filtration rate.
    
    Higher filtration rates lead to higher moisture content due to reduced drying time.
    
    Args:
        base_moisture: Base moisture content at reference filtration rate
        filtration_rate: Actual filtration rate (kg dry solids/hr/m²)
        
    Returns:
        Outlet cake moisture content (fraction)
        
    References:
    [7] EP-Minerals. "Rotary Vacuum Precoat Filter Operation Guide."
    """
    # Reference filtration rate (kg dry solids/hr/m²)
    reference_rate = 60.0
    
    # Moisture sensitivity factor (how much moisture changes with filtration rate)
    sensitivity_factor = 0.1  # 10% change in moisture per 10 kg/hr/m² change in rate
    
    # Calculate actual moisture content
    rate_difference = filtration_rate - reference_rate
    moisture_adjustment = sensitivity_factor * (rate_difference / 10.0)
    actual_moisture = base_moisture * (1.0 + moisture_adjustment)
    
    # Ensure moisture is within physical limits
    actual_moisture = max(0.5, min(0.8, actual_moisture))
    
    return actual_moisture


def calculate_filter_area(mass_flow_kg_s: float, filtration_rate: float) -> float:
    """
    Calculate the required filter area based on mass flow rate and filtration rate.
    
    Args:
        mass_flow_kg_s: Mass flow rate of dry solids (kg/s)
        filtration_rate: Filtration rate (kg dry solids/hr/m²)
        
    Returns:
        Required filter area (m²)
    """
    # Convert mass flow rate to kg/hr
    mass_flow_kg_hr = mass_flow_kg_s * 3600
    
    # Calculate required filter area
    filter_area_m2 = mass_flow_kg_hr / filtration_rate
    
    return filter_area_m2


def calculate_drum_dimensions(filter_area: float, ld_ratio: float) -> Dict[str, float]:
    """
    Calculate the drum dimensions based on filter area and L/D ratio.
    
    Args:
        filter_area: Filter area (m²)
        ld_ratio: Length-to-diameter ratio
        
    Returns:
        Dictionary containing drum dimensions:
        - diameter_m: Drum diameter in meters
        - length_m: Drum length in meters
        - area_m2: Filter area in m²
        
    References:
    [7] Krauss-Maffei (2021). "Vacuum Drum Filter TSF Brochure."
    """
    # Calculate drum dimensions
    # Filter area = π * D * L
    # With L/D ratio = ld_ratio, we have L = ld_ratio * D
    # So, Filter area = π * D * (ld_ratio * D) = π * ld_ratio * D²
    # Solving for D: D = sqrt(Filter area / (π * ld_ratio))
    
    diameter_m = math.sqrt(filter_area / (math.pi * ld_ratio))
    length_m = ld_ratio * diameter_m
    
    # Recalculate area to verify
    calculated_area = math.pi * diameter_m * length_m
    
    return {
        'diameter_m': diameter_m,
        'length_m': length_m,
        'area_m2': calculated_area
    }


def calculate_vacuum_pump_power(filter_area: float, specific_airflow_rate: float, vacuum_level_inhg: float) -> Dict[str, float]:
    """
    Calculate the vacuum pump power requirements using the empirical model from the AI report.
    
    Args:
        filter_area: Filter area (m²)
        specific_airflow_rate: Specific airflow rate (acfm/sq.ft.)
        vacuum_level_inhg: Vacuum level (inches of Hg)
        
    Returns:
        Dictionary containing vacuum pump specifications:
        - airflow_acfm: Airflow rate in acfm
        - airflow_m3_hr: Airflow rate in m³/hr
        - power_kW: Power requirement in kW
        
    References:
    [6] Huttunen, J. et al. (2017). "Specific energy consumption of cake dewatering with vacuum filters."
    """
    # Convert filter area from m² to sq.ft.
    filter_area_sqft = filter_area * 10.7639
    
    # Calculate total airflow rate
    airflow_acfm = specific_airflow_rate * filter_area_sqft
    
    # Convert to m³/hr
    airflow_m3_hr = airflow_acfm * 1.699
    
    # Implement the empirical model from the AI report
    
    # Step 1: Calculate air density at operating vacuum pressure
    # Standard atmospheric pressure = 101325 Pa = 29.92 inHg
    # Operating pressure = atmospheric pressure - vacuum level
    atmospheric_pressure_inhg = 29.92
    operating_pressure_inhg = atmospheric_pressure_inhg - vacuum_level_inhg
    
    # Convert to absolute pressure in Pa
    operating_pressure_pa = operating_pressure_inhg * 3386.39  # 1 inHg = 3386.39 Pa
    
    # Air density at operating pressure (assuming ideal gas at 25°C)
    # ρ = P * M / (R * T)
    # Where P = pressure, M = molar mass of air (0.029 kg/mol), R = gas constant (8.314 J/mol·K), T = temperature
    temperature_K = 298.15  # 25°C
    air_density = operating_pressure_pa * 0.029 / (8.314 * temperature_K)
    
    # Step 2: Convert volumetric airflow to mass flow rate
    # Convert m³/hr to m³/s
    airflow_m3_s = airflow_m3_hr / 3600
    # Calculate mass flow rate in kg/s
    mass_flow_kg_s = air_density * airflow_m3_s
    # Convert to kg/hr
    mass_flow_kg_hr = mass_flow_kg_s * 3600
    
    # Step 3: Calculate the Size Factor (SF)
    # Convert vacuum level from inHg to torr (1 inHg = 25.4 torr)
    operating_pressure_torr = operating_pressure_inhg * 25.4
    # Calculate SF = m / P
    size_factor = mass_flow_kg_hr / operating_pressure_torr
    
    # Step 4: Calculate the Brake Power
    # BkW = 21.4 * (SF ** 0.924)
    brake_power_kW = 21.4 * (size_factor ** 0.924)
    
    # Step 5: Account for motor efficiency
    motor_efficiency = 0.9  # 90% efficiency
    electrical_power_kW = brake_power_kW / motor_efficiency
    
    return {
        'airflow_acfm': airflow_acfm,
        'airflow_m3_hr': airflow_m3_hr,
        'mass_flow_kg_hr': mass_flow_kg_hr,
        'size_factor': size_factor,
        'brake_power_kW': brake_power_kW,
        'electrical_power_kW': electrical_power_kW,
        'power_kW': electrical_power_kW  # For backward compatibility
    }


def calculate_drum_drive_power(filter_area: float, specific_power_constant: float) -> float:
    """
    Calculate the drum drive power requirements.
    
    Formula: Power_drive (kW) = C * Filter_Area (m²)
    Where C is the specific power constant
    
    Args:
        filter_area: Filter area (m²)
        specific_power_constant: Specific power constant (kW/m²)
        
    Returns:
        Drum drive power requirement in kW
        
    References:
    [7] Krauss-Maffei (2021). "Vacuum Drum Filter TSF Brochure."
    """
    # Calculate power requirement
    power_kW = specific_power_constant * filter_area
    
    return power_kW


def design_rotary_vacuum_precoat_filter(inlet_stream: Stream, config: RotaryVacuumPrecoatFilterConfig) -> Dict[str, Any]:
    """
    Design a rotary vacuum precoat filter for dewatering corn stover.
    """
    # Initialize warnings list
    warning_messages = []
    
    try:
        # Input validation
        if inlet_stream.mass_flow_kg_s <= 0:
            raise ValueError(f"Invalid mass flow rate: {inlet_stream.mass_flow_kg_s} kg/s")
        if inlet_stream.temperature_K < 273.15:
            raise ValueError(f"Temperature too low: {inlet_stream.temperature_K} K")
        if inlet_stream.bulk_density_kg_m3 <= 0:
            raise ValueError(f"Invalid bulk density: {inlet_stream.bulk_density_kg_m3} kg/m³")
        
        # Validate config parameters
        if config.target_cake_moisture < 0.5 or config.target_cake_moisture > 0.8:
            warning_messages.append(f"Target cake moisture {config.target_cake_moisture} is outside typical range (0.5-0.8)")
        if config.dilution_factor < 1.0 or config.dilution_factor > 5.0:
            warning_messages.append(f"Dilution factor {config.dilution_factor} is outside recommended range (1.0-5.0)")
        if config.filtration_rate < 50.0 or config.filtration_rate > 75.0:
            warning_messages.append(f"Filtration rate {config.filtration_rate} kg/hr/m² is outside recommended range (50-75)")
        if config.ld_ratio < 1.0 or config.ld_ratio > 2.0:
            warning_messages.append(f"L/D ratio {config.ld_ratio} is outside recommended range (1.0-2.0)")
        
        # --- 1. Normalize Composition ---
        # Check if composition sums to 1.0, and normalize if needed
        composition_sum = sum(inlet_stream.composition.values())
        if abs(composition_sum - 1.0) > 0.01:  # Allow small tolerance
            warning_messages.append(f"Composition fractions sum to {composition_sum:.4f}, normalizing to 1.0")
            normalized_composition = normalize_composition(inlet_stream.composition)
        else:
            normalized_composition = inlet_stream.composition.copy()
        
        # --- 2. Component Identification (Phase-Tagged Approach) ---
        total_mass_flow = inlet_stream.mass_flow_kg_s
        
        # Categorize components based on phase tags or known solids
        solid_components, dissolved_components, water_components, solid_flow, dissolved_flow, water_flow = categorize_components(
            normalized_composition, total_mass_flow
        )
        
        # Ensure we have some solids for filtering (minimum requirement)
        if solid_flow < 1e-6:
            # If no solids, treat a small portion as filterable
            solid_flow = total_mass_flow * 0.01  # 1% as minimum solid
            water_flow = total_mass_flow * 0.99      # Rest as water
            # Add a generic component
            solid_components = [('generic_solid(s)', 0.01)]
            water_components = [('water', 0.99)]

        # --- 3. Calculate Filter Performance ---
        filter_area = calculate_filter_area(solid_flow, config.filtration_rate)
        
        # Calculate target cake moisture with safety bounds
        target_moisture = config.target_cake_moisture
        actual_cake_moisture = calculate_cake_moisture(target_moisture, config.filtration_rate)
        actual_cake_moisture = max(0.4, min(0.9, actual_cake_moisture))  # 40-90% bounds
        
        # --- 4. Calculate Wash Water ---
        wash_water_flow_kg_s = solid_flow * config.dilution_factor
        
        # --- 5. Calculate Displacement Ratio ---
        # Calculate liquor to pulp ratio (L)
        liquor_flow = water_flow + dissolved_flow
        liquor_to_pulp_ratio = liquor_flow / solid_flow if solid_flow > 0 else 0
        
        # Calculate displacement ratio using Cullinan's equation
        displacement_ratio = calculate_displacement_ratio(
            config.dilution_factor, 
            liquor_to_pulp_ratio, 
            config.stage_efficiency
        )
        
        # --- 6. Component Mass Balance (Using Displacement Ratio) ---
        
        # Step 1: Initial Separation
        # All solids initially go to the cake
        solids_to_cake_initial = solid_flow * config.solids_capture_efficiency
        solids_to_filtrate_initial = solid_flow * (1 - config.solids_capture_efficiency)
        
        # Step 2: Apply Displacement Ratio to Liquor Components
        # The DR determines what fraction of dissolved components are removed
        dissolved_to_filtrate = dissolved_flow * displacement_ratio
        dissolved_to_cake = dissolved_flow * (1 - displacement_ratio)
        
        # Step 3: Water Distribution
        # Water: distributed based on cake moisture
        # Cake moisture = mass_water_in_cake / (mass_water_in_cake + mass_solids_in_cake)
        water_in_cake = (actual_cake_moisture * solids_to_cake_initial) / max(0.1, 1 - actual_cake_moisture)
        water_to_filtrate = water_flow + wash_water_flow_kg_s - water_in_cake
        
        # Safety check for negative water in filtrate
        if water_to_filtrate < 0:
            water_to_filtrate = 0
            water_in_cake = water_flow + wash_water_flow_kg_s  # All water goes to cake

        # --- 7. Create Output Streams ---
        cake_mass_flow = solids_to_cake_initial + dissolved_to_cake + water_in_cake
        
        # Cake composition
        cake_composition = {}
        if cake_mass_flow > 1e-9:  # Avoid division by zero
            # Add solid components (captured)
            for comp, frac in solid_components:
                original_mass = total_mass_flow * frac
                captured_mass = original_mass * config.solids_capture_efficiency
                cake_composition[comp] = captured_mass / cake_mass_flow
            
            # Add remaining dissolved components (not washed out)
            for comp, frac in dissolved_components:
                original_mass = total_mass_flow * frac
                remaining_mass = original_mass * (1 - displacement_ratio)
                cake_composition[comp] = remaining_mass / cake_mass_flow
            
            # Add water
            cake_composition['water'] = water_in_cake / cake_mass_flow

        cake_stream = Stream(
            stream_id=f"{inlet_stream.stream_id}_cake",
            location=f"{inlet_stream.location}_out",
            mass_flow_kg_s=cake_mass_flow,
            temperature_K=inlet_stream.temperature_K,
            pressure_Pa=inlet_stream.pressure_Pa,
            composition=cake_composition,
            phase="solid",
            bulk_density_kg_m3=inlet_stream.bulk_density_kg_m3
        )

        filtrate_mass_flow = solids_to_filtrate_initial + dissolved_to_filtrate + water_to_filtrate
        
        # Filtrate composition
        filtrate_composition = {}
        if filtrate_mass_flow > 1e-9:  # Avoid division by zero
            # Add dissolved components (washed out)
            for comp, frac in dissolved_components:
                original_mass = total_mass_flow * frac
                washed_mass = original_mass * displacement_ratio
                filtrate_composition[comp] = washed_mass / filtrate_mass_flow
            
            # Add suspended solids (if any)
            if solids_to_filtrate_initial > 1e-9:
                filtrate_composition['suspended_solids'] = solids_to_filtrate_initial / filtrate_mass_flow
            
            # Add water
            filtrate_composition['water'] = water_to_filtrate / filtrate_mass_flow

        filtrate_stream = Stream(
            stream_id=f"{inlet_stream.stream_id}_filtrate",
            location=f"{inlet_stream.location}_out",
            mass_flow_kg_s=filtrate_mass_flow,
            temperature_K=inlet_stream.temperature_K,
            pressure_Pa=inlet_stream.pressure_Pa,
            composition=filtrate_composition,
            phase="liquid",
            bulk_density_kg_m3=1000.0
        )
        
        # --- 8. Equipment Specifications ---
        drum_dimensions = calculate_drum_dimensions(filter_area, config.ld_ratio)
        vacuum_pump_specs = calculate_vacuum_pump_power(filter_area, config.specific_airflow_rate, config.vacuum_level_inhg)
        drum_drive_power = calculate_drum_drive_power(filter_area, config.specific_power_constant)
        
        equipment_specs = {
            'type': 'Rotary Vacuum Precoat Filter',
            'diameter_m': drum_dimensions['diameter_m'],
            'length_m': drum_dimensions['length_m'],
            'area_m2': drum_dimensions['area_m2'],
            'ld_ratio': config.ld_ratio,
            'drum_speed_rpm': config.drum_speed_rpm,
            'vacuum_level_inhg': config.vacuum_level_inhg,
            'cake_thickness_in': config.cake_thickness_in,
            'precoat_material': config.precoat_material,
            'precoat_thickness_mm': config.precoat_thickness_mm,
            'knife_advance_rate': config.knife_advance_rate,
            'vacuum_pump_power_kW': vacuum_pump_specs['electrical_power_kW'],
            'drum_drive_power_kW': drum_drive_power,
            'total_power_kW': vacuum_pump_specs['electrical_power_kW'] + drum_drive_power
        }
        
        # --- 9. Performance Metrics ---
        inlet_moisture_content = water_flow / total_mass_flow if total_mass_flow > 0 else 0
        
        performance_metrics = {
            'filtration_rate_kg_hr_m2': config.filtration_rate,
            'inlet_moisture_content': inlet_moisture_content,
            'target_cake_moisture': target_moisture,
            'actual_cake_moisture': actual_cake_moisture,
            'moisture_reduction_percent': (inlet_moisture_content - actual_cake_moisture) / inlet_moisture_content * 100 if inlet_moisture_content > 0 else 0,
            'displacement_ratio': displacement_ratio,
            'liquor_to_pulp_ratio': liquor_to_pulp_ratio,
            'solids_capture_efficiency': config.solids_capture_efficiency,
            'dilution_factor': config.dilution_factor,
            'stage_efficiency': config.stage_efficiency,
            'wash_water_flow_kg_s': wash_water_flow_kg_s,
            'specific_airflow_rate_acfm_sqft': config.specific_airflow_rate,
            'airflow_m3_hr': vacuum_pump_specs['airflow_m3_hr'],
            'solids_recovery_percent': config.solids_capture_efficiency * 100,
            'cake_mass_flow_kg_s': cake_mass_flow,
            'filtrate_mass_flow_kg_s': filtrate_mass_flow,
            'solid_mass_flow_kg_s': solid_flow,
            'dissolved_mass_flow_kg_s': dissolved_flow,
            'water_mass_flow_kg_s': water_flow
        }
        
        # --- 10. Mass Balance Check ---
        total_input = total_mass_flow + wash_water_flow_kg_s
        total_output = cake_mass_flow + filtrate_mass_flow
        mass_balance_error = abs(total_input - total_output) / total_input * 100 if total_input > 0 else 0
        
        if mass_balance_error > 1.0:
            warnings.warn(f"Mass balance error in filter: {mass_balance_error:.2f}%")
        
        return {
            'output_stream': cake_stream,
            'filtrate_stream': filtrate_stream,
            'equipment_specs': equipment_specs,
            'performance_metrics': performance_metrics,
            'warnings': warning_messages
        }
        
    except Exception as e:
        # --- DEBUG OUTPUT (Remove after fixing) ---
        import traceback
        print("---!!! AN ERROR OCCURRED IN THE MAIN TRY BLOCK !!!---")
        print(f"ERROR TYPE: {type(e)}")
        print(f"ERROR DETAILS: {e}")
        print("TRACEBACK:")
        traceback.print_exc()
        print("---!!! NOW RUNNING SIMPLIFIED FALLBACK MODEL !!!---")
        # --- END DEBUG OUTPUT ---
        
        # Fallback to simplified model
        error_msg = f"Calculation failed: {e}. Using simplified model."
        warnings.warn(error_msg)
        warning_messages.append(error_msg)
        
        # ... (keep your existing fallback code)
        
        # Implement fallback solution with simplified calculations
        try:
            # Extract current moisture from the stream composition
            current_moisture = inlet_stream.composition.get('moisture', 0.0)
            
            # Calculate solids and water fractions in the inlet stream
            solids_fraction = 1.0 - current_moisture
            water_fraction = current_moisture
            
            # Calculate mass flows of solids and water in the inlet stream
            total_mass_flow_kg_s = inlet_stream.mass_flow_kg_s
            solids_mass_flow_kg_s = total_mass_flow_kg_s * solids_fraction
            water_mass_flow_kg_s = total_mass_flow_kg_s * water_fraction
            
            # Simplified filter sizing based on throughput only
            filter_area = solids_mass_flow_kg_s * 3600 / config.filtration_rate
            
            # Default L/D ratio of 1.5
            ld_ratio = 1.5
            drum_diameter_m = math.sqrt(filter_area / (math.pi * ld_ratio))
            drum_length_m = ld_ratio * drum_diameter_m
            
            # Simplified power calculations using the improved vacuum pump model
            # but with simplified assumptions
            vacuum_pump_specs = calculate_vacuum_pump_power(filter_area, config.specific_airflow_rate, config.vacuum_level_inhg)
            drum_drive_power = calculate_drum_drive_power(filter_area, config.specific_power_constant)
            
            # Simplified moisture calculation
            target_moisture = max(0.5, current_moisture * 0.7)  # 30% moisture reduction
            actual_cake_moisture = target_moisture
            
            # Simplified mass balance
            solids_in_cake_kg_s = solids_mass_flow_kg_s * config.solids_capture_efficiency
            moisture_in_cake_kg_s = solids_in_cake_kg_s * (actual_cake_moisture / (1 - actual_cake_moisture))
            cake_flow_kg_s = solids_in_cake_kg_s + moisture_in_cake_kg_s
            
            wash_water_flow_kg_s = solids_mass_flow_kg_s * config.dilution_factor
            filtrate_flow_kg_s = water_mass_flow_kg_s + wash_water_flow_kg_s - moisture_in_cake_kg_s + solids_mass_flow_kg_s * (1 - config.solids_capture_efficiency)
            
            # Create cake stream
            cake_composition = inlet_stream.composition.copy()
            cake_composition['moisture'] = actual_cake_moisture
            
            # Normalize composition to ensure it sums to 1
            total_solids = sum(v for k, v in cake_composition.items() if k != 'moisture')
            if total_solids > 0:
                for component in cake_composition:
                    if component != 'moisture':
                        cake_composition[component] = cake_composition[component] / total_solids * (1 - actual_cake_moisture)
            
            cake_stream = Stream(
                stream_id=f"{inlet_stream.stream_id}_cake",
                location=f"{inlet_stream.location}_out",
                mass_flow_kg_s=cake_flow_kg_s,
                temperature_K=inlet_stream.temperature_K,
                pressure_Pa=inlet_stream.pressure_Pa,
                composition=cake_composition,
                phase="solid",
                bulk_density_kg_m3=inlet_stream.bulk_density_kg_m3
            )
            # Add particle size attribute after creation
            setattr(cake_stream, 'particle_size_p80_um', getattr(inlet_stream, 'particle_size_p80_um', 2000.0))
            
            # Create filtrate stream
            filtrate_stream = Stream(
                stream_id=f"{inlet_stream.stream_id}_filtrate",
                location=f"{inlet_stream.location}_out",
                mass_flow_kg_s=filtrate_flow_kg_s,
                temperature_K=inlet_stream.temperature_K,
                pressure_Pa=inlet_stream.pressure_Pa,
                composition={'water': 1.0},
                phase="liquid",
                bulk_density_kg_m3=1000.0
            )
            # Add particle size attribute after creation
            setattr(filtrate_stream, 'particle_size_p80_um', 0.0)
            
            # Prepare equipment specifications
            equipment_specs = {
                'type': 'Rotary Vacuum Precoat Filter (Simplified)',
                'diameter_m': drum_diameter_m,
                'length_m': drum_length_m,
                'area_m2': filter_area,
                'ld_ratio': ld_ratio,
                'vacuum_pump_power_kW': vacuum_pump_specs['electrical_power_kW'],
                'drum_drive_power_kW': drum_drive_power,
                'total_power_kW': vacuum_pump_specs['electrical_power_kW'] + drum_drive_power
            }
            
            # Prepare performance metrics
            performance_metrics = {
                'filtration_rate_kg_hr_m2': config.filtration_rate,
                'inlet_moisture_content': current_moisture,
                'actual_cake_moisture': actual_cake_moisture,
                'moisture_reduction_percent': (current_moisture - actual_cake_moisture) / current_moisture * 100 if current_moisture > 0 else 0,
                'displacement_ratio': 0.8,  # Assumed
                'solids_capture_efficiency': config.solids_capture_efficiency,
                'dilution_factor': config.dilution_factor,
                'wash_water_flow_kg_s': wash_water_flow_kg_s,
                'solids_recovery_percent': config.solids_capture_efficiency * 100,
                'solids_mass_flow_kg_s': solids_mass_flow_kg_s,
                'water_mass_flow_kg_s': water_mass_flow_kg_s
            }
            
            return {
                'output_stream': cake_stream,
                'filtrate_stream': filtrate_stream,
                'equipment_specs': equipment_specs,
                'performance_metrics': performance_metrics,
                'warnings': warning_messages
            }
            
        except Exception as fallback_error:
            # If even the fallback fails, return a minimal response
            error_msg = f"Fallback calculation also failed: {fallback_error}"
            warnings.warn(error_msg)
            warning_messages.append(error_msg)
            
            return {
                'output_stream': inlet_stream,
                'filtrate_stream': Stream(
                    stream_id=f"{inlet_stream.stream_id}_filtrate",
                    location=f"{inlet_stream.location}_out",
                    mass_flow_kg_s=0.0,
                    temperature_K=inlet_stream.temperature_K,
                    pressure_Pa=inlet_stream.pressure_Pa,
                    composition={'water': 1.0},
                    phase="liquid",
                    bulk_density_kg_m3=1000.0
                ),
                'equipment_specs': {'type': 'Rotary Vacuum Precoat Filter (Error)', 'error': str(e)},
                'performance_metrics': {'error': str(e)},
                'warnings': warning_messages
            }


# Test case
if __name__ == "__main__":
    
    # 1. Create a realistic test slurry stream (e.g., at 15% insoluble solids)
    total_slurry_flow_kg_s = 10.0
    
    # Define the composition of the slurry from a hydrolysis reactor
    # Using phase-tagged components
    slurry_composition = {
        # Insoluble Solids (15% of total flow)
        "cellulose(s)": 0.10,
        "lignin(s)": 0.05,
        
        # Liquid Phase (85% of total flow)
        "water": 0.80,
        "glucose(aq)": 0.04,  # Your valuable product
        "acetic_acid(aq)": 0.01 # Soluble waste
    }
    
    # Verify composition sums to 1.0 before creating the stream
    assert abs(sum(slurry_composition.values()) - 1.0) < 1e-9, "Test case composition must sum to 1.0"

    pulp_stream = Stream(
        stream_id="hydrolysis_slurry_01",
        location="hydrolysis_outlet",
        mass_flow_kg_s=total_slurry_flow_kg_s, # Total flow of the slurry
        temperature_K=323.15,  # 50°C
        pressure_Pa=101325,
        composition=slurry_composition,
        phase="slurry",
        bulk_density_kg_m3=1050.0
    )
    
    # 2. Create a test configuration
    test_config = RotaryVacuumPrecoatFilterConfig(
        target_cake_moisture=0.65,
        dilution_factor=2.5,
        stage_efficiency=1.2,
        solids_capture_efficiency=0.995,
        filtration_rate=60.0,
        ld_ratio=1.5,
        drum_speed_rpm=0.25,
        vacuum_level_inhg=15.0,
        cake_thickness_in=0.375,
        specific_airflow_rate=3.0,
        specific_power_constant=0.1
    )
    
    # 3. Run the design
    design_result = design_rotary_vacuum_precoat_filter(pulp_stream, test_config)
    
    # 4. Print the results
    print("Rotary Vacuum Precoat Filter Design Results:")
    print("=" * 50)
    
    # Print equipment specifications
    print("\nEquipment Specifications:")
    specs = design_result['equipment_specs']
    print(f"  Type: {specs['type']}")
    print(f"  Diameter: {specs['diameter_m']:.2f} m")
    print(f"  Length: {specs['length_m']:.2f} m")
    print(f"  Area: {specs['area_m2']:.2f} m²")
    print(f"  L/D Ratio: {specs['ld_ratio']:.2f}")
    print(f"  Drum Speed: {specs['drum_speed_rpm']:.2f} rpm")
    print(f"  Vacuum Level: {specs['vacuum_level_inhg']:.1f} inHg")
    print(f"  Cake Thickness: {specs['cake_thickness_in']:.3f} inches")
    print(f"  Precoat Material: {specs['precoat_material']}")
    print(f"  Precoat Thickness: {specs['precoat_thickness_mm']:.1f} mm")
    print(f"  Knife Advance Rate: {specs['knife_advance_rate']:.4f} inches/rev")
    print(f"  Vacuum Pump Power: {specs['vacuum_pump_power_kW']:.2f} kW")
    print(f"  Drum Drive Power: {specs['drum_drive_power_kW']:.2f} kW")
    print(f"  Total Power: {specs['total_power_kW']:.2f} kW")
    
    # Print cake stream
    print("\nCake Stream:")
    cake_stream = design_result['output_stream']
    print(f"  Stream ID: {cake_stream.stream_id}")
    print(f"  Mass Flow: {cake_stream.mass_flow_kg_s:.2f} kg/s")
    print(f"  Temperature: {cake_stream.temperature_K:.2f} K ({cake_stream.temperature_K - 273.15:.2f}°C)")
    print(f"  Composition:")
    for component, fraction in cake_stream.composition.items():
        print(f"    {component}: {fraction:.4f} ({fraction * cake_stream.mass_flow_kg_s:.2f} kg/s)")
    
    # Print filtrate stream
    print("\nFiltrate Stream:")
    filtrate_stream = design_result['filtrate_stream']
    print(f"  Stream ID: {filtrate_stream.stream_id}")
    print(f"  Mass Flow: {filtrate_stream.mass_flow_kg_s:.2f} kg/s")
    print(f"  Temperature: {filtrate_stream.temperature_K:.2f} K ({filtrate_stream.temperature_K - 273.15:.2f}°C)")
    print(f"  Composition:")
    for component, fraction in filtrate_stream.composition.items():
        print(f"    {component}: {fraction:.4f} ({fraction * filtrate_stream.mass_flow_kg_s:.2f} kg/s)")
    
    # Print performance metrics
    print("\nPerformance Metrics:")
    metrics = design_result['performance_metrics']
    print(f"  Filtration Rate: {metrics['filtration_rate_kg_hr_m2']:.2f} kg/hr/m²")
    print(f"  Actual Cake Moisture: {metrics['actual_cake_moisture']:.2%}")
    print(f"  Displacement Ratio: {metrics['displacement_ratio']:.2%}")
    print(f"  Liquor to Pulp Ratio: {metrics['liquor_to_pulp_ratio']:.2f}")
    print(f"  Solids Capture Efficiency: {metrics['solids_capture_efficiency']:.2%}")
    print(f"  Dilution Factor: {metrics['dilution_factor']:.2f} kg/kg")
    print(f"  Stage Efficiency: {metrics['stage_efficiency']:.2f}")
    print(f"  Wash Water Flow: {metrics['wash_water_flow_kg_s']:.2f} kg/s")
    print(f"  Specific Airflow Rate: {metrics['specific_airflow_rate_acfm_sqft']:.2f} acfm/sq.ft.")
    print(f"  Airflow: {metrics['airflow_m3_hr']:.2f} m³/hr")
    print(f"  Solids Recovery: {metrics['solids_recovery_percent']:.2f}%")
    
    # Print warnings
    if design_result['warnings']:
        print("\nWarnings:")
        for warning in design_result['warnings']:
            print(f"  - {warning}")
    else:
        print("\nNo warnings generated.")
    
    # Verify mass balance
    input_mass = pulp_stream.mass_flow_kg_s + metrics['wash_water_flow_kg_s']
    output_mass = cake_stream.mass_flow_kg_s + filtrate_stream.mass_flow_kg_s
    mass_balance_error = abs(input_mass - output_mass) / input_mass * 100
    
    print(f"\nMass Balance Check:")
    print(f"  Total Input Mass Flow: {input_mass:.4f} kg/s")
    print(f"  Total Output Mass Flow: {output_mass:.4f} kg/s")
    print(f"  Mass Balance Error: {mass_balance_error:.2f}%")
    
    if mass_balance_error < 0.01:
        print("  Mass balance is maintained.")
    else:
        print("  Warning: Mass balance is not maintained.")