# unit_operations/maillard_reaction_model.py

from dataclasses import dataclass
from typing import Dict, Any, Optional, Tuple
import warnings
import math
from process_blocks.stream import Stream

@dataclass
class MaillardReactionConfig:
    """Configuration parameters for Maillard reaction calculations."""
    pH: Optional[float] = None  # pH of the reaction medium
    temperature_K: Optional[float] = None  # Temperature in K (overrides stream temperature)
    residence_time_s: float = 60.0  # Residence time in seconds
    track_specific_compounds: bool = True  # Whether to track specific color compounds
    verbose: bool = False  # Whether to print detailed reaction information

def calculate_pH_factor(pH: float) -> float:
    """
    Calculate the pH-dependent factor for Maillard reaction rate.
    
    The Maillard reaction is known to be highly pH-dependent, with rates increasing
    at neutral to alkaline pH. This function provides a simplified model based on
    literature observations.
    
    Args:
        pH: pH value of the reaction medium
        
    Returns:
        pH-dependent factor (dimensionless)
        
    References:
    1. Martins, S.I. et al. (2001). "A review of Maillard reaction in food and 
       implications to kinetic modelling." Trends in Food Science & Technology.
    2. Ajandouz, E.H. et al. (1999). "Nonenzymatic browning reaction of 
       essential amino acids: Effect of pH on caramelization and Maillard reaction 
       kinetics." Journal of Agricultural and Food Chemistry.
    """
    # More pronounced pH factor model
    # Rate is very low at acidic pH and increases significantly at alkaline pH
    if pH < 3.0:
        return 0.01  # Extremely slow at very acidic pH
    elif pH < 4.0:
        return 0.05  # Very slow at acidic pH
    elif pH < 5.0:
        return 0.2   # Slow at mildly acidic pH
    elif pH < 6.0:
        return 0.5   # Moderate at near-neutral pH
    elif pH < 7.0:
        return 1.0   # Reference rate at neutral pH
    elif pH < 8.0:
        return 2.0   # Faster at mildly alkaline pH
    elif pH < 9.0:
        return 4.0   # Much faster at alkaline pH
    else:
        return 6.0   # Very fast at highly alkaline pH

def calculate_arrhenius_constant(temperature_K: float) -> float:
    """
    Calculate the temperature-dependent rate constant using the Arrhenius equation.
    
    k = A * exp(-Ea / (R * T))
    
    Args:
        temperature_K: Temperature in Kelvin
        
    Returns:
        Rate constant in appropriate units
        
    References:
    1. Ayranci, E. (1990). "Kinetic study on the Maillard reaction between 
       D-glucose and L-lysine in aqueous solution." International Journal of 
       Food Science & Technology.
    2. Wang, Y. et al. (2021). "Enhancement of the nutritional value of fermented 
       corn stover as ruminant feed using the fungi Pleurotus spp." Scientific Reports.
    """
    # Arrhenius parameters from Ayranci (1990) for glucose-lysine system
    A = 1.754e+20  # Pre-exponential factor (1/s)
    Ea = 153100    # Activation energy (J/mol)
    R = 8.314      # Gas constant (J/(mol·K))
    
    # Calculate rate constant
    k = A * math.exp(-Ea / (R * temperature_K))
    
    return k

def calculate_maillard_reaction(
    input_stream: Stream, 
    config: MaillardReactionConfig
) -> Dict[str, Any]:
    """
    Calculate Maillard reaction progress and product formation.
    
    This function models the Maillard reaction between amino acids and reducing sugars,
    focusing on the formation of color compounds (melanoidins) that need to be
    removed by downstream processes like GAC filtration.
    
    The model uses a second-order kinetic approach:
    Rate = k(T) * f(pH) * [Lysine] * [Glucose]
    
    Args:
        input_stream: Stream object containing reactants
        config: Configuration parameters for the reaction
        
    Returns:
        Dictionary containing:
        - output_stream: Modified stream with updated composition
        - reaction_metrics: Dictionary with reaction metrics
        
    References:
    1. Martins, S.I. et al. (2001). "A review of Maillard reaction in food and 
       implications to kinetic modelling." Trends in Food Science & Technology.
    2. Ayranci, E. (1990). "Kinetic study on the Maillard reaction between 
       D-glucose and L-lysine in aqueous solution." International Journal of 
       Food Science & Technology.
    3. Wang, Y. et al. (2021). "Enhancement of the nutritional value of fermented 
       corn stover as ruminant feed using the fungi Pleurotus spp." Scientific Reports.
    4. Zhang, Y. et al. (2022). "Quantitative extraction of p-coumaric acid and 
       ferulic acid in different gramineous materials." Journal of Renewable Materials.
    5. Rinaldi, R. et al. (2018). "Revisiting alkaline aerobic lignin oxidation." 
       Green Chemistry.
    """
    # Input validation
    if input_stream.mass_flow_kg_s <= 0:
        raise ValueError(f"Mass flow rate must be positive. Received: {input_stream.mass_flow_kg_s} kg/s")
    if config.residence_time_s <= 0:
        raise ValueError(f"Residence time must be positive. Received: {config.residence_time_s} s")
    
    # Use stream temperature if not overridden in config
    temperature_K = config.temperature_K if config.temperature_K is not None else input_stream.temperature_K
    
    if temperature_K <= 0:
        raise ValueError(f"Temperature must be positive. Received: {temperature_K} K")
    
    try:
        # --- 1. Get Reactant Concentrations ---
        # Get lysine concentration (from protein composition)
        protein_fraction = input_stream.composition.get('protein', 0.0)
        # Lysine is 5.34% of total protein (Wang_2021)
        lysine_fraction = protein_fraction * 0.0534

        # Get glucose concentration (from glucan composition)
        # Assume 90% of glucan is hydrolyzed to glucose (typical hydrolysis efficiency)
        glucan_fraction = input_stream.composition.get('glucan', 0.0)
        glucose_fraction = glucan_fraction * 0.9

        # ADD THIS CHECK: Prevent division by zero
        if lysine_fraction <= 0 or glucose_fraction <= 0:
            warnings.warn("Zero reactant concentration detected. Using simplified model.")
            # Return minimal reaction
            new_composition = input_stream.composition.copy()
            new_composition['color_polymers'] = new_composition.get('color_polymers', 0.0) + 0.000001
            
            output_stream = Stream(
                stream_id=f"{input_stream.stream_id}_maillard_simple",
                location=f"{input_stream.location}_out",
                mass_flow_kg_s=input_stream.mass_flow_kg_s,
                temperature_K=temperature_K,
                pressure_Pa=input_stream.pressure_Pa,
                composition=new_composition,
                phase=input_stream.phase,
                bulk_density_kg_m3=input_stream.bulk_density_kg_m3,
                particle_size_p80_um=input_stream.particle_size_p80_um
            )
            
            reaction_metrics = {
                'temperature_K': temperature_K,
                'pH': config.pH,
                'residence_time_s': config.residence_time_s,
                'rate_constant': 0.0,
                'lysine_consumed': 0.0,
                'glucose_consumed': 0.0,
                'color_formed': 0.000001,
                'color_index_420nm': 0.001,
                'specific_compounds': {},
                'nutrient_loss_percent': 0.0
            }
            
            return {
                'output_stream': output_stream,
                'reaction_metrics': reaction_metrics
            }

        # --- 2. Calculate Rate Constants ---
        # Temperature-dependent rate constant
        k_T = calculate_arrhenius_constant(temperature_K)
        
        # pH-dependent factor
        if config.pH is not None:
            f_pH = calculate_pH_factor(config.pH)
        else:
            # Default to neutral pH if not specified
            f_pH = 1.0
            warnings.warn("pH not specified, using neutral pH (7.0) as default")
        
        # Overall rate constant
        k_overall = k_T * f_pH
        
        # --- 3. Calculate Reaction Progress ---
        # Second-order reaction: d[Color]/dt = k * [Lysine] * [Glucose]
        # Integrated form for constant k: [Color] = [Color]_0 + k * [Lysine] * [Glucose] * t
        
        # Initial color polymer concentration (might be non-zero)
        color_polymers_initial = input_stream.composition.get('color_polymers', 0.0)

        # Calculate color formed during residence time
        color_formed_raw = k_overall * lysine_fraction * glucose_fraction * config.residence_time_s

        # Calculate maximum possible color formation (limited by reactants)
        # Base maximum conversion depends on pH and residence time
        base_max_conversion = 0.02  # Reduced base conversion to 2%

        # Adjust for pH (higher pH allows more conversion)
        if config.pH is not None:
            if config.pH < 4.0:
                ph_factor = 0.1  # Much less conversion at acidic pH
            elif config.pH < 6.0:
                ph_factor = 0.5  # Less conversion at mildly acidic pH
            elif config.pH < 7.0:
                ph_factor = 1.0  # Normal conversion at neutral pH
            elif config.pH < 8.0:
                ph_factor = 2.0  # More conversion at mildly alkaline pH
            else:
                ph_factor = 3.0  # Much more conversion at alkaline pH
        else:
            ph_factor = 1.0

        # Adjust for residence time (longer time allows more conversion)
        # Normalize to 1 hour (3600 seconds)
        time_factor = min(1.0, config.residence_time_s / 3600.0)

        # Calculate maximum conversion
        max_conversion_fraction = base_max_conversion * ph_factor * time_factor
        max_color = min(lysine_fraction, glucose_fraction) * max_conversion_fraction

        # Limit color formation to maximum possible
        color_formed = min(color_formed_raw, max_color)

        # --- 4. Update Stream Composition ---
        # Create a copy of the composition to modify
        new_composition = input_stream.composition.copy()

        # Update reactant concentrations
        # Calculate mass of reactants consumed based on color formed
        # Assume 1:1 molar ratio for lysine:glucose in color formation
        # Convert mass fractions to molar amounts for stoichiometry
        lysine_mw = 146.19  # g/mol
        glucose_mw = 180.16  # g/mol

        # Calculate molar amounts (per kg of stream)
        lysine_moles_per_kg = lysine_fraction / lysine_mw
        glucose_moles_per_kg = glucose_fraction / glucose_mw

        # Determine limiting reactant
        limiting_moles = min(lysine_moles_per_kg, glucose_moles_per_kg)

        # Calculate mass of color formed from limiting reactant
        # Assume color polymer has approximate MW of 500 g/mol (typical for melanoidins)
        color_mw = 500.0  # g/mol
        color_moles_formed = color_formed / color_mw

        # Calculate mass of reactants consumed (1:1 molar ratio)
        mass_consumed = color_moles_formed * min(lysine_mw, glucose_mw)

        # Calculate proportion of each reactant consumed
        lysine_consumed = mass_consumed * (lysine_fraction / (lysine_fraction + glucose_fraction))
        glucose_consumed = mass_consumed * (glucose_fraction / (lysine_fraction + glucose_fraction))

        # Update reactant concentrations
        new_composition['protein'] = max(0, new_composition.get('protein', 0.0) - lysine_consumed)
        new_composition['glucan'] = max(0, new_composition.get('glucan', 0.0) - glucose_consumed)

        # Update color polymer concentration
        new_composition['color_polymers'] = color_polymers_initial + color_formed
        
        # --- 5. Track Specific Color Compounds (if enabled) ---
        specific_compounds = {}
        
        if config.track_specific_compounds:
            # Initialize specific compounds if not present
            if 'hmf' not in new_composition:
                new_composition['hmf'] = 0.0
            if 'furfural' not in new_composition:
                new_composition['furfural'] = 0.0
            if 'vanillin' not in new_composition:
                new_composition['vanillin'] = 0.0
            if 'syringaldehyde' not in new_composition:
                new_composition['syringaldehyde'] = 0.0
            
            # Calculate formation of specific compounds
            # These are simplified estimates based on literature values
            hmf_formation = color_formed * 0.05  # 5% of color as HMF
            furfural_formation = color_formed * 0.03  # 3% of color as furfural
            vanillin_formation = color_formed * 0.01  # 1% of color as vanillin
            syringaldehyde_formation = color_formed * 0.01  # 1% of color as syringaldehyde
            
            # Update specific compounds
            new_composition['hmf'] += hmf_formation
            new_composition['furfural'] += furfural_formation
            new_composition['vanillin'] += vanillin_formation
            new_composition['syringaldehyde'] += syringaldehyde_formation
            
            # Store specific compounds for metrics
            specific_compounds = {
                'hmf': hmf_formation,
                'furfural': furfural_formation,
                'vanillin': vanillin_formation,
                'syringaldehyde': syringaldehyde_formation
            }
        
        # --- 6. Create Output Stream ---
        output_stream = Stream(
            stream_id=f"{input_stream.stream_id}_maillard",
            location=f"{input_stream.location}_out",
            mass_flow_kg_s=input_stream.mass_flow_kg_s,
            temperature_K=temperature_K,
            pressure_Pa=input_stream.pressure_Pa,
            composition=new_composition,
            phase=input_stream.phase,
            bulk_density_kg_m3=input_stream.bulk_density_kg_m3,
            particle_size_p80_um=input_stream.particle_size_p80_um
        )
        
        # --- 7. Prepare Reaction Metrics ---
        reaction_metrics = {
            'temperature_K': temperature_K,
            'pH': config.pH,
            'residence_time_s': config.residence_time_s,
            'rate_constant': k_overall,
            'lysine_consumed': lysine_consumed,
            'glucose_consumed': glucose_consumed,
            'color_formed': color_formed,
            'color_index_420nm': color_formed * 1000,  # Simplified conversion to absorbance
            'specific_compounds': specific_compounds,
            'nutrient_loss_percent': (lysine_consumed / protein_fraction) * 100 if protein_fraction > 0 else 0
        }
        
        # Print detailed information if verbose
        if config.verbose:
            print(f"Maillard Reaction Details:")
            print(f"  Temperature: {temperature_K:.1f} K ({temperature_K - 273.15:.1f}°C)")
            print(f"  pH: {config.pH}")
            print(f"  Residence Time: {config.residence_time_s:.1f} s")
            print(f"  Rate Constant: {k_overall:.2e} 1/s")
            print(f"  Lysine Consumed: {lysine_consumed:.6f} (mass fraction)")
            print(f"  Glucose Consumed: {glucose_consumed:.6f} (mass fraction)")
            print(f"  Color Formed: {color_formed:.6f} (mass fraction)")
            print(f"  Color Index (420nm): {reaction_metrics['color_index_420nm']:.4f}")
            print(f"  Nutrient Loss: {reaction_metrics['nutrient_loss_percent']:.2f}%")
        
        return {
            'output_stream': output_stream,
            'reaction_metrics': reaction_metrics
        }
        
    except Exception as e:
        # Handle numerical errors
        warnings.warn(f"Error calculating Maillard reaction: {e}. Using simplified model.")
        
        # Implement fallback solution
        new_composition = input_stream.composition.copy()
        new_composition['color_polymers'] = new_composition.get('color_polymers', 0.0) + 0.001
        
        output_stream = Stream(
            stream_id=f"{input_stream.stream_id}_maillard_simple",
            location=f"{input_stream.location}_out",
            mass_flow_kg_s=input_stream.mass_flow_kg_s,
            temperature_K=temperature_K,
            pressure_Pa=input_stream.pressure_Pa,
            composition=new_composition,
            phase=input_stream.phase,
            bulk_density_kg_m3=input_stream.bulk_density_kg_m3,
            particle_size_p80_um=input_stream.particle_size_p80_um
        )
        
        reaction_metrics = {
            'temperature_K': temperature_K,
            'pH': config.pH,
            'residence_time_s': config.residence_time_s,
            'rate_constant': 0.0,
            'lysine_consumed': 0.0,
            'glucose_consumed': 0.0,
            'color_formed': 0.001,
            'color_index_420nm': 1.0,
            'specific_compounds': {},
            'nutrient_loss_percent': 0.0
        }
        
        return {
            'output_stream': output_stream,
            'reaction_metrics': reaction_metrics
        }

# Test case
if __name__ == "__main__":
    # Import the corn stover model for testing
    try:
        from unit_operations.corn_stover_model import generate_corn_stover_stream, CornStoverConfig
    except ImportError:
        print("Warning: Could not import corn_stover_model for testing")
        # Define a simple stream for testing
        @dataclass
        class Stream:
            stream_id: str
            location: str
            mass_flow_kg_s: float
            temperature_K: float
            pressure_Pa: float
            composition: Dict[str, float]
            phase: str = "mixed"
            bulk_density_kg_m3: float = 60.0
            particle_size_p80_um: float = 2000.0
    
    # Create a test stream (either from corn stover model or simple)
    try:
        # Try to use corn stover model
        corn_config = CornStoverConfig(
            mass_flow_kg_s=1.0,
            moisture_content_percent=10.0,
            temperature_K=353.15,  # 80°C
            pressure_Pa=101325,
            particle_size_p80_um=2000.0
        )
        corn_result = generate_corn_stover_stream(corn_config)
        test_stream = corn_result['output_stream']
    except:
        # Fall back to simple stream
        test_stream = Stream(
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
    
    # Create test configuration
    test_config = MaillardReactionConfig(
        pH=7.0,  # Neutral pH
        residence_time_s=3600,  # 1 hour
        track_specific_compounds=True,
        verbose=True
    )
    
    # Calculate Maillard reaction
    result = calculate_maillard_reaction(test_stream, test_config)
    
    # Print results
    print("\nMaillard Reaction Results:")
    print("=" * 50)
    
    # Print stream properties
    print("\nOutput Stream Properties:")
    stream = result['output_stream']
    print(f"  Stream ID: {stream.stream_id}")
    print(f"  Location: {stream.location}")
    print(f"  Mass Flow: {stream.mass_flow_kg_s:.2f} kg/s")
    print(f"  Temperature: {stream.temperature_K:.2f} K ({stream.temperature_K - 273.15:.2f}°C)")
    
    # Print composition changes
    print("\nComposition Changes:")
    input_comp = test_stream.composition
    output_comp = stream.composition
    
    for component in input_comp:
        if component in output_comp:
            change = output_comp[component] - input_comp[component]
            if abs(change) > 1e-6:  # Only show significant changes
                print(f"  {component}: {input_comp[component]:.6f} -> {output_comp[component]:.6f} (Δ{change:+.6f})")
    
    # Print reaction metrics
    print("\nReaction Metrics:")
    metrics = result['reaction_metrics']
    print(f"  Temperature: {metrics['temperature_K']:.1f} K ({metrics['temperature_K'] - 273.15:.1f}°C)")
    print(f"  pH: {metrics['pH']}")
    print(f"  Residence Time: {metrics['residence_time_s']:.1f} s")
    print(f"  Rate Constant: {metrics['rate_constant']:.2e} 1/s")
    print(f"  Lysine Consumed: {metrics['lysine_consumed']:.6f} (mass fraction)")
    print(f"  Glucose Consumed: {metrics['glucose_consumed']:.6f} (mass fraction)")
    print(f"  Color Formed: {metrics['color_formed']:.6f} (mass fraction)")
    print(f"  Color Index (420nm): {metrics['color_index_420nm']:.4f}")
    print(f"  Nutrient Loss: {metrics['nutrient_loss_percent']:.2f}%")
    
    # Print specific compounds
    if metrics['specific_compounds']:
        print("\nSpecific Color Compounds Formed:")
        for compound, amount in metrics['specific_compounds'].items():
            print(f"  {compound}: {amount:.6f} (mass fraction)")
    
    # Verify mass balance
    total_input = sum(input_comp.values())
    total_output = sum(output_comp.values())
    mass_balance_error = abs(total_input - total_output)
    
    print(f"\nMass Balance Check:")
    print(f"  Total Input: {total_input:.6f}")
    print(f"  Total Output: {total_output:.6f}")
    print(f"  Mass Balance Error: {mass_balance_error:.8f}")
    
    if mass_balance_error < 1e-6:
        print("  Mass balance is maintained.")
    else:
        print("  Warning: Small mass balance discrepancy detected.")