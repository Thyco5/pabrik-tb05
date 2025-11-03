# unit_operations/corn_stover_model.py

from dataclasses import dataclass
from typing import Dict, Any, Optional
import warnings
import sys
import os
from process_blocks.stream import Stream

# Add the parent directory to the path to allow direct execution
# This is only needed for running the script directly for testing
if __name__ == "__main__":
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Feedstock data dictionary - could be moved to a separate file in the future
FEEDSTOCK_DATA = {
    "default_corn_stover": {
        # Dry basis composition (mass fraction)
        # Source: Chen_2013, Fu_2023, Sluiter_2003
        "dry_basis_composition": {
            "glucan": 0.4021,  # 40.21% (Chen_2013)
            "xylan": 0.2228,   # 22.28% (Chen_2013)
            "lignin": 0.1993,  # 19.93% (Fu_2023)
            "protein": 0.0600,  # 6.00% (Validated design basis)
            "ash": 0.0750,      # 7.50% (Conservative design basis)
            "acetyl_groups": 0.0300,  # 3.00% (Sluiter_2003)
            "extractives": 0.0108,     # 1.08% (Calculated by difference)
        },
        
        # Ash composition (as fraction of total ash)
        # Source: Apoorva_2019, Feedipedia, Li_2014
        "ash_composition": {
            "Si": 0.453,  # 45.3% of ash
            "K": 0.239,   # 23.9% of ash
            "Ca": 0.135,  # 13.5% of ash
            "Mg": 0.031,  # 3.1% of ash
            "P": 0.027,   # 2.7% of ash
            "S": 0.012,   # 1.2% of ash
            "Other": 0.104 # 10.4% of ash
        },
        
        # Amino acid profile (as fraction of total protein)
        # Source: Wang_2021
        "amino_acid_profile": {
            "glutamic_acid": 0.1665,
            "alanine": 0.1344,
            "aspartic_acid": 0.1044,
            "leucine": 0.0819,
            "valine": 0.0760,
            "glycine": 0.0671,
            "threonine": 0.0649,
            "serine": 0.0538,
            "lysine": 0.0534,
            "isoleucine": 0.0513,
            "phenylalanine": 0.0476,
            "arginine": 0.0386,
            "tyrosine": 0.0185,
            "methionine": 0.0141,
            "cystine": 0.0139,
            "histidine": 0.0137
        },
        
        # Lignin degradation products (mg/g dry stover)
        # Source: Zhang_2022, Rinaldi_2018, Lyu_2019
        "lignin_degradation_products": {
            "p_coumaric_acid": 20.0,  # mg/g dry stover
            "ferulic_acid": 8.0,      # mg/g dry stover
            "vanillin": 0.5,          # mg/g dry stover
            "syringaldehyde": 0.5,    # mg/g dry stover
            "other_organics": 1.0     # mg/g dry stover
        },
        
        # Carbohydrate degradation products (mg/g dry stover)
        # Source: Fu_2023, Liu_2014, Fontes_2024
        "carbohydrate_degradation_products": {
            "acetic_acid": 40.4,      # mg/g dry stover
            "lactic_acid": 2.0,       # mg/g dry stover
            "saccharinic_acids": 3.0, # mg/g dry stover
            "furfural_hmf": 0.1       # mg/g dry stover
        },
        
        # Physical properties
        # Source: Mani_2004, Kim_2004
        "bulk_density_kg_m3": 60.0,  # Design value from validated range (40-80 kg/m³)
        "default_particle_size_p80_um": 2000.0,  # Representative value in 20-4 mesh range
        "default_moisture_content_percent": 10.0  # Source: Chen_2013, Fu_2023
    }
}

@dataclass
class CornStoverConfig:
    """Configuration parameters for corn stover generation."""
    mass_flow_kg_s: float = 1.0  # Default mass flow rate in kg/s
    moisture_content_percent: float = None  # Will use default if None
    temperature_K: float = 298.15  # Default temperature in K (25°C)
    pressure_Pa: float = 101325  # Default pressure in Pa (1 atm)
    particle_size_p80_um: float = None  # Will use default if None
    feedstock_type: str = "default_corn_stover"  # Type of feedstock to use

def generate_corn_stover_stream(config: CornStoverConfig) -> Dict[str, Any]:
    """
    Generate a corn stover stream with detailed composition based on research data.
    
    This function creates a Stream object representing raw corn stover with a detailed
    composition including structural carbohydrates, lignin, protein, ash, and other
    components. The composition is based on validated research data from multiple
    sources including Chen_2013, Fu_2023, and Sluiter_2003.
    
    Assumptions:
    - The corn stover has 10% moisture content (Chen_2013, Fu_2023)
    - The initial temperature is 298.15 K (25°C) and pressure is 101325 Pa (1 atm)
    - The particle size p80 is 2000 µm (representative of the 20-4 mesh range)
    - The detailed composition is based on dry basis and adjusted for moisture
    
    Args:
        config: Configuration parameters for corn stover generation
        
    Returns:
        Dictionary containing:
        - output_stream: Stream object representing corn stover
        - corn_stover_specs: Dictionary with corn stover properties
        
    References:
    1. Chen, X. et al. (2013). "Understanding of alkaline pretreatment parameters 
       for corn stover enzymatic saccharification." Biotechnology for Biofuels.
    2. Fu, C. et al. (2023). "Enhanced enzymatic sugar recovery of dilute acid 
       pretreated corn stover by sodium carbonate deacetylation." Bioengineering.
    3. Sluiter, A. et al. (2003). "Compositional Variability Among Corn Stover 
       Samples." NREL Technical Report.
    4. Kim, S. (2004). "Particle size distribution of corn stover." 
    5. Wang, Y. et al. (2021). "Enhancement of the nutritional value of fermented 
       corn stover as ruminant feed using the fungi Pleurotus spp." Scientific Reports.
    6. Zhang, Y. et al. (2022). "Quantitative extraction of p-coumaric acid and 
       ferulic acid in different gramineous materials." Journal of Renewable Materials.
    7. Rinaldi, R. et al. (2018). "Revisiting alkaline aerobic lignin oxidation." 
       Green Chemistry.
    8. Lyu, H. et al. (2019). "Alkaline oxidative cracking for depolymerization 
       of lignin to mono-aromatic compounds and organic acids." Biomass and Bioenergy.
    9. Liu, Y. et al. (2014). "Coupling alkaline pre-extraction with alkaline 
       oxidative post-treatment of corn stover." Biotechnology for Biofuels.
    10. Fontes, D. et al. (2024). "Monitoring yeast cultures grown on corn stover 
       hydrolysate for lipid production." Processes.
    11. Apoorva, S. et al. (2019). "Biochemical Composition of Stover from Different 
       Maize Genotypes." Indian Journal of Agricultural Biochemistry.
    12. Li, Y. et al. (2014). "Assessment of the Nutritive Value of Whole Corn Stover 
       and Its Morphological Fractions." Asian-Australasian Journal of Animal Sciences.
    13. Mani, S. et al. (2004). "Specific energy consumption for compacting 
       corn stover." Bioresource Technology.
    """

    # Initialize warnings list
    warnings_list = []
    
    # Input validation
    if config.mass_flow_kg_s <= 0:
        raise ValueError(f"Mass flow rate must be positive. Received: {config.mass_flow_kg_s} kg/s")
    
    # Get feedstock data
    if config.feedstock_type not in FEEDSTOCK_DATA:
        raise ValueError(f"Unknown feedstock type: {config.feedstock_type}")
    
    feedstock = FEEDSTOCK_DATA[config.feedstock_type]
    
    # Use default values if not provided
    moisture_content = config.moisture_content_percent if config.moisture_content_percent is not None else feedstock["default_moisture_content_percent"]
    particle_size = config.particle_size_p80_um if config.particle_size_p80_um is not None else feedstock["default_particle_size_p80_um"]
    
    if moisture_content < 0 or moisture_content >= 100:
        raise ValueError(f"Moisture content must be between 0 and 100%. Received: {moisture_content}%")  # Fixed variable name
    if config.temperature_K <= 0:
        raise ValueError(f"Temperature must be positive. Received: {config.temperature_K} K")
    if config.pressure_Pa <= 0:
        raise ValueError(f"Pressure must be positive. Received: {config.pressure_Pa} Pa")
    if particle_size <= 0:
        raise ValueError(f"Particle size must be positive. Received: {particle_size} µm")
    
    try:
        # --- 1. Calculate Dry and Moisture Mass Flows ---
        moisture_fraction = moisture_content / 100.0
        dry_mass_flow_kg_s = config.mass_flow_kg_s * (1 - moisture_fraction)
        moisture_mass_flow_kg_s = config.mass_flow_kg_s * moisture_fraction
        
        # --- 2. Get Dry Basis Composition ---
        dry_basis_composition = feedstock["dry_basis_composition"].copy()
        
        # Verify dry basis composition sums to 1.0
        total_dry_fraction = sum(dry_basis_composition.values())
        if abs(total_dry_fraction - 1.0) > 0.001:
            warnings.warn(f"Dry basis composition sums to {total_dry_fraction:.4f}, not 1.0")
        
        # --- 3. Get and Normalize Ash Composition ---
        ash_composition_raw = feedstock["ash_composition"].copy()
        
        # Normalize to ensure sum is exactly 1.0
        total_ash_fraction = sum(ash_composition_raw.values())
        ash_composition = {component: fraction/total_ash_fraction 
                          for component, fraction in ash_composition_raw.items()}
        
        # --- 4. Get Amino Acid Profile ---
        amino_acid_profile = feedstock["amino_acid_profile"].copy()
        
        # Verify amino acid profile sums to 1.0
        total_aa_fraction = sum(amino_acid_profile.values())
        if abs(total_aa_fraction - 1.0) > 0.001:
            warnings.warn(f"Amino acid profile sums to {total_aa_fraction:.4f}, not 1.0")
        
        # --- 5. Get Lignin Degradation Products ---
        lignin_degradation_products = feedstock["lignin_degradation_products"].copy()
        
        # --- 6. Get Carbohydrate Degradation Products ---
        carbohydrate_degradation_products = feedstock["carbohydrate_degradation_products"].copy()
        
        # --- 7. Calculate Wet Basis Composition ---
        # Convert dry basis composition to wet basis (including moisture)
        wet_basis_composition = {}
        for component, fraction in dry_basis_composition.items():
            wet_basis_composition[component] = fraction * (1 - moisture_fraction)
        wet_basis_composition['moisture'] = moisture_fraction
        
        # --- 8. Create Output Stream ---
        output_stream = Stream(
            stream_id="corn_stover_input",
            location="plant_input",
            mass_flow_kg_s=config.mass_flow_kg_s,
            temperature_K=config.temperature_K,
            pressure_Pa=config.pressure_Pa,
            composition=wet_basis_composition,
            phase="mixed",
            bulk_density_kg_m3=feedstock["bulk_density_kg_m3"],
            particle_size_p80_um=particle_size
        )
        
        # --- 9. Prepare Corn Stover Specifications ---
        corn_stover_specs = {
            'feedstock_type': config.feedstock_type,
            'dry_mass_flow_kg_s': dry_mass_flow_kg_s,
            'moisture_mass_flow_kg_s': moisture_mass_flow_kg_s,
            'moisture_content_percent': moisture_content,
            'dry_basis_composition': dry_basis_composition,
            'ash_composition': ash_composition,
            'amino_acid_profile': amino_acid_profile,
            'lignin_degradation_products': lignin_degradation_products,
            'carbohydrate_degradation_products': carbohydrate_degradation_products,
            'bulk_density_kg_m3': feedstock["bulk_density_kg_m3"],
            'particle_size_p80_um': particle_size
        }
        
        return {
            'output_stream': output_stream,
            'corn_stover_specs': corn_stover_specs
        }
        
    except Exception as e:
        # Handle numerical errors
        warnings.warn(f"Error generating corn stover stream: {e}. Using simplified model.")
        
        # Implement fallback solution
        simplified_composition = {
            'glucan': 0.3619,
            'xylan': 0.2005,
            'lignin': 0.1794,
            'protein': 0.0540,
            'ash': 0.0675,
            'acetyl_groups': 0.0270,
            'extractives': 0.0097,
            'moisture': moisture_fraction
        }
        
        output_stream = Stream(
            stream_id="corn_stover_input_simplified",
            location="plant_input",
            mass_flow_kg_s=config.mass_flow_kg_s,
            temperature_K=config.temperature_K,
            pressure_Pa=config.pressure_Pa,
            composition=simplified_composition,
            phase="mixed",
            bulk_density_kg_m3=feedstock["bulk_density_kg_m3"],
            particle_size_p80_um=particle_size
        )
        
        corn_stover_specs = {
            'feedstock_type': config.feedstock_type,
            'dry_mass_flow_kg_s': dry_mass_flow_kg_s,
            'moisture_mass_flow_kg_s': moisture_mass_flow_kg_s,
            'moisture_content_percent': moisture_content,
            'dry_basis_composition': dry_basis_composition,
            'bulk_density_kg_m3': feedstock["bulk_density_kg_m3"],
            'particle_size_p80_um': particle_size
        }
        
        return {
            'output_stream': output_stream,
            'corn_stover_specs': corn_stover_specs,
            'warnings': warnings_list
        }

# Test case
if __name__ == "__main__":
    # Create a test configuration
    test_config = CornStoverConfig(
        mass_flow_kg_s=1.0,  # 1 kg/s
        moisture_content_percent=10.0,  # 10% moisture
        temperature_K=298.15,  # 25°C
        pressure_Pa=101325,  # 1 atm
        particle_size_p80_um=2000.0  # 2000 µm
    )
    
    # Generate corn stover stream
    result = generate_corn_stover_stream(test_config)
    
    # Print results
    print("Corn Stover Stream Generation Results:")
    print("=" * 50)
    
    # Print stream properties
    print("\nStream Properties:")
    stream = result['output_stream']
    print(f"  Stream ID: {stream.stream_id}")
    print(f"  Location: {stream.location}")
    print(f"  Mass Flow: {stream.mass_flow_kg_s:.2f} kg/s")
    print(f"  Temperature: {stream.temperature_K:.2f} K ({stream.temperature_K - 273.15:.2f}°C)")
    print(f"  Pressure: {stream.pressure_Pa:.0f} Pa")
    print(f"  Phase: {stream.phase}")
    print(f"  Bulk Density: {stream.bulk_density_kg_m3:.1f} kg/m³")
    print(f"  Particle Size p80: {stream.particle_size_p80_um:.0f} µm")
    
    # Print composition
    print("\nComposition (wet basis):")
    for component, fraction in stream.composition.items():
        print(f"  {component}: {fraction:.4f} ({fraction * stream.mass_flow_kg_s:.2f} kg/s)")
    
    # Print detailed specifications
    print("\nDetailed Specifications:")
    specs = result['corn_stover_specs']
    print(f"  Feedstock Type: {specs['feedstock_type']}")
    print(f"  Dry Mass Flow: {specs['dry_mass_flow_kg_s']:.2f} kg/s")
    print(f"  Moisture Mass Flow: {specs['moisture_mass_flow_kg_s']:.2f} kg/s")
    print(f"  Moisture Content: {specs['moisture_content_percent']:.1f}%")
    
    # Print dry basis composition
    print("\nDry Basis Composition:")
    for component, fraction in specs['dry_basis_composition'].items():
        print(f"  {component}: {fraction:.4f} ({fraction * specs['dry_mass_flow_kg_s']:.2f} kg/s)")
    
    # Print ash composition
    print("\nAsh Composition (as fraction of total ash):")
    for component, fraction in specs['ash_composition'].items():
        print(f"  {component}: {fraction:.3f}")
    
    # Print amino acid profile
    print("\nAmino Acid Profile (as fraction of total protein):")
    for component, fraction in specs['amino_acid_profile'].items():
        print(f"  {component}: {fraction:.4f}")
    
    # Print lignin degradation products
    print("\nLignin Degradation Products (mg/g dry stover):")
    for component, yield_mg_g in specs['lignin_degradation_products'].items():
        print(f"  {component}: {yield_mg_g:.1f} mg/g")
    
    # Print carbohydrate degradation products
    print("\nCarbohydrate Degradation Products (mg/g dry stover):")
    for component, yield_mg_g in specs['carbohydrate_degradation_products'].items():
        print(f"  {component}: {yield_mg_g:.1f} mg/g")
    
    # Verify mass balance
    total_composition = sum(stream.composition.values())
    print(f"\nMass Balance Check:")
    print(f"  Total Composition: {total_composition:.4f}")
    if abs(total_composition - 1.0) < 0.001:
        print("  Mass balance is maintained.")
    else:
        print("  Warning: Mass balance is not maintained.")

def calculate_required_feedstock(target_output_stream: Stream, config: CornStoverConfig = None) -> Dict[str, Any]:
    """
    Calculate the required corn stover feedstock to achieve a target output stream.
    
    Args:
        target_output_stream: Target output stream
        config: Optional configuration parameters (will use defaults if None)
        
    Returns:
        Dictionary with feedstock requirements and specifications
    """
    # If no config provided, use default values
    if config is None:
        config = CornStoverConfig()
    
    # For corn stover, the output is the same as the input (no transformation)
    # So the required feedstock is the same as the target output
    # But we need to ensure it has the correct composition based on our feedstock data
    
    # Get feedstock data
    if config.feedstock_type not in FEEDSTOCK_DATA:
        raise ValueError(f"Unknown feedstock type: {config.feedstock_type}")
    
    feedstock = FEEDSTOCK_DATA[config.feedstock_type]
    
    # Use default values if not provided
    moisture_content = config.moisture_content_percent if config.moisture_content_percent is not None else feedstock["default_moisture_content_percent"]
    particle_size = config.particle_size_p80_um if config.particle_size_p80_um is not None else feedstock["default_particle_size_p80_um"]
    
    # Create input stream with target flow rate but standard composition
    input_stream = Stream(
        stream_id="corn_stover_input",
        location="plant_input",
        mass_flow_kg_s=target_output_stream.mass_flow_kg_s,
        temperature_K=config.temperature_K,
        pressure_Pa=config.pressure_Pa,
        composition=target_output_stream.composition,  # Use target composition
        phase="mixed",
        bulk_density_kg_m3=feedstock["bulk_density_kg_m3"],
        particle_size_p80_um=particle_size
    )
    
    # Calculate dry and moisture mass flows
    moisture_fraction = moisture_content / 100.0
    dry_mass_flow_kg_s = input_stream.mass_flow_kg_s * (1 - moisture_fraction)
    moisture_mass_flow_kg_s = input_stream.mass_flow_kg_s * moisture_fraction
    
    # Get dry basis composition
    dry_basis_composition = feedstock["dry_basis_composition"].copy()
    
    # Get and normalize ash composition
    ash_composition_raw = feedstock["ash_composition"].copy()
    total_ash_fraction = sum(ash_composition_raw.values())
    ash_composition = {component: fraction/total_ash_fraction 
                      for component, fraction in ash_composition_raw.items()}
    
    # Get amino acid profile
    amino_acid_profile = feedstock["amino_acid_profile"].copy()
    
    # Get degradation products
    lignin_degradation_products = feedstock["lignin_degradation_products"].copy()
    carbohydrate_degradation_products = feedstock["carbohydrate_degradation_products"].copy()
    
    # Prepare corn stover specifications
    corn_stover_specs = {
        'feedstock_type': config.feedstock_type,
        'dry_mass_flow_kg_s': dry_mass_flow_kg_s,
        'moisture_mass_flow_kg_s': moisture_mass_flow_kg_s,
        'moisture_content_percent': moisture_content,
        'dry_basis_composition': dry_basis_composition,
        'ash_composition': ash_composition,
        'amino_acid_profile': amino_acid_profile,
        'lignin_degradation_products': lignin_degradation_products,
        'carbohydrate_degradation_products': carbohydrate_degradation_products,
        'bulk_density_kg_m3': feedstock["bulk_density_kg_m3"],
        'particle_size_p80_um': particle_size
    }
    
    # Return standardized results
    return {
        'output_stream': input_stream,
        'corn_stover_specs': corn_stover_specs,
        'warnings': []
    }

def get_energy_data(corn_stover_specs: Dict[str, Any]) -> Dict[str, float]:
    """
    Calculate energy-related data for corn stover.
    
    Args:
        corn_stover_specs: Corn stover specifications
        
    Returns:
        Dictionary with energy data
    """
    # Import physical properties
    from physical_properties.physical_properties import get_corn_stover_cp
    
    # Get specific heat capacity
    cp = get_corn_stover_cp()  # J/kg·K
    
    # Calculate sensible heat (assuming room temperature to processing temperature)
    delta_T = 50.0  # K (example temperature increase)
    sensible_heat_kW = corn_stover_specs['dry_mass_flow_kg_s'] * cp * delta_T / 1000
    
    return {
        'specific_heat_capacity_J_per_kg_K': cp,
        'sensible_heat_requirement_kW': sensible_heat_kW
    }