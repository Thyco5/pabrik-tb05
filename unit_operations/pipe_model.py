from dataclasses import dataclass
from typing import Dict, Any, Optional, List
import math
import warnings

# Import physical properties with better error handling
try:
    # Try to import from the physical_properties module
    import sys
    import os
    sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'physical_properties'))
    
    # Check if the module exists
    if os.path.exists(os.path.join(os.path.dirname(__file__), '..', 'physical_properties', 'physical_properties.py')):
        from physical_properties.physical_properties import get_corn_stover_bulk_density, get_corn_stover_particle_density
    else:
        raise ImportError("physical_properties.py not found")
        
except ImportError:
    # Fallback values if the functions are not available
    def get_corn_stover_bulk_density():
        """Bulk density of loose, dry corn stover (kg/m³)"""
        return 100.0  # [Ref: Bitra et al. (2009), mid-range of 92-115]
    
    def get_corn_stover_particle_density():
        """True particle density of corn stover (kg/m³)"""
        return 1250.0  # [Ref: Adapa et al. (2011)]
    
    warnings.warn("Using fallback values for corn stover properties. Could not import from physical_properties module.")

@dataclass
class Stream:
    """Class representing a material stream."""
    mass_flow_kg_s: float
    temperature_K: float
    pressure_Pa: float
    composition: Dict[str, float]  # Component name -> mass fraction
    density_kg_m3: float
    
    # Fluid properties - either Newtonian or non-Newtonian
    viscosity_Pa_s: Optional[float] = None  # For Newtonian fluids
    flow_behavior_index: Optional[float] = None  # n value for power-law model
    consistency_index: Optional[float] = None    # K value for power-law model (Pa.s^n)

@dataclass
class PipeConfig:
    """Configuration parameters for pipe design."""
    length_m: float  # Pipe length
    schedule: str  # Pipe schedule (e.g., "40", "80", "10S")
    material: str  # Pipe material (e.g., "stainless_steel_new")
    fittings: List[Dict[str, Any]]  # List of fittings with types and quantities
    design_velocity_m_s: Optional[float] = None  # Optional design velocity

@dataclass
class PipeResults:
    """Results from pipe calculations."""
    output_stream: Stream
    equipment_specs: Dict[str, Any]
    performance_metrics: Dict[str, Any]
    warnings: List[str]

# Pipe roughness database (in meters)
# Source: Perry's Chemical Engineers' Handbook, Crane Technical Paper 410, PipeFlow.com
PIPE_ROUGHNESS_DATABASE = {
    # Plastics & Glass (very smooth)
    "pvc_new": 0.0000015,
    "hdpe_new": 0.0000015,
    "glass_new": 0.0000015,
    "frp_new": 0.000005,
    
    # Stainless Steel (primary material for bioprocess)
    "stainless_steel_new": 0.0000015,  # For seamless/drawn SS304/SS316
    "stainless_steel_welded": 0.000045,

    # Carbon Steel (for comparison or other plant sections)
    "carbon_steel_new": 0.000045,
    "carbon_steel_light_rust": 0.00015,
    "carbon_steel_heavy_rust": 0.0005,
    
    # Other Metals
    "galvanized_steel_new": 0.00015,
    "cast_iron_new": 0.00026,
    "copper_drawn_new": 0.0000015,
    
    # Other Materials
    "concrete_smooth": 0.0003,
    "concrete_rough": 0.002,
}

# Standard pipe dimensions for Schedule 40S (in meters)
# Source: ASME B36.10M Welded and Seamless Steel Pipe
PIPE_SCHEDULE_40S = {
    0.125: {"od": 0.010287, "id": 0.006833, "wt": 0.001727},  # 1/8 inch
    0.25: {"od": 0.013716, "id": 0.009246, "wt": 0.002235},   # 1/4 inch
    0.375: {"od": 0.017145, "id": 0.012522, "wt": 0.002311},  # 3/8 inch
    0.5: {"od": 0.021336, "id": 0.015799, "wt": 0.002769},    # 1/2 inch
    0.75: {"od": 0.026670, "id": 0.020930, "wt": 0.002870},   # 3/4 inch
    1: {"od": 0.033401, "id": 0.026645, "wt": 0.003378},      # 1 inch
    1.25: {"od": 0.042164, "id": 0.035052, "wt": 0.003556},   # 1 1/4 inch
    1.5: {"od": 0.048260, "id": 0.040894, "wt": 0.003683},    # 1 1/2 inch
    2: {"od": 0.060325, "id": 0.052502, "wt": 0.003912},      # 2 inch
    2.5: {"od": 0.073025, "id": 0.062713, "wt": 0.005156},    # 2 1/2 inch
    3: {"od": 0.088900, "id": 0.077927, "wt": 0.005486},      # 3 inch
    3.5: {"od": 0.101600, "id": 0.090119, "wt": 0.005740},    # 3 1/2 inch
    4: {"od": 0.114300, "id": 0.102260, "wt": 0.006020},      # 4 inch
    5: {"od": 0.141300, "id": 0.128194, "wt": 0.006553},      # 5 inch
    6: {"od": 0.168275, "id": 0.154051, "wt": 0.007112},      # 6 inch
    8: {"od": 0.219075, "id": 0.202718, "wt": 0.008179},      # 8 inch
    10: {"od": 0.273050, "id": 0.254508, "wt": 0.009271},     # 10 inch
}

# Minor loss coefficients (K-factors) for pipe fittings
# Source: Couper et al. (2012), Chemical Process Equipment Selection and Design
MINOR_LOSS_COEFFICIENTS = {
    "sharp_edged_entrance": 0.5,
    "pipe_exit": 1.0,
    "90_degree_elbow": 0.3,
    "gate_valve_open": 0.17,
    "globe_valve_open": 10.0,
}

# Velocity constraints (validated design range)
# Source: Couper et al. (2012), Chemical Process Equipment Selection and Design
MIN_DESIGN_VELOCITY = 1.0  # m/s, to avoid deposition
MAX_DESIGN_VELOCITY = 1.8  # m/s, to avoid erosion (conservative)
DEFAULT_DESIGN_VELOCITY = 1.2  # m/s, our chosen optimum

def calculate_generalized_reynolds(diameter: float, velocity: float, density: float, 
                                 n: float, K: float) -> float:
    """
    Calculate the Generalized Reynolds Number for a Power-Law fluid.
    This is the validated Metzner-Reed formulation.
    
    Source: Couper et al. (2012), Chemical Process Equipment Selection and Design
    
    Args:
        diameter: Pipe diameter in meters
        velocity: Fluid velocity in m/s
        density: Fluid density in kg/m³
        n: Flow behavior index (dimensionless)
        K: Consistency index in Pa.s^n
        
    Returns:
        Generalized Reynolds number (dimensionless)
    """
    # Metzner-Reed formulation for generalized Reynolds number
    # Re_MR = (D^n * V^(2-n) * ρ) / (K * [(3n+1)/(4n)]^n * 8^(n-1))
    term1 = (diameter**n) * (velocity**(2 - n)) * density
    term2 = K * (((3 * n + 1) / (4 * n))**n) * (8**(n - 1))
    
    if term2 == 0:
        return float('inf')
        
    Re_gen = term1 / term2
    return Re_gen

def calculate_buzzelli_friction_factor(reynolds_number: float, diameter: float, 
                                     roughness: float) -> float:
    """
    Calculate the Darcy friction factor using the explicit Buzzelli approximation.
    This is a highly accurate alternative to the iterative Colebrook-White equation.
    
    Source: Buzzelli, D. (2008). "Evaluating the Colebrook-White Equation to 
    Replace the Moody Diagram." International Journal of Aerospace Engineering.
    
    Args:
        reynolds_number: Reynolds number (dimensionless)
        diameter: Pipe diameter in meters
        roughness: Pipe absolute roughness in meters
        
    Returns:
        Darcy friction factor (dimensionless)
    """
    Re = reynolds_number
    rel_roughness = roughness / diameter
    
    # For laminar flow, use the standard formula
    if Re < 2300:
        return 64 / Re
    
    # Buzzelli approximation for turbulent flow
    # Per IJAERS paper (Eq 2.12 & 2.13)
    A = (0.744 * math.log(Re) - 1.41) / (1 + 1.32 * math.sqrt(rel_roughness))
    B = (rel_roughness / 3.7) * Re + 2.51 * A
    
    # Per IJAERS paper (Eq 2.11)
    term = A - ((A + 2 * math.log10(B / Re)) / (1 + 2.18 / B))
    friction_factor = (1 / term)**2
    return friction_factor

def calculate_colebrook_friction_factor(reynolds_number: float, diameter: float, 
                                      roughness: float, max_iter: int = 100, 
                                      tol: float = 1e-6) -> float:
    """
    Calculate the Darcy friction factor using the Colebrook-White equation.
    This function uses an iterative approach to solve the implicit equation.
    
    Source: Colebrook, C. F. (1939). "Turbulent flow in pipes, with particular
    reference to the transition region between the smooth and rough pipe laws."
    
    Args:
        reynolds_number: Reynolds number (dimensionless)
        diameter: Pipe diameter in meters
        roughness: Pipe absolute roughness in meters
        max_iter: Maximum number of iterations
        tol: Convergence tolerance
        
    Returns:
        Darcy friction factor (dimensionless)
    """
    Re = reynolds_number
    rel_roughness = roughness / diameter
    
    # For laminar flow, use the standard formula
    if Re < 2300:
        return 64 / Re
    
    # Initial guess using Swamee-Jain equation
    f_guess = 0.25 / (math.log10(rel_roughness/3.7 + 5.74/Re**0.9))**2
    
    # Iterative solution using Newton-Raphson method
    for i in range(max_iter):
        # Colebrook equation: 1/sqrt(f) = -2*log10((ε/D)/3.7 + 2.51/(Re*sqrt(f)))
        # Rearranged for Newton-Raphson
        x = 1 / math.sqrt(f_guess)
        fx = x + 2 * math.log10(rel_roughness/3.7 + 2.51/(Re * x))
        
        # Derivative of the function
        dfx = 1 - (2.51 / (Re * math.log(10) * (rel_roughness/3.7 + 2.51/(Re * x)) * x**2))
        
        # Newton-Raphson update
        x_new = x - fx / dfx
        f_new = 1 / x_new**2
        
        # Check for convergence
        if abs(f_new - f_guess) < tol:
            return f_new
            
        f_guess = f_new
    
    # If convergence fails, return the last iteration
    warnings.warn(f"Colebrook equation did not converge after {max_iter} iterations")
    return f_guess

def calculate_minor_loss(fittings: List[Dict[str, Any]], velocity: float, 
                        density: float) -> float:
    """
    Calculate the minor pressure loss due to fittings and valves.
    
    Source: Couper et al. (2012), Chemical Process Equipment Selection and Design
    
    Args:
        fittings: List of fittings with types and quantities
        velocity: Fluid velocity in m/s
        density: Fluid density in kg/m³
        
    Returns:
        Minor pressure loss in Pa
    """
    total_k = 0.0
    
    for fitting in fittings:
        fitting_type = fitting.get("type", "")
        quantity = fitting.get("quantity", 1)
        
        if fitting_type in MINOR_LOSS_COEFFICIENTS:
            total_k += MINOR_LOSS_COEFFICIENTS[fitting_type] * quantity
        else:
            warnings.warn(f"Unknown fitting type: {fitting_type}")
    
    # Minor loss = K * (ρ * V² / 2)
    minor_loss = total_k * (density * velocity**2) / 2
    return minor_loss

def calculate_pipe_diameter(flow_rate: float, velocity: float) -> float:
    """
    Calculate the required pipe diameter based on flow rate and velocity.
    
    Args:
        flow_rate: Volumetric flow rate in m³/s
        velocity: Design velocity in m/s
        
    Returns:
        Required pipe diameter in meters
    """
    # Q = V * A = V * (π * D² / 4)
    # D = sqrt(4 * Q / (π * V))
    diameter = math.sqrt(4 * flow_rate / (math.pi * velocity))
    return diameter

def select_standard_pipe_size(required_diameter: float, schedule: str = "40S") -> Dict[str, float]:
    """
    Select the next larger standard pipe size.
    
    Args:
        required_diameter: Required pipe diameter in meters
        schedule: Pipe schedule (e.g., "40", "80", "10S")
        
    Returns:
        Dictionary with pipe dimensions (od, id, wt) in meters
    """
    # For now, only supporting Schedule 40S
    if schedule != "40S":
        warnings.warn(f"Only Schedule 40S is currently supported. Using 40S instead of {schedule}")
    
    # Find the next larger standard pipe size
    for nominal_size, dimensions in sorted(PIPE_SCHEDULE_40S.items()):
        if dimensions["id"] >= required_diameter:
            return {
                "nominal_size_in": nominal_size,
                "od": dimensions["od"],
                "id": dimensions["id"],
                "wt": dimensions["wt"]
            }
    
    # If no suitable size found, return the largest available
    largest_size = max(PIPE_SCHEDULE_40S.items(), key=lambda x: x[1]["id"])
    return {
        "nominal_size_in": largest_size[0],
        "od": largest_size[1]["od"],
        "id": largest_size[1]["id"],
        "wt": largest_size[1]["wt"]
    }

def analyze_pipe_performance(inlet_stream: Stream, pipe_config: Dict[str, Any]) -> PipeResults:
    """
    Analyze the performance of a pre-selected pipe size.
    
    This function is used when you want to analyze the performance of a specific
    pipe size rather than having the function determine the optimal size.
    
    Args:
        inlet_stream: Input material stream
        pipe_config: Dictionary with pipe dimensions and properties
        
    Returns:
        Pipe analysis results
    """
    # Initialize warnings list
    warnings_list = []
    
    # Validate inputs
    if inlet_stream.mass_flow_kg_s <= 0:
        raise ValueError(f"Mass flow rate must be positive. Received: {inlet_stream.mass_flow_kg_s} kg/s")
    
    if pipe_config["length_m"] <= 0:
        raise ValueError(f"Pipe length must be positive. Received: {pipe_config['length_m']} m")
    
    # Get pipe properties
    pipe_diameter = pipe_config["id_m"]
    pipe_length = pipe_config["length_m"]
    pipe_material = pipe_config.get("material", "stainless_steel_new")
    pipe_fittings = pipe_config.get("fittings", [])
    
    # Get pipe roughness
    try:
        roughness = PIPE_ROUGHNESS_DATABASE[pipe_material]
    except KeyError:
        warnings_list.append(f"Unknown pipe material: {pipe_material}. Using default roughness for stainless steel.")
        roughness = PIPE_ROUGHNESS_DATABASE["stainless_steel_new"]
    
    # Calculate volumetric flow rate
    volumetric_flow = inlet_stream.mass_flow_kg_s / inlet_stream.density_kg_m3
    
    # Calculate actual velocity
    actual_velocity = volumetric_flow / (math.pi * pipe_diameter**2 / 4)
    
    # Determine fluid type and get Reynolds number
    is_newtonian = inlet_stream.viscosity_Pa_s is not None
    is_non_newtonian = inlet_stream.flow_behavior_index is not None or inlet_stream.consistency_index is not None
    
    if is_newtonian and is_non_newtonian:
        raise ValueError("Stream cannot have both Newtonian (viscosity) and non-Newtonian (n, K) properties defined.")
    
    if not is_newtonian and not is_non_newtonian:
        raise ValueError("Stream must have either viscosity (for Newtonian) or both n and K (for non-Newtonian) defined.")
    
    if is_non_newtonian and (inlet_stream.flow_behavior_index is None or inlet_stream.consistency_index is None):
        raise ValueError("For non-Newtonian fluids, both flow_behavior_index (n) and consistency_index (K) must be provided.")
    
    if is_newtonian:
        # Newtonian case
        n = 1.0
        K = inlet_stream.viscosity_Pa_s
        Re = (inlet_stream.density_kg_m3 * actual_velocity * pipe_diameter) / K
    else:
        # Non-Newtonian case
        n = inlet_stream.flow_behavior_index
        K = inlet_stream.consistency_index
        Re = calculate_generalized_reynolds(pipe_diameter, actual_velocity, inlet_stream.density_kg_m3, n, K)
    
    # Calculate Darcy Friction Factor
    friction_factor = calculate_buzzelli_friction_factor(Re, pipe_diameter, roughness)
    
    # Calculate major pressure loss (Darcy-Weisbach equation)
    # ΔP = f * (L/D) * (ρ * V² / 2)
    major_loss = friction_factor * (pipe_length / pipe_diameter) * (inlet_stream.density_kg_m3 * actual_velocity**2) / 2
    
    # Calculate minor pressure loss
    minor_loss = calculate_minor_loss(pipe_fittings, actual_velocity, inlet_stream.density_kg_m3)
    
    # Calculate total pressure loss
    total_loss = major_loss + minor_loss
    
    # Create output stream (same as input for a pipe)
    output_stream = inlet_stream
    
    # Prepare equipment specifications
    equipment_specs = {
        'length_m': pipe_length,
        'nominal_size_in': pipe_config.get("nominal_size_in"),
        'od_m': pipe_config.get("od_m"),
        'id_m': pipe_diameter,
        'wt_m': pipe_config.get("wt_m"),
        'material': pipe_material,
        'roughness_m': roughness,
        'actual_velocity_m_s': actual_velocity,
        'volumetric_flow_m3_s': volumetric_flow,
        'reynolds_number': Re,
        'friction_factor': friction_factor,
        'major_loss_Pa': major_loss,
        'minor_loss_Pa': minor_loss,
        'total_loss_Pa': total_loss,
        'total_loss_bar': total_loss / 100000,  # Convert to bar
        'total_loss_psi': total_loss / 6894.76,  # Convert to psi
    }
    
    # Prepare performance metrics
    performance_metrics = {
        'mass_flow_kg_s': inlet_stream.mass_flow_kg_s,
        'volumetric_flow_m3_s': volumetric_flow,
        'volumetric_flow_m3_hr': volumetric_flow * 3600,
        'velocity_m_s': actual_velocity,
        'reynolds_number': Re,
        'flow_regime': 'Laminar' if Re < 2300 else 'Turbulent',
        'pressure_drop_per_100m_bar': (total_loss / pipe_length) * 100 / 100000,
        'pumping_power_kw': (total_loss * volumetric_flow) / 1000,  # P = ΔP * Q
    }
    
    return PipeResults(
        output_stream=output_stream,
        equipment_specs=equipment_specs,
        performance_metrics=performance_metrics,
        warnings=warnings_list
    )

def design_pipe(inlet_stream: Stream, config: PipeConfig) -> PipeResults:
    """
    Design a pipe for transporting a fluid.
    
    This function determines the optimal pipe size based on flow rate and velocity,
    then calculates the pressure drop and performance metrics.
    
    Args:
        inlet_stream: Input material stream
        config: Pipe configuration parameters
        
    Returns:
        Pipe design results
    """
    # Initialize warnings list
    warnings_list = []
    
    # --- Input Validation ---
    if inlet_stream.mass_flow_kg_s <= 0:
        raise ValueError(f"Mass flow rate must be positive. Received: {inlet_stream.mass_flow_kg_s} kg/s")
    
    if config.length_m <= 0:
        raise ValueError(f"Pipe length must be positive. Received: {config.length_m} m")
    
    # Validate fluid properties
    is_newtonian = inlet_stream.viscosity_Pa_s is not None
    is_non_newtonian = inlet_stream.flow_behavior_index is not None or inlet_stream.consistency_index is not None
    
    if is_newtonian and is_non_newtonian:
        raise ValueError("Stream cannot have both Newtonian (viscosity) and non-Newtonian (n, K) properties defined.")
    
    if not is_newtonian and not is_non_newtonian:
        raise ValueError("Stream must have either viscosity (for Newtonian) or both n and K (for non-Newtonian) defined.")
    
    if is_non_newtonian and (inlet_stream.flow_behavior_index is None or inlet_stream.consistency_index is None):
        raise ValueError("For non-Newtonian fluids, both flow_behavior_index (n) and consistency_index (K) must be provided.")
    
    # Get pipe roughness
    try:
        roughness = PIPE_ROUGHNESS_DATABASE[config.material]
    except KeyError:
        warnings_list.append(f"Unknown pipe material: {config.material}. Using default roughness for stainless steel.")
        roughness = PIPE_ROUGHNESS_DATABASE["stainless_steel_new"]
    
    # Calculate volumetric flow rate
    volumetric_flow = inlet_stream.mass_flow_kg_s / inlet_stream.density_kg_m3
    
    # Determine design velocity with clamping and warnings
    design_velocity = config.design_velocity_m_s if config.design_velocity_m_s is not None else DEFAULT_DESIGN_VELOCITY
    
    if design_velocity < MIN_DESIGN_VELOCITY:
        warnings_list.append(f"Design velocity {design_velocity:.2f} m/s is below the recommended minimum of {MIN_DESIGN_VELOCITY:.2f} m/s. Clamping to the minimum.")
        design_velocity = MIN_DESIGN_VELOCITY
    elif design_velocity > MAX_DESIGN_VELOCITY:
        warnings_list.append(f"Design velocity {design_velocity:.2f} m/s is above the recommended maximum of {MAX_DESIGN_VELOCITY:.2f} m/s. Clamping to the maximum.")
        design_velocity = MAX_DESIGN_VELOCITY
    
    # Calculate the THEORETICAL required diameter
    required_diameter = calculate_pipe_diameter(volumetric_flow, design_velocity)
    
    # Select the NEXT LARGER STANDARD pipe size from the database
    pipe_dimensions = select_standard_pipe_size(required_diameter, config.schedule)
    pipe_diameter = pipe_dimensions["id"]  # This is now the REAL diameter
    
    # Recalculate the REAL velocity based on the standard pipe we selected
    actual_velocity = volumetric_flow / (math.pi * pipe_diameter**2 / 4)
    
    # Determine fluid type and get Reynolds number
    if is_newtonian:
        # Newtonian case
        n = 1.0
        K = inlet_stream.viscosity_Pa_s
        Re = (inlet_stream.density_kg_m3 * actual_velocity * pipe_diameter) / K
    else:
        # Non-Newtonian case
        n = inlet_stream.flow_behavior_index
        K = inlet_stream.consistency_index
        Re = calculate_generalized_reynolds(pipe_diameter, actual_velocity, inlet_stream.density_kg_m3, n, K)
    
    # Calculate Darcy Friction Factor
    friction_factor = calculate_buzzelli_friction_factor(Re, pipe_diameter, roughness)
    
    # Calculate major pressure loss (Darcy-Weisbach equation)
    # ΔP = f * (L/D) * (ρ * V² / 2)
    major_loss = friction_factor * (config.length_m / pipe_diameter) * (inlet_stream.density_kg_m3 * actual_velocity**2) / 2
    
    # Calculate minor pressure loss
    minor_loss = calculate_minor_loss(config.fittings, actual_velocity, inlet_stream.density_kg_m3)
    
    # Calculate total pressure loss
    total_loss = major_loss + minor_loss
    
    # Create output stream (same as input for a pipe)
    output_stream = inlet_stream
    
    # Prepare equipment specifications
    equipment_specs = {
        'length_m': config.length_m,
        'nominal_size_in': pipe_dimensions["nominal_size_in"],
        'od_m': pipe_dimensions["od"],
        'id_m': pipe_diameter,
        'wt_m': pipe_dimensions["wt"],
        'material': config.material,
        'roughness_m': roughness,
        'design_velocity_m_s': design_velocity,
        'actual_velocity_m_s': actual_velocity,
        'volumetric_flow_m3_s': volumetric_flow,
        'reynolds_number': Re,
        'friction_factor': friction_factor,
        'major_loss_Pa': major_loss,
        'minor_loss_Pa': minor_loss,
        'total_loss_Pa': total_loss,
        'total_loss_bar': total_loss / 100000,  # Convert to bar
        'total_loss_psi': total_loss / 6894.76,  # Convert to psi
    }
    
    # Prepare performance metrics
    performance_metrics = {
        'mass_flow_kg_s': inlet_stream.mass_flow_kg_s,
        'volumetric_flow_m3_s': volumetric_flow,
        'volumetric_flow_m3_hr': volumetric_flow * 3600,
        'velocity_m_s': actual_velocity,
        'reynolds_number': Re,
        'flow_regime': 'Laminar' if Re < 2300 else 'Turbulent',
        'pressure_drop_per_100m_bar': (total_loss / config.length_m) * 100 / 100000,
        'pumping_power_kw': (total_loss * volumetric_flow) / 1000,  # P = ΔP * Q
    }
    
    return PipeResults(
        output_stream=output_stream,
        equipment_specs=equipment_specs,
        performance_metrics=performance_metrics,
        warnings=warnings_list
    )

if __name__ == "__main__":
    # Test case for pipe design with corn stover slurry (non-Newtonian)
    test_stream = Stream(
        mass_flow_kg_s=5.0,
        temperature_K=298.15,
        pressure_Pa=101325,
        composition={'corn_stover': 0.15, 'water': 0.85},
        density_kg_m3=1050.0,
        flow_behavior_index=0.29,  # Source: Knutsen & Liberatore (2009)
        consistency_index=18.2     # Source: Knutsen & Liberatore (2009)
    )
    
    test_config = PipeConfig(
        length_m=50.0,
        schedule="40S",
        material="stainless_steel_new",
        fittings=[
            {"type": "sharp_edged_entrance", "quantity": 1},
            {"type": "90_degree_elbow", "quantity": 3},
            {"type": "gate_valve_open", "quantity": 2},
            {"type": "pipe_exit", "quantity": 1}
        ]
    )
    
    # Run the design
    result = design_pipe(test_stream, test_config)
    
    # Print results
    print("Pipe Design Results (Non-Newtonian Slurry):")
    print(f"Nominal Pipe Size: {result.equipment_specs['nominal_size_in']} inch")
    print(f"Internal Diameter: {result.equipment_specs['id_m']*1000:.2f} mm")
    print(f"Actual Velocity: {result.equipment_specs['actual_velocity_m_s']:.2f} m/s")
    print(f"Reynolds Number: {result.equipment_specs['reynolds_number']:.0f}")
    print(f"Flow Regime: {result.performance_metrics['flow_regime']}")
    print(f"Total Pressure Drop: {result.equipment_specs['total_loss_bar']:.2f} bar")
    print(f"Pressure Drop per 100m: {result.performance_metrics['pressure_drop_per_100m_bar']:.2f} bar/100m")
    print(f"Pumping Power: {result.performance_metrics['pumping_power_kw']:.2f} kW")
    
    if result.warnings:
        print("\nWarnings:")
        for warning in result.warnings:
            print(f"- {warning}")
    
    # Test case for pipe design with sugar solution (Newtonian)
    newtonian_stream = Stream(
        mass_flow_kg_s=5.0,
        temperature_K=298.15,
        pressure_Pa=101325,
        composition={'sugar': 0.15, 'water': 0.85},
        density_kg_m3=1080.0,
        viscosity_Pa_s=0.0025  # Viscosity of sugar solution
    )
    
    # Run the design
    newtonian_result = design_pipe(newtonian_stream, test_config)
    
    # Print results
    print("\nPipe Design Results (Newtonian Sugar Solution):")
    print(f"Nominal Pipe Size: {newtonian_result.equipment_specs['nominal_size_in']} inch")
    print(f"Internal Diameter: {newtonian_result.equipment_specs['id_m']*1000:.2f} mm")
    print(f"Actual Velocity: {newtonian_result.equipment_specs['actual_velocity_m_s']:.2f} m/s")
    print(f"Reynolds Number: {newtonian_result.equipment_specs['reynolds_number']:.0f}")
    print(f"Flow Regime: {newtonian_result.performance_metrics['flow_regime']}")
    print(f"Total Pressure Drop: {newtonian_result.equipment_specs['total_loss_bar']:.2f} bar")
    print(f"Pressure Drop per 100m: {newtonian_result.performance_metrics['pressure_drop_per_100m_bar']:.2f} bar/100m")
    print(f"Pumping Power: {newtonian_result.performance_metrics['pumping_power_kw']:.2f} kW")
    
    if newtonian_result.warnings:
        print("\nWarnings:")
        for warning in newtonian_result.warnings:
            print(f"- {warning}")