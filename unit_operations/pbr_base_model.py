# unit_operations/pbr_base_model.py

"""
Base Model for Packed Bed Reactors

This module contains the core, shared physics functions that are used by both
the Glucose Isomerase (GI) and D-Allulose Epimerase (DAE) packed bed reactors.

References:
- Levenspiel, O. (1999). "Chemical Reaction Engineering" (3rd ed.). Wiley.
- Froment, G. F., et al. (2011). "Chemical Reactor Analysis and Design" (3rd ed.). Wiley.
- Shuler, M. L., & Kargi, F. (2002). "Bioprocess Engineering: Basic Concepts" (2nd ed.). Prentice Hall.
- Takasaki, Y. (1967). "Kinetic and equilibrium studies on D-glucose-D-fructose isomerization 
  catalyzed by glucose isomerase from Streptomyces sp." Agricultural and Biological Chemistry, 31(8), 825-832.
- Hartig, G., et al. (2020). "Diffusion studies of glucose and sucrose in chitosan membranes 
  and beads for enzymatic production processes." Chemical Engineering & Technology, 43(12), 1945-1953.
- Estape, M., et al. (1991). "Determination of glucose and ethanol effective diffusion 
  coefficients in Ca-alginate gel." Process Biochemistry, 26(5), 277-283.
- Cui, J., Li, Y., & Yan, M. (2025). "Thermostable D-Allulose 3-Epimerase for Long-Term 
  Food-Compatible Continuous Production Systems." Preprints.org.
"""

from dataclasses import dataclass, field
from typing import Dict, Any, List, Tuple, Optional
import numpy as np
import math
import warnings
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
from process_blocks.stream import Stream
from unit_operations.mechanical_design import design_mechanical_components, VesselDimensions

# Physical constants
R_J_molK = 8.314  # Universal gas constant in J/(mol·K)

@dataclass
class BasePBRConfig:
    """Base configuration parameters for packed bed reactor design."""
    # Reactor operating conditions
    operating_temperature_K: float = field(default=333.15)
    operating_pressure_Pa: float = field(default=101325.0)
    
    # Reactor design parameters
    particle_diameter_m: float = field(default=0.003)
    catalyst_bulk_density_kg_m3: float = field(default=800.0)
    bed_porosity: float = field(default=0.4)
    L_D_ratio: float = field(default=4.0)
    
    # Mass transfer parameters
    De: float = field(default=5.1e-10)
    
    # Simulation parameters
    target_conversion: float = field(default=0.45)
    solver_method: str = field(default='LSODA') # from RK45 
    solver_rtol: float = field(default=1e-6)
    solver_atol: float = field(default=1e-9)


def calculate_effectiveness_factor(Thiele_modulus: float) -> float:
    """
    Calculate the effectiveness factor for a spherical catalyst particle.
    
    Args:
        Thiele_modulus: Thiele modulus (dimensionless)
        
    Returns:
        Effectiveness factor (dimensionless)
        
    References:
    - Levenspiel, O. (1999). "Chemical Reaction Engineering" (3rd ed.). Wiley.
    """
    if Thiele_modulus < 0.1:
        # For very small Thiele modulus, effectiveness factor approaches 1
        return 1.0 - Thiele_modulus**2 / 15.0
    else:
        # For larger Thiele modulus, use the exact solution for first-order kinetics
        return 3.0 / Thiele_modulus**2 * (Thiele_modulus / math.tanh(Thiele_modulus) - 1.0)


def calculate_thiele_modulus(Vmax: float, Km: float, substrate_conc: float, 
                            particle_radius_m: float, De: float) -> float:
    """
    Calculate the Thiele modulus for Michaelis-Menten kinetics in a spherical particle.
    
    Args:
        Vmax: Maximum reaction rate in mol/(kg_cat·s)
        Km: Michaelis constant in mol/m³
        substrate_conc: Substrate concentration at particle surface in mol/m³
        particle_radius_m: Particle radius in m
        De: Effective diffusivity in m²/s
        
    Returns:
        Thiele modulus (dimensionless)
        
    References:
    - Shuler, M. L., & Kargi, F. (2002). "Bioprocess Engineering: Basic Concepts" (2nd ed.). Prentice Hall.
    
    Note: This implementation uses Vmax in the Thiele modulus as a good approximation.
    The more complex generalized form exists but is not necessary for this level of design.
    """
    # Characteristic length for a sphere is R/3
    L = particle_radius_m / 3.0
    
    # For Michaelis-Menten kinetics, we use the maximum rate in the Thiele modulus
    # This is a simplification but provides a good approximation
    if substrate_conc > 0 and Km > 0:
        # Modified Thiele modulus for Michaelis-Menten kinetics
        # Using the characteristic maximum rate
        return L * math.sqrt(Vmax / (De * Km))
    else:
        return 0.0


def calculate_deactivation_factor(kd: float, time_on_stream_days: float) -> float:
    """
    Calculate the enzyme activity factor after a given time on stream.
    
    Args:
        kd: Deactivation rate constant in 1/s
        time_on_stream_days: Time on stream in days
        
    Returns:
        Activity factor (dimensionless, 0-1)
        
    References:
    - Illeová, V., et al. (2003). "Design of operational temperature for immobilized glucose 
      isomerase using an accelerated inactivation method." Biotechnology Techniques, 17(8), 619-623.
    """
    # Convert time to seconds
    time_on_stream_s = time_on_stream_days * 24.0 * 3600.0
    
    # First-order decay law: Activity(t) = Activity_initial * exp(-kd * t)
    return math.exp(-kd * time_on_stream_s)


def calculate_pressure_drop(velocity: float, viscosity: float, density: float,
                          bed_height: float, particle_diameter: float, porosity: float) -> float:
    """
    Calculate the pressure drop across a packed bed using the Ergun equation.
    
    Args:
        velocity: Superficial velocity in m/s
        viscosity: Fluid viscosity in Pa·s
        density: Fluid density in kg/m³
        bed_height: Height of the packed bed in m
        particle_diameter: Particle diameter in m
        porosity: Bed porosity (void fraction)
        
    Returns:
        Pressure drop in Pa
        
    References:
    - Ergun, S. (1952). "Fluid flow through packed columns." Chemical Engineering Progress, 48(2), 89-94.
    """
    # Ergun equation: ΔP = (150 * (1-ε)² * μ * u * L) / (ε³ * dp²) + (1.75 * (1-ε) * ρ * u² * L) / (ε³ * dp)
    term1 = 150.0 * (1.0 - porosity)**2 * viscosity * velocity * bed_height
    term1 /= porosity**3 * particle_diameter**2
    
    term2 = 1.75 * (1.0 - porosity) * density * velocity**2 * bed_height
    term2 /= porosity**3 * particle_diameter
    
    return term1 + term2


def calculate_reactor_dimensions(catalyst_weight: float, catalyst_bulk_density: float,
                               bed_porosity: float, L_D_ratio: float) -> Tuple[float, float, float]:
    """
    Calculate reactor dimensions from catalyst weight and design parameters.
    
    Args:
        catalyst_weight: Weight of catalyst in kg
        catalyst_bulk_density: Bulk density of catalyst in kg/m³
        bed_porosity: Bed porosity (void fraction) - not needed for volume calculation but kept for consistency
        L_D_ratio: Length to diameter ratio
        
    Returns:
        Tuple of (reactor_volume, reactor_diameter, reactor_height) in meters
        
    References:
    - Couper, J. R., et al. (2012). "Chemical Process Equipment: Selection and Design" (3rd ed.). Elsevier.
    """
    # Reactor volume is directly from the bulk density
    # Note: catalyst_bulk_density already accounts for the void space between particles
    reactor_volume = catalyst_weight / catalyst_bulk_density  # m³
    
    # Calculate reactor diameter and height using L/D ratio
    reactor_diameter = (4.0 * reactor_volume / (math.pi * L_D_ratio))**(1/3)
    reactor_height = L_D_ratio * reactor_diameter
    
    return reactor_volume, reactor_diameter, reactor_height


def plot_pbr_results(result: Dict[str, Any], title: str = "Packed Bed Reactor Results", 
                    save_path: Optional[str] = None) -> None:
    """
    Plot the results of the packed bed reactor simulation.
    
    Args:
        result: Result dictionary from simulate_packed_bed_reactor
        title: Plot title
        save_path: Path to save the plot (optional)
    """
    try:
        # Extract data
        profiles = result['concentration_profiles']
        catalyst_weight = profiles['catalyst_weight_kg']
        conversion = profiles['conversion']
        
        # Create figure
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # Plot conversion profile
        ax.plot(catalyst_weight, conversion, 'b-', linewidth=2, label='Substrate Conversion')
        ax.set_xlabel('Catalyst Weight (kg)')
        ax.set_ylabel('Conversion')
        ax.set_title(title)
        ax.legend()
        ax.grid(True)
        
        # Add target conversion line
        target_conversion = result['equipment_specs'].get('target_conversion', 0.8)
        ax.axhline(y=target_conversion, color='r', linestyle='--', 
                  label=f'Target Conversion ({target_conversion:.1%})')
        ax.legend()
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path)
        
        plt.show()
        
    except Exception as e:
        warnings.warn(f"Failed to plot results: {e}")