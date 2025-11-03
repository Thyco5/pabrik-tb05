# process_blocks/stream.py
from dataclasses import dataclass
from typing import Dict, Optional

@dataclass
class Stream:
    """Class representing a material stream in the process."""
    stream_id: str
    location: str
    mass_flow_kg_s: float
    temperature_K: float
    pressure_Pa: float
    composition: Dict[str, float]  # Component name -> mass fraction
    phase: str = "mixed"  # solid, liquid, gas, or mixed
    bulk_density_kg_m3: float = 0.0  # Bulk density of the material
    particle_size_p80_um: float = 0.0  # 80% passing particle size in microns
    
    # Rheological properties - only define ONE of these:
    # Newtonian fluid properties
    viscosity_Pa_s: Optional[float] = None
    
    # Non-Newtonian fluid properties (Power-law model)
    flow_behavior_index: Optional[float] = None  # Power-law index (n)
    consistency_index: Optional[float] = None   # Consistency index (K, Pa·s^n)
    
    # Additional properties that might be useful
    yield_stress_Pa: Optional[float] = None     # Yield stress (for Bingham plastics)
    thermal_conductivity_W_mK: Optional[float] = None  # Thermal conductivity
    specific_heat_capacity_J_kgK: Optional[float] = None  # Specific heat capacity
    vapor_pressure_Pa: Optional[float] = None  # Vapor pressure (if applicable)
    
    # Density attribute needed by pipe model
    density_kg_m3: Optional[float] = None  # Density for pipe calculations