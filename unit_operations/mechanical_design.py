# mechanical_design.py
"""
Mechanical Design Module for Process Equipment

This module provides reusable functions for mechanical design calculations of
process equipment, including support structures, nozzles, and other mechanical
components based on validated engineering principles and codes.

Date: 2024
References:
1. Moss, D.R. (2004). "Pressure Vessel Design Manual"
2. Couper, J.R., et al. (2012). "Chemical Process Equipment"
3. AISC (2010). "Specification for Structural Steel Buildings"
4. ASME (2019). "Boiler and Pressure Vessel Code, Section VIII"
"""

from dataclasses import dataclass
from typing import Dict, Any, Optional, Tuple
import warnings
import math

@dataclass
class VesselDimensions:
    """Vessel dimensions for mechanical design."""
    diameter_m: float
    height_m: float
    wall_thickness_m: float
    top_head_thickness_m: float
    bottom_thickness_m: float
    operating_weight_kg: float
    design_pressure_Pa: float
    material_allowable_stress_Pa: float
    joint_efficiency: float

@dataclass
class SupportConfig:
    """Configuration for support structure design."""
    wind_speed_m_s: float = 40.0  # m/s (typical design wind speed)
    seismic_zone: int = 2  # Seismic zone (1-4)
    importance_factor: float = 1.0  # I from ASCE 7
    site_class: str = "C"  # Site class (A-D)
    foundation_modulus: float = 2.5e10  # Pa (concrete)

def select_support_type(dimensions: VesselDimensions) -> Dict[str, Any]:
    """
    Select appropriate support type based on vessel size and weight.
    
    Args:
        dimensions: Vessel dimensions
        
    Returns:
        Dictionary with support type selection
        
    References:
    1. Couper et al., "Chemical Process Equipment" - Leg supports for <1000 gallons
    2. Moss, "Pressure Vessel Design Manual" - Skirt supports for tall vessels
    3. Sinnott, "Chemical Engineering Design" - H/D ratio considerations
    """
    # Calculate vessel volume
    volume_m3 = math.pi * dimensions.diameter_m**2 * dimensions.height_m / 4
    volume_gallons = volume_m3 * 264.172  # Convert to gallons
    
    # Calculate H/D ratio
    H_D_ratio = dimensions.height_m / dimensions.diameter_m
    
    # Selection criteria [Validated from brief]
    volume_threshold = 3.8  # m³ (1000 gallons)
    H_D_threshold = 4.0
    weight_threshold = 20000  # kg (20 metric tons)
    
    # Decision logic
    if (volume_m3 < volume_threshold and 
        H_D_ratio < H_D_threshold and 
        dimensions.operating_weight_kg < weight_threshold):
        support_type = "Leg Supports"
        reason = ("Small vessel (V < 1000 gal, H/D < 4, W < 20 tons) "
                   "suitable for leg supports")
    else:
        support_type = "Skirt Support"
        reason = ("Large vessel (V > 1000 gal or H/D > 4 or W > 20 tons) "
                   "requires skirt support for stability")
    
    return {
        'support_type': support_type,
        'reason': reason,
        'volume_m3': volume_m3,
        'volume_gallons': volume_gallons,
        'H_D_ratio': H_D_ratio,
        'weight_kg': dimensions.operating_weight_kg
    }

def design_leg_supports(dimensions: VesselDimensions, 
                        num_legs: int = 4) -> Dict[str, Any]:
    """
    Design leg supports for vertical vessels.
    
    Args:
        dimensions: Vessel dimensions
        num_legs: Number of legs
        
    Returns:
        Dictionary with leg support design
        
    References:
    1. Moss, "Pressure Vessel Design Manual" - Leg support design formulas
    2. AISC, "Specification for Structural Steel Buildings" - Structural design
    """
    # Material properties (carbon steel)
    F_y = 250e6  # Pa (yield strength of A36 steel)
    E = 200e9  # Pa (modulus of elasticity)
    
    # Operating weight [Moss]
    W = dimensions.operating_weight_kg * 9.81  # N
    
    # Dead load per leg [Moss]
    F_D = W / num_legs
    
    # Wind load calculation [ASCE 7]
    # Simplified wind force on cylindrical vessel
    rho_air = 1.2  # kg/m³
    A_projected = dimensions.diameter_m * dimensions.height_m  # m²
    C_d = 0.7  # Drag coefficient for cylinder
    v_wind = 40.0  # m/s (design wind speed)
    
    F_wind = 0.5 * rho_air * v_wind**2 * C_d * A_projected  # N
    
    # Overturning moment at base [Moss]
    # Assume wind acts at 2/3 height
    M_wind = F_wind * dimensions.height_m * 2/3  # N·m
    
    # Distance between extreme legs [Moss]
    d_legs = dimensions.diameter_m  # Assume legs on perimeter
    
    # Live load due to moment [Moss]
    F_L = 4 * M_wind / (num_legs * d_legs)
    
    # Maximum axial load on leg [Moss]
    F_max = F_D + F_L
    
    # Required cross-sectional area [Moss]
    # A_req = F_max / F_a
    # Allowable stress for compression (AISC)
    K_l = 1.0  # Effective length factor for pinned-pinned ends
    L_leg = dimensions.height_m * 0.7  # Effective length (70% of height)
    r_gyration = 0.03  # m (estimated for leg section)
    slenderness_ratio = K_l * L_leg / r_gyration
    
    # Calculate allowable stress from AISC tables (simplified)
    if slenderness_ratio < 50:
        F_a = 0.6 * F_y  # Pa
    else:
        F_a = 0.4 * F_y  # Pa
    
    A_req = F_max / F_a  # m²
    
    # Select standard leg size
    standard_legs = [
        (0.05, "L3x3x1/4"),  # 3" Schedule 40
        (0.07, "L4x4x1/4"),  # 4" Schedule 40
        (0.09, "L6x6x3/8"),  # 6" Schedule 40
        (0.11, "L8x8x1/2"),  # 8" Schedule 40
    ]
    
    selected_leg = None
    for area, size in standard_legs:
        if area >= A_req:
            selected_leg = (area, size)
            break
    
    if selected_leg is None:
        # Use larger size
        selected_leg = standard_legs[-1]
        warnings.warn("Required leg size exceeds standard options")
    
    # Check buckling [Moss]
    # CORRECTED BUCKLING CALCULATION
    # I = Area moment of inertia. For a simplified solid circular section, I = A² / (4*pi)
    moment_of_inertia_I = selected_leg[0]**2 / (4 * math.pi)
    
    # Euler's critical load formula: P_cr = (π² * E * I) / (K * L)²
    F_buckling = (math.pi**2 * E * moment_of_inertia_I) / ((K_l * L_leg)**2)
    
    if F_buckling < F_max:
        warnings.warn(f"Leg buckling load {F_buckling:.0f} N < required load {F_max:.0f} N. Consider a more robust cross-section.")
    
    # Base plate design
    # Base plate thickness [Moss]
    P_base = F_max / (math.pi * (selected_leg[0]/2)**2)  # Pa
    t_base = math.sqrt(3 * P_base / F_y) * 1.5  # m (with safety factor)
    t_base = max(t_base, 0.012)  # Minimum 12mm
    
    # Anchor bolt design
    # 4 bolts per leg
    num_bolts_per_leg = 4
    total_bolts = num_legs * num_bolts_per_leg
    
    # Bolt load (uplift + shear)
    F_bolt = F_max / total_bolts * 1.5  # Safety factor
    A_bolt_req = F_bolt / 140e6  # Pa (allowable stress for A325 bolts)
    d_bolt = math.sqrt(4 * A_bolt_req / math.pi) * 1000  # mm
    
    # Select standard bolt size
    standard_bolts = [12, 16, 20, 24, 30, 36]  # mm
    selected_bolt = min(bolt for bolt in standard_bolts if bolt >= d_bolt)
    
    return {
        'support_type': 'Leg Supports',
        'num_legs': num_legs,
        'leg_size': selected_leg[1],
        'leg_area_m2': selected_leg[0],
        'leg_diameter_m': selected_leg[0],
        'max_axial_load_N': F_max,
        'allowable_stress_Pa': F_a,
        'buckling_load_N': F_buckling,
        'base_plate_thickness_m': t_base,
        'anchor_bolts': {
            'num_total': total_bolts,
            'num_per_leg': num_bolts_per_leg,
            'diameter_mm': selected_bolt,
            'load_per_bolt_N': F_bolt
        },
        'wind_load_N': F_wind,
        'overturning_moment_Nm': M_wind
    }

def design_skirt_support(dimensions: VesselDimensions) -> Dict[str, Any]:
    """
    Design skirt support for tall vertical vessels.
    
    Args:
        dimensions: Vessel dimensions
        
    Returns:
        Dictionary with skirt support design
        
    References:
    1. Moss, "Pressure Vessel Design Manual" - Skirt support design
    2. ASME, "Boiler and Pressure Vessel Code" - Skirt design
    """
    # Skirt dimensions [Moss]
    D_skirt = dimensions.diameter_m
    H_skirt = dimensions.height_m * 0.8  # 80% of vessel height
    
    # Skirt thickness [ASME Code]
    # t = P * D / (2 * S * E)
    P_skirt = dimensions.design_pressure_Pa
    S = dimensions.material_allowable_stress_Pa
    E = dimensions.joint_efficiency
    
    t_skirt = (P_skirt * D_skirt / 2) / (S * E)
    t_skirt = max(t_skirt, 0.006)  # Minimum 6mm
    t_skirt = t_skirt + 0.003  # Add corrosion allowance
    
    # Top ring stiffener [Moss]
    # Stiffener to prevent ovaling
    b_stiffener = 0.1 * D_skirt  # Width
    t_stiffener = t_skirt * 0.7  # Thickness
    
    # Bottom ring stiffener
    b_bottom = 0.15 * D_skirt
    t_bottom = t_skirt * 0.8
    
    # Anchor bolt design
    # Calculate overturning moment from wind and seismic
    # Wind moment
    rho_air = 1.2  # kg/m³
    A_projected = D_skirt * dimensions.height_m
    C_d = 0.7
    v_wind = 40.0  # m/s
    F_wind = 0.5 * rho_air * v_wind**2 * C_d * A_projected
    M_wind = F_wind * dimensions.height_m * 0.6  # N·m
    
    # Seismic moment (simplified)
    W = dimensions.operating_weight_kg * 9.81
    C_s = 0.2  # Seismic coefficient
    M_seismic = C_s * W * dimensions.height_m / 4  # N·m
    
    # Total overturning moment
    M_total = M_wind + M_seismic
    
    # Anchor bolt circle diameter
    D_bolt_circle = D_skirt * 0.9

    # Number of anchor bolts (REVISED LOGIC)
    # Heuristic: Aim for a bolt spacing of ~450 mm (0.45 m) around the circumference
    circumference = math.pi * D_bolt_circle
    spacing = 0.45 # meters
    num_bolts_calculated = int(round(circumference / spacing))

    # Ensure an even number of bolts, and a minimum of 8
    if num_bolts_calculated % 2 != 0:
        num_bolts_calculated += 1
    num_bolts = max(8, num_bolts_calculated)
    
    # Load per bolt
    F_bolt = M_total / (num_bolts * D_bolt_circle / 2)
    
    # Required bolt area
    A_bolt_req = F_bolt / 140e6  # Pa (A325 bolts)
    d_bolt = math.sqrt(4 * A_bolt_req / math.pi) * 1000  # mm
    
    # Select standard bolt size
    standard_bolts = [20, 24, 30, 36, 42, 48]  # mm
    selected_bolt = min(bolt for bolt in standard_bolts if bolt >= d_bolt)
    
    # Skirt to shell weld design
    # Fillet weld size
    t_weld = min(t_skirt, dimensions.wall_thickness_m) * 0.7
    
    return {
        'support_type': 'Skirt Support',
        'skirt_diameter_m': D_skirt,
        'skirt_height_m': H_skirt,
        'skirt_thickness_m': t_skirt,
        'top_stiffener': {
            'width_m': b_stiffener,
            'thickness_m': t_stiffener
        },
        'bottom_stiffener': {
            'width_m': b_bottom,
            'thickness_m': t_bottom
        },
        'anchor_bolts': {
            'num_bolts': num_bolts,
            'circle_diameter_m': D_bolt_circle,
            'diameter_mm': selected_bolt,
            'load_per_bolt_N': F_bolt
        },
        'overturning_moment_Nm': M_total,
        'wind_moment_Nm': M_wind,
        'seismic_moment_Nm': M_seismic,
        'weld_size_m': t_weld
    }

def design_nozzle_schedule(dimensions: VesselDimensions) -> Dict[str, Any]:
    """
    Design standard nozzle schedule for the reactor.
    
    Args:
        dimensions: Vessel dimensions
        
    Returns:
        Dictionary with nozzle specifications
        
    References:
    1. Moss, "Pressure Vessel Design Manual" - Nozzle design
    2. Couper et al., "Chemical Process Equipment" - Nozzle sizing
    """
    nozzles = {}
    
    # 1. Manway [Moss, Couper et al.]
    nozzles['manway'] = {
        'purpose': 'Personnel access for inspection and cleaning',
        'location': 'Top head',
        'size_inches': 24,  # Standard size for large vessels
        'type': 'Flanged',
        'rating_Pa': dimensions.design_pressure_Pa,
        'standard': 'ASME B16.5'
    }
    
    # 2. Liquid Inlet [Couper et al.]
    # Size based on velocity (4-6.5 ft/s for liquids)
    rho_slurry = 1050  # kg/m³
    v_liquid = 2.0  # m/s (conservative)
    A_inlet = 0.01  # m² (assumed flow rate)
    D_inlet = math.sqrt(4 * A_inlet / math.pi)
    D_inlet_mm = D_inlet * 1000
    
    nozzles['liquid_inlet'] = {
        'purpose': 'Introduce liquid reactants and slurry',
        'location': 'Top head (near impeller)',
        'size_mm': max(50, D_inlet_mm),  # Minimum 50mm
        'type': 'Flanged',
        'rating_Pa': dimensions.design_pressure_Pa,
        'velocity_m_s': v_liquid
    }
    
    # 3. Liquid Outlet [Couper et al.]
    # Size for complete drainage
    D_outlet = 0.1  # m (100mm for slurry)
    
    nozzles['liquid_outlet'] = {
        'purpose': 'Remove slurry product',
        'location': 'Bottom of conical section',
        'size_mm': D_outlet * 1000,
        'type': 'Flanged with flush connection',
        'rating_Pa': dimensions.design_pressure_Pa
    }
    
    # 4. Air Inlet (Sparger) [Couper et al.]
    # Size for gas distribution
    Q_air = 0.05  # m³/s (from blower design)
    v_gas = 20.0  # m/s (atmospheric pressure)
    A_sparger = Q_air / v_gas
    D_sparger = math.sqrt(4 * A_sparger / math.pi)
    D_sparger_mm = D_sparger * 1000
    
    nozzles['air_inlet'] = {
        'purpose': 'Introduce air for aeration',
        'location': 'Bottom of vessel (immersed)',
        'size_mm': max(25, D_sparger_mm),  # Minimum 25mm
        'type': 'Threaded with sparger',
        'rating_Pa': dimensions.design_pressure_Pa,
        'pressure_drop_Pa': 1.4e6  # 20 psi [Pump Handbook]
    }
    
    # 5. Gas Outlet (Vent) [Couper et al.]
    nozzles['gas_outlet'] = {
        'purpose': 'Remove excess gas',
        'location': 'Top head (highest point)',
        'size_mm': 100,  # Standard vent size
        'type': 'Flanged',
        'rating_Pa': dimensions.design_pressure_Pa
    }
    
    # 6. Pressure Relief [ASME Code]
    # Size based on relieving capacity (simplified)
    nozzles['pressure_relief'] = {
        'purpose': 'Overpressure protection',
        'location': 'Top head',
        'size_mm': 50,  # Standard PRV size
        'type': 'Flanged',
        'set_pressure_Pa': dimensions.design_pressure_Pa * 1.1,
        'standard': 'ASME API 526'
    }
    
    # 7. Instrument Nozzles [Couper et al.]
    nozzles['temperature'] = {
        'purpose': 'Temperature measurement',
        'location': 'Shell (multiple levels)',
        'size_mm': 25,  # Standard thermowell size
        'type': 'Threaded'
    }
    
    nozzles['pressure'] = {
        'purpose': 'Pressure measurement',
        'location': 'Top head',
        'size_mm': 20,  # Standard pressure tap
        'type': 'Threaded'
    }
    
    nozzles['level'] = {
        'purpose': 'Level measurement',
        'location': 'Shell side (operating range)',
        'size_mm': 25,  # Standard level gauge
        'type': 'Flanged'
    }
    
    # 8. Spare Nozzles [Couper et al.]
    nozzles['spare_1'] = {
        'purpose': 'Future flexibility',
        'location': 'Top head',
        'size_mm': 50,
        'type': 'Blind flanged'
    }
    
    nozzles['spare_2'] = {
        'purpose': 'Future flexibility',
        'location': 'Shell side',
        'size_mm': 50,
        'type': 'Blind flanged'
    }
    
    # 9. Drain Nozzle [Moss]
    nozzles['drain'] = {
        'purpose': 'Complete vessel drainage',
        'location': 'Lowest point of bottom',
        'size_mm': 80,
        'type': 'Flanged with flush-bottom'
    }
    
    return nozzles

def calculate_lug_stresses(dimensions: VesselDimensions, 
                        lug_load_N: float = 10000) -> Dict[str, Any]:
    """
    Calculate localized stresses from lug attachments using beam-on-elastic-foundation theory.
    
    Args:
        dimensions: Vessel dimensions
        lug_load_N: Load on each lug
        
    Returns:
        Dictionary with stress calculations
        
    References:
    1. Moss, "Pressure Vessel Design Manual" - Local load analysis
    2. Gupta et al. - Stress concentration factors
    """
    # Vessel parameters
    R = dimensions.diameter_m / 2  # m
    T = dimensions.wall_thickness_m  # m
    
    # Lug parameters (assume)
    L = 0.3  # m (lug length)
    R_T_ratio = R / T
    
    # Check applicability range [Gupta et al.]
    if not (40 < R_T_ratio < 250 and 0.04 < L/R < 0.6):
        warnings.warn("Lug stress calculations outside validated range")
    
    # Stress concentration factors [Gupta et al.]
    # For thrust load
    SCF_thrust = 1.55 * (R_T_ratio)**0.38 * (L/R + 0.125)
    
    # For moment load
    SCF_moment = 0.23 * (R_T_ratio)**0.62 * (L/R)
    
    # Line loads
    P_line = lug_load_N / L  # N/m
    M_line = 6 * lug_load_N * 0.1 / L**2  # N/m (assume 0.1m moment arm)
    
    # Stress intensity calculations [Gupta et al.]
    # σ = SCF * [(R*T)^0.5 / T²] * [line load]
    sigma_thrust = SCF_thrust * math.sqrt(R * T) / T**2 * P_line
    sigma_moment = SCF_moment * math.sqrt(R * T) / T**2 * M_line
    
    # Allowable stress (simplified)
    sigma_allowable = dimensions.material_allowable_stress_Pa * 0.8  # 80% for local stresses
    
    # Check if reinforcement needed
    if max(sigma_thrust, sigma_moment) > sigma_allowable:
        reinforcement_needed = True
        # Calculate required pad thickness [Moss]
        # Simplified: increase effective thickness
        t_pad = T * (max(sigma_thrust, sigma_moment) / sigma_allowable - 1)
    else:
        reinforcement_needed = False
        t_pad = 0.0
    
    return {
        'stress_thrust_Pa': sigma_thrust,
        'stress_moment_Pa': sigma_moment,
        'stress_allowable_Pa': sigma_allowable,
        'reinforcement_needed': reinforcement_needed,
        'pad_thickness_m': t_pad,
        'SCF_thrust': SCF_thrust,
        'SCF_moment': SCF_moment,
        'R_T_ratio': R_T_ratio
    }

def design_mechanical_components(vessel_dimensions: VesselDimensions) -> Dict[str, Any]:
    """
    Design all mechanical components for the reactor.
    
    Args:
        vessel_dimensions: Vessel dimensions
        
    Returns:
        Dictionary with all mechanical design specifications
        
    References:
    1. Moss, "Pressure Vessel Design Manual"
    2. Couper et al., "Chemical Process Equipment"
    3. ASME, "Boiler and Pressure Vessel Code"
    """
    # Select support type# Select support type
    support_selection = select_support_type(vessel_dimensions)

    # Design support structure
    if support_selection['support_type'] == 'Leg Supports':
        support_design = design_leg_supports(vessel_dimensions)
    else:
        support_design = design_skirt_support(vessel_dimensions)

    # Design nozzle schedule
    nozzle_design = design_nozzle_schedule(vessel_dimensions)

    # Calculate lug stresses (for lifting lugs)
    lug_stresses = calculate_lug_stresses(vessel_dimensions)

    # --- START MODIFICATION ---
    # Combine all designs
    mechanical_design = {
        'support_selection': support_selection,
        'support_design': support_design,
        'nozzle_schedule': nozzle_design,
        'lug_stresses': lug_stresses,
        'vessel_dimensions': {
            'diameter_m': vessel_dimensions.diameter_m,
            'height_m': vessel_dimensions.height_m,
            'wall_thickness_m': vessel_dimensions.wall_thickness_m,
            'top_head_thickness_m': vessel_dimensions.top_head_thickness_m,
            'bottom_thickness_m': vessel_dimensions.bottom_thickness_m,
            'design_pressure_Pa': vessel_dimensions.design_pressure_Pa,
            'material_allowable_stress_Pa': vessel_dimensions.material_allowable_stress_Pa,
            'operating_weight_kg': vessel_dimensions.operating_weight_kg
        }
    }
    # --- END MODIFICATION ---

    return mechanical_design

# Test case
if __name__ == "__main__":
    # Create test vessel dimensions
    test_dimensions = VesselDimensions(
        diameter_m=4.0,
        height_m=14.0,
        wall_thickness_m=0.025,
        top_head_thickness_m=0.030,
        bottom_thickness_m=0.035,
        operating_weight_kg=150000,  # 150 tons
        design_pressure_Pa=200000,  # 2 bar gauge
        material_allowable_stress_Pa=115e6,  # 316L SS
        joint_efficiency=0.85
    )
    
    print("Mechanical Design Results:")
    print("=" * 50)
    
    # Design mechanical components
    result = design_mechanical_components(test_dimensions)
    
    # Print support selection
    print("\nSupport Selection:")
    support = result['support_selection']
    print(f"  Type: {support['support_type']}")
    print(f"  Reason: {support['reason']}")
    print(f"  Volume: {support['volume_m3']:.1f} m³ ({support['volume_gallons']:.0f} gal)")
    print(f"  H/D Ratio: {support['H_D_ratio']:.2f}")
    print(f"  Weight: {support['weight_kg']:.0f} kg")
    
    # Print support design
    print(f"\n{result['support_design']['support_type']} Design:")
    support = result['support_design']
    if 'leg_diameter_m' in support:
        print(f"  Number of Legs: {support['num_legs']}")
        print(f"  Leg Size: {support['leg_size']}")
        print(f"  Leg Diameter: {support['leg_diameter_m']:.3f} m")
        print(f"  Max Axial Load: {support['max_axial_load_N']:.0f} N")
        print(f"  Allowable Stress: {support['allowable_stress_Pa']/1e6:.1f} MPa")
        print(f"  Buckling Load: {support['buckling_load_N']:.0f} N")
        print(f"  Base Plate Thickness: {support['base_plate_thickness_m']:.3f} m")
        print(f"  Anchor Bolts: {support['anchor_bolts']['num_total']} total, "
              f"{support['anchor_bolts']['diameter_mm']} mm diameter")
    else:
        print(f"  Skirt Diameter: {support['skirt_diameter_m']:.2f} m")
        print(f"  Skirt Height: {support['skirt_height_m']:.2f} m")
        print(f"  Skirt Thickness: {support['skirt_thickness_m']:.3f} m")
        print(f"  Anchor Bolts: {support['anchor_bolts']['num_bolts']} total, "
              f"Ø{support['anchor_bolts']['diameter_mm']} mm")
        print(f"  Overturning Moment: {support['overturning_moment_Nm']:.0f} N·m")
    
    # Print nozzle schedule
    print("\nNozzle Schedule:")
    nozzles = result['nozzle_schedule']
    for nozzle_name, nozzle_spec in nozzles.items():
        print(f"  {nozzle_name.replace('_', ' ').title()}:")
        print(f"    Purpose: {nozzle_spec['purpose']}")
        print(f"    Location: {nozzle_spec['location']}")
        print(f"    Size: {nozzle_spec['size_mm']} mm")
        print(f"    Type: {nozzle_spec['type']}")
        if 'rating_Pa' in nozzle_spec:
            print(f"    Rating: {nozzle_spec['rating_Pa']/1000:.1f} kPa")
        if 'velocity_m_s' in nozzle_spec:
            print(f"    Velocity: {nozzle_spec['velocity_m_s']:.2f} m/s")
    
    # Print lug stresses
    print("\nLug Stress Analysis:")
    lugs = result['lug_stresses']
    print(f"  Thrust Stress: {lugs['stress_thrust_Pa']/1e6:.2f} MPa")
    print(f"  Moment Stress: {lugs['stress_moment_Pa']/1e6:.2f} MPa")
    print(f"  Allowable Stress: {lugs['stress_allowable_Pa']/1e6:.2f} MPa")
    print(f"  Reinforcement Needed: {lugs['reinforcement_needed']}")
    if lugs['reinforcement_needed']:
        print(f"  Required Pad Thickness: {lugs['pad_thickness_m']:.3f} m")
    
    print("\nVessel Dimensions Summary:")
    vessel = result['vessel_dimensions']
    print(f"  Diameter: {vessel['diameter_m']:.2f} m")
    print(f"  Height: {vessel['height_m']:.2f} m")
    print(f"  Wall Thickness: {vessel['wall_thickness_m']:.3f} m")
    print(f"  Top Head Thickness: {vessel['top_head_thickness_m']:.3f} m")
    print(f"  Bottom Thickness: {vessel['bottom_thickness_m']:.3f} m")
    print(f"  Design Pressure: {vessel['design_pressure_Pa']/1000:.1f} kPa")
    print(f"  Allowable Stress: {vessel['material_allowable_stress_Pa']/1e6:.1f} MPa")