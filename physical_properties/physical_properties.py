# physical_properties/physical_properties.py

"""
Validated physical properties for corn stover and air.
These are placeholder functions returning constant values as validated in the research.
"""

def get_corn_stover_cp() -> float:
    """Specific heat capacity of dry corn stover (J/kg·K)"""
    return 1700.0  # [Ref: Mani et al. (2004)]

def get_corn_stover_k(temp_K: float = None) -> float:
    """
    Get the thermal conductivity of corn stover.
    
    Args:
        temp_K: Temperature in Kelvin (optional, for consistency with other functions)
        
    Returns:
        Thermal conductivity in W/m·K
        
    Reference:
    Based on validated data from Sokhansanj et al. (2006) for corn stover
    """
    # Use the constant value from your validated research
    return 0.08  # [Ref: Sokhansanj et al. (2006)]

def get_corn_stover_bulk_density() -> float:
    """Bulk density of loose, dry corn stover (kg/m³)"""
    return 100.0  # [Ref: Bitra et al. (2009), mid-range of 92-115]

def get_corn_stover_particle_density() -> float:
    """True particle density of corn stover (kg/m³)"""
    return 1250.0  # [Ref: Adapa et al. (2011)]

def get_air_cp() -> float:
    """Specific heat capacity of dry air at ~300K (J/kg·K)"""
    return 1007.0  # [Ref: Çengel & Ghajar (2015)]

def get_air_k() -> float:
    """Thermal conductivity of dry air at ~300K (W/m·K)"""
    return 0.0257  # [Ref: Buist et al. (2017), Table 2]

def get_air_mu() -> float:
    """Dynamic viscosity of dry air at ~300K (kg/m·s)"""
    return 1.8e-5  # [Ref: Buist et al. (2017), Table 2]

def get_air_density() -> float:
    """Density of dry air at ~300K (kg/m³)"""
    return 1.2  # [Ref: Buist et al. (2017), Table 2]

def get_air_pr() -> float:
    """Prandtl number of dry air at ~300K"""
    return 0.71  # [Ref: Buist et al. (2017)]

def get_water_cp(temp_K: float = None) -> float:
    """
    Calculate the specific heat capacity of water at a given temperature.
    
    Args:
        temp_K: Temperature in Kelvin (optional)
        
    Returns:
        Specific heat capacity in J/kg·K
        
    Reference:
    Based on validated data
    """
    # Use a constant value for water specific heat capacity
    return 4186.0  # J/kg·K # [Ref: Huttunen et al. (2019)]

def get_calcite_cp() -> float:
    """Specific heat capacity of calcite solids (J/kg·K)"""
    return 800.0  # [Ref: Huttunen et al. (2019)]

def get_slurry_cp(solids_fraction: float) -> float:
    """
    Calculate specific heat capacity of slurry based on solids content.
    
    Args:
        solids_fraction: Mass fraction of solids in the slurry (0-1)
        
    Returns:
        Specific heat capacity of the slurry (J/kg·K)
    """
    # Cp_slurry = x_s * Cp_solids + x_w * Cp_water
    # where x_s is solids fraction and x_w is water fraction (1 - x_s)
    cp_solids = get_calcite_cp()  # Using calcite as proxy for biomass solids
    cp_water = get_water_cp()
    
    return solids_fraction * cp_solids + (1 - solids_fraction) * cp_water

def get_heat_of_neutralization() -> float:
    """
    Heat of neutralization for Ca(OH)₂ + H₂SO₄ reaction.
    
    Returns:
        Heat of reaction in J/mol (negative for exothermic)
    """
    return -113000.0  # J/mol of Ca(OH)₂

# Add these functions to your physical_properties/physical_properties.py file

def get_water_k(temp_K: float) -> float:
    """
    Calculate the thermal conductivity of water at a given temperature.
    
    Args:
        temp_K: Temperature in Kelvin
        
    Returns:
        Thermal conductivity in W/m·K
        
    Reference:
    Based on validated data from Pritchard_Fox_McDonalds_2011_8ed_Fluid_M.pdf
    """
    temp_C = temp_K - 273.15
    
    # Use interpolation with validated data points
    # Data points: (0°C, 0.566), (10°C, 0.585), (20°C, 0.603), (30°C, 0.618), (40°C, 0.632)
    data_points = [(0, 0.566), (10, 0.585), (20, 0.603), (30, 0.618), (40, 0.632)]
    
    # Simple linear interpolation
    if temp_C <= data_points[0][0]:
        return data_points[0][1]
    elif temp_C >= data_points[-1][0]:
        return data_points[-1][1]
    else:
        # Find the interval and interpolate
        for i in range(len(data_points)-1):
            if data_points[i][0] <= temp_C <= data_points[i+1][0]:
                x1, y1 = data_points[i]
                x2, y2 = data_points[i+1]
                return y1 + (y2 - y1) * (temp_C - x1) / (x2 - x1)
    
    # Default fallback
    return 0.603

def get_water_density(temp_K: float) -> float:
    """
    Calculate the density of water at a given temperature.
    
    Args:
        temp_K: Temperature in Kelvin
        
    Returns:
        Density in kg/m³
        
    Reference:
    Based on validated data from Pritchard_Fox_McDonalds_2011_8ed_Fluid_M.pdf
    """
    temp_C = temp_K - 273.15
    
    # Use interpolation with validated data points
    # Data points: (0°C, 1000), (10°C, 1000), (15°C, 999), (20°C, 998), (30°C, 996), 
    #              (40°C, 992), (50°C, 988), (60°C, 983), (70°C, 978), (80°C, 972), 
    #              (90°C, 965), (100°C, 958)
    data_points = [
        (0, 1000), (10, 1000), (15, 999), (20, 998), (30, 996),
        (40, 992), (50, 988), (60, 983), (70, 978), (80, 972),
        (90, 965), (100, 958)
    ]
    
    # Simple linear interpolation
    if temp_C <= data_points[0][0]:
        return data_points[0][1]
    elif temp_C >= data_points[-1][0]:
        return data_points[-1][1]
    else:
        # Find the interval and interpolate
        for i in range(len(data_points)-1):
            if data_points[i][0] <= temp_C <= data_points[i+1][0]:
                x1, y1 = data_points[i]
                x2, y2 = data_points[i+1]
                return y1 + (y2 - y1) * (temp_C - x1) / (x2 - x1)
    
    # Default fallback
    return 998

def get_water_viscosity(temp_K: float) -> float:
    """
    Calculate the dynamic viscosity of water at a given temperature.
    
    Args:
        temp_K: Temperature in Kelvin
        
    Returns:
        Dynamic viscosity in Pa·s
        
    Reference:
    Based on validated data from Pritchard_Fox_McDonalds_2011_8ed_Fluid_M.pdf
    """
    temp_C = temp_K - 273.15
    
    # Use interpolation with validated data points
    # Data points: (0°C, 1.76E-03), (10°C, 1.30E-03), (20°C, 1.01E-03), (30°C, 8.00E-04), 
    #              (40°C, 6.53E-04), (90°C, 3.12E-04), (100°C, 2.79E-04)
    data_points = [
        (0, 1.76E-03), (10, 1.30E-03), (20, 1.01E-03), (30, 8.00E-04),
        (40, 6.53E-04), (90, 3.12E-04), (100, 2.79E-04)
    ]
    
    # Simple linear interpolation
    if temp_C <= data_points[0][0]:
        return data_points[0][1]
    elif temp_C >= data_points[-1][0]:
        return data_points[-1][1]
    else:
        # Find the interval and interpolate
        for i in range(len(data_points)-1):
            if data_points[i][0] <= temp_C <= data_points[i+1][0]:
                x1, y1 = data_points[i]
                x2, y2 = data_points[i+1]
                return y1 + (y2 - y1) * (temp_C - x1) / (x2 - x1)
    
    # Default fallback
    return 1.01E-03

def get_water_pr(temp_K: float) -> float:
    """
    Calculate the Prandtl number of water at a given temperature.
    
    Args:
        temp_K: Temperature in Kelvin
        
    Returns:
        Prandtl number (dimensionless)
    """
    cp = get_water_cp()
    k = get_water_k(temp_K)
    mu = get_water_viscosity(temp_K)
    rho = get_water_density(temp_K)
    return cp * mu / k

def get_steam_cp(temp_K: float) -> float:
    """
    Calculate the specific heat capacity of steam at a given temperature.
    
    Args:
        temp_K: Temperature in Kelvin
        
    Returns:
        Specific heat capacity in J/kg·K
        
    Reference:
    Based on validated data: approximately 2.09 kJ/kg·K for low-pressure steam
    """
    # Constant value based on validated research
    return 2090  # J/kg·K

def get_steam_k(temp_K: float) -> float:
    """
    Calculate the thermal conductivity of steam at a given temperature.
    
    Args:
        temp_K: Temperature in Kelvin
        
    Returns:
        Thermal conductivity in W/m·K
        
    Reference:
    Based on validated data from Heatand Mass Transfer 7th Edition Incropera.pdf
    """
    temp_C = temp_K - 273.15
    
    # Use interpolation with validated data points
    # Data points: (177°C, 0.0299)
    # For temperatures below 177°C, use linear extrapolation from 100°C
    # For temperatures above 177°C, use linear extrapolation
    
    if temp_C <= 100:
        # Linear extrapolation from 100°C to 177°C
        # Assuming k = 0.024 + 0.0001 * temp_C (from the original approximation)
        return 0.024 + 0.0001 * temp_C
    elif temp_C >= 177:
        # Linear extrapolation from 177°C
        # Assuming slope of 0.0001 W/m·K/°C
        return 0.0299 + 0.0001 * (temp_C - 177)
    else:
        # Linear interpolation between 100°C and 177°C
        k_100 = 0.024 + 0.0001 * 100  # 0.034
        k_177 = 0.0299
        return k_100 + (k_177 - k_100) * (temp_C - 100) / (177 - 100)

def get_steam_density(temp_K: float, pressure_Pa: float) -> float:
    """
    Calculate the density of steam at a given temperature and pressure.
    
    Args:
        temp_K: Temperature in Kelvin
        pressure_Pa: Pressure in Pascals
        
    Returns:
        Density in kg/m³
        
    Reference:
    Based on ideal gas law with correction factor
    """
    # Simplified calculation using ideal gas law
    R_steam = 461.5  # J/(kg·K) specific gas constant for water vapor
    rho = pressure_Pa / (R_steam * temp_K)
    return rho

def get_steam_viscosity(temp_K: float) -> float:
    """
    Calculate the dynamic viscosity of steam at a given temperature.
    
    Args:
        temp_K: Temperature in Kelvin
        
    Returns:
        Dynamic viscosity in Pa·s
        
    Reference:
    Based on validated data from R. K. Sinnott - Coulson & Richardson's Chemical Engineering
    """
    temp_C = temp_K - 273.15
    
    # Use interpolation with validated data points
    # Data points: (133.5°C, 1.0E-05)
    # For temperatures below 133.5°C, use linear extrapolation
    # For temperatures above 133.5°C, use linear extrapolation
    
    if temp_C <= 133.5:
        # Linear extrapolation from 100°C to 133.5°C
        # Assuming mu = 8.5e-6 + 4e-8 * temp_C (from the original approximation)
        return 8.5e-6 + 4e-8 * temp_C
    else:
        # Linear extrapolation from 133.5°C
        # Assuming slope of 4e-8 Pa·s/°C
        return 1.0E-05 + 4e-8 * (temp_C - 133.5)

def get_steam_pr(temp_K: float) -> float:
    """
    Calculate the Prandtl number of steam at a given temperature.
    
    Args:
        temp_K: Temperature in Kelvin
        
    Returns:
        Prandtl number (dimensionless)
    """
    cp = get_steam_cp(temp_K)
    k = get_steam_k(temp_K)
    mu = get_steam_viscosity(temp_K)
    return cp * mu / k

def get_corn_stover_k() -> float:
    """
    Get the thermal conductivity of corn stover.
    
    Returns:
        Thermal conductivity in W/m·K
        
    Reference:
    Based on validated data from Sokhansanj et al. (2006) for corn stover
    """
    # Use the constant value from your validated research
    return 0.08  # W/m·K

def get_corn_stover_density(temp_K: float = None) -> float:
    """
    Get the density of corn stover.
    
    Args:
        temp_K: Temperature in Kelvin (optional, for consistency with other functions)
        
    Returns:
        Density in kg/m³
        
    Reference:
    Based on validated data from Bitra et al. (2009) for corn stover
    """
    # Use the constant value from your validated research
    return 100.0  # kg/m³

def get_corn_stover_viscosity(
    solids_fraction: float = 0.2,          # mass fraction (e.g., 0.2 = 20% w/w)
    pretreatment: str = "untreated",       # "untreated", "ball_milled", "steam_exploded"
    shear_rate: float = 25.0,              # s⁻¹ (typical for bioreactor impellers)
    hydrolysis_time_h: float = 0.0         # hours into enzymatic hydrolysis
) -> float:
    """
    Estimate the apparent dynamic viscosity of corn stover slurry (Pa·s).
    
    Based on experimental data from:
    - Lu et al. (2020), Biotechnol Biofuels 13:77 (ball milling effects)
    - Pimenova & Hanley (2003, 2004) (untreated/acid-pretreated)
    - Szeto et al. (2021) (enzyme liquefaction)
    
    Args:
        solids_fraction: Mass fraction of total solids (0.05 to 0.3 typical)
        pretreatment: One of "untreated", "ball_milled", or "steam_exploded"
        shear_rate: Shear rate in s⁻¹ (default = 25 s⁻¹, representative of stirred tanks)
        hydrolysis_time_h: Time into enzymatic hydrolysis (reduces viscosity over time)
    
    Returns:
        Apparent dynamic viscosity in Pa·s
    """
    if not (0.0 <= solids_fraction <= 1.0):
        raise ValueError("solids_fraction must be between 0 and 1")
    
    # Cap solids to realistic range for correlation validity
    solids_pct = max(5.0, min(30.0, solids_fraction * 100.0))

    # Base apparent viscosity at 25 s⁻¹ based on pretreatment and solids
    if pretreatment == "ball_milled":
        # From Lu et al. (2020): BMCS30 (30% solids, 30 min milling) ~0.037 Pa·s at 25 s⁻¹
        # Approximate exponential decay with solids
        if solids_pct <= 10:
            eta_base = 0.005
        elif solids_pct <= 20:
            eta_base = 0.01
        else:  # ~30%
            eta_base = 0.037
    elif pretreatment == "steam_exploded":
        # From Zhang et al. (2017): ~1–5 mPa·s at 5–15% solids → scale up
        if solids_pct <= 10:
            eta_base = 0.005
        elif solids_pct <= 20:
            eta_base = 0.1
        else:
            eta_base = 2.0  # conservative for high solids
    else:  # untreated
        # From Pimenova & Hanley (2004): 20% solids → ~10–100 Pa·s
        # Use power-law fit: η ≈ 0.05 * (solids_pct/10)^6  (rough fit to their Table 2)
        eta_base = 0.05 * (solids_pct / 10.0) ** 6
        eta_base = min(eta_base, 200.0)  # cap to avoid extreme values

    # Shear-thinning correction (optional but recommended)
    # Approximate n ≈ 0.1–0.3 for high-solids biomass (from literature)
    n = 0.2  # typical flow index
    eta_shear_corrected = eta_base * (shear_rate / 25.0) ** (n - 1)

    # Hydrolysis time correction: viscosity drops as solids convert to soluble sugars
    # From Lu et al.: viscosity drops ~50–90% over 24–48 h
    if hydrolysis_time_h > 0:
        # Simple exponential decay; half-life ~10 h
        decay_factor = max(0.1, 0.9 ** (hydrolysis_time_h / 2.0))
        eta_shear_corrected *= decay_factor

    return max(1e-4, eta_shear_corrected)  # floor to avoid zero/negative


def get_sugar_solution_density(temp_K: float, sugar_conc_ww: float) -> float:
    """
    Calculate the density of a sugar solution at a given temperature and concentration.
    
    Args:
        temp_K: Temperature in Kelvin
        sugar_conc_ww: Sugar concentration in weight percent (w/w %)
        
    Returns:
        Density in kg/m³
        
    Reference:
    Based on empirical correlations for sugar solutions
    """
    # Base water density at the given temperature
    water_density = get_water_density(temp_K)
    
    # Approximate density increase due to sugar
    # Typical sugar solution density increases by ~4-6 kg/m³ per % w/w sugar
    density_increase = 5.0 * sugar_conc_ww  # kg/m³ per % w/w
    
    return water_density + density_increase

def get_sugar_solution_viscosity(temp_K: float, sugar_conc_ww: float) -> float:
    """
    Calculate the dynamic viscosity of a sugar solution at a given temperature and concentration.
    
    Args:
        temp_K: Temperature in Kelvin
        sugar_conc_ww: Sugar concentration in weight percent (w/w %)
        
    Returns:
        Dynamic viscosity in Pa·s
        
    Reference:
    Based on empirical correlations for sugar solutions
    """
    # Base water viscosity at the given temperature
    water_viscosity = get_water_viscosity(temp_K)
    
    # Approximate viscosity increase due to sugar
    # Sugar solutions can be significantly more viscous than water
    # Viscosity increases exponentially with sugar concentration
    viscosity_multiplier = 1.0 + 0.1 * sugar_conc_ww + 0.01 * sugar_conc_ww**2
    
    return water_viscosity * viscosity_multiplier