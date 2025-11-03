"""
Thermodynamic properties module using CoolProp for accurate property calculations.
"""

import CoolProp.CoolProp as CP
from typing import Dict, Optional, Tuple
import warnings

class ThermoProperties:
    """Class for calculating thermodynamic properties using CoolProp."""
    
    def __init__(self):
        """Initialize the thermodynamic properties calculator."""
        self.available_components = {
            'Water': 'Water',
            'Air': 'Air',
            'Nitrogen': 'Nitrogen',
            'Oxygen': 'Oxygen',
            'CO2': 'CarbonDioxide',
            'Ethanol': 'Ethanol',
            'Methanol': 'Methanol'
        }
    
    def get_property(self, fluid: str, prop: str, T_K: float, P_Pa: float, 
                   quality: Optional[float] = None) -> float:
        """
        Get a thermodynamic property using CoolProp.
        
        Args:
            fluid: Fluid name (CoolProp format)
            prop: Property name ('T', 'P', 'H', 'S', 'C', 'D', 'V', 'Q', etc.)
            T_K: Temperature in Kelvin
            P_Pa: Pressure in Pascal
            quality: Vapor quality (0-1) for two-phase regions
            
        Returns:
            Property value in SI units
        """
        try:
            if quality is not None:
                # For two-phase properties
                return CP.PropsSI(prop, 'T', T_K, 'P', P_Pa, 'Q', quality, fluid)
            else:
                # For single-phase properties
                return CP.PropsSI(prop, 'T', T_K, 'P', P_Pa, fluid)
        except ValueError as e:
            warnings.warn(f"CoolProp error for {fluid} at T={T_K}K, P={P_Pa}Pa: {e}")
            return 0.0
    
    def get_water_enthalpy(self, T_K: float, P_Pa: float, phase: Optional[str] = None) -> float:
        """
        Get water enthalpy at given conditions.
        
        Args:
            T_K: Temperature in Kelvin
            P_Pa: Pressure in Pascal
            phase: 'liquid', 'vapor', or None (auto-detect)
            
        Returns:
            Enthalpy in J/kg
        """
        try:
            if phase == 'liquid':
                # For liquid water, use quality = 0
                return CP.PropsSI('H', 'T', T_K, 'P', P_Pa, 'Q', 0, 'Water')
            elif phase == 'vapor':
                # For vapor, use quality = 1
                return CP.PropsSI('H', 'T', T_K, 'P', P_Pa, 'Q', 1, 'Water')
            else:
                # Auto-detect phase
                return CP.PropsSI('H', 'T', T_K, 'P', P_Pa, 'Water')
        except ValueError as e:
            warnings.warn(f"CoolProp error for water enthalpy at T={T_K}K, P={P_Pa}Pa: {e}")
            return 4180 * (T_K - 273.15)  # Fallback to liquid water approximation
    
    def get_water_cp(self, T_K: float, P_Pa: float, phase: Optional[str] = None) -> float:
        """
        Get water specific heat at given conditions.
        
        Args:
            T_K: Temperature in Kelvin
            P_Pa: Pressure in Pascal
            phase: 'liquid', 'vapor', or None (auto-detect)
            
        Returns:
            Specific heat in J/kg·K
        """
        try:
            if phase == 'liquid':
                # For liquid water, use quality = 0
                return CP.PropsSI('C', 'T', T_K, 'P', P_Pa, 'Q', 0, 'Water')
            elif phase == 'vapor':
                # For vapor, use quality = 1
                return CP.PropsSI('C', 'T', T_K, 'P', P_Pa, 'Q', 1, 'Water')
            else:
                # Auto-detect phase
                return CP.PropsSI('C', 'T', T_K, 'P', P_Pa, 'Water')
        except ValueError as e:
            warnings.warn(f"CoolProp error for water cp at T={T_K}K, P={P_Pa}Pa: {e}")
            return 4180  # Fallback to liquid water approximation
    
    def get_water_saturation_temp(self, P_Pa: float) -> float:
        """
        Get water saturation temperature at given pressure.
        
        Args:
            P_Pa: Pressure in Pascal
            
        Returns:
            Saturation temperature in Kelvin
        """
        try:
            # Correct CoolProp API call for saturation temperature
            return CP.PropsSI('T', 'P', P_Pa, 'Q', 1.0, 'Water')
        except ValueError as e:
            warnings.warn(f"CoolProp error for saturation temperature at P={P_Pa}Pa: {e}")
            return 373.15  # Default to 100°C
    
    def get_water_saturation_pressure(self, T_K: float) -> float:
        """
        Get water saturation pressure at given temperature.
        
        Args:
            T_K: Temperature in Kelvin
            
        Returns:
            Saturation pressure in Pascal
        """
        try:
            # Correct CoolProp API call for saturation pressure
            return CP.PropsSI('P', 'T', T_K, 'Q', 1.0, 'Water')
        except ValueError as e:
            warnings.warn(f"CoolProp error for saturation pressure at T={T_K}K: {e}")
            return 101325  # Default to 1 atm
    
    def get_steam_quality(self, T_K: float, P_Pa: float, h_J_kg: float) -> float:
        """
        Calculate steam quality from enthalpy.
        
        Args:
            T_K: Temperature in Kelvin
            P_Pa: Pressure in Pascal
            h_J_kg: Specific enthalpy in J/kg
            
        Returns:
            Steam quality (0-1)
        """
        return self.get_property('Water', 'Q', 'H', h_J_kg, 'T', T_K, 'P', P_Pa)
    
    def get_air_cp(self, T_K: float, P_Pa: float = 101325) -> float:
        """
        Get air specific heat at given conditions.
        
        Args:
            T_K: Temperature in Kelvin
            P_Pa: Pressure in Pascal
            
        Returns:
            Specific heat in J/kg·K
        """
        return self.get_property('Air', 'C', T_K, P_Pa)
    
    def get_air_density(self, T_K: float, P_Pa: float = 101325) -> float:
        """
        Get air density at given conditions.
        
        Args:
            T_K: Temperature in Kelvin
            P_Pa: Pressure in Pascal
            
        Returns:
            Density in kg/m³
        """
        return self.get_property('Air', 'D', T_K, P_Pa)
    
    def get_mixture_cp(self, composition: Dict[str, float], T_K: float, P_Pa: float) -> float:
        """
        Calculate mixture specific heat using mixing rules.
        
        Args:
            composition: Dictionary of component fractions
            T_K: Temperature in Kelvin
            P_Pa: Pressure in Pascal
            
        Returns:
            Mixture specific heat in J/kg·K
        """
        mixture_cp = 0.0
        
        for component, fraction in composition.items():
            if component == 'water':
                cp = self.get_water_cp(T_K, P_Pa)
            elif component == 'air':
                cp = self.get_air_cp(T_K, P_Pa)
            else:
                # For other components, use estimated values
                cp = self._estimate_component_cp(component, T_K)
            
            mixture_cp += fraction * cp
        
        return mixture_cp
    
    def _estimate_component_cp(self, component: str, T_K: float) -> float:
        """
        Estimate specific heat for components not in CoolProp database.
        
        Args:
            component: Component name
            T_K: Temperature in Kelvin
            
        Returns:
            Estimated specific heat in J/kg·K
        """
        # Simplified correlations for common biomass components
        cp_estimates = {
            'glucan': 1500 + 0.5 * (T_K - 298.15),
            'xylan': 1600 + 0.5 * (T_K - 298.15),
            'lignin': 1200 + 0.3 * (T_K - 298.15),
            'protein': 2000 + 0.6 * (T_K - 298.15),
            'ash': 800 + 0.2 * (T_K - 298.15),
            'moisture': 4180,  # Water
            'extractives': 1800 + 0.4 * (T_K - 298.15)
        }
        
        return cp_estimates.get(component.lower(), 1500.0)
    
    def get_steam_properties_simple(self, T_K: float, P_Pa: float) -> Dict[str, float]:
        """
        Get steam properties using simplified correlations (fallback method).
        
        Args:
            T_K: Temperature in Kelvin
            P_Pa: Pressure in Pascal
            
        Returns:
            Dictionary with steam properties
        """
        # Simplified correlations for steam properties
        properties = {}
        
        # Enthalpy (kJ/kg) - simplified correlation
        if T_K > 373.15:  # Superheated steam
            properties['enthalpy_kJ_kg'] = 2675 + 2.0 * (T_K - 373.15)
        else:  # Saturated steam
            properties['enthalpy_kJ_kg'] = 2675
        
        # Specific heat (J/kg·K)
        properties['cp_J_kg_K'] = 2010 + 0.5 * (T_K - 373.15) / 100
        
        # Density (kg/m³) - simplified
        properties['density_kg_m3'] = 0.6 * (P_Pa / 101325) ** 0.5
        
        return properties