"""
Robust thermodynamic manager with multiple library fallbacks.
"""

import warnings
from typing import Dict, Optional, Any, Tuple
from enum import Enum
from process_blocks.stream import Stream

class ThermoLibrary(Enum):
    """Available thermodynamic libraries."""
    COOLPROP = "coolprop"
    IAPWS = "iapws"
    CANTERA = "cantera"
    THERMOPY = "thermopy"
    CUSTOM = "custom"

class ThermoManager:
    """Robust thermodynamic manager with multiple library fallbacks."""
    
    def __init__(self, preferred_library: str = ThermoLibrary.COOLPROP):
        """
        Initialize the thermodynamic manager.
        
        Args:
            preferred_library: Preferred library to use
        """
        self.preferred_library = preferred_library
        self.library_priority = [
            ThermoLibrary.COOLPROP,
            ThermoLibrary.IAPWS,
            ThermoLibrary.CANTERA,
            ThermoLibrary.THERMOPY,
            ThermoLibrary.CUSTOM
        ]
        
        # Test library availability
        self.available_libraries = self._test_library_availability()
        
        # Set current library
        self.current_library = self._select_best_available_library()
    
    def _test_library_availability(self) -> Dict[str, bool]:
        """Test which thermodynamic libraries are available."""
        availability = {}
        
        # Test CoolProp
        try:
            import CoolProp.CoolProp as CP
            availability[ThermoLibrary.COOLPROP.value] = True
            print(f"✓ CoolProp available")
        except ImportError:
            availability[ThermoLibrary.COOLPROP.value] = False
            print("✗ CoolProp not available")
        
        # Test iapws
        try:
            import iapws
            availability[ThermoLibrary.IAPWS] = True
            print(f"✓ iapws available")
        except ImportError:
            availability[ThermoLibrary.IAPWS.value] = False
            print("✗ iapws not available")
        
        # Test Cantera
        try:
            from cantera import thermo
            availability[ThermoLibrary.CANTERA.value] = True
            print(f"✓ Cantera available")
        except ImportError:
            availability[ThermoLibrary.CANTERA.value] = False
            print("✗ Cantera not available")
        
        # Test ThermoPy
        try:
            import thermopy
            availability[ThermoLibrary.THERMOPY.value] = True
            print(f"✓ ThermoPy available")
        except ImportError:
            availability[ThermoLibrary.THERMOPY.value] = availability.get(ThermoLibrary.THERMOPY.value, False)
            print("✗ ThermoPy not available")
        
        return availability
    
    def _select_best_available_library(self) -> str:
        """Select the best available library based on priority."""
        for library in self.library_priority:
            if self.available_libraries.get(library.value, False):
                print(f"Using {library.value} as thermodynamic library")
                return library.value
        
        print("No thermodynamic libraries available. Using custom correlations.")
        return ThermoLibrary.CUSTOM.value
    
    def get_water_enthalpy(self, T_K: float, P_Pa: float, phase: Optional[str] = None) -> float:
        """
        Get water enthalpy using the best available method.
        
        Args:
            T_K: Temperature in Kelvin
            P_Pa: Pressure in Pascal
            phase: 'liquid', 'vapor', or None (auto-detect)
            
        Returns:
            Enthalpy in J/kg
        """
        method_used = f"{self.current_library} (fallback)"
        
        try:
            if self.current_library == ThermoLibrary.COOLPROP:
                return self._get_water_enthalpy_coolprop(T_K, P_Pa, phase)
            
            elif self.current_library == ThermoLibrary.IAPWS:
                return self._get_water_enthalpy_iapws(T_K, P_Pa, phase)
            
            elif self.current_library == ThermoLibrary.CANTERA:
                return self._get_water_enthalpy_cantera(T_K, P_Pa, phase)
            
            elif self.current_library == ThermoLibrary.THERMOPY:
                return self._get_water_enthalpy_thermopy(T_K, P_Pa, phase)
            
            else:  # Custom
                return self._get_water_enthalpy_custom(T_K, P_Pa, phase)
                
        except Exception as e:
            warnings.warn(f"Error with {method_used}: {e}")
            return self._get_water_enthalpy_custom(T_K, P_Pa, phase)
    
    def _get_water_enthalpy_coolprop(self, T_K: float, P_Pa: float, phase: Optional[str] = None) -> float:
        """Get water enthalpy using CoolProp."""
        import CoolProp.CoolProp as CP
        
        if phase == 'liquid':
            return CP.PropsSI('H', 'T', T_K, 'P', P_Pa, 'Q', 0, 'Water')
        elif phase == 'vapor':
            return CP.PropsSI('H', 'T', T_K, 'P', P_Pa, 'Q', 1, 'Water')
        else:
            return CP.PropsSI('H', 'T', T_K, 'P', P_Pa, 'Water')
    
    def _get_water_enthalpy_iapws(self, T_K: float, P_Pa: float, phase: Optional[str] = None) -> float:
        """Get water enthalpy using iapws."""
        import iapws
        
        if phase == 'liquid':
            return iapws.iapws97(T=T_K, P=P_Pa)
        elif phase == 'vapor':
            return iapws.iapws97(T=T_K, P=P_Pa)
        else:
            return iapws.iapws97(T=T_K, P=P_Pa)
    
    def _get_water_enthalpy_cantera(self, T_K: float, P_Pa: float, phase: Optional[str] = None) -> float:
        """Get water enthalpy using Cantera."""
        from cantera import thermo
        
        water = thermo('Water', T=T_K, P=P_Pa)
        return water.h
    
    def _get_water_enthalpy_thermopy(self, T_K: float, P_Pa: float, phase: Optional[str] = None) -> float:
        """Get water enthalpy using ThermoPy."""
        import thermopy
        
        water = thermopy.thermo.Phase('water', T=T_K, P=P_Pa)
        return water.h
    
    def _get_water_enthalpy_custom(self, T_K: float, P_Pa: float, phase: Optional[str] = None) -> float:
        """Get water enthalpy using custom correlations."""
        # Simplified correlations for water enthalpy
        if phase == 'liquid':
            return 4180 * (T_K - 273.15)  # J/kg
        elif phase == 'vapor':
            # Saturated steam at 100°C
            if T_K <= 373.15:
                return 2675000  # J/kg
            else:
                # Superheated steam
                return 2675000 + 2010 * (T_K - 373.15)  # J/kg
        else:
            return 4180 * (T_K - 273.15)  # J/kg
    
    def get_steam_properties(self, T_K: float, P_Pa: float) -> Dict[str, float]:
        """Get steam properties using the best available method."""
        method_used = f"{self.current_library} (fallback)"
        
        try:
            if self.current_library == ThermoLibrary.COOLPROP:
                return self._get_steam_properties_coolprop(T_K, P_Pa)
            
            elif self.current_library == ThermoLibrary.IAPWS:
                return self._get_steam_properties_iapws(T_K, P_Pa)
            
            elif self.current_library == ThermoLibrary.CANTERA:
                return self._get_steam_properties_cantera(T_K, P_Pa)
            
            elif self.current_library == ThermoLibrary.THERMOPY:
                return self._get_steam_properties_thermopy(T_K, P_Pa)
            
            else:  # Custom
                return self._get_steam_properties_custom(T_K, P_Pa)
                
        except Exception as e:
            warnings.warn(f"Error with {method_used}: {e}")
            return self._get_steam_properties_custom(T_K, P_Pa)
    
    def _get_steam_properties_coolprop(self, T_K: float, P_Pa: float) -> Dict[str, float]:
        """Get steam properties using CoolProp."""
        import CoolProp.CoolProp as CP
        
        properties = {}
        
        # Get various properties
        properties['enthalpy_kJ_kg'] = CP.PropsSI('H', 'T', T_K, 'P', P_Pa, 'Q', 1.0, 'Water') / 1000
        properties['cp_J_kg_K'] = CP.PropsSI('C', 'T', T_K, 'P', P_Pa, 'Q', 1.0, 'Water')
        properties['density_kg_m3'] = CP.PropsSI('D', 'T', T_K, 'P', P_Pa, 'Q', 1.0, 'Water')
        properties['viscosity_cP'] = CP.PropsSI('V', 'T', T_K, 'P', P_Pa, 'Q', 1.0, 'Water')
        properties['thermal_conductivity'] = CP.PropsSI('L', 'T', T_K, 'P', P_Pa, 'Q', 1.0, 'Water')
        
        return properties
    
    def _get_steam_properties_iapws(self, T_K: float, P_Pa: float) -> Dict[str, float]:
        """Get steam properties using iapws."""
        import iapws
        
        properties = {}
        
        # Get steam properties
        steam = iapws.iapws97(T=T_K, P=P_Pa)
        properties['enthalpy_kJ_kg'] = steam.h
        properties['cp_J_kg_K'] = steam.cp
        properties['density_kg_m3'] = steam.rho
        properties['viscosity_cP'] = steam.mu
        properties['thermal_conductivity'] = steam.k
        
        return properties
    
    def _get_steam_properties_cantera(self, T_K: float, P_Pa: float) -> Dict[str, float]:
        """Get steam properties using Cantera."""
        from cantera import thermo
        
        properties = {}
        
        # Get steam properties
        steam = thermo.thermo.Phase('water', T=T_K, P=P_Pa)
        properties['enthalpy_kJ_kg'] = steam.h
        properties['cp_J_kg_K'] = steam.cp
        properties['density_kg_m3'] = steam.rho
        
        return properties
    
    def _get_steam_properties_thermopy(self, T_K: float, P_Pa: float) -> Dict[str, float]:
        """Get steam properties using ThermoPy."""
        import thermopy
        
        properties = {}
        
        # Get steam properties
        steam = thermopy.thermo.Phase('water', T=T_K, P=P_Pa)
        properties['enthalpy_kJ_kg'] = steam.h
        properties['cp_J_kg_K'] = steam.cp
        properties['density_kg_m3'] = steam.rho
        
        return properties
    
    def _get_steam_properties_custom(self, T_K: float, P_Pa: float) -> Dict[str, float]:
        """Get steam properties using custom correlations."""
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