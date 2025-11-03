"""
Energy balance calculations for plant simulation.
"""

import warnings
from typing import Dict, Optional, Tuple
from .thermo_manager import ThermoManager, ThermoLibrary
from process_blocks.stream import Stream

class EnergyBalance:
    """Class for performing energy balance calculations."""
    
    def __init__(self, preferred_library: str = ThermoLibrary.COOLPROP):
        """Initialize the energy balance calculator."""
        self.thermo = ThermoManager(preferred_library)
    
    def calculate_heating_duty(self, stream: Stream, T_out_K: float) -> float:
        """
        Calculate heating duty to raise stream temperature.
        
        Args:
            stream: Input stream
            T_out_K: Target outlet temperature in Kelvin
            
        Returns:
            Heating duty in Watts
        """
        if T_out_K <= stream.temperature_K:
            return 0.0
        
        # Get average specific heat
        cp_avg = self._get_stream_cp(stream, stream.temperature_K, T_out_K)
        
        # Calculate heating duty
        Q_W = stream.mass_flow_kg_s * cp_avg * (T_out_K - stream.temperature_K)
        
        return Q_W
    
    def calculate_cooling_duty(self, stream: Stream, T_out_K: float) -> float:
        """
        Calculate cooling duty to lower stream temperature.
        
        Args:
            stream: Input stream
            T_out_K: Target outlet temperature in Kelvin
            
        Returns:
            Cooling duty in Watts (positive value)
        """
        if T_out_K >= stream.temperature_K:
            return 0.0
        
        # Get average specific heat
        cp_avg = self._get_stream_cp(stream, T_out_K, stream.temperature_K)
        
        # Calculate cooling duty
        Q_W = stream.mass_flow_kg_s * cp_avg * (stream.temperature_K - T_out_K)
        
        return Q_W
    
    def calculate_steam_duty(self, Q_W: float, steam_T_K: float, steam_Pa: float, 
                          condensate_T_K: Optional[float] = None) -> Tuple[float, float]:
        """
        Calculate steam required for given heating duty.
        
        Args:
            Q_W: Heating duty in Watts
            steam_T_K: Steam temperature in Kelvin
            steam_Pa: Steam pressure in Pascal
            condensate_T_K: Condensate temperature in Kelvin
            
        Returns:
            Tuple of (steam_flow_kg_s, condensate_temp_K)
        """
        try:
            # Get steam enthalpy using the best available method
            h_steam = self.thermo.get_water_enthalpy(steam_T_K, steam_Pa, 'vapor')
            
            # Get condensate enthalpy
            if condensate_T_K is None:
                condensate_T_K = self.thermo.get_water_saturation_temp(steam_Pa)
            h_condensate = self.thermo.get_water_enthalpy(condensate_T_K, steam_Pa, 'liquid')
            
            # Calculate steam flow
            if h_steam > h_condensate:
                steam_flow_kg_s = Q_W / (h_steam - h_condensate)
            else:
                warnings.warn(f"Steam enthalpy ({h_steam/1000:.2f} kJ/kg) is not higher than condensate enthalpy ({h_condensate/1000:.2f} kJ/kg)")
                steam_flow_kg_s = Q_W / 1000000  # Fallback to 1 kJ/kg difference
            
            return steam_flow_kg_s, condensate_T_K
            
        except Exception as e:
            warnings.warn(f"Error calculating steam duty with {self.thermo.current_library}: {e}. Using fallback method.")
            
            # Ultimate fallback
            steam_flow_kg_s = Q_W / 2000000  # 2 MJ/kg latent heat
            condensate_T_K = 298.15  # 25°C
            
            return steam_flow_kg_s, condensate_T_K
            
        except Exception as e:
            warnings.warn(f"Error calculating steam duty with CoolProp: {e}. Using fallback method.")
            
            # Use the simplified method directly instead of through self.thermo
            try:
                # Import ThermoProperties directly
                from thermodynamics.thermo_properties import ThermoProperties
                thermo_fallback = ThermoProperties()
                
                # Get steam properties using the fallback method
                steam_props = thermo_fallback.get_steam_properties_simple(steam_T_K, steam_Pa)
                h_steam = steam_props['enthalpy_kJ_kg'] * 1000  # Convert to J/kg
                
                # Condensate enthalpy (liquid water at saturation)
                if condensate_T_K is None:
                    condensate_T_K = self.thermo.get_water_saturation_temp(steam_Pa)
                h_condensate = 4180 * (condensate_T_K - 273.15)  # J/kg
                
                # Calculate steam flow
                if h_steam > h_condensate:
                    steam_flow_kg_s = Q_W / (h_steam - h_condensate)
                else:
                    steam_flow_kg_s = Q_W / 2000000  # Fallback to 2 MJ/kg latent heat
                
                return steam_flow_kg_s, condensate_T_K
                
            except Exception as e2:
                warnings.warn(f"Error in fallback method: {e2}. Using simplified calculation.")
                # Ultimate fallback
                steam_flow_kg_s = Q_W / 2000000  # 2 MJ/kg latent heat
                condensate_T_K = 298.15  # 25°C
                
                return steam_flow_kg_s, condensate_T_K
    
    def calculate_stream_enthalpy(self, stream: Stream) -> float:
        """
        Calculate stream enthalpy relative to reference state.
        
        Args:
            stream: Input stream
            
        Returns:
            Stream enthalpy in J/kg
        """
        h_stream = 0.0
        T_ref = 298.15  # Reference temperature (25°C)
        
        for component, fraction in stream.composition.items():
            if component == 'moisture':
                # Use water properties
                h_component = self.thermo.get_water_enthalpy(stream.temperature_K, stream.pressure_Pa)
                h_ref = self.thermo.get_water_enthalpy(T_ref, stream.pressure_Pa)
            else:
                # Use estimated enthalpy
                h_component = self._estimate_component_enthalpy(component, stream.temperature_K)
                h_ref = self._estimate_component_enthalpy(component, T_ref)
            
            h_stream += fraction * (h_component - h_ref)
        
        return h_stream
    
    def _get_stream_cp(self, stream: Stream, T1_K: float, T2_K: float) -> float:
        """
        Get average specific heat for temperature range.
        
        Args:
            stream: Input stream
            T1_K: Temperature 1 in Kelvin
            T2_K: Temperature 2 in Kelvin
            
        Returns:
            Average specific heat in J/kg·K
        """
        T_avg = (T1_K + T2_K) / 2
        return self.thermo.get_mixture_cp(stream.composition, T_avg, stream.pressure_Pa)
    
    def _estimate_component_enthalpy(self, component: str, T_K: float) -> float:
        """
        Estimate component enthalpy relative to reference state.
        
        Args:
            component: Component name
            T_K: Temperature in Kelvin
            
        Returns:
            Estimated enthalpy in J/kg
        """
        T_ref = 298.15  # Reference temperature (25°C)
        
        # Simplified enthalpy correlations
        if component == 'moisture':
            return self.thermo.get_water_enthalpy(T_K, stream.pressure_Pa) - self.thermo.get_water_enthalpy(T_ref, stream.pressure_Pa)
        else:
            # Use estimated cp for other components
            cp = self.thermo._estimate_component_cp(component, T_K)
            return cp * (T_K - T_ref)