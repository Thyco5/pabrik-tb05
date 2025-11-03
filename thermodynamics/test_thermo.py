"""
Test script for thermodynamic properties using CoolProp.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from thermodynamics.thermo_properties import ThermoProperties
from thermodynamics.energy_balance import EnergyBalance

def test_thermo_properties():
    """Test thermodynamic properties calculations."""
    thermo = ThermoProperties()
    
    # Test water properties
    print("Water Properties at 100°C, 1 atm:")
    T = 373.15  # 100°C
    P = 101325  # 1 atm
    
    h = thermo.get_water_enthalpy(T, P)
    cp = thermo.get_water_cp(T, P)
    
    print(f"  Enthalpy: {h/1000:.2f} kJ/kg")
    print(f"  Specific Heat: {cp:.2f} J/kg·K")
    
    # Test saturation properties
    print("\nSaturation Properties:")
    try:
        T_sat = thermo.get_water_saturation_temp(101325)
        print(f"  Saturation Temp at 1 atm: {T_sat:.2f} K ({T_sat-273.15:.2f}°C)")
    except Exception as e:
        print(f"  Error getting saturation temp: {e}")
    
    try:
        P_sat = thermo.get_water_saturation_pressure(373.15)
        print(f"  Saturation Pressure at 100°C: {P_sat:.2f} Pa ({P_sat/101325:.2f} atm)")
    except Exception as e:
        print(f"  Error getting saturation pressure: {e}")
    
    # Test air properties
    print("\nAir Properties at 25°C, 1 atm:")
    T_air = 298.15  # 25°C
    P_air = 101325  # 1 atm
    
    cp_air = thermo.get_air_cp(T_air, P_air)
    density_air = thermo.get_air_density(T_air, P_air)
    
    print(f"  Specific Heat: {cp_air:.2f} J/kg·K")
    print(f"  Density: {density_air:.2f} kg/m³")
    
    # Test mixture properties
    print("\nMixture Properties (Corn Stover at 25°C):")
    composition = {
        'glucan': 0.3619,
        'xylan': 0.2005,
        'lignin': 0.1794,
        'protein': 0.0540,
        'ash': 0.0675,
        'moisture': 0.1000,
        'acetyl_groups': 0.0270,
        'extractives': 0.0097
    }
    
    cp_mixture = thermo.get_mixture_cp(composition, T_air, P_air)
    print(f"  Mixture Specific Heat: {cp_mixture:.2f} J/kg·K")

def test_energy_balance():
    """Test energy balance calculations."""
    print("\n" + "="*50)
    print("ENERGY BALANCE TESTS")
    print("="*50)
    
    energy_calc = EnergyBalance()
    
    # Test heating duty
    print("\nHeating 1000 kg/hr water from 25°C to 100°C:")
    from process_blocks.stream import Stream
    
    test_stream = Stream(
        stream_id="test",
        location="test",
        mass_flow_kg_s=1000/3600,  # 1000 kg/hr
        temperature_K=298.15,  # 25°C
        pressure_Pa=101325,
        composition={'moisture': 1.0},
        phase="liquid"
    )
    
    heating_duty = energy_calc.calculate_heating_duty(test_stream, 373.15)  # 100°C
    print(f"  Heating Duty: {heating_duty/1000:.2f} kW")
    
    # Test steam requirement
    print("\nSteam required for 100 kW heating:")
    steam_T = 423.15  # 150°C steam
    steam_P = 476000  # ~4.7 bar
    
    try:
        steam_flow, cond_temp = energy_calc.calculate_steam_duty(100000, steam_T, steam_P)
        print(f"  Steam Flow: {steam_flow*3600:.2f} kg/hr")
        print(f"  Condensate Temperature: {cond_temp-273.15:.2f}°C")
    except Exception as e:
        print(f"  Error calculating steam requirement: {e}")
    
    # Test steam properties - simplified version
    print("\nSteam Properties at 150°C, 4.7 bar:")
    try:
        # Try a simpler approach
        h_steam = energy_calc.thermo.get_water_enthalpy(steam_T, steam_P, 'vapor')
        print(f"  Enthalpy: {h_steam/1000:.2f} kJ/kg")
    except Exception as e:
        print(f"  Error getting steam enthalpy: {e}")
        # Use fallback calculation
        h_steam_fallback = 2500 + 2.0 * (steam_T - 373.15)  # Simplified correlation
        print(f"  Enthalpy (fallback): {h_steam_fallback/1000:.2f} kJ/kg")
    
    try:
        cp_steam = energy_calc.thermo.get_water_cp(steam_T, steam_P, 'vapor')
        print(f"  Specific Heat: {cp_steam:.2f} J/kg·K")
    except Exception as e:
        print(f"  Error getting steam cp: {e}")
        # Use fallback value
        print(f"  Specific Heat (fallback): 2010 J/kg·K")

def test_multiple_libraries():
    """Test multiple thermodynamic libraries."""
    
    libraries = [ThermoLibrary.COOLPROP, ThermoLibrary.IAPWS, ThermoLibrary.CANTERA, ThermoLibrary.THERMOPY]
    
    print("\n" + "="*50)
    print("TESTING MULTIPLE THERMODYNAMIC LIBRARIES")
    print("="*50)
    
    for library in libraries:
        print(f"\nTesting with {library.value}:")
        
        try:
            thermo_manager = ThermoManager(library.value)
            
            # Test steam properties
            h = thermo_manager.get_water_enthalpy(423.15, 761000, 'vapor')
            print(f"  Steam Enthalpy: {h/1000:.2f} kJ/kg")
            
            # Test steam properties
            props = thermo_manager.get_steam_properties(423.15, 761000)
            print(f"  Steam Density: {props.get('density_kg_m3', 0):.2f} kg/m³")
            print(f"  Using thermodynamic library: {thermo_manager.current_library}")
            
        except Exception as e:
            print(f"  Error with {library.value}: {e}")

if __name__ == "__main__":
    print("Testing Thermodynamic Properties with CoolProp")
    print("="*50)
    
    test_thermo_properties()
    test_energy_balance()
    
    print("\n" + "="*50)
    print("All tests completed!")