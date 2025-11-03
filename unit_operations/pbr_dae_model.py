# unit_operations/pbr_dae_model.py

"""
D-Allulose Epimerase Packed Bed Reactor Model

This module implements the kinetic model for fructose epimerization to allulose
in a packed bed reactor with immobilized D-allulose 3-epimerase enzyme.

References:
- Levenspiel, O. (1999). "Chemical Reaction Engineering" (3rd ed.). Wiley.
- Froment, G. F., et al. (2011). "Chemical Reactor Analysis and Design" (3rd ed.). Wiley.
- Shuler, M. L., & Kargi, F. (2002). "Bioprocess Engineering: Basic Concepts" (2nd ed.). Prentice Hall.
- Cui, J., Li, Y., & Yan, M. (2025). "Thermostable D-Allulose 3-Epimerase for Long-Term 
  Food-Compatible Continuous Production Systems." Preprints.org.
- Capstone Design Team. (2025). "Derivation of Effective Kinetic Parameters for 
  Immobilized TcDAEase for Process Simulation."
"""

from dataclasses import dataclass, field
from typing import Dict, Any, List, Tuple, Optional
import numpy as np
import math
import warnings
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
from process_blocks.stream import Stream
from unit_operations.pbr_base_model import (
    BasePBRConfig, calculate_pressure_drop, calculate_reactor_dimensions,
    plot_pbr_results
)
from unit_operations.mechanical_design import design_mechanical_components, VesselDimensions

@dataclass
class DAEPBRConfig(BasePBRConfig):
    """Configuration parameters for D-Allulose Epimerase Packed Bed Reactor."""
    # Override base class defaults where needed
    operating_temperature_K: float = 333.15  # 60°C
    operating_pressure_Pa: float = 101325.0
    particle_diameter_m: float = 0.00075  # 0.75 mm from Cui et al.
    catalyst_bulk_density_kg_m3: float = 700.0  # From Cui et al.
    bed_porosity: float = 0.4
    L_D_ratio: float = 15.0  # 30 cm height, 2 cm diameter from Cui et al.
    target_conversion: float = 0.30  # 30% conversion (equilibrium)
    
    # Kinetic parameters for DAE (D-Allulose Epimerase)
    # These are already effective parameters that account for mass transfer limitations
    # and time-averaged deactivation over the campaign lifetime
    k_effective_kmol_m3_s: float = 0.00899  # From team derivation report
    K1_kmol_m3: float = 0.2609  # From team derivation report
    
    # Campaign parameters
    campaign_length_days: float = 150.0  # From team derivation report


def dae_reaction_rate(fructose_conc: float, k: float, K1: float) -> float:
    """
    Calculate the rate of fructose epimerization to allulose using effective Michaelis-Menten kinetics.
    
    Note: This uses the effective parameters that already account for mass transfer limitations
    and time-averaged deactivation over the campaign lifetime.
    
    Args:
        fructose_conc: Fructose concentration in kmol/m³
        k: Effective rate constant in kmol/(m³·s)
        K1: Effective Michaelis constant in kmol/m³
        
    Returns:
        Net reaction rate in kmol/(m³·s)
        
    References:
    - Capstone Design Team. (2025). "Derivation of Effective Kinetic Parameters for 
      Immobilized TcDAEase for Process Simulation."
    """
    # Michaelis-Menten kinetics with effective parameters
    # v = k * [S] / (K1 + [S])
    return k * fructose_conc / (K1 + fructose_conc)


def dae_ode_system(W: float, y: np.ndarray, config: DAEPBRConfig, 
                 F_A0: float, C_A0: float) -> np.ndarray:
    """
    Define the ODE system for the D-Allulose Epimerase packed bed reactor.
    
    Args:
        W: Catalyst weight in kg
        y: State vector [X_dae] where X_dae is fructose conversion
        config: DAE PBR configuration
        F_A0: Inlet molar flow rate of fructose in mol/s
        C_A0: Inlet molar concentration of fructose in mol/m³
        
    Returns:
        Derivatives [dX_dae/dW]
        
    References:
    - Froment, G. F., et al. (2011). "Chemical Reactor Analysis and Design" (3rd ed.). Wiley.
    """
    # Unpack state variables
    X_dae = y[0]
    
    # Calculate concentrations based on conversions
    # Using the provided inlet concentration
    C_fructose = C_A0 * (1 - X_dae)  # Fructose concentration in mol/m³
    
    # Convert to kmol/m³ for consistency with kinetic parameters
    C_fructose_kmol_m3 = C_fructose / 1000.0
    
    # Calculate reaction rate using effective parameters
    # Note: No need to calculate effectiveness factor or activity factor
    # as they are already incorporated into the effective parameters
    r_dae = dae_reaction_rate(
        C_fructose_kmol_m3, config.k_effective_kmol_m3_s, config.K1_kmol_m3
    )
    
    # Calculate derivative
    # dX/dW = -r_A / F_A0
    # Convert F_A0 to kmol/s for consistency
    dX_dae_dW = r_dae / (F_A0 / 1000.0)
    
    return np.array([dX_dae_dW])


def target_conversion_event(W: float, y: np.ndarray, config: DAEPBRConfig, 
                          F_A0: float, C_A0: float) -> float:
    """
    Event function to stop integration when target conversion is reached.
    
    Args:
        W: Catalyst weight in kg
        y: State vector [X_dae]
        config: DAE PBR configuration
        F_A0: Inlet molar flow rate of fructose in mol/s
        C_A0: Inlet molar concentration of fructose in mol/m³
        
    Returns:
        Difference between current conversion and target conversion
    """
    return y[0] - config.target_conversion


# Set event to terminate when target conversion is reached
target_conversion_event.terminal = True
target_conversion_event.direction = 1  # Only trigger when increasing


def simulate_dae_pbr(stream: Stream, config: DAEPBRConfig) -> Dict[str, Any]:
    """
    Simulate a D-Allulose Epimerase packed bed reactor.
    Uses a root-finding approach to achieve the target conversion.

    Args:
        stream: Input stream
        config: DAE PBR configuration

    Returns:
        Dictionary with simulation results

    References:
    - Froment, G. F., et al. (2011). "Chemical Reactor Analysis and Design" (3rd ed.). Wiley.
    - Levenspiel, O. (1999). "Chemical Reaction Engineering" (3rd ed.). Wiley.
    - Cui, J., Li, Y., & Yan, M. (2025). "Thermostable D-Allulose 3-Epimerase for Long-Term
      Food-Compatible Continuous Production Systems." Preprints.org.
    """
    from scipy.optimize import brentq # Import root finder

    # Initialize warnings list
    warnings_list = []

    try:
        # Calculate inlet molar flow rate of fructose
        # Assuming the stream composition includes fructose mass fraction
        fructose_mass_fraction = stream.composition.get('fructose', 0.0)
        fructose_molar_mass = 180.16  # g/mol

        # Convert mass flow to molar flow
        fructose_mass_flow = stream.mass_flow_kg_s * fructose_mass_fraction  # kg/s
        F_A0 = fructose_mass_flow / (fructose_molar_mass / 1000.0)  # mol/s

        if F_A0 <= 0:
            warnings_list.append("No fructose in input stream")
            raise ValueError("No fructose in input stream")

        # Calculate fluid properties (assuming water-like)
        from physical_properties.physical_properties import get_water_viscosity, get_water_density
        density = get_water_density(config.operating_temperature_K)  # kg/m³

        # Calculate volumetric flow rate
        volumetric_flow_rate = stream.mass_flow_kg_s / density  # m³/s

        # Calculate inlet molar concentration (corrected for liquid)
        C_A0 = F_A0 / volumetric_flow_rate  # mol/m³

        # Initial conditions
        y0 = np.array([0.0])  # [X_dae] initially zero

        # Set up the ODE solver
        solver_method = config.solver_method
        if solver_method not in ['BDF', 'LSODA', 'RK45']:
            warnings_list.append(f"Unknown solver method {solver_method}, using RK45")
            solver_method = 'RK45'

        # --- NEW: Root finding logic ---
        def conversion_error(catalyst_weight_guess):
            """Function to find the error between achieved and target conversion."""
            # Define the ODE system for this specific guess
            def ode_sys(W, y):
                # Unpack state variables
                X_dae = y[0]

                # Calculate concentrations based on conversions
                C_fructose = C_A0 * (1 - X_dae)  # Fructose concentration in mol/m³

                # Convert to kmol/m³ for consistency with kinetic parameters
                C_fructose_kmol_m3 = C_fructose / 1000.0

                # Calculate reaction rate using effective parameters
                r_allulose_formation = dae_reaction_rate(
                    C_fructose_kmol_m3, config.k_effective_kmol_m3_s, config.K1_kmol_m3
                )

                # Calculate derivative
                # dX/dW = r_net_product / F_A0_reactant
                # F_A0 is in mol/s, r_allulose_formation is in kmol/(m³*s) * m³/kg_cat = kmol/kg_cat/s
                # F_A0 / 1000 is mol/s / 1000 = kmol/s
                # So, dX_dae_dW = r_allulose_formation / (F_A0 / 1000.0)
                # This is the CORRECT SIGN: conversion of reactant increases as product forms.
                dX_dae_dW = r_allulose_formation / (F_A0 / 1000.0)
                return np.array([dX_dae_dW])

            # Solve the ODE system up to the guessed catalyst weight
            sol = solve_ivp(
                ode_sys,
                [0, catalyst_weight_guess],  # Integrate from 0 to the guess
                y0,
                method=solver_method,
                # rtol=config.solver_rtol, # Use relaxed tolerances if needed later
                # atol=config.solver_atol,
                rtol=1e-4, # Try relaxed tolerances for root finding
                atol=1e-6,
                # dense_output=True # Not strictly needed here
            )

            if not sol.success:
                # If the solver fails for this guess, return a large positive error
                # This might happen if the guess is too small and the system is stiff
                # or if the ODE is inherently unstable.
                # Let's try returning +1.0 for failure, assuming failure implies high conversion error,
                # or if it fails for a tiny W, return negative error (assuming no conversion).
                if catalyst_weight_guess <= 0.0001:
                    return -config.target_conversion # Error is negative (0 - target)
                return 1.0 # Assume failure implies high conversion error, return positive error

            # Get the final conversion from the solved trajectory
            final_conversion = sol.y[0][-1] # Get last value of X_dae
            # Calculate the error relative to the target
            error = final_conversion - config.target_conversion
            return error

        # Use a root finder to get the weight that achieves the target conversion
        # Need sensible bounds for brentq. W_min should be very small, W_max should be large enough.
        W_min = 0.0001 # Start very small
        W_max = 100000.0 # Upper bound

        # Check if target is potentially unreachable by seeing if max possible conversion is below target
        # Run solver with a very large W guess to see max achievable conversion
        error_at_max_W = conversion_error(W_max)
        if error_at_max_W < 0: # Even with huge W, conversion < target
            # Target conversion is unreachable
            warnings_list.append(f"Target conversion {config.target_conversion} is unreachable. Max achievable is ~{error_at_max_W + config.target_conversion:.4f}")
            # Use fallback or return max possible conversion
            # Let's use fallback for now
            raise RuntimeError(f"Target conversion {config.target_conversion} is unreachable.")

        # Check if even minimal catalyst achieves target
        error_at_min_W = conversion_error(W_min)
        if error_at_min_W > 0: # Even W_min achieves > target
            # The reaction is too fast for the target at these conditions.
            # This means the minimum possible catalyst weight leads to conversion > target_conversion.
            warnings_list.append(f"Target conversion {config.target_conversion} is exceeded even with minimal catalyst ({W_min} kg). Using minimal weight.")
            target_catalyst_weight = W_min
            # Re-run solver to get the final state at W_min
            final_solution = solve_ivp(
                lambda W, y: dae_ode_system(W, y, config, F_A0, C_A0), # Use the original ODE function for final calc if needed, but our internal one is identical
                [0, target_catalyst_weight],
                y0,
                method=solver_method,
                rtol=1e-4,
                atol=1e-6,
                # dense_output=True
            )
            if final_solution.success:
                final_conversion = final_solution.y[0][-1]
            else:
                warnings_list.append(f"Final ODE solve failed for minimal W {target_catalyst_weight}.")
                final_conversion = 0.0 # Fallback
                target_catalyst_weight = 100000.0 # Fallback

        else: # f(W_min) <= 0, f(W_max) > 0, brentq can find the root
            try:
                target_catalyst_weight = brentq(conversion_error, W_min, W_max, xtol=1e-6)
            except ValueError: # Raised if f(W_min) and f(W_max) have the same sign (shouldn't happen now)
                # This means brentq couldn't find a sign change, likely because the target
                # is unreachable or the initial bounds were wrong despite our check.
                warnings_list.append(f"Could not find catalyst weight for target {config.target_conversion}. f(W_min)={error_at_min_W}, f(W_max)={error_at_max_W}")
                raise RuntimeError(f"Could not find catalyst weight for target {config.target_conversion}.")

            # Now that we have the target weight, re-run the ODE solver to get the full profile and final state
            # We need to define the ODE function again for the final solve, using the same logic as inside conversion_error
            def final_ode_sys(W, y):
                X_dae = y[0]
                C_fructose = C_A0 * (1 - X_dae)
                C_fructose_kmol_m3 = C_fructose / 1000.0
                r_allulose_formation = dae_reaction_rate(
                    C_fructose_kmol_m3, config.k_effective_kmol_m3_s, config.K1_kmol_m3
                )
                # CORRECT SIGN: dX_dae_dW = r_allulose_formation / (F_A0 / 1000.0)
                dX_dae_dW = r_allulose_formation / (F_A0 / 1000.0)
                return np.array([dX_dae_dW])

            final_solution = solve_ivp(
                final_ode_sys,
                [0, target_catalyst_weight],
                y0,
                method=solver_method,
                rtol=config.solver_rtol, # Use original tolerances for final calculation
                atol=config.solver_atol,
                dense_output=True # Needed for profiles
            )

            if final_solution.success:
                final_conversion = final_solution.y[0][-1]
                # Calculate profiles using dense_output if needed
                W_points = np.linspace(0, target_catalyst_weight, 100)
                sol_interp = final_solution.sol(W_points)
                conversion_profile = sol_interp[0, :]
            else:
                warnings_list.append(f"Final ODE solve failed for found W {target_catalyst_weight}. Using fallback.")
                # Use fallback values
                target_catalyst_weight = 100000.0
                final_conversion = 0.0
                W_points = [0, target_catalyst_weight]
                conversion_profile = [0, 0.0]

        # --- END NEW: Root finding logic ---

        # --- Calculate remaining outputs using target_catalyst_weight and final_conversion ---
        # Calculate reactor dimensions
        reactor_volume, reactor_diameter, reactor_height = calculate_reactor_dimensions(
            target_catalyst_weight, config.catalyst_bulk_density_kg_m3,
            config.bed_porosity, config.L_D_ratio
        )

        # Calculate pressure drop using Ergun equation
        viscosity = get_water_viscosity(config.operating_temperature_K)  # Pa·s

        # Calculate superficial velocity
        cross_section_area = math.pi * reactor_diameter**2 / 4.0  # m²
        superficial_velocity = volumetric_flow_rate / cross_section_area  # m/s

        # Calculate pressure drop
        pressure_drop = calculate_pressure_drop(
            superficial_velocity, viscosity, density, reactor_height,
            config.particle_diameter_m, config.bed_porosity
        )

        # Calculate LHSV (Liquid Hourly Space Velocity)
        LHSV = volumetric_flow_rate * 3600.0 / reactor_volume  # hr⁻¹

        # Calculate final concentrations
        final_fructose_conc = C_A0 * (1 - final_conversion)
        final_allulose_conc = C_A0 * final_conversion

        # Prepare equipment specifications
        equipment_specs = {
            'reactor_type': 'D-Allulose Epimerase Packed Bed Reactor',
            'catalyst_weight_kg': target_catalyst_weight,
            'reactor_volume_m3': reactor_volume,
            'reactor_diameter_m': reactor_diameter,
            'reactor_height_m': reactor_height,
            'L_D_ratio': config.L_D_ratio,
            'pressure_drop_Pa': pressure_drop,
            'LHSV_hr': LHSV,
            'operating_temperature_K': config.operating_temperature_K,
            'operating_pressure_Pa': config.operating_pressure_Pa,
            'particle_diameter_m': config.particle_diameter_m,
            'bed_porosity': config.bed_porosity,
            'catalyst_bulk_density_kg_m3': config.catalyst_bulk_density_kg_m3,
            'campaign_length_days': config.campaign_length_days,
            'target_conversion': config.target_conversion
        }

        # Prepare performance metrics
        performance_metrics = {
            'fructose_conversion': final_conversion,
            'allulose_yield': final_conversion,  # For 1:1 conversion
            'final_fructose_conc_mol_m3': final_fructose_conc,
            'final_allulose_conc_mol_m3': final_allulose_conc,
            'catalyst_productivity': stream.mass_flow_kg_s * 3600.0 * final_conversion / target_catalyst_weight  # kg product/kg cat/hr
        }

        # Prepare concentration profiles
        # Use W_points and conversion_profile calculated above if final_solution was successful
        if 'W_points' in locals() and 'conversion_profile' in locals():
            concentration_profiles = {
                'catalyst_weight_kg': W_points,
                'conversion': conversion_profile
            }
        else:
            # Fallback if final solve failed
            concentration_profiles = {
                'catalyst_weight_kg': [0, target_catalyst_weight],
                'conversion': [0, final_conversion]
            }

                # Create output stream
        # Update composition based on final conversions
        # For a 1:1 reaction (Fru -> Allu), total *sugar* moles are conserved.
        # Initial sugar moles = F_A0
        # Final moles of Fructose = F_A0 * (1 - final_conversion)
        # Final moles of Allulose = F_A0 * final_conversion
        # Total sugar moles out = F_A0 * (1 - final_conversion) + F_A0 * final_conversion = F_A0 (conserved)
        # Total mass flow is also conserved (assuming liquid, no evaporation/condensation).
        # Water mass flow in = Water mass flow out (calculated from input stream)

        # Calculate molar flows of each sugar component at the outlet
        fructose_molar_flow_out = F_A0 * (1 - final_conversion)
        allulose_molar_flow_out = F_A0 * final_conversion

        # Convert molar flows to mass flows using molar mass (same for Fru/Allu = 180.16 g/mol)
        fructose_mass_flow_out = fructose_molar_flow_out * (fructose_molar_mass / 1000.0)  # kg/s
        allulose_mass_flow_out = allulose_molar_flow_out * (fructose_molar_mass / 1000.0)  # kg/s

        # Calculate the water mass flow out (should be same as input water flow for liquid system)
        input_water_mass_flow = stream.mass_flow_kg_s * stream.composition.get('water', 0.0)
        water_mass_flow_out = input_water_mass_flow

        # Calculate total mass flow out (should be same as input for liquid system)
        # This is already stored in 'total_mass_flow' variable from earlier, but let's be explicit
        total_mass_flow_out = stream.mass_flow_kg_s # This is correct for liquid systems without side reactions

        # Calculate mass fractions for the output stream
        # Ensure no division by zero if total flow is zero (shouldn't happen if stream exists)
        if total_mass_flow_out > 0:
            new_composition = {
                'water': water_mass_flow_out / total_mass_flow_out,
                'fructose': fructose_mass_flow_out / total_mass_flow_out,
                'allulose': allulose_mass_flow_out / total_mass_flow_out
            }
        else:
            # Fallback if somehow mass flow is zero
            new_composition = stream.composition.copy()

        # Add any other components from the input stream that are not sugars or water
        for component, fraction in stream.composition.items():
            if component not in new_composition:
                new_composition[component] = fraction

        output_stream = Stream(
            stream_id="dae_pbr_output",
            location="after_dae_pbr",
            mass_flow_kg_s=total_mass_flow_out, # Use the calculated (or confirmed) mass flow
            temperature_K=config.operating_temperature_K,
            pressure_Pa=config.operating_pressure_Pa - pressure_drop,
            composition=new_composition,
            phase="liquid",
            bulk_density_kg_m3=density,
            particle_size_p80_um=0.0  # Fully dissolved solution
        )

        # Calculate mechanical design
        vessel_dimensions = VesselDimensions(
            diameter_m=reactor_diameter,
            height_m=reactor_height,
            wall_thickness_m=0.025,  # Default 25mm
            top_head_thickness_m=0.030,  # Default 30mm
            bottom_thickness_m=0.035,  # Default 35mm
            operating_weight_kg=reactor_volume * density,  # Approximate
            design_pressure_Pa=config.operating_pressure_Pa * 1.5,  # 1.5x design factor
            material_allowable_stress_Pa=115e6,  # 316L SS
            joint_efficiency=0.85
        )

        mechanical_design = design_mechanical_components(vessel_dimensions)

        return {
            'output_stream': output_stream,
            'equipment_specs': equipment_specs,
            'performance_metrics': performance_metrics,
            'concentration_profiles': concentration_profiles,
            'mechanical_design': mechanical_design,
            'warnings': warnings_list
        }

    except Exception as e:
        # Handle numerical errors or unreachable targets
        warnings.warn(f"DAE PBR simulation failed: {e}. Using fallback model.")

        # Fallback to simple model
        output_stream = Stream(
            stream_id="dae_pbr_output",
            location="after_dae_pbr",
            mass_flow_kg_s=stream.mass_flow_kg_s,
            temperature_K=config.operating_temperature_K,
            pressure_Pa=config.operating_pressure_Pa,
            composition=stream.composition,
            phase=stream.phase,
            bulk_density_kg_m3=stream.bulk_density_kg_m3,
            particle_size_p80_um=stream.particle_size_p80_um
        )

        equipment_specs = {
            'reactor_type': 'D-Allulose Epimerase Packed Bed Reactor',
            'catalyst_weight_kg': 1000.0,  # Default value
            'reactor_volume_m3': 1.0,  # Default value
            'reactor_diameter_m': 1.0,  # Default value
            'reactor_height_m': 4.0,  # Default value
            'L_D_ratio': config.L_D_ratio,
            'pressure_drop_Pa': 10000.0,  # Default value
            'LHSV_hr': 1.0,  # Default value
            'operating_temperature_K': config.operating_temperature_K,
            'operating_pressure_Pa': config.operating_pressure_Pa,
            'particle_diameter_m': config.particle_diameter_m,
            'bed_porosity': config.bed_porosity,
            'catalyst_bulk_density_kg_m3': config.catalyst_bulk_density_kg_m3,
            'campaign_length_days': config.campaign_length_days,
            'target_conversion': config.target_conversion,
            'error': str(e)
        }

        performance_metrics = {
            'fructose_conversion': 0.3,  # Default 30% conversion
            'allulose_yield': 0.3,  # Default 30% yield
            'final_fructose_conc_mol_m3': 0.1,
            'final_allulose_conc_mol_m3': 0.05,
            'catalyst_productivity': 0.1,
            'error': str(e)
        }

        concentration_profiles = {
            'catalyst_weight_kg': [0, 1000],
            'conversion': [0, 0.3]
        }

        mechanical_design = {
            'support_selection': {'support_type': 'Skirt Support', 'reason': 'Default'},
            'support_design': {'skirt_diameter_m': 1.0, 'skirt_height_m': 3.2},
            'nozzle_schedule': {'manway': {'size_inches': 24}},
            'lug_stresses': {'stress_thrust_Pa': 1e6},
            'vessel_dimensions': {
                'diameter_m': 1.0,
                'height_m': 4.0,
                'wall_thickness_m': 0.025
            }
        }

        return {
            'output_stream': output_stream,
            'equipment_specs': equipment_specs,
            'performance_metrics': performance_metrics,
            'concentration_profiles': concentration_profiles,
            'mechanical_design': mechanical_design,
            'warnings': warnings_list + [f"Simulation failed: {e}"]
        }


# Test case
if __name__ == "__main__":
    # Test case
    test_stream = Stream(
        stream_id="test_input",
        location="test",
        mass_flow_kg_s=1.0,
        temperature_K=333.15,  # 60°C
        pressure_Pa=101325.0,
        composition={
            'water': 0.9,
            'fructose': 0.1,
            'allulose': 0.0
        },
        phase="liquid",
        bulk_density_kg_m3=1000.0,
        particle_size_p80_um=0.0
    )
    
    test_config = DAEPBRConfig(
        operating_temperature_K=333.15,  # 60°C
        operating_pressure_Pa=101325.0,
        particle_diameter_m=0.00075,  # 0.75 mm (average of 0.5-1.0 mm from Cui et al.)
        catalyst_bulk_density_kg_m3=700.0,  # From Cui et al.
        bed_porosity=0.4,
        L_D_ratio=15.0,  # 30 cm height, 2 cm diameter from Cui et al.
        De=5.1e-10,  # m²/s (assumed same as glucose)
        target_conversion=0.3,  # 30% conversion (equilibrium)
        solver_method='RK45',
        solver_rtol=1e-2,
        solver_atol=1e-3,
        k_effective_kmol_m3_s=0.00899,  # From team derivation report
        K1_kmol_m3=0.2609,  # From team derivation report
        campaign_length_days=150.0  # From team derivation report
    )
    
    result = simulate_dae_pbr(test_stream, test_config)
    
    print("DAE Packed Bed Reactor Simulation Results:")
    print(f"Fructose Conversion: {result['performance_metrics']['fructose_conversion']:.2%}")
    print(f"Allulose Yield: {result['performance_metrics']['allulose_yield']:.2%}")
    print(f"Catalyst Weight: {result['equipment_specs']['catalyst_weight_kg']:.2f} kg")
    print(f"Reactor Volume: {result['equipment_specs']['reactor_volume_m3']:.2f} m³")
    print(f"Reactor Diameter: {result['equipment_specs']['reactor_diameter_m']:.2f} m")
    print(f"Reactor Height: {result['equipment_specs']['reactor_height_m']:.2f} m")
    print(f"Pressure Drop: {result['equipment_specs']['pressure_drop_Pa']/1000:.2f} kPa")
    print(f"LHSV: {result['equipment_specs']['LHSV_hr']:.2f} hr⁻¹")
    print(f"Warnings: {result['warnings']}")
    
    # Plot results
    plot_pbr_results(result, "DAE Packed Bed Reactor Conversion Profile")