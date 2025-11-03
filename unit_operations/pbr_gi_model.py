# unit_operations/pbr_gi_model.py

"""
Glucose Isomerase Packed Bed Reactor Model

This module implements the kinetic model for glucose isomerization to fructose
in a packed bed reactor with immobilized glucose isomerase enzyme.

References:
- Levenspiel, O. (1999). "Chemical Reaction Engineering" (3rd ed.). Wiley.
- Froment, G. F., et al. (2011). "Chemical Reactor Analysis and Design" (3rd ed.). Wiley.
- Shuler, M. L., & Kargi, F. (2002). "Bioprocess Engineering: Basic Concepts" (2nd ed.). Prentice Hall.
- Takasaki, Y. (1967). "Kinetic and equilibrium studies on D-glucose-D-fructose isomerization 
  catalyzed by glucose isomerase from Streptomyces sp." Agricultural and Biological Chemistry, 31(8), 825-832.
- Akpınar, O., et al. (2011). "Immobilization of glucose isomerase on DEAE-Sepharose and 
  its application in continuous production of high-fructose corn syrup." Journal of Molecular Catalysis B: Enzymatic, 72(3-4), 182-188.
- Illeová, V., et al. (2003). "Design of operational temperature for immobilized glucose 
  isomerase using an accelerated inactivation method." Biotechnology Techniques, 17(8), 619-623.
"""

from dataclasses import dataclass, field
from typing import Dict, Any, List, Tuple, Optional
import numpy as np
import math
import warnings
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
import matplotlib.pyplot as plt
from process_blocks.stream import Stream
from unit_operations.pbr_base_model import (
    BasePBRConfig, calculate_effectiveness_factor, calculate_thiele_modulus,
    calculate_deactivation_factor, calculate_pressure_drop, calculate_reactor_dimensions,
    plot_pbr_results
)
from unit_operations.mechanical_design import design_mechanical_components, VesselDimensions

@dataclass
class GIPBRConfig(BasePBRConfig):
    """Configuration parameters for Glucose Isomerase Packed Bed Reactor."""
    # Override base class defaults where needed
    operating_temperature_K: float = 333.15  # 60°C
    operating_pressure_Pa: float = 101325.0
    target_conversion: float = 0.45  # 45% conversion
    
    # Enzyme properties
    enzyme_loading_mg_g: float = 10.0
    
    # Kinetic parameters for GI (Glucose Isomerase)
    Vmax_umol_min_mg_protein: float = 40.51
    Km_mM: float = 100.0
    K_eq: float = 1.0
    
    # Deactivation parameters
    Ed_J_mol: float = 170000.0  # 170 kJ/mol
    kd_ref_d: float = 0.1  # Reference at 80°C
    T_ref_K: float = 353.15  # 80°C
    
    # Time on stream
    time_on_stream_days: float = 30.0

    # Engineering constraints
    min_LHSV_hr: float = 0.5
    max_LHSV_hr: float = 10.0
    target_LHSV_hr: float = 2.0

    # Kinetic interpretation flag
    vmax_is_per_catalyst_particle: bool = False
    """
    Flag to indicate how Vmax_umol_min_mg_protein should be interpreted.
    - False (default): Vmax is per mg of *active protein*. 
                    Requires enzyme_loading_mg_g to calculate total activity.
                    Suitable for many literature kinetic studies.
    - True: Vmax is already the effective activity per mg of *whole catalyst particle*.
            enzyme_loading_mg_g is ignored for Vmax calculation.
            Suitable for kinetics reported directly for immobilized particles 
            (e.g., Dehkordi et al. for Sweetzyme IT).
    """


def calculate_kd_temperature(Ed_J_mol: float, kd_ref: float, T_ref_K: float, T_K: float) -> float:
    """
    Calculate the deactivation rate constant at a given temperature using Arrhenius equation.
    
    Args:
        Ed_J_mol: Activation energy for deactivation in J/mol
        kd_ref: Reference deactivation rate constant at T_ref in 1/d
        T_ref_K: Reference temperature in K
        T_K: Operating temperature in K
        
    Returns:
        Deactivation rate constant at operating temperature in 1/d
        
    References:
    - Illeová, V., et al. (2003). "Design of operational temperature for immobilized glucose 
      isomerase using an accelerated inactivation method." Biotechnology Techniques, 17(8), 619-623.
    """
    R_J_molK = 8.314  # Universal gas constant in J/(mol·K)
    
    # Arrhenius equation: k(T) = k_ref * exp(-Ea/R * (1/T - 1/T_ref))
    return kd_ref * math.exp(-Ed_J_mol / R_J_molK * (1/T_K - 1/T_ref_K))


def gi_reaction_rate(glucose_conc: float, fructose_conc: float, 
                    Vmax: float, Km: float, K_eq: float) -> float:
    """
    Calculate the rate of glucose isomerization to fructose using reversible Michaelis-Menten kinetics.
    
    Args:
        glucose_conc: Glucose concentration in mol/m³
        fructose_conc: Fructose concentration in mol/m³
        Vmax: Maximum forward rate in mol/(kg_cat·s)
        Km: Michaelis constant in mol/m³
        K_eq: Equilibrium constant (dimensionless)
        
    Returns:
        Net reaction rate in mol/(kg_cat·s)
        
    References:
    - Shuler, M. L., & Kargi, F. (2002). "Bioprocess Engineering: Basic Concepts" (2nd ed.). Prentice Hall.
    
    Note: Assumes Km_glucose is approximately equal to Km_fructose for simplification.
    """
    # Reversible Michaelis-Menten kinetics
    # v = (Vmax/Km * [S] - Vmax/(Km*K_eq) * [P]) / (1 + [S]/Km + [P]/(Km*K_eq))
    
    # Calculate forward and reverse rates
    forward_rate = Vmax * glucose_conc / Km
    reverse_rate = Vmax * fructose_conc / (Km * K_eq)
    
    # Net rate is forward minus reverse
    denominator = 1.0 + glucose_conc / Km + fructose_conc / (Km * K_eq)
    
    if denominator > 0:
        return (forward_rate - reverse_rate) / denominator
    else:
        return 0.0


def gi_ode_system(W: float, y: np.ndarray, config: GIPBRConfig, 
                 F_A0: float, C_A0: float, activity_factor: float) -> np.ndarray:
    """
    Define the ODE system for the Glucose Isomerase packed bed reactor.
    
    Args:
        W: Catalyst weight in kg
        y: State vector [X_gi] where X_gi is glucose conversion
        config: GI PBR configuration
        F_A0: Inlet molar flow rate of glucose in mol/s
        C_A0: Inlet molar concentration of glucose in mol/m³
        activity_factor: Enzyme activity factor
        
    Returns:
        Derivatives [dX_gi/dW]
        
    References:
    - Froment, G. F., et al. (2011). "Chemical Reactor Analysis and Design" (3rd ed.). Wiley.
    """
    # Unpack state variables
    X_gi = y[0]
    
    # Calculate concentrations based on conversions
    # Using the provided inlet concentration
    C_glucose = C_A0 * (1 - X_gi)  # Glucose concentration
    C_fructose = C_A0 * X_gi  # Fructose concentration
    
    # --- CORRECTED Vmax Unit Conversion ---
    # Convert Vmax from µmol/(min·mg) to mol/(kg_cat·s)
    # Interpretation depends on the flag
    if config.vmax_is_per_catalyst_particle:
        # Vmax_umol_min_mg_protein is ALREADY effective activity per mg of WHOLE catalyst particle
        # Units: (µmol/min·mg_particle) -> (mol/s·kg_particle)
        Vmax_mol_kg_s = config.Vmax_umol_min_mg_protein * 1e-6 / 60.0 * 1000.0  # 1e-6 mol/µmol * 1/60 s/min * 1000 mg/g
        # Note: No multiplication by enzyme_loading or extra 1000 g/kg factor
    else:
        # Vmax_umol_min_mg_protein is activity per mg of ACTIVE PROTEIN
        # Must scale by enzyme loading to get activity per g of catalyst particle
        # Units: (µmol/min·mg_protein) -> (mol/s·kg_particle)
        Vmax_mol_kg_s = config.Vmax_umol_min_mg_protein * 1e-6 / 60.0 * 1000.0 * config.enzyme_loading_mg_g * 1000.0
        # 1e-6 mol/µmol * 1/60 s/min * 1000 mg/g * enzyme_loading mg_protein/g_support * 1000 g/kg
    
    # Convert Km from mM to mol/m³
    Km_mol_m3 = config.Km_mM * 1e-3 * 1000.0  # mol/m³
    
    # Calculate effectiveness factor
    eta = calculate_effectiveness_factor(
        calculate_thiele_modulus(
            Vmax_mol_kg_s, Km_mol_m3, C_glucose, 
            config.particle_diameter_m / 2.0, config.De
        )
    )
    
    # Apply activity and effectiveness factors
    Vmax_eff = Vmax_mol_kg_s * activity_factor * eta
    
    # Calculate reaction rate
    r_gi = gi_reaction_rate(
        C_glucose, C_fructose, Vmax_eff, Km_mol_m3, config.K_eq
    )
    
    # Calculate derivative
    # dX/dW = -r_A / F_A0
    dX_gi_dW = r_gi / F_A0
    
    return np.array([dX_gi_dW])


def target_conversion_event(W: float, y: np.ndarray, config: GIPBRConfig, 
                          F_A0: float, C_A0: float, activity_factor: float) -> float:
    """
    Event function to stop integration when target conversion is reached.
    
    Args:
        W: Catalyst weight in kg
        y: State vector [X_gi]
        config: GI PBR configuration
        F_A0: Inlet molar flow rate of glucose in mol/s
        C_A0: Inlet molar concentration of glucose in mol/m³
        activity_factor: Enzyme activity factor
        
    Returns:
        Difference between current conversion and target conversion
    """
    return y[0] - config.target_conversion


# Set event to terminate when target conversion is reached
target_conversion_event.terminal = True
target_conversion_event.direction = 1  # Only trigger when increasing


def simulate_gi_pbr(stream: Stream, config: GIPBRConfig) -> Dict[str, Any]:
    """
    Simulate a Glucose Isomerase packed bed reactor.
    
    Args:
        stream: Input stream
        config: GI PBR configuration
        
    Returns:
        Dictionary with simulation results
        
    References:
    - Froment, G. F., et al. (2011). "Chemical Reactor Analysis and Design" (3rd ed.). Wiley.
    - Levenspiel, O. (1999). "Chemical Reaction Engineering" (3rd ed.). Wiley.
    """
    # Initialize warnings list
    warnings_list = []
    
    try:
        # Calculate inlet molar flow rate of glucose
        # Assuming the stream composition includes glucose mass fraction
        glucose_mass_fraction = stream.composition.get('glucose', 0.0)
        glucose_molar_mass = 180.16  # g/mol
        
        # Convert mass flow to molar flow
        glucose_mass_flow = stream.mass_flow_kg_s * glucose_mass_fraction  # kg/s
        F_A0 = glucose_mass_flow / (glucose_molar_mass / 1000.0)  # mol/s
        
        if F_A0 <= 0:
            warnings_list.append("No glucose in input stream")
            raise ValueError("No glucose in input stream")
        
        # Calculate fluid properties (assuming water-like)
        from physical_properties.physical_properties import get_water_viscosity, get_water_density
        density = get_water_density(config.operating_temperature_K)  # kg/m³
        
        # Calculate volumetric flow rate
        volumetric_flow_rate = stream.mass_flow_kg_s / density  # m³/s
        volumetric_flow_rate_m3_hr = volumetric_flow_rate * 3600.0  # m³/hr
        
        # Calculate inlet molar concentration (corrected for liquid)
        C_A0 = F_A0 / volumetric_flow_rate  # mol/m³
        
        # Calculate deactivation rate constant at operating temperature
        kd_d = calculate_kd_temperature(
            config.Ed_J_mol, config.kd_ref_d, config.T_ref_K, config.operating_temperature_K
        )
        
        # Calculate activity factor based on time on stream
        activity_factor = calculate_deactivation_factor(kd_d / 86400.0, config.time_on_stream_days)
        
        # Initial conditions
        y0 = np.array([0.0])  # [X_gi] initially zero
        
        # Set up the ODE solver
        solver_method = config.solver_method
        if solver_method not in ['BDF', 'LSODA', 'RK45']:
            warnings_list.append(f"Unknown solver method {solver_method}, using RK45")
            solver_method = 'RK45'

        # --- Root finding logic ---
        def conversion_error(catalyst_weight_guess):
            """Function to find the error between achieved and target conversion."""
            # Define the ODE system for this specific guess
            def ode_sys(W, y):
                return gi_ode_system(W, y, config, F_A0, C_A0, activity_factor)

            # Solve the ODE system up to the guessed catalyst weight
            sol = solve_ivp(
                ode_sys,
                [0, catalyst_weight_guess],  # Integrate from 0 to the guess
                y0,
                method=solver_method,
                rtol=1e-4,  # Try relaxed tolerances for root finding
                atol=1e-6,
            )

            if not sol.success:
                # If the solver fails for this guess, return a large error
                warnings.warn(f"ODE solver failed for W_guess={catalyst_weight_guess}.")
                return 1.0  # Assume failure implies high conversion error, return positive error

            # Get the final conversion from the solved trajectory
            final_conversion = sol.y[0][-1]  # Get last value of X_gi
            # Calculate the error relative to the target
            error = final_conversion - config.target_conversion
            return error

        # Use a root finder to get the weight that achieves the target conversion
        # Need sensible bounds for brentq. W_min should be very small, W_max should be large enough.
        W_min = 0.0001  # Start very small
        W_max = 100000.0  # Upper bound

        # Check if target is potentially unreachable by seeing if max possible conversion is below target
        # Run solver with a very large W guess to see max achievable conversion
        error_at_max_W = conversion_error(W_max)
        if error_at_max_W < 0:  # Even with huge W, conversion < target
            # Target conversion is unreachable
            warnings_list.append(f"Target conversion {config.target_conversion} is unreachable. Max achievable is ~{error_at_max_W + config.target_conversion:.4f}")
            raise RuntimeError(f"Target conversion {config.target_conversion} is unreachable.")

        # Check if even minimal catalyst achieves target
        error_at_min_W = conversion_error(W_min)
        if error_at_min_W > 0:  # Even 0.001 kg achieves > target
            # The reaction is too fast for the target at these conditions.
            warnings_list.append(f"Target conversion {config.target_conversion} is exceeded even with minimal catalyst ({W_min} kg). Using minimal weight.")
            target_catalyst_weight = W_min
            # Re-run solver to get the final state at W_min
            final_solution = solve_ivp(
                lambda W, y: gi_ode_system(W, y, config, F_A0, C_A0, activity_factor),
                [0, target_catalyst_weight],
                y0,
                method=solver_method,
                rtol=1e-4,
                atol=1e-6,
            )
            if final_solution.success:
                final_conversion = final_solution.y[0][-1]
            else:
                warnings_list.append(f"Final ODE solve failed for minimal W {target_catalyst_weight}.")
                final_conversion = 0.0  # Fallback
                target_catalyst_weight = 100000.0  # Fallback

        else:  # f(W_min) <= 0, f(W_max) > 0, brentq can find the root
            try:
                target_catalyst_weight = brentq(conversion_error, W_min, W_max, xtol=1e-6)
            except ValueError:  # Raised if f(W_min) and f(W_max) have the same sign (shouldn't happen now)
                # This means brentq couldn't find a sign change, likely because the target
                # is unreachable or the initial bounds were wrong despite our check.
                warnings_list.append(f"Could not find catalyst weight for target {config.target_conversion}. f(W_min)={error_at_min_W}, f(W_max)={error_at_max_W}")
                raise RuntimeError(f"Could not find catalyst weight for target {config.target_conversion}.")

            # Now that we have the target weight, re-run the ODE solver to get the full profile and final state
            final_solution = solve_ivp(
                lambda W, y: gi_ode_system(W, y, config, F_A0, C_A0, activity_factor),
                [0, target_catalyst_weight],
                y0,
                method=solver_method,
                rtol=config.solver_rtol,  # Use original tolerances for final calculation
                atol=config.solver_atol,
                dense_output=True  # Needed for profiles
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

        # --- Check against engineering constraints ---
        # Calculate resulting reactor volume and LHSV from the found catalyst weight
        reactor_volume_m3_from_rootfinder = target_catalyst_weight / config.catalyst_bulk_density_kg_m3
        LHSV_from_rootfinder_hr = volumetric_flow_rate_m3_hr / reactor_volume_m3_from_rootfinder if reactor_volume_m3_from_rootfinder > 0 else float('inf')

        # Initialize final variables with root-finder results
        final_reactor_volume_m3 = reactor_volume_m3_from_rootfinder
        final_catalyst_weight_kg = target_catalyst_weight
        final_LHSV_hr = LHSV_from_rootfinder_hr
        final_conversion_achieved = final_conversion
        W_points_final = W_points
        conversion_profile_final = conversion_profile

        # Check if LHSV is within engineering constraints
        if not (config.min_LHSV_hr <= LHSV_from_rootfinder_hr <= config.max_LHSV_hr):
            # --- CONSTRAINT VIOLATION: Apply Engineering Sizing ---
            warnings_list.append(
                f"Root-finder LHSV ({LHSV_from_rootfinder_hr:.2f} hr⁻¹) outside engineering range "
                f"({config.min_LHSV_hr}-{config.max_LHSV_hr} hr⁻¹). Applying constraints."
            )

            # Choose design LHSV (could be fixed, or based on target_conversion proximity within bounds)
            design_LHSV_hr = max(config.min_LHSV_hr, min(config.target_LHSV_hr, config.max_LHSV_hr))

            # Calculate reactor volume and catalyst weight based on constrained LHSV
            constrained_reactor_volume_m3 = volumetric_flow_rate_m3_hr / design_LHSV_hr
            constrained_catalyst_weight_kg = constrained_reactor_volume_m3 * config.catalyst_bulk_density_kg_m3

            # Use the constrained values for reactor design
            final_reactor_volume_m3 = constrained_reactor_volume_m3
            final_catalyst_weight_kg = constrained_catalyst_weight_kg
            final_LHSV_hr = design_LHSV_hr

            # Re-run the ODE/PFR simulation with the constrained catalyst weight to find the *actual* conversion achieved
            final_solution_constrained = solve_ivp(
                lambda W, y: gi_ode_system(W, y, config, F_A0, C_A0, activity_factor),
                [0, constrained_catalyst_weight_kg],
                y0,
                method=solver_method,
                rtol=config.solver_rtol,
                atol=config.solver_atol,
                dense_output=True
            )
            if final_solution_constrained.success:
                final_conversion_achieved = final_solution_constrained.y[0][-1]
                warnings_list.append(
                    f"Used constrained reactor size (LHSV={design_LHSV_hr:.2f} hr⁻¹). "
                    f"Achieved conversion: {final_conversion_achieved:.4f}"
                )
                # Use profiles from constrained solution
                W_points_final = np.linspace(0, constrained_catalyst_weight_kg, 100)
                sol_interp_final = final_solution_constrained.sol(W_points_final)
                conversion_profile_final = sol_interp_final[0, :]
            else:
                warnings_list.append("Constrained ODE solve failed. Using target conversion for reporting.")
                final_conversion_achieved = config.target_conversion  # Fallback
                W_points_final = [0, constrained_catalyst_weight_kg]
                conversion_profile_final = [0, config.target_conversion]  # Fallback

        # --- Calculate remaining outputs using final variables ---
        # Calculate reactor dimensions
        reactor_volume, reactor_diameter, reactor_height = calculate_reactor_dimensions(
            final_catalyst_weight_kg, config.catalyst_bulk_density_kg_m3,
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

        # Calculate final concentrations
        final_glucose_conc = C_A0 * (1 - final_conversion_achieved)
        final_fructose_conc = C_A0 * final_conversion_achieved

        # Prepare equipment specifications
        equipment_specs = {
            'reactor_type': 'Glucose Isomerase Packed Bed Reactor',
            'catalyst_weight_kg': final_catalyst_weight_kg,
            'reactor_volume_m3': final_reactor_volume_m3,
            'reactor_diameter_m': reactor_diameter,
            'reactor_height_m': reactor_height,
            'L_D_ratio': config.L_D_ratio,
            'pressure_drop_Pa': pressure_drop,
            'LHSV_hr': final_LHSV_hr,
            'operating_temperature_K': config.operating_temperature_K,
            'operating_pressure_Pa': config.operating_pressure_Pa,
            'particle_diameter_m': config.particle_diameter_m,
            'bed_porosity': config.bed_porosity,
            'catalyst_bulk_density_kg_m3': config.catalyst_bulk_density_kg_m3,
            'activity_factor': activity_factor,
            'time_on_stream_days': config.time_on_stream_days,
            'target_conversion': config.target_conversion,
            'actual_conversion': final_conversion_achieved
        }

        # Prepare performance metrics
        performance_metrics = {
            'glucose_conversion': final_conversion_achieved,
            'final_glucose_conc_mol_m3': final_glucose_conc,
            'final_fructose_conc_mol_m3': final_fructose_conc,
            'catalyst_productivity': stream.mass_flow_kg_s * 3600.0 * final_conversion_achieved / final_catalyst_weight_kg  # kg product/kg cat/hr
        }

        # Prepare concentration profiles
        concentration_profiles = {
            'catalyst_weight_kg': W_points_final,
            'conversion': conversion_profile_final
        }

        # Create output stream
        # Update composition based on final conversions
        # For a 1:1 reaction (Gluc -> Fru), total *sugar* moles are conserved.
        # Initial sugar moles = F_A0
        # Final moles of Glucose = F_A0 * (1 - final_conversion_achieved)
        # Final moles of Fructose = F_A0 * final_conversion_achieved
        # Total sugar moles out = F_A0 * (1 - final_conversion_achieved) + F_A0 * final_conversion_achieved = F_A0 (conserved)
        # Total mass flow is also conserved (assuming liquid, no evaporation/condensation).
        # Water mass flow in = Water mass flow out (calculated from input stream)

        # Calculate molar flows of each sugar component at the outlet
        glucose_molar_flow_out = F_A0 * (1 - final_conversion_achieved)
        fructose_molar_flow_out = F_A0 * final_conversion_achieved

        # Convert molar flows to mass flows using molar mass (same for Gluc/Fru = 180.16 g/mol)
        glucose_mass_flow_out = glucose_molar_flow_out * (glucose_molar_mass / 1000.0)  # kg/s
        fructose_mass_flow_out = fructose_molar_flow_out * (glucose_molar_mass / 1000.0)  # kg/s

        # Calculate the water mass flow out (should be same as input water flow for liquid system)
        input_water_mass_flow = stream.mass_flow_kg_s * stream.composition.get('water', 0.0)
        water_mass_flow_out = input_water_mass_flow

        # Calculate total mass flow out (should be same as input for liquid system)
        total_mass_flow_out = stream.mass_flow_kg_s  # This is correct for liquid systems without side reactions

        # Calculate mass fractions for the output stream
        # Ensure no division by zero if total flow is zero (shouldn't happen if stream exists)
        if total_mass_flow_out > 0:
            new_composition = {
                'water': water_mass_flow_out / total_mass_flow_out,
                'glucose': glucose_mass_flow_out / total_mass_flow_out,
                'fructose': fructose_mass_flow_out / total_mass_flow_out
            }
        else:
            # Fallback if somehow mass flow is zero
            new_composition = stream.composition.copy()

        # Add any other components from the input stream that are not sugars or water
        for component, fraction in stream.composition.items():
            if component not in new_composition:
                new_composition[component] = fraction

        output_stream = Stream(
            stream_id="gi_pbr_output",
            location="after_gi_pbr",
            mass_flow_kg_s=total_mass_flow_out,  # Use the calculated (or confirmed) mass flow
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
            operating_weight_kg=final_reactor_volume_m3 * density,  # Approximate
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
        warnings.warn(f"GI PBR simulation failed: {e}. Using fallback model.")

        # Fallback to simple model
        output_stream = Stream(
            stream_id="gi_pbr_output",
            location="after_gi_pbr",
            mass_flow_kg_s=stream.mass_flow_kg_s,
            temperature_K=config.operating_temperature_K,
            pressure_Pa=config.operating_pressure_Pa,
            composition=stream.composition,
            phase=stream.phase,
            bulk_density_kg_m3=stream.bulk_density_kg_m3,
            particle_size_p80_um=stream.particle_size_p80_um
        )

        equipment_specs = {
            'reactor_type': 'Glucose Isomerase Packed Bed Reactor',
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
            'activity_factor': 0.5,  # Default value
            'time_on_stream_days': config.time_on_stream_days,
            'target_conversion': config.target_conversion,
            'error': str(e)
        }

        performance_metrics = {
            'glucose_conversion': 0.5,  # Default 50% conversion
            'final_glucose_conc_mol_m3': 0.1,
            'final_fructose_conc_mol_m3': 0.1,
            'catalyst_productivity': 0.1,
            'error': str(e)
        }

        concentration_profiles = {
            'catalyst_weight_kg': [0, 1000],
            'conversion': [0, 0.5]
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
            'glucose': 0.1,
            'fructose': 0.0
        },
        phase="liquid",
        bulk_density_kg_m3=1000.0,
        particle_size_p80_um=0.0
    )
    
    # Example 1: Using traditional enzyme kinetics (per mg protein)
    test_config_traditional = GIPBRConfig(
        operating_temperature_K=333.15,  # 60°C
        operating_pressure_Pa=101325.0,
        particle_diameter_m=0.003,  # 3 mm
        catalyst_bulk_density_kg_m3=800.0,
        bed_porosity=0.4,
        L_D_ratio=4.0,
        De=5.1e-10,  # m²/s
        target_conversion=0.45,  # 45% conversion
        solver_method='RK45',
        solver_rtol=1e-2,
        solver_atol=1e-3,
        enzyme_loading_mg_g=10.0,
        Vmax_umol_min_mg_protein=40.51,  # From Akpınar et al.
        Km_mM=100.0,  # Estimated
        K_eq=1.0,  # Equilibrium constant
        Ed_J_mol=170000.0,  # 170 kJ/mol from Illeová et al.
        kd_ref_d=0.1,  # Reference deactivation rate at T_ref
        T_ref_K=353.15,  # 80°C reference temperature
        time_on_stream_days=30.0,  # 30 days
        vmax_is_per_catalyst_particle=False  # Traditional interpretation
    )
    
    # Example 2: Using Sweetzyme IT kinetics (per mg catalyst particle)
    # Sweetzyme IT kinetics from Dehkordi et al. (2009) Table 2 at 60°C
    # Vmg = 8.104 × 10⁻⁶ mol/(gcat·s) - This is ALREADY the effective rate per g of catalyst particle
    # Convert to µmol/(min·mg): 8.104e-6 mol/(gcat·s) * 60 s/min * 1e6 µmol/mol * 1/1000 g/mg
    # = 8.104e-6 * 60 * 1e6 / 1000 = 486.24 µmol/(min·mg_particle)
    test_config_sweetzyme = GIPBRConfig(
        operating_temperature_K=333.15,  # 60°C
        operating_pressure_Pa=101325.0,
        particle_diameter_m=0.003,  # 3 mm
        catalyst_bulk_density_kg_m3=800.0,
        bed_porosity=0.4,
        L_D_ratio=4.0,
        De=5.1e-10,  # m²/s
        target_conversion=0.45,  # 45% conversion
        solver_method='RK45',
        solver_rtol=1e-2,
        solver_atol=1e-3,
        enzyme_loading_mg_g=10.0,  # Not used for Vmax calculation with the flag set to True
        Vmax_umol_min_mg_protein=486.24,  # µmol/(min·mg_particle) - Directly from Dehkordi conversion
        Km_mM=497.260,  # mol/m³ = mM (Directly from Dehkordi et al. 2009)
        K_eq=1.0,  # Equilibrium constant
        Ed_J_mol=304000.0,  # J/mol (304 kJ/mol from Illeová et al. 2017)
        kd_ref_d=0.1,  # Reference deactivation rate at T_ref
        T_ref_K=353.15,  # 80°C reference temperature
        time_on_stream_days=30.0,  # 30 days
        vmax_is_per_catalyst_particle=True  # Sweetzyme IT interpretation
    )
    
    # Run simulation with traditional kinetics
    print("Running simulation with traditional enzyme kinetics...")
    result_traditional = simulate_gi_pbr(test_stream, test_config_traditional)
    
    print("\nTraditional Kinetics Results:")
    print(f"Glucose Conversion: {result_traditional['performance_metrics']['glucose_conversion']:.2%}")
    print(f"Catalyst Weight: {result_traditional['equipment_specs']['catalyst_weight_kg']:.2f} kg")
    print(f"Reactor Volume: {result_traditional['equipment_specs']['reactor_volume_m3']:.2f} m³")
    print(f"Reactor Diameter: {result_traditional['equipment_specs']['reactor_diameter_m']:.2f} m")
    print(f"Reactor Height: {result_traditional['equipment_specs']['reactor_height_m']:.2f} m")
    print(f"Pressure Drop: {result_traditional['equipment_specs']['pressure_drop_Pa']/1000:.2f} kPa")
    print(f"LHSV: {result_traditional['equipment_specs']['LHSV_hr']:.2f} hr⁻¹")
    print(f"Warnings: {result_traditional['warnings']}")
    
    # Run simulation with Sweetzyme IT kinetics
    print("\nRunning simulation with Sweetzyme IT kinetics...")
    result_sweetzyme = simulate_gi_pbr(test_stream, test_config_sweetzyme)
    
    print("\nSweetzyme IT Kinetics Results:")
    print(f"Glucose Conversion: {result_sweetzyme['performance_metrics']['glucose_conversion']:.2%}")
    print(f"Catalyst Weight: {result_sweetzyme['equipment_specs']['catalyst_weight_kg']:.2f} kg")
    print(f"Reactor Volume: {result_sweetzyme['equipment_specs']['reactor_volume_m3']:.2f} m³")
    print(f"Reactor Diameter: {result_sweetzyme['equipment_specs']['reactor_diameter_m']:.2f} m")
    print(f"Reactor Height: {result_sweetzyme['equipment_specs']['reactor_height_m']:.2f} m")
    print(f"Pressure Drop: {result_sweetzyme['equipment_specs']['pressure_drop_Pa']/1000:.2f} kPa")
    print(f"LHSV: {result_sweetzyme['equipment_specs']['LHSV_hr']:.2f} hr⁻¹")
    print(f"Warnings: {result_sweetzyme['warnings']}")
    
    # Plot results
    plot_pbr_results(result_traditional, "Traditional Kinetics - GI Packed Bed Reactor Conversion Profile")
    plot_pbr_results(result_sweetzyme, "Sweetzyme IT Kinetics - GI Packed Bed Reactor Conversion Profile")