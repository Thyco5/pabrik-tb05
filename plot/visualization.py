"""
Visualization Module for Chemical Process Simulation

This module provides plotting functions for analyzing reactor performance,
kinetic profiles, and process validation against literature data.

Author: Process Simulation Team
Date: 2024
"""

import matplotlib.pyplot as plt
import numpy as np
import math
from typing import Dict, List, Tuple, Optional
import warnings

def plot_lignin_kinetics(k2_T: float, k3_T: float, reaction_time_hours: float = 672.0) -> plt.Figure:
    """
    Plot lignin removal kinetics over time using three-phase model.
    
    Args:
        k2_T: Temperature-dependent rate constant for bulk phase (s⁻¹)
        k3_T: Temperature-dependent rate constant for residual phase (s⁻¹)
        reaction_time_hours: Total reaction time in hours (default 672 = 4 weeks)
        
    Returns:
        matplotlib figure object
    """
    # Three-phase model coefficients
    a2_bulk = 0.27
    a3_residual = 0.57
    
    # Time array
    time_days = np.linspace(0, reaction_time_hours/24, 1000)
    time_seconds = time_days * 24 * 3600
    
    # Calculate remaining lignin fraction
    WL_over_time = (a2_bulk * np.exp(-k2_T * time_seconds)) + (a3_residual * np.exp(-k3_T * time_seconds))
    delignification_over_time = 1 - WL_over_time
    
    # Create the plot
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(time_days, WL_over_time * 100, label='Remaining Lignin Fraction', linewidth=2, color='red')
    ax.plot(time_days, delignification_over_time * 100, label='Delignification %', linewidth=2, color='blue')
    
    # Mark the 4-week point
    final_time = reaction_time_hours / 24
    final_WL = (a2_bulk * math.exp(-k2_T * reaction_time_hours * 3600)) + (a3_residual * math.exp(-k3_T * reaction_time_hours * 3600))
    final_delig = 1 - final_WL
    ax.plot(final_time, final_WL * 100, 'ro', markersize=8, label=f'4 weeks: {final_WL*100:.1f}% remaining')
    ax.plot(final_time, final_delig * 100, 'bo', markersize=8, label=f'4 weeks: {final_delig*100:.1f}% removed')
    
    ax.set_xlabel('Time (days)')
    ax.set_ylabel('Lignin Fraction (%)')
    ax.set_title('Lime Pretreatment: Lignin Removal Kinetics')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    return fig

def plot_multi_component_evolution(initial_composition: Dict[str, float], 
                                 k2_T: float, k3_T: float,
                                 reaction_time_hours: float = 672.0) -> plt.Figure:
    """
    Plot all component changes over time.
    
    Args:
        initial_composition: Dictionary with initial component fractions
        k2_T: Temperature-dependent rate constant for bulk phase (s⁻¹)
        k3_T: Temperature-dependent rate constant for residual phase (s⁻¹)
        reaction_time_hours: Total reaction time in hours
        
    Returns:
        matplotlib figure object
    """
    # Three-phase model coefficients
    a2_bulk = 0.27
    a3_residual = 0.57
    
    # Time array
    time_days = np.linspace(0, reaction_time_hours/24, 100)
    time_seconds = time_days * 24 * 3600
    
    # Calculate delignification and deacetylation profiles
    WL_over_time = (a2_bulk * np.exp(-k2_T * time_seconds)) + (a3_residual * np.exp(-k3_T * time_seconds))
    delignification_profile = 1 - WL_over_time
    
    # Simplified deacetylation profile (assumes faster kinetics)
    k_deacetyl = 3e-6  # s⁻¹, faster than lignin
    deacetylation_profile = 1 - np.exp(-k_deacetyl * time_seconds)
    deacetylation_profile = np.minimum(deacetylation_profile, 0.961)  # Cap at 96.1%
    
    # Initial component values
    initial_lignin = initial_composition.get('lignin', 0.196)
    initial_acetyl = initial_composition.get('acetyl', 0.022)
    initial_glucan = initial_composition.get('glucan', 0.375)
    initial_xylan = initial_composition.get('xylan', 0.208)
    
    # Component evolution over time - FIX: Make sure all arrays have the same length
    lignin_remaining = initial_lignin * (1 - delignification_profile)
    acetyl_remaining = initial_acetyl * (1 - deacetylation_profile)
    # For glucan and xylan, assume constant recovery factor throughout the process
    glucan_remaining = np.ones_like(time_days) * initial_glucan * 0.978  # FIX: Create array with same length
    xylan_remaining = np.ones_like(time_days) * initial_xylan * 0.678    # FIX: Create array with same length
    
    # Create the plot
    fig, ax = plt.subplots(figsize=(12, 8))
    
    ax.plot(time_days, lignin_remaining * 100, label='Lignin', linewidth=2, color='red')
    ax.plot(time_days, glucan_remaining * 100, label='Glucan', linewidth=2, color='green')
    ax.plot(time_days, xylan_remaining * 100, label='Xylan', linewidth=2, color='orange')
    ax.plot(time_days, acetyl_remaining * 100, label='Acetyl', linewidth=2, color='purple')
    
    ax.set_xlabel('Time (days)')
    ax.set_ylabel('Component Fraction in Solid (%)')
    ax.set_title('Multi-Component Kinetic Evolution in Lime Pretreatment')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    return fig

def plot_reactor_concentration_profile(reactor_height_m: float, 
                                     composition_profile: Optional[Dict[str, np.ndarray]] = None) -> plt.Figure:
    """
    Plot concentration profile along reactor height (for packed bed analysis).
    
    Args:
        reactor_height_m: Total reactor height in meters
        composition_profile: Optional dictionary with composition at different heights
        
    Returns:
        matplotlib figure object
    """
    # For now, we'll plot a generic concentration profile
    # In a more advanced model, this would show actual spatial variation
    z_positions = np.linspace(0, reactor_height_m, 50)
    
    # Simulate concentration decay along height (example: first-order decay)
    # This represents concentration gradient in a packed bed
    concentration_profile = np.exp(-z_positions / (reactor_height_m / 3))  # Arbitrary decay constant
    
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(concentration_profile * 100, z_positions, linewidth=2, color='blue')
    ax.set_ylabel('Height in Reactor (m)')
    ax.set_xlabel('Relative Concentration (%)')
    ax.set_title('Simulated Concentration Profile Along Reactor Height')
    ax.grid(True, alpha=0.3)
    ax.invert_yaxis()  # Invert y-axis so bottom of reactor is at bottom
    
    return fig

def plot_parametric_sensitivity(temperatures: List[float], 
                              k2_ref: float, k3_ref: float,
                              Ea2: float, Ea3: float,
                              reaction_time_hours: float = 672.0) -> plt.Figure:
    """
    Plot conversion vs temperature to show parametric sensitivity.
    
    Args:
        temperatures: List of temperatures to analyze (°C)
        k2_ref: Reference rate constant for bulk phase at reference temperature
        k3_ref: Reference rate constant for residual phase at reference temperature
        Ea2: Activation energy for bulk phase (J/mol)
        Ea3: Activation energy for residual phase (J/mol)
        reaction_time_hours: Total reaction time in hours
        
    Returns:
        matplotlib figure object
    """
    R = 8.314  # J/mol·K
    T_ref = 328.15  # 55°C in K
    
    conversions = []
    for T in temperatures:
        T_K = T + 273.15
        k2_T = k2_ref * math.exp(-Ea2/R * (1/T_K - 1/T_ref))
        k3_T = k3_ref * math.exp(-Ea3/R * (1/T_K - 1/T_ref))
        
        t_seconds = reaction_time_hours * 3600
        WL_remaining = (0.27 * math.exp(-k2_T * t_seconds)) + (0.57 * math.exp(-k3_T * t_seconds))
        conversion = 1 - WL_remaining
        conversions.append(conversion * 100)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(temperatures, conversions, 'o-', linewidth=2, markersize=8)
    ax.set_xlabel('Temperature (°C)')
    ax.set_ylabel('Delignification (%)')
    ax.set_title('Temperature Sensitivity: Delignification vs Temperature')
    ax.grid(True, alpha=0.3)
    
    return fig

def plot_reaction_rate_analysis(k2_T: float, k3_T: float, 
                              reaction_time_hours: float = 672.0) -> plt.Figure:
    """
    Plot instantaneous reaction rates over time.
    
    Args:
        k2_T: Temperature-dependent rate constant for bulk phase (s⁻¹)
        k3_T: Temperature-dependent rate constant for residual phase (s⁻¹)
        reaction_time_hours: Total reaction time in hours
        
    Returns:
        matplotlib figure object
    """
    # Time array (start from small value to avoid division by zero in rate calculation)
    time_days = np.linspace(0.1, reaction_time_hours/24, 1000)  # Start from 0.1 to avoid division by zero
    time_seconds = time_days * 24 * 3600
    
    # Calculate concentrations over time
    a2_bulk = 0.27
    a3_residual = 0.57
    
    C_bulk = a2_bulk * np.exp(-k2_T * time_seconds)
    C_residual = a3_residual * np.exp(-k3_T * time_seconds)
    
    # Calculate instantaneous rates (-dC/dt)
    rate_bulk = k2_T * C_bulk
    rate_residual = k3_T * C_residual
    total_rate = rate_bulk + rate_residual
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 10))
    
    # Plot concentrations
    ax1.plot(time_days, C_bulk * 100, label='Bulk Phase Concentration', linewidth=2, color='red')
    ax1.plot(time_days, C_residual * 100, label='Residual Phase Concentration', linewidth=2, color='blue')
    ax1.set_ylabel('Concentration (%)')
    ax1.set_title('Lignin Phase Concentrations Over Time')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot rates
    ax2.plot(time_days, rate_bulk * 1e6, label='Bulk Phase Rate', linewidth=2, color='red')
    ax2.plot(time_days, rate_residual * 1e6, label='Residual Phase Rate', linewidth=2, color='blue')
    ax2.plot(time_days, total_rate * 1e6, label='Total Rate', linewidth=2, color='black', linestyle='--')
    ax2.set_xlabel('Time (days)')
    ax2.set_ylabel('Reaction Rate (×10⁻⁶ %/s)')
    ax2.set_title('Instantaneous Reaction Rates Over Time')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig

def plot_comparison_with_literature(simulation_data: Dict[str, float],
                                  literature_data: Optional[Dict[str, float]] = None) -> plt.Figure:
    """
    Plot simulation results vs literature data for validation.
    
    Args:
        simulation_data: Dictionary with simulation results
        literature_data: Dictionary with literature values (if available)
        
    Returns:
        matplotlib figure object
    """
    if literature_data is None:
        literature_data = {
            'delignification_4weeks_55C': 67.0,  # %
            'deacetylation_4weeks_55C': 96.1,   # %
            'glucan_recovery_4weeks_55C': 97.8, # %
            'xylan_recovery_4weeks_55C': 67.8   # %
        }
    
    parameters = ['Delignification', 'Deacetylation', 'Glucan Recovery', 'Xylan Recovery']
    sim_values = [
        simulation_data.get('delignification_conversion', 0) * 100,
        simulation_data.get('deacetylation_conversion', 0) * 100,
        simulation_data.get('glucan_recovery', 0) * 100,
        simulation_data.get('xylan_recovery', 0) * 100
    ]
    lit_values = [
        literature_data['delignification_4weeks_55C'],
        literature_data['deacetylation_4weeks_55C'], 
        literature_data['glucan_recovery_4weeks_55C'],
        literature_data['xylan_recovery_4weeks_55C']
    ]
    
    x = np.arange(len(parameters))
    width = 0.35
    
    fig, ax = plt.subplots(figsize=(10, 6))
    bars1 = ax.bar(x - width/2, sim_values, width, label='Simulation', alpha=0.8)
    bars2 = ax.bar(x + width/2, lit_values, width, label='Literature', alpha=0.8)
    
    ax.set_xlabel('Parameter')
    ax.set_ylabel('Value (%)')
    ax.set_title('Simulation vs Literature Comparison')
    ax.set_xticks(x)
    ax.set_xticklabels(parameters)
    ax.legend()
    
    # Add value labels on bars
    for bar in bars1:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.1f}%', ha='center', va='bottom', fontsize=9)
    for bar in bars2:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.1f}%', ha='center', va='bottom', fontsize=9)
    
    ax.grid(True, alpha=0.3, axis='y')
    
    return fig

def generate_all_plots(reactor_results: Dict, 
                      initial_composition: Dict[str, float],
                      temperatures: List[float] = [25, 35, 45, 55]) -> Dict[str, plt.Figure]:
    """
    Generate all visualization plots for reactor analysis.
    
    Args:
        reactor_results: Dictionary containing reactor simulation results
        initial_composition: Initial composition of feed
        temperatures: List of temperatures for parametric study
        
    Returns:
        Dictionary mapping plot names to figure objects
    """
    plots = {}
    
    try:
        # Extract kinetics data
        k2_T = reactor_results['rate_constant_bulk_s1']
        k3_T = reactor_results['rate_constant_residual_s1']
        Ea2 = reactor_results['activation_energy_bulk_Jmol']
        Ea3 = reactor_results['activation_energy_residual_Jmol']
        reaction_time_hours = reactor_results.get('reaction_time_hours', 672.0)
        
        # Plot 1: Lignin Kinetics
        plots['lignin_kinetics'] = plot_lignin_kinetics(k2_T, k3_T, reaction_time_hours)
        
        # Plot 2: Multi-Component Evolution
        plots['multi_component'] = plot_multi_component_evolution(
            initial_composition, k2_T, k3_T, reaction_time_hours
        )
        
        # Plot 3: Reactor Concentration Profile
        reactor_height = reactor_results.get('reactor_height_m', 36.13)
        plots['concentration_profile'] = plot_reactor_concentration_profile(reactor_height)
        
        # Plot 4: Parametric Sensitivity
        k2_ref = k2_T / math.exp(-Ea2/(8.314 * 328.15))  # Back-calculate reference
        k3_ref = k3_T / math.exp(-Ea3/(8.314 * 328.15))
        plots['parametric_sensitivity'] = plot_parametric_sensitivity(
            temperatures, k2_ref, k3_ref, Ea2, Ea3, reaction_time_hours
        )
        
        # Plot 5: Reaction Rate Analysis
        plots['reaction_rate_analysis'] = plot_reaction_rate_analysis(k2_T, k3_T, reaction_time_hours)
        
        # Plot 6: Comparison with Literature
        plots['literature_comparison'] = plot_comparison_with_literature(reactor_results)
        
    except Exception as e:
        warnings.warn(f"Error generating plots: {e}")
        return {}
    
    return plots

if __name__ == "__main__":
    # Test the visualization functions
    print("Testing visualization module...")
    
    # Example usage
    reactor_results = {
        'rate_constant_bulk_s1': 4.08e-06,  # Example value
        'rate_constant_residual_s1': 1.82e-07,  # Example value
        'activation_energy_bulk_Jmol': 50150.0,
        'activation_energy_residual_Jmol': 54210.0,
        'delignification_conversion': 0.80,
        'deacetylation_conversion': 0.90,
        'glucan_recovery': 0.978,
        'xylan_recovery': 0.678,
        'reactor_height_m': 36.13,
        'reaction_time_hours': 672.0
    }
    
    initial_composition = {
        'glucan': 0.375,
        'xylan': 0.208,
        'lignin': 0.196,
        'acetyl': 0.022,
        'ash': 0.095,
        'protein': 0.034,
        'other': 0.070
    }
    
    # Generate all plots
    all_plots = generate_all_plots(reactor_results, initial_composition)
    
    print(f"Generated {len(all_plots)} plots successfully!")
    for plot_name in all_plots.keys():
        print(f"  - {plot_name}")