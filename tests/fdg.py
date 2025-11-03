import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
import pandas as pd

class FSGDiffusionSolver:
    """
    FSG (Fractional Stokes-Einstein-Gordon) Method for Diffusion Coefficient Calculation
    Suitable for sugars like D-allulose and fructose in water
    """
    
    def __init__(self):
        # Physical constants
        self.k_B = 1.380649e-23  # Boltzmann constant (J/K)
        self.R = 8.314  # Gas constant (J/mol·K)
        self.NA = 6.022e23  # Avogadro's number
        
        # Reference data for calibration (if needed)
        self.reference_data = {
            'water': {'T': 298.15, 'eta': 0.00089, 'D': 2.299e-9},
            'glucose': {'T': 298.15, 'eta': 0.00089, 'D': 0.67e-9, 'M': 180.16}
        }
    
    def stokes_einstein(self, T, eta, r_h):
        """
        Classical Stokes-Einstein equation
        D = k_B * T / (6 * pi * eta * r_h)
        
        Parameters:
        T: Temperature (K)
        eta: Viscosity (Pa·s)
        r_h: Hydrodynamic radius (m)
        
        Returns:
        D: Diffusion coefficient (m²/s)
        """
        return self.k_B * T / (6 * np.pi * eta * r_h)
    
    def fsg_equation(self, T, eta, M, alpha=0.54, beta=1.0, A=1.0):
        """
        Fractional Stokes-Einstein-Gordon equation
        D = A * (k_B * T / eta) * (M^(-alpha)) * (T^beta)
        
        Parameters:
        T: Temperature (K)
        eta: Viscosity (Pa·s)
        M: Molecular weight (g/mol)
        alpha, beta: FSG exponents
        A: Pre-exponential factor
        
        Returns:
        D: Diffusion coefficient (m²/s)
        """
        return A * (self.k_B * T / eta) * (M ** (-alpha)) * (T ** beta)
    
    def calculate_hydrodynamic_radius(self, M, density=1500):
        """
        Estimate hydrodynamic radius from molecular weight
        Using spherical approximation: V = (4/3)*pi*r^3 = M/(NA*density)
        
        Parameters:
        M: Molecular weight (g/mol)
        density: Density (kg/m³) - typical for sugars
        
        Returns:
        r_h: Hydrodynamic radius (m)
        """
        # Convert density to g/m³
        density_g_m3 = density * 1000
        
        # Volume per molecule
        V = M / (self.NA * density_g_m3)  # m³
        
        # Radius from volume
        r_h = (3 * V / (4 * np.pi)) ** (1/3)
        return r_h
    
    def viscosity_water(self, T):
        """
        Calculate viscosity of water using Andrade equation
        eta = A * exp(B/T)
        
        Parameters:
        T: Temperature (K)
        
        Returns:
        eta: Viscosity of water (Pa·s)
        """
        # Parameters for water viscosity
        A = 2.414e-5  # Pa·s
        B = 247.8     # K
        C = 140.0     # K
        
        return A * 10 ** (B / (T - C))
    
    def fit_fsg_parameters(self, T_data, eta_data, M_data, D_exp_data):
        """
        Fit FSG parameters from experimental data
        
        Parameters:
        T_data: Temperature array (K)
        eta_data: Viscosity array (Pa·s)
        M_data: Molecular weight array (g/mol)
        D_exp_data: Experimental diffusion coefficients (m²/s)
        
        Returns:
        popt: Optimized parameters [A, alpha, beta]
        """
        def fsg_fit_func(data, A, alpha, beta):
            T, eta, M = data
            return A * (self.k_B * T / eta) * (M ** (-alpha)) * (T ** beta)
        
        # Initial guess for parameters
        p0 = [1.0, 0.54, 1.0]
        
        # Fit the data
        popt, pcov = curve_fit(fsg_fit_func, (T_data, eta_data, M_data), 
                              D_exp_data, p0=p0, maxfev=5000)
        
        return popt, pcov
    
    def calculate_diffusion_sugar(self, sugar_name, T=298.15, method='FSG', **kwargs):
        """
        Calculate diffusion coefficient for specific sugars
        
        Parameters:
        sugar_name: 'd-allulose' or 'fructose'
        T: Temperature (K)
        method: 'FSG' or 'Stokes-Einstein'
        **kwargs: Additional parameters
        
        Returns:
        D: Diffusion coefficient (m²/s)
        """
        
        # Sugar properties
        sugar_properties = {
            'd-allulose': {'M': 180.16, 'common_name': 'D-Allulose'},
            'fructose': {'M': 180.16, 'common_name': 'Fructose'}
        }
        
        if sugar_name.lower() not in sugar_properties:
            raise ValueError(f"Unknown sugar: {sugar_name}. Available: {list(sugar_properties.keys())}")
        
        prop = sugar_properties[sugar_name.lower()]
        M = prop['M']
        
        # Calculate water viscosity at given temperature
        eta_water = self.viscosity_water(T)
        
        if method.lower() == 'stokes-einstein':
            # Use Stokes-Einstein with estimated hydrodynamic radius
            r_h = self.calculate_hydrodynamic_radius(M)
            D = self.stokes_einstein(T, eta_water, r_h)
            
        elif method.lower() == 'fsg':
            # Use FSG method with typical parameters for sugars
            alpha = kwargs.get('alpha', 0.54)
            beta = kwargs.get('beta', 1.0)
            A = kwargs.get('A', 1.0e10)  # Adjusted for typical sugar values
            
            D = self.fsg_equation(T, eta_water, M, alpha, beta, A)
            
        else:
            raise ValueError("Method must be 'FSG' or 'Stokes-Einstein'")
        
        return D
    
    def temperature_sweep(self, sugar_name, T_min=273.15, T_max=373.15, n_points=50):
        """
        Calculate diffusion coefficient over a temperature range
        
        Parameters:
        sugar_name: Sugar name
        T_min, T_max: Temperature range (K)
        n_points: Number of points
        
        Returns:
        tuple: (T_array, D_fsg_array, D_se_array)
        """
        T_array = np.linspace(T_min, T_max, n_points)
        D_fsg_array = []
        D_se_array = []
        
        for T in T_array:
            D_fsg = self.calculate_diffusion_sugar(sugar_name, T, method='FSG')
            D_se = self.calculate_diffusion_sugar(sugar_name, T, method='Stokes-Einstein')
            
            D_fsg_array.append(D_fsg)
            D_se_array.append(D_se)
        
        return T_array, np.array(D_fsg_array), np.array(D_se_array)
    
    def plot_results(self, sugar_name, T_array, D_fsg, D_se):
        """
        Plot diffusion coefficient vs temperature
        """
        plt.figure(figsize=(10, 6))
        
        plt.plot(T_array - 273.15, D_fsg * 1e9, 'b-', linewidth=2, label='FSG Method')
        plt.plot(T_array - 273.15, D_se * 1e9, 'r--', linewidth=2, label='Stokes-Einstein')
        
        plt.xlabel('Temperature (°C)')
        plt.ylabel('Diffusion Coefficient (×10⁻⁹ m²/s)')
        plt.title(f'Diffusion Coefficient of {sugar_name.title()} in Water')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()

# Example usage and demonstration
def main():
    # Initialize solver
    solver = FSGDiffusionSolver()
    
    # Calculate for specific conditions
    T_room = 298.15  # 25°C
    
    print("=== Diffusion Coefficient Calculation using FSG Method ===")
    print(f"Temperature: {T_room - 273.15:.1f}°C")
    print()
    
    # Calculate for D-allulose
    D_allulose_fsg = solver.calculate_diffusion_sugar('d-allulose', T_room, method='FSG')
    D_allulose_se = solver.calculate_diffusion_sugar('d-allulose', T_room, method='Stokes-Einstein')
    
    print("D-Allulose in Water:")
    print(f"  FSG Method: {D_allulose_fsg:.3e} m²/s")
    print(f"  Stokes-Einstein: {D_allulose_se:.3e} m²/s")
    print()
    
    # Calculate for Fructose
    D_fructose_fsg = solver.calculate_diffusion_sugar('fructose', T_room, method='FSG')
    D_fructose_se = solver.calculate_diffusion_sugar('fructose', T_room, method='Stokes-Einstein')
    
    print("Fructose in Water:")
    print(f"  FSG Method: {D_fructose_fsg:.3e} m²/s")
    print(f"  Stokes-Einstein: {D_fructose_se:.3e} m²/s")
    print()
    
    # Temperature sweep and plot
    print("Generating temperature dependence plot...")
    
    # For D-allulose
    T_array, D_fsg_allulose, D_se_allulose = solver.temperature_sweep('d-allulose')
    solver.plot_results('D-Allulose', T_array, D_fsg_allulose, D_se_allulose)
    
    # For fructose
    T_array, D_fsg_fructose, D_se_fructose = solver.temperature_sweep('fructose')
    solver.plot_results('Fructose', T_array, D_fsg_fructose, D_se_fructose)
    
    # Create comparison table
    temperatures = [273.15, 298.15, 323.15, 333.15, 348.15]  # 0°C, 25°C, 50°C, 75°C
    results = []
    
    for T in temperatures:
        D_allu_fsg = solver.calculate_diffusion_sugar('d-allulose', T, method='FSG')
        D_fruc_fsg = solver.calculate_diffusion_sugar('fructose', T, method='FSG')
        
        results.append({
            'Temperature (°C)': T - 273.15,
            'D_allulose_FSG (×10⁻⁹ m²/s)': D_allu_fsg * 1e9,
            'D_fructose_FSG (×10⁻⁹ m²/s)': D_fruc_fsg * 1e9
        })
    
    df = pd.DataFrame(results)
    print("\nDiffusion Coefficients at Different Temperatures:")
    print(df.to_string(index=False, float_format='%.3f'))

if __name__ == "__main__":
    main()