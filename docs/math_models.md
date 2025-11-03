# Mathematical Models for D-Allulose Plant Simulation

## Physical Properties Models

### Specific Heat Capacity
For temperature-dependent specific heat capacity:
 $$C_p(T) = C_{p,ref} + a \cdot (T - T_{ref})$$ Where:
- $C_p(T)$ is the specific heat at temperature T
- $C_{p,ref}$ is the reference specific heat
- $a$ is the temperature coefficient
- $T_{ref}$ is the reference temperature

### Ideal Gas Law
For gas density calculations:
 $$\rho = \frac{P \cdot M}{R \cdot T}$$ Where:
- $\rho$ is the gas density (kg/m³)
- $P$ is the pressure (Pa)
- $M$ is the molar mass (kg/mol)
- $R$ is the universal gas constant (8.314 J/mol·K)
- $T$ is the temperature (K)

## Stream Data Models

### Moisture Content Conversion
Converting from wet basis to dry basis:
 $$X = \frac{MC_{wet}}{1 - MC_{wet}}$$ Where:
- $X$ is the moisture content (dry basis)
- $MC_{wet}$ is the moisture content (wet basis)

### Air Humidity
Absolute humidity of air:
 $$Y = \frac{m_{H_2O}}{m_{dry\ air}}$$ Where:
- $Y$ is the absolute humidity (kg H₂O / kg dry air)
- $m_{H_2O}$ is the mass of water vapor (kg)
- $m_{dry\ air}$ is the mass of dry air (kg)

## Equipment Models

### Belt Conveyor

#### Cross-Sectional Area Calculation
The cross-sectional area of material on the belt is calculated as:
 $$A = A_t + A_s$$ Where:
- $A_t$ is the trapezoidal area formed by the belt trough
- $A_s$ is the circular segment area (surcharge) on top of the trapezoid

#### Effective Tension Calculation
The CEMA effective tension equation:
 $$T_e = L \cdot K_t \cdot (K_x + K_y \cdot W_b) + W_m \cdot (L \cdot K_y \pm H) + T_p + T_{am} + T_{ac}$$ 
#### Power Calculation
 $$P = \frac{T_e \cdot V}{33000}$$ Where:
- $P$ is power in horsepower
- $T_e$ is effective tension in pounds
- $V$ is belt speed in feet per minute

### Rotary Drum Washer

#### L/D Ratio Calculation
The length-to-diameter ratio for the rotary drum washer:
 $$\frac{L}{D} = \frac{\tau \cdot N \cdot S}{k}$$ Where:
- $\tau$ is the residence time (minutes)
- $N$ is the rotational speed (RPM)
- $S$ is the slope factor (tan of the slope angle)
- $k$ is the residence time constant (1.77)

#### Drum Volume Calculation
The required drum volume:
 $$V_{drum} = \frac{Q \cdot \tau}{f}$$ Where:
- $Q$ is the volumetric flow rate (m³/hr)
- $\tau$ is the residence time (hours)
- $f$ is the fill factor (0.15)

#### Drum Dimensions
The drum dimensions are calculated from:
 $$V_{drum} = \frac{\pi}{4} \cdot D^2 \cdot L$$  $$L = \frac{L}{D} \cdot D$$ 
#### Torque Calculation
The total resistive torque:
 $$T = \frac{M_{holdup} \cdot g \cdot D_{mm}}{2000}$$ Where:
- $M_{holdup}$ is the total mass of solids and water in the drum (kg)
- $g$ is gravitational acceleration (9.81 m/s²)
- $D_{mm}$ is the drum internal diameter in millimeters

#### Power Calculation
Power at the girth gear:
 $$P_{gear} = \frac{T \cdot N}{9549}$$ Final motor sizing:
 $$P_{design} = \frac{P_{gear}}{\eta_{drive}} \cdot SF$$ Where:
- $T$ is torque (Nm)
- $N$ is rotational speed (RPM)
- $\eta_{drive}$ is drivetrain efficiency (0.90)
- $SF$ is service factor (1.25)

#### Mass Balance Equations
For component i in the washing process:
 $$m_{i,in} = m_{i,solids} + m_{i,wastewater}$$ Ash removal:
 $$m_{ash,removed} = m_{ash,in} \cdot \eta_{ash}$$ Where $\eta_{ash}$ is the ash removal efficiency (0.40)

Water balance:
 $$m_{water,absorbed} = m_{dry\ biomass} \cdot 2.0$$  $$m_{water,wastewater} = m_{water,in} - m_{water,absorbed}$$ 
### Screw Press

#### Screw Press Unit Capacity Calculation
The capacity of a single screw press unit is calculated as:
 $$Q_{\text{unit}} = \frac{\pi}{4} \cdot (D_{\text{unit}}^2 - d^2) \cdot S \cdot n \cdot \Psi_{\text{press}}$$ Where:
- $Q_{\text{unit}}$ is the unit capacity in m³/s
- $D_{\text{unit}}$ is the unit diameter in meters
- $d$ is the shaft diameter in meters
- $S$ is the pitch in meters
- $n$ is the rotational speed in revolutions per second
- $\Psi_{\text{press}}$ is the heuristic pressing factor (dimensionless)

#### Screw Press Power Consumption Calculation
The power consumption of a single screw press unit is calculated as:
 $$P_{\text{unit}} = E_{\text{spec}} \cdot \dot{m}_{\text{solids}}$$ Where:
- $P_{\text{unit}}$ is the power consumption in kW
- $E_{\text{spec}}$ is the specific energy consumption in kWh/kg of dry solids
- $\dot{m}_{\text{solids}}$ is the mass flow of dry solids in kg/s

#### Screw Press Mass Balance
The mass balance for the screw press is calculated as:
 $$\dot{m}_{\text{solids,cake}} = \dot{m}_{\text{solids,feed}} \cdot \eta_{\text{solids}}$$  $$\dot{m}_{\text{solids,liquor}} = \dot{m}_{\text{solids,feed}} \cdot (1 - \eta_{\text{solids}})$$  $$\dot{m}_{\text{cake,total}} = \frac{\dot{m}_{\text{solids,cake}}}{X_{\text{solids,cake}}}$$ Where:
- $\dot{m}_{\text{solids,cake}}$ is the mass flow of solids in the press cake
- $\dot{m}_{\text{solids,feed}}$ is the mass flow of solids in the feed
- $\eta_{\text{solids}}$ is the solids recovery efficiency
- $\dot{m}_{\text{solids,liquor}}$ is the mass flow of solids in the press liquor
- $\dot{m}_{\text{cake,total}}$ is the total mass flow of the press cake
- $X_{\text{solids,cake}}$ is the mass fraction of solids in the press cake

### Rotary Dryer

#### Drying Kinetics
Temperature-dependent drying rate constant using the Arrhenius equation:
 $$k(T) = k_{ref} \cdot \exp\left(\frac{-E_a}{R} \cdot \left(\frac{1}{T} - \frac{1}{T_{ref}}\right)\right)$$ Where:
- $k(T)$ is the drying rate constant at temperature T (s⁻¹)
- $k_{ref}$ is the reference drying rate constant at T_ref (s⁻¹)
- $E_a$ is the activation energy (J/mol)
- $R$ is the universal gas constant (8.314 J/mol·K)
- $T$ is the absolute temperature (K)
- $T_{ref}$ is the reference temperature (K)

#### Drying Rate
The drying rate based on temperature and moisture content:
 $$R_w = k(T_s) \cdot (X - X_e)$$ Where:
- $R_w$ is the drying rate (kg H₂O / kg dry solid · s)
- $k(T_s)$ is the temperature-dependent drying rate constant (s⁻¹)
- $X$ is the moisture content (dry basis)
- $X_e$ is the equilibrium moisture content (dry basis)

#### ODE System for Dryer
The system of ODEs for the rotary dryer model:
 $$\frac{dX}{dz} = -\frac{R_w}{v_s}$$  $$\frac{dT_s}{dz} = \frac{1}{v_s \cdot \rho_b \cdot C_{p,s}} \cdot [U_a \cdot (T_g - T_s) - R_w \cdot \lambda_w]$$  $$\frac{dT_g}{dz} = -\frac{U_a}{v_g \cdot \rho_g \cdot C_{p,g}} \cdot (T_g - T_s)$$ Where:
- $X$ is the moisture content (dry basis)
- $T_s$ is the solids temperature (K)
- $T_g$ is the gas temperature (K)
- $z$ is the axial position (m)
- $v_s$ is the solids velocity (m/s)
- $v_g$ is the gas velocity (m/s)
- $\rho_b$ is the bulk density of solids (kg/m³)
- $\rho_g$ is the gas density (kg/m³)
- $C_{p,s}$ is the specific heat of solids (J/kg·K)
- $C_{p,g}$ is the specific heat of gas (J/kg·K)
- $U_a$ is the volumetric heat transfer coefficient (W/m³·K)
- $\lambda_w$ is the latent heat of vaporization (J/kg)

#### Volumetric Heat Transfer Coefficient
The overall heat transfer coefficient:
 $$U_a = \frac{k_{corr} \cdot (G \cdot 3600)^{0.67}}{D}$$ Where:
- $U_a$ is the volumetric heat transfer coefficient (W/m³·K)
- $k_{corr}$ is the empirical constant (4.75)
- $G$ is the gas mass velocity (kg/m²·s)
- $D$ is the dryer diameter (m)

#### Dryer Dimensions
The dryer dimensions are calculated from:
 $$A_c = \frac{\dot{V}_{air}}{v_{air}}$$  $$D = \sqrt{\frac{4 \cdot A_c}{\pi}}$$  $$L = D \cdot \left(\frac{L}{D}\right)$$ Where:
- $A_c$ is the cross-sectional area (m²)
- $\dot{V}_{air}$ is the volumetric air flow rate (m³/s)
- $v_{air}$ is the superficial air velocity (m/s)
- $D$ is the dryer diameter (m)
- $L$ is the dryer length (m)
- $L/D$ is the length-to-diameter ratio

#### Fan Power Calculation
 $$P_{fan} = \frac{\dot{V}_{air} \cdot \Delta P}{3600 \cdot 1000}$$ Where:
- $P_{fan}$ is the fan power (kW)
- $\dot{V}_{air}$ is the volumetric air flow rate (m³/h)
- $\Delta P$ is the pressure drop (Pa)

#### Drum Rotational Power Calculation
 $$P_{D,bhp} = \frac{N_{rpm} \cdot (4.75 \cdot D_{ft} \cdot W_{material,lbs} + 0.1925 \cdot D'_{ft} \cdot W_{total,lbs} + 0.33 \cdot W_{total,lbs})}{100000}$$  $$P_{rot} = P_{D,bhp} \cdot 0.7457$$ Where:
- $P_{D,bhp}$ is the drum power in brake horsepower
- $P_{rot}$ is the rotational power in kW
- $N_{rpm}$ is the rotational speed (RPM)
- $D_{ft}$ is the dryer diameter in feet
- $D'_{ft}$ is the dryer diameter plus 2 feet
- $W_{material,lbs}$ is the material weight in pounds
- $W_{total,lbs}$ is the total weight (material + shell) in pounds

## Hammer Mill (GR-101)

### Bond's Third Theory of Comminution
The specific energy consumption for size reduction:
 $$W = 10 \cdot W_i \left( \frac{1}{\sqrt{P_{80}}} - \frac{1}{\sqrt{F_{80}}} \right)$$ Where:
- $W$ is the specific energy consumption (kWh/t)
- $W_i$ is the Bond Work Index (kWh/t)
- $P_{80}$ is the product 80% passing size (µm)
- $F_{80}$ is the feed 80% passing size (µm)

### Power Calculations
#### Shaft Power
 $$P_{shaft} = W \cdot \dot{m}$$ Where:
- $P_{shaft}$ is the shaft power (kW)
- $W$ is the specific energy consumption (kWh/t)
- $\dot{m}$ is the mass flow rate (t/h)

#### Required Motor Power
 $$P_{motor} = \frac{P_{shaft}}{\eta_{transmission}}$$ Where:
- $P_{motor}$ is the required motor power (kW)
- $\eta_{transmission}$ is the transmission efficiency

#### Electrical Load
 $$P_{electrical} = \frac{P_{motor}}{\eta_{motor}}$$ Where:
- $P_{electrical}$ is the electrical load (kW)
- $\eta_{motor}$ is the motor efficiency

### Heat Transfer Model
The system of ODEs for the heat transfer in the hammer mill:
 $$\frac{dT_s}{dt} = \frac{Q_{gen} - Q_{sg}}{m_{solid} \cdot C_{p,s}}$$  $$\frac{dT_g}{dt} = \frac{Q_{sg}}{m_{gas} \cdot C_{p,g}}$$  $$\frac{dT_h}{dt} = \frac{Q_{to\_housing} - Q_{ha}}{m_{housing} \cdot C_{p,h}}$$ Where:
- $T_s$, $T_g$, $T_h$ are the solid, gas, and housing temperatures (K)
- $Q_{gen}$ is the heat generated from mechanical energy (W)
- $Q_{sg}$ is the solid-to-gas heat transfer (W)
- $Q_{ha}$ is the housing-to-ambient heat loss (W)
- $m_{solid}$, $m_{gas}$, $m_{housing}$ are the masses of solid, gas, and housing (kg)
- $C_{p,s}$, $C_{p,g}$, $C_{p,h}$ are the specific heats of solid, gas, and housing (J/kg·K)

### Solid-to-Gas Heat Transfer (Ranz-Marshall Correlation)
The convective heat transfer from solid particles to the gas:
 $$Q_{sg} = \eta_{ht} \cdot h_{sg} \cdot A_{s,total} \cdot (T_s - T_g)$$ Where:
- $\eta_{ht}$ is the heat transfer efficiency factor
- $h_{sg}$ is the convective heat transfer coefficient (W/m²·K)
- $A_{s,total}$ is the total surface area of all particles (m²)

The heat transfer coefficient is calculated using:
 $$Nu_p = 2.0 + 0.6 \cdot Re_p^{0.5} \cdot Pr^{0.33}$$  $$h_{sg} = \frac{Nu_p \cdot k_g}{d_p}$$ Where:
- $Nu_p$ is the Nusselt number for a particle
- $Re_p$ is the Reynolds number for a particle
- $Pr$ is the Prandtl number of the gas
- $k_g$ is the thermal conductivity of the gas (W/m·K)
- $d_p$ is the particle diameter (m)

### Housing-to-Ambient Heat Loss
The total heat loss from the housing to the environment is the sum of convective and radiative losses:
 $$Q_{ha} = Q_{conv} + Q_{rad}$$  $$Q_{conv} = h_{conv} \cdot A_{housing} \cdot (T_h - T_{ambient})$$  $$Q_{rad} = \epsilon \cdot \sigma \cdot A_{housing} \cdot (T_h^4 - T_{ambient}^4)$$ Where:
- $h_{conv}$ is the external convective heat transfer coefficient (W/m²·K)
- $A_{housing}$ is the external surface area of the housing (m²)
- $\epsilon$ is the emissivity of the housing surface
- $\sigma$ is the Stefan-Boltzmann constant (5.67 × 10⁻⁸ W/m²·K⁴)

## Process Models

### Hydrolysis
- 90% cellulose conversion to glucose
- 85% hemicellulose conversion to xylose
- 70% xylose conversion to D-allulose
- 10% D-allulose conversion to byproducts

### Isomerization
- 30% D-glucose to D-allulose conversion
- 95% D-allulose recovery in purification
- 99.5% purity in final product