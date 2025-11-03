# Assumptions for D-Allulose Plant Simulation

## General Assumptions
- Steady-state operation
- Ideal gas behavior for vapor phases
- Constant pressure throughout the plant (except where pressure changes are explicitly modeled)
- 8000 operating hours per year
- Ambient temperature of 25°C (298.15 K)
- Atmospheric pressure of 1 atm (101325 Pa)

## Physical Properties Assumptions
- Specific heat of dry stover: 1700 J/kg·K [Ref: Czajkowski, Ł., et al. (2017)]
- Specific heat of liquid water: 4187 J/kg·K
- Specific heat of water vapor: 1880 J/kg·K
- Specific heat of dry air: 1005 J/kg·K
- Latent heat of vaporization: 2257000 J/kg at 100°C
- Molar mass of air: 0.029 kg/mol
- Universal gas constant: 8.314 J/mol·K
- Steel density: 7850 kg/m³

## Stream Data Assumptions
- Inlet corn stover moisture content: 60% (wet basis)
- Target dried stover moisture content: 10% (wet basis)
- Inlet air absolute humidity: 0.01 kg H₂O / kg dry air
- Superficial air velocity: 2.0 m/s
- Heat loss factor: 0.15

## Equipment-Specific Assumptions

### Belt Conveyor
- Conveyor speed: 0.5 m/s
- Belt width: 0.8 m
- Trough angle: 20 degrees
- Surcharge angle: 25 degrees
- Bulk density of corn stover: 120 kg/m³

### Rotary Drum Washer
- Target residence time of 20 minutes for effective leaching
- Water-to-solids ratio of 5:1 (kg water : kg dry stover)
- 85% removal efficiency for soluble Potassium (K) and Chloride (Cl)
- 40% removal efficiency for total ash
- 15% drum fill factor for optimal cascading
- Isothermal operation (output stream temperature equals wash water temperature)
- No significant heat of reaction or heat transfer effects
- Biomass absorbs 2 kg of water per kg of dry biomass
- Residence time constant (k) of 1.77 (adapted from Sullivan et al., 1927)

### Dewatering (Screw Press)
- Inlet slurry has a dry solids content of 8% w/w (design basis)
- Target press cake has a dry solids content of 45% w/w
- Solids Recovery Efficiency (η_solids) is 98%
- 2% of dry solids are lost in the press liquor
- Unit diameter of 0.914 m (36-inch industrial press)
- Pressing factor (Ψ_press) of 0.1 (dimensionless)
- Rotational speed of 8 RPM
- Pitch-to-diameter ratio of 1.0 (Square Pitch)
- Shaft-to-diameter ratio of 0.3
- Specific energy consumption of 8.3 kWh/ODMT (0.0083 kWh per kg of dry solids)
- L/D ratio between 6:1 to 9:1
- Screen slot size of 0.5 mm
- Density of dilute inlet slurry is approximately that of water (1000 kg/m³)
- Isothermal operation (output stream temperature equals input stream temperature)
- No significant heat of reaction or heat transfer effects

### Rotary Dryer
- Co-current flow configuration
- Length-to-diameter ratio of 9.0 (ideal range: 8-10)
- Minimum dryer diameter: 2.0 m
- Minimum dryer length: 10.0 m
- Dryer slope: 2.0 degrees
- Rotational speed: 4.0 RPM
- Particle diameter: 5000.0 microns
- Pressure drop for fan calculation: 2000.0 Pa
- Inlet air temperature: 523.15 K (250°C)
- Outlet air temperature: 383.15 K (110°C)
- Equilibrium moisture content: 0.0 (dry basis)
- Reference drying rate constant: 0.18 h⁻¹ at 333.15 K (60°C)
- Activation energy: 11.09 × 4184 J/mol
- Number of flights: 10 × D (where D is dryer diameter in meters)
- Flight depth range: D/12 to D/8 (where D is dryer diameter in meters)

## Hammer Mill (GR-101)

- **Bond's Law Applicability**: Bond's Third Theory of Comminution is applicable for calculating the specific energy required for size reduction of corn stover.
- **Effective Work Index**: The calculated Bond Work Index (Wi = 83.42 kWh/t) is a process-specific "effective" value derived from experimental data, not a fixed material property.
- **Constant Efficiencies**: Transmission efficiency (95%) and motor efficiency (96.2%) are assumed to be constant values.
- **Mass Balance**: The grinding process is assumed to be a 1-to-1 mass balance with no material loss. Dust losses are considered negligible for the main process stream.
- **Negligible Moisture Change**: The moisture content of the corn stover is assumed to remain unchanged during the dry grinding process.
- **Particle Shape**: Particles are assumed to be spherical for the purpose of calculating heat transfer surface area.
- **Constant Gas Velocity**: The velocity of the pneumatic conveying air within the mill is assumed to be constant at 15 m/s.
- **Heat Transfer Efficiency**: A reduction factor (20%) is applied to the solid-to-gas heat transfer to account for imperfect contact between particles and the cooling air stream.
- **Housing Heat Transfer**: A simplified model is used for housing heat transfer, assuming 30% of the generated heat is transferred to the housing.
- **Housing Properties**: The housing is assumed to have a surface area of 20 m² and a thermal mass of 2,500,000 J/K (5000 kg * 500 J/kg·K).
- **Pneumatic Conveying**: The air-to-solids mass ratio for pneumatic conveying is assumed to be 1.5.
- **Motor Selection**: The next standard NEMA motor size (HP) is selected to meet or exceed the calculated required motor power.
- **Residence Time**: The residence time of material in the grinding zone is assumed to be 7.5 seconds for the heat transfer simulation.


## Process Assumptions

### Pretreatment
- 95% solids recovery in pretreatment
- No sugar degradation during pretreatment
- Complete delignification in pretreatment reactor
- 20% moisture content after pretreatment

### Hydrolysis
- 90% cellulose conversion to glucose
- 85% hemicellulose conversion to xylose
- 70% xylose conversion to D-allulose
- 10% D-allulose conversion to byproducts

### Isomerization
- 30% D-glucose to D-allulose conversion
- 95% D-allulose recovery in purification
- 99.5% purity in final product

## Economic Assumptions
- Electricity cost: $0.10/kWh
- Plant lifetime: 20 years
- Discount rate: 8%
- Construction period: 2 years