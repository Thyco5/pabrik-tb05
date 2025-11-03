import matplotlib.pyplot as plt
import numpy as np

# --- Data Extracted from the Chart ---

# 20 mesh Bingham YS (Solid Black Circles)
x_20_bingham = [0.1, 0.12, 0.15, 0.16, 0.2, 0.22, 0.25]
y_20_bingham = [100, 200, 600, 650, 1075, 1300, 1450]
yerr_20_bingham = [50, 50, 100, 100, 150, 150, 150] # Estimated error bars

# 80 mesh Bingham YS (Open White Circles)
x_80_bingham = [0.12, 0.15, 0.2, 0.22, 0.24, 0.25, 0.27, 0.3, 0.32]
y_80_bingham = [100, 300, 800, 1200, 1400, 1550, 1500, 1500, 1450]
yerr_80_bingham = [75, 100, 150, 150, 150, 175, 175, 175, 175] # Estimated error bars

# 20 mesh Casson YS (Solid Black Triangles)
x_20_casson = [0.12, 0.15, 0.25, 0.27, 0.3, 0.32]
y_20_casson = [350, 650, 1500, 1400, 1400, 1400]
yerr_20_casson = [100, 100, 150, 150, 150, 150] # Estimated error bars

# 80 mesh Casson YS (Open White Triangles)
x_80_casson = [0.12, 0.15, 0.2, 0.22, 0.24]
y_80_casson = [100, 350, 850, 1150, 1350]
yerr_80_casson = [75, 100, 150, 150, 150] # Estimated error bars

# 20 mesh Casson YS PLR line (Solid Line)
x_20_plr = [0.09, 0.25, 0.35]
y_20_plr = [0, 1425, 1425]

# 80 mesh Casson YS PLR line (Dotted Line)
x_80_plr = [0.12, 0.25]
y_80_plr = [0, 1450]

# --- Plotting the Figure ---
fig, ax = plt.subplots(figsize=(10, 8))

# Plot the scatter data with error bars
# 'fmt' controls the marker style, 'capsize' makes the error bars have caps
ax.errorbar(x_20_bingham, y_20_bingham, yerr=yerr_20_bingham, fmt='o', color='black', label='20 mesh Bingham YS', capsize=3)
ax.errorbar(x_80_bingham, y_80_bingham, yerr=yerr_80_bingham, fmt='o', color='black', markerfacecolor='white', label='80 mesh Bingham YS', capsize=3)
ax.errorbar(x_20_casson, y_20_casson, yerr=yerr_20_casson, fmt='v', color='black', label='20 mesh Casson YS', capsize=3)
ax.errorbar(x_80_casson, y_80_casson, yerr=yerr_80_casson, fmt='v', color='black', markerfacecolor='white', label='80 mesh Casson YS', capsize=3)

# Plot the regression lines
ax.plot(x_20_plr, y_20_plr, color='black', linestyle='-', label='20 mesh Casson YS PLR line')
ax.plot(x_80_plr, y_80_plr, color='black', linestyle=':', label='80 mesh Casson YS PLR line')

# --- Formatting the Plot ---
# Add labels and title
ax.set_ylabel(r'$\tau_y$ (Pa)', fontsize=14)
# The x-axis label is not present in the original image, so you can change this
ax.set_xlabel('Solid Fraction (Volume/Volume)', fontsize=14)

# Set axis limits to match the original image
ax.set_xlim(0, 0.5)
ax.set_ylim(0, 2000)

# Customize ticks to make it look cleaner
ax.tick_params(axis='both', which='major', labelsize=12)

# Add a legend
ax.legend(fontsize=12)

# Display the plot
plt.show()