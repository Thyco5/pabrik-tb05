import matplotlib.pyplot as plt
import numpy as np

# --- Digitized Data ---
# Unpretreated data
unpretreated_x = np.array([0.12, 0.16, 0.20, 0.24, 0.27, 0.30, 0.33])
unpretreated_y = np.array([1.7, 2.7, 5.0, 6.2, 5.5, 6.0, 5.4])
unpretreated_y_err = np.array([0.5, 0.5, 0.8, 0.7, 0.8, 0.8, 0.7])

# 170C pretreated data
pretreated_170_x = np.array([0.11, 0.14, 0.18, 0.22, 0.26, 0.29, 0.32])
pretreated_170_y = np.array([0.9, 2.4, 5.1, 7.0, 6.5, 7.0, 6.5])
pretreated_170_y_err = np.array([0.5, 0.7, 1.0, 1.2, 0.8, 0.8, 0.8])

# 190C pretreated data
pretreated_190_x = np.array([0.11, 0.14, 0.16, 0.20, 0.23, 0.27, 0.30])
pretreated_190_y = np.array([1.0, 0.6, 3.1, 4.8, 6.8, 7.5, 7.6])
pretreated_190_y_err = np.array([0.4, 0.4, 0.6, 0.7, 0.7, 0.9, 0.8])

# --- Plotting ---
# Create the figure and axes
fig, ax = plt.subplots(figsize=(8, 6.5))

# Plot data points with error bars
ax.errorbar(unpretreated_x, unpretreated_y, yerr=unpretreated_y_err,
            fmt='o', color='black', ecolor='black', capsize=4,
            label='Unpretreated', markersize=8)

ax.errorbar(pretreated_170_x, pretreated_170_y, yerr=pretreated_170_y_err,
            fmt='o', mfc='white', mec='black', ecolor='black', capsize=4,
            label='170C pretreated', markersize=8)

ax.errorbar(pretreated_190_x, pretreated_190_y, yerr=pretreated_190_y_err,
            fmt='v', color='black', ecolor='black', capsize=4,
            label='190C pretreated', markersize=8)

# Plot Piecewise Linear Regression (PLR) lines
# (Coordinates estimated visually from the original plot)
ax.plot([0.10, 0.21, 0.34], [0.3, 5.8, 5.8], color='black', linestyle='-', label='Unpretreated PLR line')
ax.plot([0.10, 0.25, 0.34], [-0.2, 7.2, 7.2], color='black', linestyle=':', label='170C pretreated PLR line')
ax.plot([0.15, 0.28], [2.0, 8.0], color='black', linestyle='--', label='190C pretreated PLR line')

# --- Formatting ---
# Set labels and limits to match the original
ax.set_ylabel('plastic viscosity (Pa-s)', fontsize=14)
ax.set_ylim(0, 10)
ax.set_xlim(0, 0.5)

# Customize ticks to match original style
ax.tick_params(axis='both', which='major', labelsize=12, direction='in', top=True, right=True)

# Add the 'a' label in the top-left corner
ax.text(-0.08, 1.02, 'a', transform=ax.transAxes, fontsize=24, fontweight='bold', va='top')

# Create a legend similar to the original
ax.legend(loc='lower right', frameon=False, fontsize=12)

# Display the plot
plt.show()