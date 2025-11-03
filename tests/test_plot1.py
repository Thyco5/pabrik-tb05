import matplotlib.pyplot as plt
import numpy as np

# --- Digitized Data ---
# Unpretreated data
unpretreated_x = np.array([0.13, 0.15, 0.17, 0.20, 0.23, 0.26, 0.29, 0.32])
unpretreated_y = np.array([1.5, 2.3, 2.8, 3.7, 5.7, 6.3, 6.3, 5.8])
unpretreated_y_err = np.array([0.3, 0.2, 0.3, 0.3, 0.5, 0.5, 0.5, 0.6])

# 170C pretreated data
pretreated_170_x = np.array([0.15, 0.15, 0.18, 0.23, 0.26, 0.30, 0.35])
pretreated_170_y = np.array([0.3, 1.0, 2.2, 4.0, 4.9, 5.4, 5.4])
pretreated_170_y_err = np.array([0.4, 0.3, 0.3, 0.5, 0.5, 0.4, 0.4])

# 190C pretreated data
pretreated_190_x = np.array([0.18, 0.20, 0.23, 0.27, 0.30, 0.32, 0.37, 0.40])
pretreated_190_y = np.array([1.8, 2.1, 2.0, 4.3, 5.5, 3.8, 4.1, 4.7])
pretreated_190_y_err = np.array([0.3, 0.2, 0.5, 0.5, 0.5, 0.4, 0.4, 0.5])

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
ax.plot([0.12, 0.25, 0.33], [1.2, 6.1, 6.1], color='black', linestyle='-', label='Unpretreated PLR line')
ax.plot([0.14, 0.29, 0.36], [0.0, 5.3, 5.3], color='black', linestyle=':', label='170C pretreated PLR line')
ax.plot([0.17, 0.28, 0.38], [1.5, 4.4, 4.4], color='black', linestyle='--', label='190C pretreated PLR line')


# --- Formatting ---
# Set labels and limits to match the original
ax.set_ylabel('plastic viscosity (Pa-s)', fontsize=14)
ax.set_xlabel('solids conc. (wt. fraction)', fontsize=14)
ax.set_ylim(0, 8)
ax.set_xlim(0.08, 0.52)

# Customize ticks to match original style
ax.tick_params(axis='both', which='major', labelsize=12, direction='in', top=True, right=True)

# Add the 'b' label in the top-left corner
ax.text(-0.08, 1.02, 'b', transform=ax.transAxes, fontsize=24, fontweight='bold', va='top')

# Create a legend similar to the original
ax.legend(loc='center right', frameon=False, fontsize=12)

# Display the plot
plt.show()