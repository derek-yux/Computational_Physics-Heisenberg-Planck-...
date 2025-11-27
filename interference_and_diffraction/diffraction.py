import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

filename = "interference_and_diffraction/diffraction.csv"
raw = np.loadtxt(filename, comments="#", delimiter=",", skiprows=1)

intensity = raw[:, 1]
pos = raw[:, 0]

unc_pos = np.zeros(len(pos)) + 0.0001 # Least significant digit on the digital measurement

# I will begin by calculating the angle theta from the central position of the laser to each min using tangent.
central_pos = -0.02345
distance_to_screen = 0.604 - 0.009
# Preserve the sign of the displacement so theta covers both sides of the pattern
theta = np.arctan((pos - central_pos) / distance_to_screen)
unc_theta = (1 / (1 + ((pos - central_pos) / distance_to_screen)**2)) * (unc_pos / distance_to_screen)

phi = np.pi * np.sin(theta) / (650 * 10**-9)
unc_phi = (np.pi * np.cos(theta) / (650 * 10**-9)) * unc_theta

baseline_mask = (np.abs(phi) > 50000)
unc_intensity = np.std(intensity[baseline_mask])  # Should be ~0.005-0.01 V
unc_intensity = np.full(len(intensity), unc_intensity)

def intensity_func(phi, inot, a):
    x = 2 * phi * a
    # Avoid division by zero
    result = np.ones_like(x)
    mask = np.abs(x) > 1e-10
    result[mask] = (np.sin(x[mask]) / x[mask])**2
    return inot * result

# FIT: intensity as a function of phi
popt, pcov = curve_fit(intensity_func, phi, intensity, sigma=unc_intensity, p0=(0.1, 0.00004), bounds=([0, 1e-6], [1, 1e-3]), absolute_sigma=False)
inot, a = popt
unc_inot, unc_a = np.sqrt(np.diag(pcov))

# Uncertainties kept at 1 sig fig, then the actual value matches that.
print(f"inot = {inot:.2e} ± {unc_inot:.1e}")
print(f"a = {a:.2e} ± {unc_a:.1e} m = {a*1000:.2f} ± {unc_a*1000:.2f} mm")

intensity_pred = intensity_func(phi, *popt)
residuals = intensity - intensity_pred  # In Volts
chi_sq = np.sum(((intensity - intensity_pred) / unc_intensity)**2)
dof = len(intensity) - 2
red_chi_sq = chi_sq / dof
unc_red_chi_sq = np.sqrt(2 / dof)

print(f"Reduced Chi Squared = {red_chi_sq:.1f} ± {unc_red_chi_sq:.1f}") 

beta = 2 * phi * a
unc_beta = 2 * unc_phi * a

plt.figure(figsize=(8, 6))
plt.errorbar(beta, intensity, xerr=unc_beta, yerr=unc_intensity,
             fmt='o', capsize=3, label='Data', color='blue')

x_fit = np.linspace(min(beta), max(beta), 500)
y_fit = inot * np.where(np.abs(x_fit) > 1e-10, (np.sin(x_fit) / x_fit)**2, 1)
plt.plot(x_fit, y_fit, color='red', label=f'Fit: y = {inot:.2e} * (sin(Phi) / Phi)^2')

plt.xlabel("Phi (dimensionless)")
plt.ylabel("Intensity (Volts)")
plt.title("Diffraction Intensity vs Phi")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

plt.figure(figsize=(8, 5))
plt.errorbar(beta, residuals, yerr=unc_intensity,
             fmt='o', capsize=3, color='green', label='Residuals')
plt.axhline(0, color='red', linestyle='--', label='0 (expected)')

plt.xlabel("Phi (dimensionless)")
plt.ylabel("Residual Intensity (Volts)")
plt.suptitle(f'Reduced Chi-Squared: {red_chi_sq:.1f} ± {unc_red_chi_sq:.1f}', fontsize=10)
plt.title("Diffraction Intensity vs Phi")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()