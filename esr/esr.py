import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

filename = "esr.csv"
raw = np.loadtxt(filename, comments="#", delimiter=",", skiprows=1)

mean_freq = raw[:, 3]
upper_bound_freq = raw[:, 1]
lower_bound_freq = raw[:, 2]
current = raw[:, 0]
current = current / 2  # Convert to current through a single coil

# Uncertainty is 2% plus minus 10 digits for the 400mA range according to the spec sheet
unc_current = (current * 0.02) + 0.01
unc_mean_freq = upper_bound_freq - lower_bound_freq

mag_field = (4/5)**(3/2) * (4 * np.pi * 10**-7 * 320 / 0.0675) * current
unc_mag_field = (4/5)**(3/2) * (4 * np.pi * 10**-7 * 320 / 0.0675) * unc_current

def func_linear(mag_field, a, b):
    return a * mag_field + b

# FIT: mean_freq as a function of magnetic field
popt, pcov = curve_fit(func_linear, mag_field, mean_freq, sigma=unc_mean_freq, absolute_sigma=True)
a, b = popt
unc_a, unc_b = np.sqrt(np.diag(pcov))

# Uncertainties kept at 1 sig fig, then the actual value matches that.
print(f"a = {a:.2e} ± {unc_a:.1e}")
print(f"b = {b:.2e} ± {unc_b:.1e}")

mean_freq_pred = func_linear(mag_field, *popt)
residuals = (mean_freq - mean_freq_pred) / unc_mean_freq
chi_sq = np.sum(residuals**2)
dof = len(mean_freq) - 2
red_chi_sq = chi_sq / dof
unc_red_chi_sq = np.sqrt(2 / dof)

print(f"Reduced Chi Squared = {red_chi_sq:.1f} ± {unc_red_chi_sq:.1f}")

# Now, we will calculate the Landé g-factor
# First, let's calculate gamma.
gamma = 2 * np.pi * a * 10**6
unc_gamma = gamma * (unc_a / abs(a))
g_factor = gamma * 2 * 9.11 * 10**-31 / (1.6 * 10**-19)
unc_g_factor = g_factor * (unc_gamma / abs(gamma))
print(f"g-factor = {g_factor:.3f} ± {unc_g_factor:.3f}")   

plt.figure(figsize=(8, 6))
plt.errorbar(mag_field, mean_freq, xerr=unc_mag_field, yerr=unc_mean_freq,
             fmt='o', capsize=3, label='Data', color='blue')

x_fit = np.linspace(min(mag_field), max(mag_field), 500)
y_fit = func_linear(x_fit, *popt)
plt.plot(x_fit, y_fit, color='red', label=f'Fit: y = {a:.2e}x + {b:.2e}')

plt.xlabel("Magnetic Field (T)")
plt.ylabel("Resonance Frequency (MHz)")
plt.title("Resonance Frequencies for Different Magnetic Fields")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

plt.figure(figsize=(8, 5))
plt.errorbar(current, residuals, yerr=1,
             fmt='o', capsize=3, color='green', label='Residuals')
plt.axhline(0, color='red', linestyle='--', label='0 (expected)')

plt.xlabel("Magnetic Field (T)")
plt.ylabel("Resonance Frequency (MHz)")
plt.suptitle(f'Reduced Chi-Squared: {red_chi_sq:.1f} ± {unc_red_chi_sq:.1f}', fontsize=10)
plt.title("Resonance Frequencies for Different Magnetic Fields")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
