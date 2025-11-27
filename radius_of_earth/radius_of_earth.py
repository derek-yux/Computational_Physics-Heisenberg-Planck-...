import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

filename = "gravimeter.csv"
raw = np.loadtxt(filename, comments="#", delimiter=",", skiprows=2)

change_g = raw[:, 2]
unc_change_g = raw[:, 3]
change_r = raw[:, 6]
unc_change_r = raw[:, 7]

# Convert the meter_constant readings to units in m/s^2 by multiplying by the spec 0.10055 mGal/div
change_g = change_g * 0.10055
unc_change_g = unc_change_g * 0.10055
# Then, convert mGal to m/s^2
change_g = change_g * (0.00001)
unc_change_g = unc_change_g * (0.00001)


def func_linear(delta_r, a, b):
    return a * delta_r + b


# FIT: change_g as a function of change_r
popt, pcov = curve_fit(func_linear, change_r, change_g, 
                       p0=(-0.000003, 0.00001), 
                       sigma=unc_change_g, 
                       absolute_sigma=True)
a, b = popt
unc_a, unc_b = np.sqrt(np.diag(pcov))

# Uncertainties kept at 1 sig fig, then the actual value matches that.
print(f"a = {a:.2e} ± {unc_a:.1e}")
print(f"b = {b:.2e} ± {unc_b:.1e}")

change_g_pred = func_linear(change_r, *popt)
residuals = (change_g - change_g_pred) / unc_change_g
chi_sq = np.sum(residuals**2)
dof = len(change_g) - 2
red_chi_sq = chi_sq / dof
unc_red_chi_sq = np.sqrt(2 / dof)

print(f"Reduced Chi Squared = {red_chi_sq:.1f} ± {unc_red_chi_sq:.1f}")

g_surface = 9.804253 # Provided by the lab handout
R_earth = -2 * g_surface / a
unc_R_earth = R_earth * (unc_a / abs(a))

# Convert to kilometers
R_earth_km = R_earth / 1000
unc_R_earth_km = unc_R_earth / 1000

print(f"R_earth = {R_earth_km:.0f} ± {unc_R_earth_km:.0f} km")
print(f"R_earth = ({R_earth_km:.2f} ± {unc_R_earth_km:.2f}) × 10^3 km")

plt.figure(figsize=(8, 6))
plt.errorbar(change_r, change_g, xerr=unc_change_r, yerr=unc_change_g,
             fmt='o', capsize=3, label='Data', color='blue')

x_fit = np.linspace(min(change_r), max(change_r), 500)
y_fit = func_linear(x_fit, *popt)
plt.plot(x_fit, y_fit, color='red', label=f'Fit: y = {a:.2e}x + {b:.2e}')

plt.xlabel("Change in Radius (m)")
plt.ylabel("Change in g (divs)")
plt.title("Change in Gravity Measurements Over Change in Radius")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

plt.figure(figsize=(8, 5))
plt.errorbar(change_r, residuals, yerr=1,
             fmt='o', capsize=3, color='green', label='Residuals')
plt.axhline(0, color='red', linestyle='--', label='0 (expected)')

plt.xlabel("Change in Radius (m)")
plt.ylabel("Change in g (divs)")
plt.title("Differences in Fitted and Measured Changes in g")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
