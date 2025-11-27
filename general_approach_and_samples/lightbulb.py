import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

filename = "lightbulb_data.csv"
raw = np.loadtxt(filename, comments="#", delimiter=",", skiprows=1)

v_lightbulb = raw[:, 0]
unc_v = raw[:, 1]
i_out = raw[:, 2]
unc_i = raw[:, 3]

# I will be plotting a log-log plot for a nice, linear graph! Also, it reduces dependency on initial parameter guesses, as is specified in the manual.
v_logged = np.log(v_lightbulb)
i_logged = np.log(i_out)
unc_v_logged = unc_v / np.abs(v_lightbulb)
unc_i_logged = unc_i / np.abs(i_out)

def model_loglog(v_log, a, b):
    return b * v_log + np.log(a)

popt, pcov = curve_fit(model_loglog, v_logged, i_logged, p0=(5, 0.5), sigma=unc_i_logged, absolute_sigma=True)
a, b = popt
unc_a, unc_b = np.sqrt(np.diag(pcov))

# Uncertainties kept at 1 sig fig, then the actual value matches that.
print(f"a = {a:.2f} ± {unc_a:.2f}")
print(f"b = {b:.4f} ± {unc_b:.4f}")

i_log_pred = model_loglog(v_logged, *popt)
residuals = (i_logged - i_log_pred) / unc_i
chi_sq = np.sum(residuals**2)
dof = len(v_lightbulb) - 2
red_chi_sq = chi_sq / dof
unc_red_chi_sq = np.sqrt(2 / dof)

# Once again, keeping only one significant figure for the uncertainty and having the value match it.
print(f"Reduced Chi Squared = {red_chi_sq:.1f} ± {unc_red_chi_sq:.1f}")

v_smooth_log = np.linspace(v_logged.min(), v_logged.max(), 200)

# # I will call the first plot ax1 as to modify it and refer to it easier
fig1, ax1 = plt.subplots(figsize=(10, 6))
ax1.errorbar(v_logged, i_logged, xerr=unc_v_logged, yerr=unc_i_logged,
             fmt='o', color='blue', markersize=5, capsize=3, 
             label='Data', zorder=2)
ax1.plot(v_smooth_log, model_loglog(v_smooth_log, *popt),
         'r-', linewidth=2, label=f'Fit: log(I) = {b:.3f}·log(V) + {np.log(a):.3f}', 
         zorder=3)
ax1.set_xlabel('log(V) [log(Volts)]', fontsize=12)
ax1.set_ylabel('log(I) [log(Amps)]', fontsize=12)
ax1.set_title('Log-Log Plot: Current vs Voltage', fontsize=14, fontweight='bold')
ax1.legend(fontsize=10)
ax1.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

residuals_plot = i_logged - model_loglog(v_logged, *popt)

fig2, ax2 = plt.subplots(figsize=(10, 4))
ax2.errorbar(v_logged, residuals_plot, yerr=unc_i_logged,
             fmt='o', color='blue', markersize=5, capsize=3)
ax2.axhline(y=0, color='r', linestyle='--', linewidth=1)
ax2.set_xlabel('log(V) [log(Volts)]', fontsize=12)
ax2.set_ylabel('Residuals of log(I) [log(Amps)]', fontsize=12)
ax2.set_title(f'Residuals (χ²_red = {red_chi_sq:.3f})', fontsize=11)
ax2.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# # Linear plot with original data
def model_powerlaw(v, a, b):
    return a * v**b

v_smooth = np.linspace(v_lightbulb.min(), v_lightbulb.max(), 200)

fig3, ax3 = plt.subplots(figsize=(10, 6))
ax3.errorbar(v_lightbulb, i_out, xerr=unc_v, yerr=unc_i,
             fmt='o', color='blue', markersize=5, capsize=3,
             label='Data', zorder=2)
ax3.plot(v_smooth, model_powerlaw(v_smooth, a, b),
         'r-', linewidth=2, label=f'Fit: I = {a:.2f}·V^{b:.3f}',
         zorder=3)
ax3.set_xlabel('Voltage (V)', fontsize=12)
ax3.set_ylabel('Current (mA)', fontsize=12)
ax3.set_title('Linear Scale: Current vs Voltage', fontsize=14, fontweight='bold')
ax3.legend(fontsize=10)
ax3.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()