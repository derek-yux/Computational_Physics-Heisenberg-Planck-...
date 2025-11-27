import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

filename = "ledplanckconstant.csv"
raw = np.loadtxt(filename, comments="#", delimiter=",", skiprows=1)

all_v_led = raw[:, 2]
all_unc_v = raw[:, 4]
all_i_out = raw[:, 1]
all_unc_i = raw[:, 3]
wavelen = raw[:, 0]
unique_wavelengths = np.unique(wavelen)
v_dict = {}
unc_v_dict = {}
i_dict = {}
unc_i_dict = {}
for wl in unique_wavelengths:
    mask = wavelen == wl
    v_dict[wl] = all_v_led[mask]
    unc_v_dict[wl] = all_unc_v[mask]
    i_dict[wl] = all_i_out[mask]
    unc_i_dict[wl] = all_unc_i[mask]

def model_powerlaw(v, a, b, c):
    return a * v**b + c

popt, pcov = curve_fit(model_powerlaw, v_dict[464], i_dict[464], p0=(1.0, 0.7, 0), sigma=unc_i_dict[464], absolute_sigma=True)

a, b, c = popt

print(f"a = {a:.3f}, b = {b:.3f}")

# Plot
V_fit = np.linspace(0, 7.5, 200)
plt.scatter(v_dict[464], i_dict[464], label='Data')
plt.plot(V_fit, model_powerlaw(V_fit, *popt), 'r--', label='Fit')
plt.xlabel("Voltage (V)")
plt.ylabel("Current (arbitrary units)")
plt.legend()
plt.show()

# v_smooth = np.linspace(v_led.min(), v_led.max(), 200)

# fig3, ax3 = plt.subplots(figsize=(10, 6))
# ax3.errorbar(v_led, i_out, xerr=unc_v, yerr=unc_i,
#              fmt='o', color='blue', markersize=5, capsize=3,
#              label='Data', zorder=2)
# ax3.plot(v_smooth, model_powerlaw(v_smooth, a, b),
#          'r-', linewidth=2, label=f'Fit: I = {a:.2f}·V^{b:.3f}',
#          zorder=3)
# ax3.set_xlabel('Voltage (V)', fontsize=12)
# ax3.set_ylabel('Current (mA)', fontsize=12)
# ax3.set_title('Linear Scale: Current vs Voltage', fontsize=14, fontweight='bold')
# ax3.legend(fontsize=10)
# ax3.grid(True, alpha=0.3)
# plt.tight_layout()
# plt.show()


# i_log_pred = model_loglog(v_logged, *popt)
# residuals = (i_logged - i_log_pred) / unc_i
# chi_sq = np.sum(residuals**2)
# dof = len(v_led) - 2
# red_chi_sq = chi_sq / dof
# unc_red_chi_sq = np.sqrt(2 / dof)

# # Once again, keeping only one significant figure for the uncertainty and having the value match it.
# print(f"Reduced Chi Squared = {red_chi_sq:.1f} ± {unc_red_chi_sq:.1f}")

# residuals_plot = i_logged - model_loglog(v_logged, *popt)

# fig2, ax2 = plt.subplots(figsize=(10, 4))
# ax2.errorbar(v_logged, residuals_plot, yerr=unc_i_logged,
#              fmt='o', color='blue', markersize=5, capsize=3)
# ax2.axhline(y=0, color='r', linestyle='--', linewidth=1)
# ax2.set_xlabel('log(V) [log(Volts)]', fontsize=12)
# ax2.set_ylabel('Residuals of log(I) [log(Amps)]', fontsize=12)
# ax2.set_title(f'Residuals (χ
              
# plt.show()