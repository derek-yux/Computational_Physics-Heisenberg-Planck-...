import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

filename = "method_2.csv"
raw = np.loadtxt(filename, comments="#", delimiter=",", skiprows=1)

time = raw[:, 0]
voltage = raw[:, 1]
unc_v = raw[:, 2]
unc_t = raw[:, 3]

# Exponential decay model!
def exp_decay(t, V0, rc):
    return V0 * np.exp(-t / rc)

# Our physical components' values that help us get an initial theoretical guess for RC
R = 2700.0
C = 1.0e-6
rc_nominal = R * C

V0_1 = float(voltage[0])
# At t = RC, voltage drops to V0/e ≈ 0.37*V0
# Find where voltage is roughly 37% of initial value
target_voltage = 0.37 * V0_1
idx = np.argmin(np.abs(voltage - target_voltage))
rc0_1 = float(time[idx])

print(f"Initial guesses: V0 = {V0_1:.2f} V, RC = {rc0_1:.4f} ms")

# Fit with better initial guess
popt, pcov = curve_fit(exp_decay, time, voltage, 
                       p0=(V0_1, rc0_1), 
                       sigma=unc_v, 
                       absolute_sigma=True,
                       bounds=([0, 0], [10, 10]))

V0, rc = popt
unc_V0, unc_rc = np.sqrt(np.diag(pcov))

# Uncertainties kept at 1 sig fig, then the actual value matches that.
print(f"V0 = {V0:.2f} ± {unc_V0:.2f} V")
print(f"RC = {rc:.4f} ± {unc_rc:.4f} s")

predicted = exp_decay(time, *popt)
residuals = (voltage - predicted) / unc_v
chi_sq = np.sum(residuals**2)
dof = len(voltage) - 2  # 2 parameters
red_chi_sq = chi_sq / dof
unc_red_chi_sq = np.sqrt(2 / dof)

# Once again, keeping only one significant figure for the uncertainty and having the value match it.
print(f"Reduced Chi Squared = {red_chi_sq:.1f} ± {unc_red_chi_sq:.1f}")

# Main plot: Voltage vs Time with extended fit line
fig1, ax1 = plt.subplots(figsize=(10, 6))
ax1.errorbar(time, voltage, xerr=unc_t, yerr=unc_v,
             fmt='o', color='blue', markersize=5, capsize=3, 
             label='Data', zorder=2)

# Create smooth curve for plotting
t_smooth = np.linspace(0, time.max(), 500)
ax1.plot(t_smooth, exp_decay(t_smooth, *popt),
         'r-', linewidth=2, label=f'Fit: V = {V0:.2f}·exp(-t/{rc:.4f})', 
         zorder=3)
ax1.set_xlabel('Time (ms)', fontsize=12)
ax1.set_ylabel('Voltage (V)', fontsize=12)
ax1.set_title('RC Circuit: Voltage vs Time (Exponential Decay)', fontsize=14, fontweight='bold')
ax1.legend(fontsize=10)
ax1.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# Residuals plot
residuals_plot = voltage - exp_decay(time, *popt)

fig2, ax2 = plt.subplots(figsize=(10, 4))
ax2.errorbar(time, residuals_plot, yerr=unc_v,
             fmt='o', color='blue', markersize=5, capsize=3)
ax2.axhline(y=0, color='r', linestyle='--', linewidth=1)
ax2.set_xlabel('Time (ms)', fontsize=12)
ax2.set_ylabel('Residuals (V)', fontsize=12)
ax2.set_title(f'Residuals (χ²_red = {red_chi_sq:.3f})', fontsize=11)
ax2.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()