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

# Organize data by wavelength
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

# Modified power law with threshold
def model_powerlaw_threshold(v, a, b, V_threshold):
    V_eff = v - V_threshold
    result = np.zeros_like(v)
    mask = V_eff > 0
    result[mask] = a * V_eff[mask]**b
    return result

wl = 464

current_threshold = 0.01
mask_nonzero = i_dict[wl] > current_threshold
v_fit = v_dict[wl][mask_nonzero]
i_fit = i_dict[wl][mask_nonzero]
unc_i_fit = unc_i_dict[wl][mask_nonzero]

v_threshold_guess = v_dict[wl][np.where(i_dict[wl] > current_threshold)[0][0]] - 0.2

popt, pcov = curve_fit(
    model_powerlaw_threshold,
    v_fit,
    i_fit,
    p0=(0.1, 2.5, v_threshold_guess),
    sigma=unc_i_fit,
    absolute_sigma=True,
    maxfev=10000
)

a, b, V_threshold = popt
unc_a, unc_b, unc_V_threshold = np.sqrt(np.diag(pcov))

i_pred = model_powerlaw_threshold(v_fit, *popt)
residuals = i_fit - i_pred
chi_squared = np.sum((residuals / unc_i_fit)**2)
dof = len(i_fit) - len(popt)
reduced_chi_squared = chi_squared / dof

print(f"464 nm LED: V0 = {V_threshold:.4f} ± {unc_V_threshold:.4f} V  (Red. Chi^2 = {reduced_chi_squared:.2f})\n")

# Plot 464 nm
fig, ax = plt.subplots(figsize=(10, 6))
V_plot = np.linspace(v_threshold_guess - 0.5, max(v_dict[wl]), 300)

ax.errorbar(v_dict[wl], i_dict[wl], yerr=unc_i_dict[wl],
           fmt='o', label='Measured Current vs Voltage Data Points', alpha=0.6, markersize=5, capsize=3)
ax.plot(V_plot, model_powerlaw_threshold(V_plot, *popt), 'r-',
       label=f'Fit: I = {a:.3f}(V - {V_threshold:.2f})^{b:.2f}', linewidth=2)
ax.axvline(V_threshold, color='green', linestyle='--',
          label=f'Threshold V₀ = {V_threshold:.3f} V', alpha=0.7)
ax.set_xlabel("Voltage (V)", fontsize=13)
ax.set_ylabel("Current (mA)", fontsize=13)
ax.set_title(f"Power Law Fit - {wl} nm LED\n(Red. Chi^2 = {reduced_chi_squared:.2f})",
            fontsize=14)
ax.legend(fontsize=11)
ax.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# Residual plot for 464 nm (separate)
fig, ax = plt.subplots(figsize=(10, 4))

v_464_nonzero = v_dict[464][i_dict[464] > current_threshold]
i_464_nonzero = i_dict[464][i_dict[464] > current_threshold]
unc_i_464_nonzero = unc_i_dict[464][i_dict[464] > current_threshold]
i_pred_464 = model_powerlaw_threshold(v_464_nonzero, a, b, V_threshold)
residuals_464 = i_464_nonzero - i_pred_464

ax.errorbar(v_464_nonzero, residuals_464, yerr=unc_i_464_nonzero,
            fmt='o', markersize=5, capsize=3, color='blue', alpha=0.6, label='Residuals')
ax.axhline(0, color='red', linestyle='--', linewidth=1, label='Zero line')
ax.set_xlabel("Voltage (V)", fontsize=13)
ax.set_ylabel("Residuals (mA)", fontsize=13)
ax.set_title(f"Residuals - {wl} nm LED (Red. Chi^2 = {reduced_chi_squared:.2f})", fontsize=14)
ax.legend(fontsize=11)
ax.grid(alpha=0.3)

plt.tight_layout()
plt.show()

threshold_voltages = []
threshold_uncertainties = []
wavelengths_fitted = []

for wl in unique_wavelengths:
    try:
        mask_nonzero = i_dict[wl] > current_threshold
        v_fit = v_dict[wl][mask_nonzero]
        i_fit = i_dict[wl][mask_nonzero]
        unc_i_fit = unc_i_dict[wl][mask_nonzero]
        
        if len(v_fit) < 5:
            continue
        
        v_threshold_guess = v_dict[wl][np.where(i_dict[wl] > current_threshold)[0][0]] - 0.2
        
        popt, pcov = curve_fit(model_powerlaw_threshold, v_fit, i_fit, p0=(0.1, 2.5, v_threshold_guess), sigma=unc_i_fit, absolute_sigma=True, maxfev=10000)
        
        V_threshold = popt[2]
        unc_V_threshold = np.sqrt(pcov[2, 2])
        
        i_pred = model_powerlaw_threshold(v_fit, *popt)
        residuals = i_fit - i_pred
        chi_squared = np.sum((residuals / unc_i_fit)**2)
        dof = len(i_fit) - len(popt)
        reduced_chi_squared = chi_squared / dof
        
        threshold_voltages.append(V_threshold)
        threshold_uncertainties.append(unc_V_threshold)
        wavelengths_fitted.append(wl)
        
        print(f"{wl} nm: V0 = {V_threshold:.4f} ± {unc_V_threshold:.4f} V  (Red. Chi^2 = {reduced_chi_squared:.2f})")
        
    except Exception as e:
        print(f"{wl} nm: Fit failed.")

wavelengths_fitted = np.array(wavelengths_fitted)
threshold_voltages = np.array(threshold_voltages)
threshold_uncertainties = np.array(threshold_uncertainties)

c = 2.998e8
wavelengths_m = wavelengths_fitted * 1e-9
frequencies = c / wavelengths_m

def linear_model(f, slope, intercept):
    return slope * f + intercept

popt_linear, pcov_linear = curve_fit(linear_model, frequencies, threshold_voltages, sigma=threshold_uncertainties, absolute_sigma=True)

slope, intercept = popt_linear
unc_slope, unc_intercept = np.sqrt(np.diag(pcov_linear))

e = 1.602e-19
h_measured = slope * e
unc_h = unc_slope * e
print(unc_slope, unc_intercept)
h_accepted = 6.626e-34
phi_eV = -intercept
unc_phi_eV = unc_intercept
percent_error = abs(h_measured - h_accepted) / h_accepted * 100

print(f"h = {h_measured:.4e} ± {unc_h:.4e} J·s")
print(f"Percent error from theoretical Planck's constant= {percent_error:.2f}%")

# Plot V_threshold vs frequency
fig, ax = plt.subplots(figsize=(10, 7))

ax.errorbar(frequencies / 1e14, threshold_voltages, 
           yerr=threshold_uncertainties,
           fmt='o', markersize=8, capsize=5, capthick=2,
           label='Measured threshold voltages', color='blue', alpha=0.7)

f_plot = np.linspace(min(frequencies), max(frequencies), 200)
ax.plot(f_plot / 1e14, linear_model(f_plot, slope, intercept), 
       'r-', linewidth=2, 
       label=f'Linear fit: V₀ = ({slope:.4e})f + {intercept:.3f}')

ax.set_xlabel("Frequency (×10^14 Hz)", fontsize=14)
ax.set_ylabel("Threshold Voltage V0 (V)", fontsize=14)
ax.set_title(f"LED Threshold Voltage vs Frequency", 
            fontsize=15, pad=20)
ax.legend(fontsize=12)
ax.grid(alpha=0.3)

ax2 = ax.twiny()
ax2.set_xlim(ax.get_xlim())
wl_ticks = np.array([940, 860, 660, 590, 565, 505, 464])
f_ticks = c / (wl_ticks * 1e-9) / 1e14
ax2.set_xticks(f_ticks)
ax2.set_xticklabels([f"{wl}" for wl in wl_ticks])
ax2.set_xlabel("Wavelength (nm)", fontsize=14)

plt.tight_layout()
plt.show()

# Residual plot for V0 vs frequency (separate)
fig, ax = plt.subplots(figsize=(10, 4))

v_pred = linear_model(frequencies, slope, intercept)
residuals_v = threshold_voltages - v_pred

chi_squared_linear = np.sum((residuals_v / threshold_uncertainties)**2)
dof_linear = len(threshold_voltages) - 2
reduced_chi_squared_linear = chi_squared_linear / dof_linear

ax.errorbar(frequencies / 1e14, residuals_v, yerr=threshold_uncertainties,
            fmt='o', markersize=8, capsize=5, capthick=2, color='blue', alpha=0.7, label='Residuals')
ax.axhline(0, color='red', linestyle='--', linewidth=1, label='Zero line')
ax.set_xlabel("Frequency (×10^14 Hz)", fontsize=14)
ax.set_ylabel("Residuals (V)", fontsize=14)
ax.set_title(f"Residuals - Threshold Voltage vs Frequency (Red. Chi^2 = {reduced_chi_squared_linear:.2f})", fontsize=14)
ax.legend(fontsize=12)
ax.grid(alpha=0.3)

plt.tight_layout()
plt.show()