import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

# Load dataset
filename = "co2_temp_1000.csv"
raw = np.loadtxt(filename, delimiter=",", skiprows=1)

years = raw[:, 0] - 1000.0     # years since 1000
temp_means = raw[:, 1]        
temp_stds = raw[:, 2]         
co2_means = raw[:, 3]       
co2_stds = raw[:, 4]  

# Separate pre-industrial vs. industrial
# Divide at ~1769 CE (start of industrial revolution, Watt’s steam engine)
pre_ind_years = years[:769]     
pre_ind_temp_means = temp_means[:769]
pre_ind_temp_stds = temp_stds[:769]
pre_ind_co2_means = co2_means[:769]
pre_ind_co2_stds = co2_stds[:769]

ind_years = years[769:]        
ind_temp_means = temp_means[769:]
ind_temp_stds = temp_stds[769:]
ind_co2_means = co2_means[769:]
ind_co2_stds = co2_stds[769:]

# Histograms
plt.hist(pre_ind_temp_means, bins=30, alpha=0.6, label="Pre-Industrial ΔT")
plt.hist(ind_temp_means, bins=30, alpha=0.6, label="Industrial ΔT")
plt.axvline(x=0, color='red', linestyle='--', linewidth=2, label="ΔT = 0")
plt.xlabel("Temperature Difference ΔT From Mean of 1970-2000 (°C)")
plt.ylabel("Counts (out of 996 total years)")
plt.title("Distribution of Differences in Temperature From the Mean Temperature Of 1970-2000")
plt.legend()
plt.show()

plt.hist(pre_ind_co2_means, bins=30, alpha=0.6, label="Pre-Industrial C02")
plt.hist(ind_co2_means, bins=30, alpha=0.6, label="Industrial C02")
plt.axvline(x=np.mean(co2_means), color='red', linestyle='--', linewidth=2, label="Mean CO2")
plt.xlabel("Atmospheric CO₂ abundance (ppm)")
plt.ylabel("Counts (out of 996 total years)")
plt.title("Distribution of Global Atmospheric C02 Abundance")
plt.legend()
plt.show()

# Means and Standard Deviations
def report_stats(label, means, stds, units):
    mu = np.mean(means)
    sigma = np.mean(stds)
    print(f"{label}: mean = {mu:.3f} {units}, std = {sigma:.3f} {units}")
    return mu, sigma

pre_T_mu, pre_T_std = report_stats("Pre-Industrial Temperature", pre_ind_temp_means, pre_ind_temp_stds, "°C")
ind_T_mu, ind_T_std = report_stats("Industrial Temperature", ind_temp_means, ind_temp_stds, "°C")
pre_C_mu, pre_C_std = report_stats("Pre-Industrial CO₂", pre_ind_co2_means, pre_ind_co2_stds, "ppm")
ind_C_mu, ind_C_std = report_stats("Industrial CO₂", ind_co2_means, ind_co2_stds, "ppm")

# Overlap check
print("\nFinding overlaps:")
print(f"ΔT difference = {ind_T_mu - pre_T_mu:.3f} °C vs combined std {pre_T_std + ind_T_std:.3f} °C")
print(f"C02 difference = {ind_C_mu - pre_C_mu:.3f} ppm vs combined std {pre_C_std + ind_C_std:.3f} ppm")

# Fit delta t equals a natural log C (doesn't affect the shape whether I use this or log) + b
def temp_change(C, a, b):
    """Model: ΔT (°C) = a * ln(C ppm) + b"""
    return a * np.log(C) + b

popt, pcov = curve_fit(temp_change, co2_means, temp_means,
                       sigma=temp_stds, absolute_sigma=True)
perr = np.sqrt(np.diag(pcov))
a_fit, b_fit = popt
a_err, b_err = perr
print(f"\nFit results: a = {a_fit:.4f} ± {a_err:.4f}, b = {b_fit:.4f} ± {b_err:.4f}")

# Plot regression
plt.errorbar(np.log(co2_means), temp_means, yerr=temp_stds,
             fmt='o', alpha=0.5, label="Data (ΔT ± σ)")
plt.plot(np.log(co2_means), temp_change(co2_means, *popt), 'r-',
         label=r"Fit: $\Delta T = a \ln C + b$")
plt.xlabel(r"$\ln(\mathrm{CO}_2$ [ppm])")
plt.ylabel("ΔT (°C)")
plt.title("Temperature anomaly vs. CO₂ abundance")
plt.legend()
plt.show()

# Residuals
residuals = temp_means - temp_change(co2_means, *popt)

plt.axhline(0, color='black', lw=1)
plt.errorbar(np.log(co2_means), residuals, yerr=temp_stds,
             fmt='o', alpha=0.2, color='blue', label="Residuals ± σ")

plt.xlabel(r"$\ln(\mathrm{CO}_2$ [ppm])")
plt.ylabel("Residuals (°C)")
plt.title("Residuals of logarithmic fit with uncertainties")
plt.legend()
plt.show()

# Reduced chi-squared
chi2 = np.sum(((temp_means - temp_change(co2_means, *popt)) / temp_stds) ** 2)
dof = len(temp_means) - len(popt)
chi2_red = chi2 / dof
print(f"Reduced χ² = {chi2_red:.3f} (dof = {dof})")

# Doubling prediction
C0 = pre_C_mu   # baseline: pre-industrial mean CO₂
delta_T_double = a_fit * np.log(2)
delta_T_unc = a_err * np.log(2)

print(f"\nPredicted ΔT for doubling CO₂ from {C0:.1f} → {2*C0:.1f} ppm: "
      f"{delta_T_double:.3f} ± {delta_T_unc:.3f} °C")

# Find first decade where industrial CO₂ > pre-industrial mean + std
for i, yr in enumerate(ind_years):
    if ind_co2_means[i] > pre_C_mu + pre_C_std and ind_temp_means[i] > pre_T_mu + pre_T_std:
        print(f"Divergence begins around year {1000 + yr:.0f} CE")
        break
