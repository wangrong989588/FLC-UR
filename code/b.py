import numpy as np
import matplotlib.pyplot as plt

# -----------------------------
# Schematic parameters (edit here)
# -----------------------------
Rup = 300.0      # half-width on hanging wall (m)
Rdn = 450.0      # half-width on footwall (m)
beta = 0.37      # correction strength
lam  = 1.00      # slip partition to footwall
kappa = 1.0      # scale factor in W(d)
p = 2.0          # shape in W(d)
Uz0 = 20.0       # nominal throw magnitude (m), schematic only

# -----------------------------
# Build a 1D profile crossing the fault at x=0
# -----------------------------
x = np.linspace(-1200, 1200, 2000)   # distance along profile
fault_x = 0.0

# Baseline surface Z1 (smooth, continuous)
Z1 = 1000 + 0.02*x + 5*np.sin(x/400.0)

# Select Rsel by side (x<0: hanging wall uses Rup, x>0: footwall uses Rdn)
Rsel = np.where(x < fault_x, Rup, Rdn)

# Band indicator: inside band only
in_band = ((x >= -Rup) & (x <= Rdn)).astype(float)

# Distance to fault
d = np.abs(x - fault_x)

# Distance-decay weight W(d)
W = np.exp(- (d / (kappa * Rsel + 1e-9))**p) * in_band

# A simple signed displacement field Uz(x) (schematic):
# Assign most correction to footwall when lam ~ 1
# hanging wall gets (1-lam) portion (can be near 0)
Uz = np.where(x < fault_x, -(1-lam)*Uz0, lam*Uz0)

# FLC correction applied only in band
ZFLC = Z1 + beta * W * Uz

# -----------------------------
# Plot
# -----------------------------
plt.figure(figsize=(8.5, 3.6))

# Band shading (two-sided half widths)
plt.axvspan(-Rup, 0, alpha=0.15)
plt.axvspan(0, Rdn, alpha=0.15)

# Fault line
plt.axvline(0, linewidth=1.5)

# Curves
plt.plot(x, Z1, linestyle="--", linewidth=2, label="Baseline surface Z1")
plt.plot(x, ZFLC, linewidth=2.5, label="FLC-corrected surface Z_FLC")

# Labels (English, for figure)
plt.text(-0.98*Rup, np.max(Z1)+8, "Hanging wall", fontsize=10)
plt.text(0.05*Rdn,  np.max(Z1)+8, "Footwall", fontsize=10)
plt.text(10, np.max(Z1)+16, "Fault trace", fontsize=10)

plt.xlabel("Distance along profile (m)")
plt.ylabel("Elevation (m)")
plt.legend(frameon=False, loc="lower right")

# Annotation about decay
plt.annotate("W(d) decays with distance",
             xy=(120, Z1[np.argmin(np.abs(x-120))]),
             xytext=(420, np.min(Z1)-10),
             arrowprops=dict(arrowstyle="->", lw=1.2),
             fontsize=10)

plt.tight_layout()
plt.savefig("Fig3_5_FLC_operator_schematic.pdf")
plt.savefig("Fig3_5_FLC_operator_schematic.svg")
plt.show()
