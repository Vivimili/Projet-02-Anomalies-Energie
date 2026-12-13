"""
Generate a physics-grounded synthetic PV time-series dataset.

This emulates the schema and fault taxonomy of the public Solar PV Anomaly
Detection Dataset on Kaggle (Isuru, CC BY 4.0). External download was not
possible from this sandbox (network policy blocks kaggle/mendeley/zenodo),
so we generate a faithful synthetic surrogate from the same five-parameter
single-diode model the original dataset is built around.

Generated columns:
    timestamp, V, I, G, T_mod, T_amb, P, label, fault_type

Fault classes (matching the public dataset taxonomy):
    0 normal
    1 partial_shading
    2 inverter_disconnection
    3 module_degradation
    4 sensor_spike
"""

import numpy as np
import pandas as pd
from pathlib import Path

rng = np.random.default_rng(42)

# ---------- Physical constants & module parameters ----------
# Generic 60-cell polycrystalline module @ STC (matches 1.2 kW array reference)
Q = 1.602176634e-19         # C
K = 1.380649e-23            # J/K
NS = 60                     # cells in series
# Reference single-diode params (typical commercial mc-Si module)
ISC_REF = 8.40              # A
VOC_REF = 37.5              # V
IMP_REF = 7.85              # A
VMP_REF = 30.7              # V
ALPHA_I = 0.0005            # A/K (Isc temp coef)
BETA_V = -0.32              # V/K (Voc temp coef)
EG = 1.121                  # eV bandgap (Si)
T_REF = 298.15              # K (25 C)
G_REF = 1000.0              # W/m^2

# Extracted-once five-parameter SDM at STC (typical mc-Si)
N_DIODE = 1.30              # ideality
RS = 0.221                  # ohm (series)
RP = 415.0                  # ohm (shunt)
I0_REF = 9.8e-10            # A (saturation @ Tref)
IPH_REF = ISC_REF           # photocurrent @ STC


def sdm_iv(V, G, T_mod_C,
           Iph_ref=IPH_REF, I0_ref=I0_REF, Rs=RS, Rp=RP, n=N_DIODE):
    """
    Five-parameter single-diode model. Returns current I (A) at terminal V (V),
    irradiance G (W/m^2), and module temperature T_mod (deg C).
    Uses Newton iteration on the implicit equation.
    """
    T = T_mod_C + 273.15
    Vt = n * NS * K * T / Q

    # Temperature & irradiance scaling
    Iph = (G / G_REF) * (Iph_ref + ALPHA_I * (T - T_REF))
    I0 = I0_ref * (T / T_REF) ** 3 * np.exp(EG * Q / (n * K) * (1 / T_REF - 1 / T))

    I = np.full_like(V, 0.5 * Iph)
    for _ in range(40):
        exp_term = np.exp(np.clip((V + I * Rs) / Vt, -50, 50))
        f = Iph - I0 * (exp_term - 1.0) - (V + I * Rs) / Rp - I
        df = -I0 * exp_term * Rs / Vt - Rs / Rp - 1.0
        I = I - f / df
    return np.clip(I, 0.0, None)


def mpp_iv(G, T_mod_C, **kw):
    """Find max-power-point (V, I, P) by scanning."""
    V = np.linspace(0.1, VOC_REF * 1.15, 220)
    I = sdm_iv(V, G, T_mod_C, **kw)
    P = V * I
    k = np.argmax(P)
    return V[k], I[k], P[k]


# ---------- Time grid: 60 days @ 1-min cadence ----------
N_DAYS = 60
SAMPLES_PER_DAY = 1440  # 1-min cadence
N = N_DAYS * SAMPLES_PER_DAY
print(f"Generating {N:,} samples ({N_DAYS} days @ 1-min cadence)")

t = np.arange(N)
day_idx = t // SAMPLES_PER_DAY
minute_of_day = t % SAMPLES_PER_DAY
hour = minute_of_day / 60.0

# ---------- Irradiance (clear-sky cosine model + clouds + noise) ----------
solar_hour_angle = (hour - 12.0) * np.pi / 12.0
G_clear = 1000.0 * np.maximum(0.0, np.cos(solar_hour_angle * 1.4))

# Random cloud-attenuation events
cloud_mask = np.ones(N)
n_cloud_events = N_DAYS * 4
for _ in range(n_cloud_events):
    center = rng.integers(0, N)
    width = rng.integers(20, 240)        # 20 min to 4 h
    depth = rng.uniform(0.2, 0.8)
    start, end = max(0, center - width // 2), min(N, center + width // 2)
    cloud_mask[start:end] *= depth

G = G_clear * cloud_mask
G += rng.normal(0, 8, N)
G = np.clip(G, 0.0, 1200.0)

# Ambient & module temperature (NOCT-style coupling)
T_amb_daily = 22.0 + 8.0 * np.sin((hour - 6) * np.pi / 12.0)
T_amb = T_amb_daily + rng.normal(0, 1.5, N)
T_mod = T_amb + 0.035 * G + rng.normal(0, 1.0, N)

# ---------- Build healthy V, I, P under MPPT ----------
print("Computing MPPT operating points (this is the slow step)...")
V = np.zeros(N)
I = np.zeros(N)
P = np.zeros(N)

# Pre-compute MPP lookup over the (G, T) grid for speed
G_grid = np.linspace(0, 1200, 49)
T_grid = np.linspace(0, 75, 16)
Vm_lut = np.zeros((len(G_grid), len(T_grid)))
Im_lut = np.zeros_like(Vm_lut)
for i, g in enumerate(G_grid):
    for j, tt in enumerate(T_grid):
        if g < 5:
            Vm_lut[i, j] = 0.0
            Im_lut[i, j] = 0.0
        else:
            v, ii, _ = mpp_iv(g, tt)
            Vm_lut[i, j] = v
            Im_lut[i, j] = ii

from scipy.interpolate import RegularGridInterpolator
fV = RegularGridInterpolator((G_grid, T_grid), Vm_lut, bounds_error=False, fill_value=0.0)
fI = RegularGridInterpolator((G_grid, T_grid), Im_lut, bounds_error=False, fill_value=0.0)

pts = np.column_stack([np.clip(G, 0, 1200), np.clip(T_mod, 0, 75)])
V = fV(pts) + rng.normal(0, 0.15, N)
I = fI(pts) + rng.normal(0, 0.03, N)
night = G < 5.0
V[night] = 0.0
I[night] = 0.0
P = V * I

# ---------- Inject faults ----------
label = np.zeros(N, dtype=np.int8)
fault_type = np.zeros(N, dtype=np.int8)

def inject(start, end, ftype, n):
    label[start:end] = 1
    fault_type[start:end] = ftype

# Class 1: partial shading -> reduce I by 25-55%, increase ripple
for day in range(5, N_DAYS, 7):
    s = day * SAMPLES_PER_DAY + rng.integers(540, 900)
    e = s + rng.integers(60, 240)
    factor = rng.uniform(0.45, 0.75)
    I[s:e] *= factor
    I[s:e] += rng.normal(0, 0.4, e - s)
    P[s:e] = V[s:e] * I[s:e]
    inject(s, e, 1, e - s)

# Class 2: inverter disconnection -> V and I collapse, daytime
for day in range(3, N_DAYS, 11):
    s = day * SAMPLES_PER_DAY + rng.integers(600, 1080)
    e = s + rng.integers(30, 180)
    V[s:e] = rng.normal(0.5, 0.2, e - s)
    I[s:e] = rng.normal(0.0, 0.05, e - s)
    P[s:e] = V[s:e] * I[s:e]
    inject(s, e, 2, e - s)

# Class 3: gradual degradation -> persistent low-yield band (entire day-segment)
for day in range(15, N_DAYS, 13):
    s = day * SAMPLES_PER_DAY + 360       # 6am
    e = day * SAMPLES_PER_DAY + 1200      # 8pm
    deg = rng.uniform(0.75, 0.88)
    I[s:e] *= deg
    P[s:e] = V[s:e] * I[s:e]
    inject(s, e, 3, e - s)

# Class 4: sensor spike -> outlier in one or two channels
n_spikes = N // 2000
for _ in range(n_spikes):
    k = rng.integers(0, N)
    ch = rng.integers(0, 3)
    if ch == 0:
        V[k] += rng.choice([-1, 1]) * rng.uniform(8, 18)
    elif ch == 1:
        I[k] += rng.choice([-1, 1]) * rng.uniform(2, 5)
    else:
        G[k] += rng.choice([-1, 1]) * rng.uniform(200, 400)
    P[k] = V[k] * I[k]
    label[k] = 1
    fault_type[k] = 4

# ---------- Diurnal phase features (used by the model) ----------
t_sine = np.sin(2 * np.pi * minute_of_day / SAMPLES_PER_DAY)
t_cosine = np.cos(2 * np.pi * minute_of_day / SAMPLES_PER_DAY)

# ---------- Assemble & save ----------
df = pd.DataFrame({
    "t": t.astype(np.int32),
    "V": V.astype(np.float32),
    "I": I.astype(np.float32),
    "G": G.astype(np.float32),
    "T_mod": T_mod.astype(np.float32),
    "T_amb": T_amb.astype(np.float32),
    "P": P.astype(np.float32),
    "t_sin": t_sine.astype(np.float32),
    "t_cos": t_cosine.astype(np.float32),
    "label": label,
    "fault_type": fault_type,
})

out = Path(__file__).resolve().parent.parent / "data"
out.mkdir(parents=True, exist_ok=True)
df.to_csv(out / "pv_sdm.csv", index=False)

# Summary statistics
print("\n=== Dataset summary ===")
print(f"Total samples: {len(df):,}")
print(f"Healthy samples: {(label == 0).sum():,} ({(label == 0).mean()*100:.2f}%)")
print(f"Faulty samples:  {(label == 1).sum():,} ({(label == 1).mean()*100:.2f}%)")
print("\nFault distribution:")
for code, name in [(0, "normal"), (1, "partial_shading"),
                   (2, "inverter_disconnection"), (3, "module_degradation"),
                   (4, "sensor_spike")]:
    n = (fault_type == code).sum()
    print(f"  [{code}] {name:25s}: {n:>8,} ({n/len(df)*100:.2f}%)")

print(f"\nFile saved: {out/'pv_sdm.csv'}")
print(f"File size: {(out/'pv_sdm.csv').stat().st_size/1024:.1f} KB")
