import time
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt 
import scipy.constants as const 
from scipy.stats import qmc
from scipy.stats import binned_statistic
import pandas as pd
from petitRADTRANS.radtrans import Radtrans

OUTPUT_DIRECTORY = Path(__file__).resolve().parents[1] / "ExoSyn"
OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)

N = 3000 #number of planets generated
SEED = 42
rng = np.random.default_rng(SEED)


ranges = {
    'planet_radius_rearth':  (0.8,  1.8,  'lin'),
    'bulk_density_gcc':      (3.0,  8.0,  'lin'),
    'star_radius_rsun':      (0.10, 0.50, 'lin'),
    'temperature_K':         (200., 400., 'lin'),
    'surface_pressure_bar':  (1e-5, 30.,  'log'),

    'vmr_O2':  (1e-3, 0.3,  'log'),
    'vmr_O3':  (3e-8, 1e-4, 'log'),
    'vmr_CH4': (1e-8, 1e-2, 'log'),
    'vmr_CO2': (1e-8, 1e-1, 'log'),
    'vmr_H2O': (1e-9, 1e-2, 'log'),
    'vmr_SO2': (3e-8, 1e-4, 'log'),
    'vmr_CO':  (1e-7, 0.1,  'log'), # upper end: ~1% abiotic-O2 scenarios
    'vmr_H2S': (3e-7, 1e-3, 'log'),
}
unit = qmc.LatinHypercube(d=len(ranges), seed=SEED).random(N)
params = {}
for j, (name, (lo, hi, scale)) in enumerate(ranges.items()):
    params[name] = (10 ** (np.log10(lo) + unit[:, j] * (np.log10(hi) - np.log10(lo)))
                    if scale == 'log' else lo + unit[:, j] * (hi - lo))
df = pd.DataFrame(params)

G, R_E, R_S = 6.674e-8, 6.371e8, 6.957e10
df['planet_mass_mearth'] = (df.bulk_density_gcc * (4/3) * np.pi
                            * (df.planet_radius_rearth * R_E) ** 3 / 5.972e27)
df['gravity_cgs'] = (4/3) * np.pi * G * df.bulk_density_gcc * df.planet_radius_rearth * R_E

gases = ['O2', 'O3', 'CH4', 'CO2', 'H2O', 'SO2', 'CO', 'H2S']
for g in gases:
    df[f'present_{g}'] = rng.random(N) >= 0.25

df['present_O3'] &= df['present_O2']                # O3 requires O2
df['present_H2S'] &= df['vmr_O2'] < 1e-3            # H2S is quickly oxidized, it's forbidden alongside abundant O2.

# Filler gas: exactly half the planets get a CO2-dominated atmosphere
df['filler'] = 'N2'
df.loc[rng.choice(N, size=N // 2, replace=False), 'filler'] = 'CO2'
is_co2 = df.filler == 'CO2'
df.loc[is_co2, 'present_CO2'] = True                # CO2 is never "absent" when it is the filler

for g in gases:
    df.loc[~df[f'present_{g}'], f'vmr_{g}'] = 0.0

others = [f'vmr_{g}' for g in gases if g != 'CO2']
df['vmr_N2'] = 0.0
# N2-filler planets: CO2 stays a sampled trace gas, N2 takes the remainder
df.loc[~is_co2, 'vmr_N2'] = 1.0 - df.loc[~is_co2, others + ['vmr_CO2']].sum(axis=1)
# CO2-filler planets: CO2 takes whatever the other gases leave, no N2
df.loc[is_co2, 'vmr_CO2'] = 1.0 - df.loc[is_co2, others].sum(axis=1)
assert (df.loc[~is_co2, 'vmr_N2'] > 0).all() and (df.vmr_CO2[is_co2] > 0).all()

mu_i = {'N2': 28.014, 'O2': 31.998, 'O3': 47.997, 'CO2': 44.010, 'CH4': 16.043,
        'H2O': 18.015, 'SO2': 64.066, 'CO': 28.010, 'H2S': 34.081}   # g/mol
df['mean_molar_mass'] = sum(df[f'vmr_{k}'] * m for k, m in mu_i.items())

prt_name = {g: g for g in mu_i}
prt_name['CO'] = 'CO-NatAbund'
species = ['O2', 'O3', 'CH4', 'CO2', 'H2O', 'SO2', 'CO-NatAbund', 'H2S']

radtrans = Radtrans(
    pressures=np.logspace(-6, 2, 100),
    line_species=species,
    rayleigh_species=['N2', 'O2', 'CO2'],                              # added CO2
    gas_continuum_contributors=['N2--N2', 'O2--O2', 'N2--O2', 'CO2--CO2'],  # added CO2--CO2
    wavelength_boundaries=[0.5, 5.5],
)
n_layers = radtrans.pressures.size






#Turns these 3000 prospective planets into spectra

def run_one(row):
    "Calculate one planet's transmission spectrum and return its wavelengths and transit depth in ppm."
    mu = row.mean_molar_mass
    mass_fractions = {prt_name[k]: (mu_i[k] / mu) * max(row[f'vmr_{k}'], 1e-30)
                                   * np.ones(n_layers)
                      for k in mu_i}
    wl, radii, _ = radtrans.calculate_transit_radii(
        temperatures=row.temperature_K * np.ones(n_layers),
        mass_fractions=mass_fractions,
        mean_molar_masses=mu * np.ones(n_layers),
        reference_gravity=row.gravity_cgs,
        planet_radius=row.planet_radius_rearth * R_E,
        reference_pressure=row.surface_pressure_bar,
        opaque_cloud_top_pressure=row.surface_pressure_bar,
    )
    return wl, (radii / (row.star_radius_rsun * R_S)) ** 2 * 1e6

t0 = time.time()
for i in range(5):
    wavelengths, _ = run_one(df.iloc[i])
print(f"{(time.time() - t0) / 5:.2f} s per spectrum -> ~{(time.time() - t0) / 5 * N / 60:.0f} min total")

spectra = np.full((N, wavelengths.size), np.nan)
failed = []
for i in range(N):
    try:
        _, spectra[i] = run_one(df.iloc[i])
    except Exception as e:
        failed.append((i, str(e)))
    if (i + 1) % 250 == 0:                          # checkpoint
        np.savez_compressed(OUTPUT_DIRECTORY / f'spectra_checkpoint_S{SEED}.npz', spectra=spectra, wavelengths=wavelengths)
        print(f"{i + 1}/{N} done")

# ---------- 4. Save ----------
df.to_csv(OUTPUT_DIRECTORY / f'spectra_params_S{SEED}.csv', index_label='id')
np.savez_compressed(OUTPUT_DIRECTORY / f'spectra_S{SEED}.npz',
                    spectra_ppm=spectra,
                    wavelength_cm=wavelengths)
print(f"{len(failed)} failures")