"""Units and conversions.

DiffCG works in GROMACS units: nm, ps, amu (g/mol), kJ/mol, K, elementary charge. Pressure is stored as
kJ mol^-1 nm^-3 and reported in bar. Inputs in other unit systems (LAMMPS ``real``: Angstrom, kcal/mol, fs)
are converted where they are read or written, never inside the numerical core.
"""

AVOGADRO = 6.02214076e23  # 1/mol (exact, SI 2019)
BOLTZMANN = 8.314462618e-3  # kJ mol^-1 K^-1 (molar gas constant R)

# 1 kJ mol^-1 nm^-3 = 1e3 J / (N_A * 1e-27 m^3) = 1e3 / (N_A * 1e-27) Pa = 16.6054 bar
BAR_PER_KJ_MOL_NM3 = 1.0e3 / (AVOGADRO * 1.0e-27) / 1.0e5
# 1 amu nm^-3 = 1e-3 kg / N_A / 1e-27 m^3 -> g/cm^3 (1 kg/m^3 = 1e-3 g/cm^3)
G_CM3_PER_AMU_NM3 = 1.0e-3 / AVOGADRO / 1.0e-27 * 1.0e-3

NM_PER_ANGSTROM = 0.1
KJ_PER_KCAL = 4.184
PS_PER_FS = 1.0e-3


def kT(temperature):
    """Thermal energy k_B T in kJ/mol for a temperature in K."""
    return BOLTZMANN * temperature


def bar_to_internal(pressure_bar):
    """Pressure in bar -> kJ mol^-1 nm^-3."""
    return pressure_bar / BAR_PER_KJ_MOL_NM3


def internal_to_bar(pressure):
    """Pressure in kJ mol^-1 nm^-3 -> bar."""
    return pressure * BAR_PER_KJ_MOL_NM3


def density_g_cm3(total_mass_amu, volume_nm3):
    """Mass density in g/cm^3 from a total mass in amu and a volume in nm^3."""
    return total_mass_amu / volume_nm3 * G_CM3_PER_AMU_NM3
