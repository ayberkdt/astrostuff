"""The cosmic microwave background from first principles, in NumPy.

>>> from kozmos.cmb import Universe, cmb_spectra
>>> universe = Universe(h=0.6736, omega_b=0.02237, omega_c=0.1200, optical_depth=0.0544)
>>> spectra = cmb_spectra(universe, ln_amplitude=3.044, tilt=0.9649)  # about ten seconds
>>> spectra.tt[220]  # microkelvin squared; the index is the multipole

A complete Einstein-Boltzmann solver: recombination of helium and hydrogen, photons, polarization, massless and massive
neutrinos, baryons, dark matter and dark energy in linear theory, the line-of-sight integral, gravitational lensing. The
spectra agree with CAMB to 0.1 %, which changes the chi-square of the Planck data by less than 1.

Two things are easy here that are hard elsewhere. The density of the dark energy, the ionization history and the potential of
a scalar field (``with_scalar_field``) are plain functions, so that a question like "what if recombination had been different"
is one line of Python. And there is no tight-coupling approximation that would have to be adapted to such a change.
"""

from kozmos.cmb.lensing import lens_spectra, reduced_wigner_d
from kozmos.cmb.perturbations import ModeFunctions, mode_functions
from kozmos.cmb.recombination import (
    IonizationHistory,
    helium_recombination_coefficient,
    hydrogen_recombination_coefficient,
    ionization_history,
    reionization_fraction,
)
from kozmos.cmb.scalar_field import FieldMotion, with_scalar_field
from kozmos.cmb.spectra import (
    Spectra,
    TransferFunctions,
    cmb_spectra,
    lensing_potential,
    matter_power,
    primordial_power,
    transfer_functions,
)
from kozmos.cmb.universe import Universe, fermi_dirac_nodes

__all__ = [
    "FieldMotion",
    "IonizationHistory",
    "ModeFunctions",
    "Spectra",
    "TransferFunctions",
    "Universe",
    "cmb_spectra",
    "fermi_dirac_nodes",
    "helium_recombination_coefficient",
    "hydrogen_recombination_coefficient",
    "ionization_history",
    "lens_spectra",
    "lensing_potential",
    "matter_power",
    "mode_functions",
    "primordial_power",
    "reduced_wigner_d",
    "reionization_fraction",
    "transfer_functions",
    "with_scalar_field",
]
