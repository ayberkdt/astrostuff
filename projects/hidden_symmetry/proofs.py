"""Proofs that black holes, planets and galaxies have no further conserved quantity of a given kind.

Two surveys of this repository (``projects/black_holes/carter_constant_survey.py``, ``projects/galaxies/third_integral.py``)
count conserved quantities that are polynomials in the momenta, in floating point. Where they find none, that is evidence.
Here the same fields are treated in exact arithmetic (``kozmos.relativity.killing_exact``,
``kozmos.mechanics.integrability``): the equations for such a quantity are expanded around one point, and their solutions are
counted modulo a prime number. The count can only be too large. If it equals the number of products of the quantities that
are known, there are no others: this is a proof, up to an error in the program, for every field of this list with the
parameters given.

For the spacetimes the same is done for light, which conserves more than matter because its H is zero: quantities are counted
up to multiples of the metric (``conformal_killing_tensor_bound``).

Usage (about ten minutes):
    python projects/hidden_symmetry/proofs.py

Output: ``projects/hidden_symmetry/proofs.json``.
"""

from __future__ import annotations

import datetime as dt
import json
import platform
import sys
import time
from collections.abc import Callable
from fractions import Fraction as F
from functools import partial
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "black_holes"))
from carter_constant_survey import accelerating, kerr_with_mass_function

import kozmos
from kozmos.core.finite_field import ExactNumber as X
from kozmos.core.finite_field import RationalAngle
from kozmos.galaxies.potentials import (
    hernquist_potential,
    kuzmin_kutuzov_potential,
    logarithmic_potential,
    miyamoto_nagai_potential,
)
from kozmos.mechanics.axisymmetric import two_centre_potential, vinti_potential, zonal_potential
from kozmos.mechanics.integrability import IntegralBound, axisymmetric_integral_bound, polynomial_integral_bound
from kozmos.relativity.kerr_alternatives import (
    johannsen_metric,
    johannsen_psaltis_metric,
    kerr_sen_metric,
    rotating_bounce_metric,
)
from kozmos.relativity.killing_exact import (
    KillingBound,
    conformal_killing_tensor_bound,
    independent_products,
    killing_tensor_bound,
)
from kozmos.relativity.metrics import kerr_metric
from kozmos.relativity.prolate_metrics import tomimatsu_sato_metric, zipoy_voorhees_metric

OUT = Path(__file__).with_suffix(".json")
OUTSIDE = [0, 4, RationalAngle(F(1, 2)), 0]  # t, r, theta with cos(theta) = 3/5, phi
PROLATE = [0, F(1, 2), 2, 0]  # t, x, y, phi, the point of [KruglikovMatveev2012] and [Vollmer2016]
CARTER = "one, quadratic"

# name: metric, point, degrees of the conserved quantities that are known, highest degree, published proof
SPACETIMES: dict[str, tuple] = {
    "Kerr, a = 9/10": (partial(kerr_metric, mass_geometric_m=1, spin_a_m=X("9/10")), OUTSIDE, CARTER, 12, "4"),
    "Kerr-Newman, a = 7/10, Q = 1/2": (
        partial(kerr_with_mass_function, mass_function=lambda r: 1 - X("1/8") / r, spin=X("7/10")), OUTSIDE, CARTER, 12, "",
    ),
    "Johannsen, a = 7/10, four deviations": (
        partial(johannsen_metric, mass_geometric_m=1, spin_a_m=X("7/10"), alpha_13=X("1/2"), alpha_22=X("3/10"),
                alpha_52=X("1/5"), epsilon_3=X("2/5")), OUTSIDE, CARTER, 12, "",
    ),
    "Kerr-Sen (Einstein frame), a = 7/10, b = 1/4": (
        partial(kerr_sen_metric, mass_geometric_m=1, spin_a_m=X("7/10"), twist_b_m=X("1/4")), OUTSIDE, CARTER, 12, "",
    ),
    "rotating Simpson-Visser, a = 7/10, l = 3": (
        partial(rotating_bounce_metric, mass_geometric_m=1, spin_a_m=X("7/10"), bounce_length_m=3), OUTSIDE, CARTER, 12, "",
    ),
    "Johannsen-Psaltis, a = 1/2, epsilon_3 = 1/4": (
        partial(johannsen_psaltis_metric, mass_geometric_m=1, spin_a_m=X("1/2"), epsilon_3=X("1/4")), OUTSIDE, "", 12, "",
    ),
    "accelerating Kerr, a = 1/2, acceleration 1/10": (
        partial(accelerating, mass=1, spin=X("1/2"), acceleration=X("1/10")), OUTSIDE, "", 12, "9, without rotation",
    ),
    "Zipoy-Voorhees, delta = 2": (partial(zipoy_voorhees_metric, delta=2), PROLATE, "", 17, "11"),
    "Zipoy-Voorhees, delta = 3": (partial(zipoy_voorhees_metric, delta=3), PROLATE, "", 12, ""),
    "Tomimatsu-Sato, delta = 2, p = 3/5": (
        partial(tomimatsu_sato_metric, p=X("3/5"), q=X("4/5")), PROLATE, "", 12, "7",
    ),
}  # fmt: skip

LIGHT_ONLY = ("accelerating Kerr, a = 1/2, acceleration 1/10",)  # [KubiznakKrtous2007] Eq. (17)


def milky_way(radius, height, flattening):
    """``milky_way_potential_km2_s2`` with exact numbers for its parameters and G = 4.30091e-6 kpc (km/s)^2 per solar mass."""
    disc = miyamoto_nagai_potential(radius, height, 430091, X("6.5"), X("0.26"))
    bulge = hernquist_potential(radius, height, X("146230.94"), X("0.7"))
    return disc + bulge + logarithmic_potential(radius, height, X("131.5"), 12, flattening)


# name: potential, radius and height of the point, known third integral, highest degree
AXISYMMETRIC: dict[str, tuple] = {
    "sphere (isochrone)": (partial(kuzmin_kutuzov_potential, gm=1, a=1, c=1), (3, 2), CARTER, 10),
    "Kuzmin-Kutuzov disc, c/a = 1/2": (partial(kuzmin_kutuzov_potential, gm=1, a=2, c=1), (3, 2), CARTER, 10),
    "two fixed centres": (partial(two_centre_potential, gm_1=1, gm_2=2, half_distance=1), (3, 2), CARTER, 10),
    "Vinti's planet": (partial(vinti_potential, gm=1, focal_radius=1), (3, 2), CARTER, 10),
    "planet with J2 = 1/8 only": (
        partial(zonal_potential, gm=1, reference_radius=1, coefficients={2: F(1, 8)}), (3, 4), "", 10,
    ),
    "Miyamoto-Nagai disc, b/a = 3/7": (partial(miyamoto_nagai_potential, gm=1, a=7, b=3), (5, 4), "", 16),
    "Miyamoto-Nagai disc, b/a = 1/25": (partial(miyamoto_nagai_potential, gm=1, a=25, b=1), (3, 2), "", 10),
    "logarithmic halo, q = 3/4": (partial(logarithmic_potential, v=1, d=F(1, 2), q=F(3, 4)), (3, 2), "", 10),
    "Milky Way of Helmi (2004), q = 4/5": (
        partial(milky_way, flattening=X("4/5")), (8, F(1, 2)), "", 10,
    ),
    "Milky Way of Helmi (2004), q = 1": (partial(milky_way, flattening=1), (8, F(1, 2)), "", 10),
}  # fmt: skip


def henon_heiles(q):
    return (q[0] ** 2 + q[1] ** 2) / 2 + q[0] ** 2 * q[1] - q[1] ** 3 / 3


def by_valence(search: Callable[..., KillingBound], metric, point, known: list[int], highest: int) -> dict:
    """Killing tensors of every valence against the products of the known ones; stops where they are not equal."""
    start = time.time()
    bounds, products, rational, proved = {}, {}, True, 0
    for valence in range(1, highest + 1):
        found = search(metric, point, valence, ignorable=(0, 3))
        bounds[valence], products[valence] = found.bound, independent_products(known, valence)
        rational &= found.rational
        if found.bound != products[valence]:
            break
        proved = valence
    return {
        "nothing_else_up_to_degree": proved,
        "bound_by_degree": bounds,
        "products_of_known_quantities_by_degree": products,
        "all_square_roots_rational_at_the_point": bool(rational),
        "seconds": round(time.time() - start, 1),
    }


def up_to_degree(bound: Callable[[int], IntegralBound], known: list[int], highest: int) -> dict:
    """Integrals of motion of all degrees up to the highest one at once, against the polynomials in the known ones."""
    start = time.time()
    found = bound(highest)
    products = sum(independent_products(known, d) for d in range(highest + 1))
    return {
        "nothing_else_up_to_degree": highest if found.bound == products else 0,
        "bound": found.bound,
        "polynomials_in_the_known_quantities": products,
        "all_square_roots_rational_at_the_point": bool(found.search.rational),
        "seconds": round(time.time() - start, 1),
    }


def main() -> None:
    start = time.time()
    results: dict[str, dict] = {
        "spacetimes": {},
        "spacetimes, light": {},
        "axisymmetric potentials": {},
        "plane potentials": {},
    }

    def add(kind: str, name: str, entry: dict, **more: str) -> None:
        results[kind][name] = {**more, **entry}
        print(f"{kind}: {name}: {entry['nothing_else_up_to_degree']} ({entry['seconds']} s)", flush=True)

    for name, (metric, point, further, highest, published) in SPACETIMES.items():
        entry = by_valence(killing_tensor_bound, metric, point, [1, 1, 2] + [2] * bool(further), highest)
        add("spacetimes", name, entry, known_beyond_the_symmetries=further or "none", published_proof_up_to=published)
        for_light = further or (CARTER if name in LIGHT_ONLY else "")
        entry = by_valence(
            conformal_killing_tensor_bound, metric, point, [1, 1] + [2] * bool(for_light), min(highest, 12)
        )
        add("spacetimes, light", name, entry, known_beyond_the_symmetries=for_light or "none")
    for name, (potential, place, further, highest) in AXISYMMETRIC.items():
        entry = up_to_degree(
            partial(axisymmetric_integral_bound, potential, *place), [1, 2] + [2] * bool(further), highest
        )
        add("axisymmetric potentials", name, entry, known_beyond_the_symmetries=further or "none")
    plane = partial(polynomial_integral_bound, henon_heiles, [F(2, 3), F(5, 7)])
    add("plane potentials", "Henon-Heiles", up_to_degree(plane, [2], 16), known_beyond_the_symmetries="none")

    record = {
        "time": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "duration_s": round(time.time() - start, 1),
        "code": {"kozmos": kozmos.__version__},
        "environment": {"python": platform.python_version(), "numpy": np.__version__},
        "meaning": "up to this degree in the momenta all conserved quantities that are polynomials (for spacetimes: that "
        "commute with the energy and the angular momentum) are products of the known ones",
        "results": results,
    }
    OUT.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT} ({record['duration_s']} s)")


if __name__ == "__main__":
    main()
