"""Which black holes keep Carter's constant? A count for the Kerr metric and the alternatives that are tested against it.

Around a Kerr black hole a particle conserves its mass, energy, angular momentum about the axis and a fourth quantity, Carter's
constant, which makes its orbit regular. The constant is the square of a deeper object, a Killing-Yano form, which also
separates the Dirac equation. This script counts both for metrics that differ from Kerr's:

- how many quantities that are polynomials of degree 2 to 7 in the momenta are conserved and do not follow from the
  others (``kozmos.relativity.killing``, restricted to those that commute with the energy and the angular momentum);
- how many Killing-Yano forms of rank 2 and 3 exist (``kozmos.relativity.killing_yano``).

Each count is made at three places; different answers would stop the script. The search is numerical and local: evidence,
not a proof. ``projects/hidden_symmetry/proofs.py`` counts in exact arithmetic, for matter and for light.

Usage (about one minute):
    python projects/black_holes/carter_constant_survey.py

Output: ``projects/black_holes/carter_constant_survey.json``.
"""

from __future__ import annotations

import datetime as dt
import json
import platform
import time
from functools import partial
from pathlib import Path

import numpy as np

import kozmos
from kozmos.relativity.kerr_alternatives import (
    johannsen_metric,
    johannsen_psaltis_metric,
    kerr_sen_metric,
    rotating_bounce_metric,
)
from kozmos.relativity.killing import KillingResolutionError, killing_tensors, killing_vectors
from kozmos.relativity.killing_yano import killing_yano_forms
from kozmos.relativity.metrics import kerr_metric

OUT = Path(__file__).with_suffix(".json")
HIGHEST_DEGREE = 7
PLACES = ([0.0, 4.0, 1.1, 0.0], [0.0, 6.3, 0.7, 0.0], [0.0, 9.0, 1.3, 0.0])


def kerr_with_mass_function(x, mass_function, spin: float):
    """Kerr metric with M replaced by m(r): charged black holes (Kerr-Newman) and rotating regular ones."""
    return kerr_metric(x, mass_function(x[1]), spin)


def accelerating(x, mass: float, spin: float, acceleration: float):
    """[HouriYasui2015] Eq. (77)-(79) without charges and cosmological constant; coordinates (tau, r, p, sigma)."""
    r, p = x[1], np.cos(x[2])  # p between -a and a in the source for b = 0; here a cos(theta) / a
    p = spin * p
    s, o = r**2 + p**2, 1.0 / (1.0 - acceleration * p * r) ** 2
    q = -((spin * acceleration) ** 2) * r**4 + r**2 - 2.0 * mass * r + spin**2
    big_p = -((spin * acceleration) ** 2) * p**4 + 2.0 * acceleration * mass * p**3 - p**2 + spin**2
    slope = -spin * np.sin(x[2])
    zero = 0.0 * r
    return np.array(
        [
            [o * (big_p - q) / s, zero, zero, o * (q * p**2 + big_p * r**2) / s],
            [zero, o * s / q, zero, zero],
            [zero, zero, o * s / big_p * slope**2, zero],
            [o * (q * p**2 + big_p * r**2) / s, zero, zero, o * (big_p * r**4 - q * p**4) / s],
        ]
    )


SPACETIMES = {
    "Kerr": partial(kerr_metric, mass_geometric_m=1.0, spin_a_m=0.7),
    "Kerr-Newman, charge 0.5": partial(kerr_with_mass_function, mass_function=lambda r: 1.0 - 0.125 / r, spin=0.7),
    "regular black hole, m(r) = M r^3 / (r^3 + 0.5)": partial(
        kerr_with_mass_function, mass_function=lambda r: r**3 / (r**3 + 0.5), spin=0.7
    ),
    "Johannsen, four deviations": partial(
        johannsen_metric, mass_geometric_m=1.0, spin_a_m=0.7, alpha_13=0.8, alpha_22=0.6, alpha_52=0.5, epsilon_3=0.9
    ),
    "Kerr-Sen, Einstein frame, b = 0.2": partial(kerr_sen_metric, mass_geometric_m=1.0, spin_a_m=0.6, twist_b_m=0.2),
    "Kerr-Sen, string frame, b = 0.2": partial(
        kerr_sen_metric, mass_geometric_m=1.0, spin_a_m=0.6, twist_b_m=0.2, frame="string"
    ),
    "rotating Simpson-Visser, l = 0.8": partial(
        rotating_bounce_metric, mass_geometric_m=1.0, spin_a_m=0.7, bounce_length_m=0.8
    ),
    "Johannsen-Psaltis, epsilon_3 = 0.9": partial(
        johannsen_psaltis_metric, mass_geometric_m=1.0, spin_a_m=0.7, epsilon_3=0.9
    ),
    "Johannsen-Psaltis, epsilon_3 = 0.01": partial(
        johannsen_psaltis_metric, mass_geometric_m=1.0, spin_a_m=0.7, epsilon_3=0.01
    ),
    "accelerating Kerr, b = 0.02": partial(accelerating, mass=1.0, spin=0.7, acceleration=0.02),
}


def survey(metric) -> dict:
    found: dict[str, int] = {}
    margin, resolution = np.inf, 0.0
    vectors = {killing_vectors(metric, x).dimension for x in PLACES}
    for degree in range(2, HIGHEST_DEGREE + 1):
        answers = set()
        for x in PLACES:
            try:
                result = killing_tensors(metric, x, degree, ignorable=(0, 3))
            except KillingResolutionError:
                continue
            answers.add(result.irreducible)
            margin, resolution = min(margin, result.separation), max(resolution, result.resolution)
        if not answers:
            break
        if len(answers) > 1:
            raise RuntimeError(f"degree {degree}: different answers at different places: {answers}")
        found[str(degree)] = answers.pop()
    forms = {}
    for rank in (2, 3):
        results = [killing_yano_forms(metric, x, rank) for x in PLACES]
        numbers = {r.dimension for r in results}
        if len(numbers) > 1:
            raise RuntimeError(f"rank {rank}: different answers at different places: {numbers}")
        forms[str(rank)] = numbers.pop()
        margin = min(margin, *(r.separation for r in results))
        resolution = max(resolution, *(r.resolution for r in results))
    if len(vectors) > 1:
        raise RuntimeError(f"different numbers of Killing vectors at different places: {vectors}")
    return {
        "killing_vectors": vectors.pop(),
        "new_integrals_by_degree": found,
        "decided_up_to_degree": max(map(int, found)),
        "killing_yano_forms_by_rank": forms,
        "least_ratio_of_condition_to_rounding_error": float(margin),
        "weakest_condition_that_would_be_seen": float(resolution),
    }


def main() -> None:
    start = time.time()
    results = {}
    for name, metric in SPACETIMES.items():
        results[name] = r = survey(metric)
        print(
            f"{name:48s} {r['new_integrals_by_degree']}  forms {r['killing_yano_forms_by_rank']}  margin "
            f"{r['least_ratio_of_condition_to_rounding_error']:.1e}  ({time.time() - start:.0f} s)",
            flush=True,
        )
    record = {
        "time": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "duration_s": round(time.time() - start, 1),
        "code": {"kozmos": kozmos.__version__},
        "environment": {"python": platform.python_version(), "numpy": np.__version__},
        "places": [list(p) for p in PLACES],
        "meaning": "quantities that are polynomials of the given degree in the momenta, are conserved along geodesics, commute "
        "with the energy and L_z, and do not follow from the mass, the energy, L_z and those of lower degree; the search is "
        "numerical and local",
        "results": results,
    }
    OUT.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT} ({record['duration_s']} s)")


if __name__ == "__main__":
    main()
