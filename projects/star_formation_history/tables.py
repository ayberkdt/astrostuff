"""Measured star formation rate densities and stellar mass densities, from Tables 1 and 2 of [MadauDickinson2014].

Numbers are log10 with their upper and lower errors, for the initial mass function of Salpeter and h = 0.7, Omega_m = 0.3.
From every table one measurement is taken for each volume of the sky and wavelength: surveys of the same fields are not
independent, and counting them twice would make every limit too narrow. What was left out is named below.
"""

from __future__ import annotations

# (lowest redshift, highest redshift, log10 rate, upper error, lower error) [solar masses / yr / Mpc^3], page 74
ULTRAVIOLET = {
    # left out: Wyder 2005 (same satellite and sky as the first line), Schiminovich 2005 and Dahlen 2007 (same redshifts
    # and partly the same fields as Cucciati 2012), Schenker 2013 (same field as Bouwens 2012)
    "Robotham and Driver 2011": [(0.03, 0.07, -1.77, 0.08, 0.09)],
    "Cucciati 2012": [
        (0.05, 0.2, -1.75, 0.18, 0.18), (0.2, 0.4, -1.55, 0.12, 0.12), (0.4, 0.6, -1.44, 0.10, 0.10),
        (0.6, 0.8, -1.24, 0.10, 0.10), (0.8, 1.0, -0.99, 0.09, 0.08), (1.0, 1.2, -0.94, 0.09, 0.09),
        (1.2, 1.7, -0.95, 0.15, 0.08), (1.7, 2.5, -0.75, 0.49, 0.09), (2.5, 3.5, -1.04, 0.26, 0.15),
        (3.5, 4.5, -1.69, 0.22, 0.32),
    ],
    "Reddy and Steidel 2009": [(1.9, 2.7, -0.75, 0.09, 0.11), (2.7, 3.4, -0.97, 0.11, 0.15)],
    # the table names the central redshifts 3.8, 4.9, 5.9, 7.0 and 7.9; the ranges end half-way between them
    "Bouwens 2012": [
        (3.3, 4.35, -1.29, 0.05, 0.05), (4.35, 5.4, -1.42, 0.06, 0.06), (5.4, 6.45, -1.65, 0.08, 0.08),
        (6.45, 7.45, -1.79, 0.10, 0.10), (7.45, 8.4, -2.09, 0.11, 0.11),
    ],
}  # fmt: skip
INFRARED = {
    # left out: Takeuchi 2003 (same satellite as the first line), Magnelli 2011 (same field as Magnelli 2013)
    "Sanders 2003": [(0.0, 0.06, -1.72, 0.02, 0.03)],
    "Magnelli 2013": [
        (0.4, 0.7, -1.22, 0.08, 0.11), (0.7, 1.0, -1.10, 0.10, 0.13), (1.0, 1.3, -0.96, 0.13, 0.20),
        (1.3, 1.8, -0.94, 0.13, 0.18), (1.8, 2.3, -0.80, 0.18, 0.15),
    ],
    "Gruppioni 2013": [
        (0.0, 0.3, -1.64, 0.09, 0.11), (0.3, 0.45, -1.42, 0.03, 0.04), (0.45, 0.6, -1.32, 0.05, 0.05),
        (0.6, 0.8, -1.14, 0.06, 0.06), (0.8, 1.0, -0.94, 0.05, 0.06), (1.0, 1.2, -0.81, 0.04, 0.05),
        (1.2, 1.7, -0.84, 0.04, 0.04), (1.7, 2.0, -0.86, 0.02, 0.03), (2.0, 2.5, -0.91, 0.09, 0.12),
        (2.5, 3.0, -0.86, 0.15, 0.23), (3.0, 4.2, -1.36, 0.23, 0.50),
    ],
}  # fmt: skip
# log10 of the mass density of stars [solar masses / Mpc^3], pages 75 and 76; one survey at a time is used
STELLAR_MASS = {
    "Moustakas 2013": [
        (0.0, 0.2, 8.59, 0.05, 0.05), (0.2, 0.3, 8.56, 0.09, 0.09), (0.3, 0.4, 8.59, 0.06, 0.06),
        (0.4, 0.5, 8.55, 0.08, 0.08),
    ],
    "Perez-Gonzalez 2008": [
        (0.0, 0.2, 8.75, 0.12, 0.12), (0.2, 0.4, 8.61, 0.06, 0.06), (0.4, 0.6, 8.57, 0.04, 0.04),
        (0.6, 0.8, 8.52, 0.05, 0.05), (0.8, 1.0, 8.44, 0.05, 0.05), (1.0, 1.3, 8.35, 0.05, 0.05),
        (1.3, 1.6, 8.18, 0.07, 0.07), (1.6, 2.0, 8.02, 0.07, 0.07), (2.0, 2.5, 7.87, 0.09, 0.09),
        (2.5, 3.0, 7.76, 0.18, 0.18), (3.0, 3.5, 7.63, 0.14, 0.14), (3.5, 4.0, 7.49, 0.13, 0.13),
    ],
    "Ilbert 2013": [
        (0.2, 0.5, 8.55, 0.08, 0.09), (0.5, 0.8, 8.47, 0.07, 0.08), (0.8, 1.1, 8.50, 0.08, 0.08),
        (1.1, 1.5, 8.34, 0.10, 0.07), (1.5, 2.0, 8.11, 0.05, 0.06), (2.0, 2.5, 7.87, 0.08, 0.08),
        (2.5, 3.0, 7.64, 0.15, 0.14), (3.0, 4.0, 7.24, 0.18, 0.20),
    ],
    "Muzzin 2013": [
        (0.2, 0.5, 8.61, 0.06, 0.06), (0.5, 1.0, 8.46, 0.03, 0.03), (1.0, 1.5, 8.22, 0.03, 0.03),
        (1.5, 2.0, 7.99, 0.05, 0.03), (2.0, 2.5, 7.63, 0.11, 0.04), (2.5, 3.0, 7.52, 0.13, 0.09),
        (3.0, 4.0, 6.84, 0.43, 0.20),
    ],
    # the table names the central redshifts; the ranges end half-way between them
    "Arnouts 2007": [
        (0.2, 0.4, 8.78, 0.12, 0.16), (0.4, 0.6, 8.64, 0.09, 0.11), (0.6, 0.8, 8.62, 0.08, 0.10),
        (0.8, 1.0, 8.70, 0.11, 0.15), (1.0, 1.225, 8.51, 0.08, 0.11), (1.225, 1.55, 8.39, 0.10, 0.13),
        (1.55, 1.95, 8.13, 0.10, 0.13),
    ],
}  # fmt: skip
