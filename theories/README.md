# Maps of assumptions

Each file here writes down one piece of physics of this library as assumptions and the results that should follow. [YKN](https://github.com/ayberkdt/YKN) checks in exact algebra that they do, says which assumption each result needs, and what becomes of the result without it.

## Results

| File | Statement | What the map adds |
|---|---|---|
| [hubble_constant](hubble_constant.theory.toml) | Oscillations and calibrated supernovae at the same redshift measure the sound horizon: r = a d_L / (1 + z). | The late history of the expansion drops out, so no dark energy can change this number. It does need the reciprocity of the two distances: if a share q of the light arrives, r = a √q d_L / (1 + z). |
| [neutrino_temperature](neutrino_temperature.theory.toml) | The neutrinos of the first minutes are cooler than the light: T_ν³ = 4/11 T³. | Without the assumption that no entropy leaks into them, T_ν³ = 4 T³ / (11 − 7 e) for a share e. The effective number 3.044 of neutrinos stands for this leak. |
| [symmetric_dark_energy](symmetric_dark_energy.theory.toml) | For the potential with slope √(3/2), w = a^(3/2) exp(−√(3/8) φ) grows evenly in time. | For any other slope s the rate of change is exactly w″ = (3/4 − √(3/8) s) V w. The result does not need the value of the matter density, but it does need matter without pressure. |
| [phantom_phase](phantom_phase.theory.toml) | The density of a dark energy that is a canonical field never rises while the universe expands: ρ′ = −3 H φ′². | If the matter gives it the energy Q per time, it becomes ρ′ = −3 H φ′² + Q: an effective phantom phase does not need a phantom. The limits of `kozmos.limits` assume Q = 0. |
| [galaxy_spin](galaxy_spin.theory.toml) | A force that is the same in all directions keeps the angular momentum. | With a tide diag(T1, T2, T3) it becomes l.x′ = r.y r.z (T2 − T3), and so on: only differences between the axes of the tide make a galaxy spin. |
| [light_ring](light_ring.theory.toml) | The light ring of a black hole stays at 3 m whatever the cosmological constant is. | The size of the shadow does depend on it: 1/b² = 1/(27 m²) − Λ/3. |
| [charges](charges.theory.toml) | Komar's mass inside a sphere around a charged black hole is m − Q²/r. | It needs the slope of the metric and nothing else; without charge the radius drops out. |
| [waves_in_stars](waves_in_stars.theory.toml) | The frequency that couples sound to buoyancy in a polytrope is c (1/r + (n + 7/2)/10 · f′/f). | [Leclerc2022] prints 7/3 in place of 7/2 and, for the buoyancy, 2/3 in place of 2/5; its own Eq. (3) gives the numbers here. |
| [third_integral](third_integral.theory.toml) | A star between two fixed masses keeps L₁·L₂ − 2a (GM₁ z₁/r₁ − GM₂ z₂/r₂). | Neither the angular momentum about the one mass nor that about the other is conserved. The masses must stand still. |
| [first_law](first_law.theory.toml) | dM = T dS for a black hole with rotation, charge and a negative cosmological constant, at constant J and Q. | The mass formula and the temperature, two functions of the library, belong to each other. |
| [accretion](accretion.theory.toml) | All black holes grow at the same rate: the time for a factor e does not contain the mass. | An error δ in the balance of light and gravity goes into the time with the factor c² η r² / (G L (η − 1) m_p). |
| [black_holes](black_holes.theory.toml) | Horizon, light ring, shadow and last stable orbit are 2, 3, 3√3 and 6 G M / c². | Which of them need the metric of Kerr and which only that of Schwarzschild. |
| [special_relativity](special_relativity.theory.toml) | The Lorentz factor and the energy of a particle, from the interval and the mass shell. | |
| [orbits](orbits.theory.toml) | The speed on an orbit, and the eccentricity from energy and angular momentum. | |
| [weak_field](weak_field.theory.toml) | The precession of a gyroscope on a circular orbit. | |
| [spectral_lines](spectral_lines.theory.toml) | The velocity from the shift of a line, the resolution in km/s. | |
| [stars](stars.theory.toml) | Time of free fall, limit of the luminosity, critical rotation. | |
| [potentials](potentials.theory.toml) | Only definitions, for the code below. | |

## The code computes the same

A part `[code.NAME]` names a function of the library, what its arguments are called in the theory, and which quantity it returns. YKN reads the source code of the function as a formula, without running it, and derives it from the assumptions. This holds for 47 functions. It covers the formula, not the rounding, the checks of the input or the units of an argument that the file does not name.

| File | Functions |
|---|---|
| accretion | `black_holes.accretion`: `eddington_luminosity_w`, `eddington_accretion_rate_kg_s`, `accretion_luminosity_w`, `salpeter_time_s` |
| black_holes | `black_holes.basics`: `gravitational_radius_m`, `schwarzschild_radius_m`, `photon_sphere_radius_m`, `critical_impact_parameter_m`, `shadow_angular_diameter_uas`, `schwarzschild_isco_radius_m`, `kerr_horizon_radius_rg`, `kerr_ergosphere_radius_rg` |
| first_law | `black_holes.thermodynamic_topology`: `kerr_newman_ads_mass`, `kerr_newman_ads_temperature` |
| orbits | `ephemeris.kepler`: `orbital_period_s`, `orbital_speed_m_s`; `mechanics.energy`: `escape_speed_m_s` |
| potentials | `galaxies.potentials`: `hernquist_potential`, `miyamoto_nagai_potential`, `logarithmic_potential`; `mechanics.axisymmetric`: `two_centre_potential` |
| special_relativity | `relativity.special`: `lorentz_factor`, `dilated_time_s`, `proper_time_s`, `contracted_length_m`, `velocity_from_rapidity_m_s`, `add_velocities_collinear_m_s`, `total_energy_j`, `energy_from_momentum_j` |
| spectral_lines | `spectroscopy.wavelengths`: `radial_velocity_from_wavelengths`, `doppler_shifted_wavelength`, `resolving_power`, `velocity_resolution_km_s`, `resolving_power_from_velocity`; `cosmology.distances`: `doppler_redshift`, `doppler_velocity_km_s` |
| stars | `stars.scaling`: `luminosity_w`, `surface_gravity_m_s2`, `mean_density_kg_m3`, `free_fall_time_s`, `eddington_luminosity_w`, `critical_angular_velocity_rad_s`; `mechanics.energy`: `uniform_sphere_binding_energy_j` |
| waves_in_stars | `waves.stellar`: `acoustic_buoyant_frequency` |
| weak_field | `relativity.weak_field`: `static_clock_ratio`, `schwarzschild_clock_ratio`, `geodetic_precession_circular_rad_s` |

```
python -m pip install git+https://github.com/ayberkdt/YKN
ykn theory check theories/galaxy_spin.theory.toml             # do the results and the functions follow?
ykn theory needs theories/galaxy_spin.theory.toml conserved   # which assumptions are needed, and what happens without them?
ykn read kozmos.relativity.special.lorentz_factor             # a function as a formula
ykn docs                                                      # every formula in a docstring against its code
```

The same statements are tested with numbers in `tests/unit`; `tests/oracle/test_theories.py` runs YKN on the files if it is installed, and so does the workflow `claims.yml`.

What YKN could not do here (version of December 2026): it does not read `~(...)`, checks joined with `&` or `|`, or the form `x[()]`, which this library uses only where a function would not return a number for a number without it; a check of the input is therefore written `not np.all(...)`. A literal in place of 2π is not 2π, so the constants of the angles are written as expressions of `math.pi`. `ykn docs` compares 40 of the 282 formulas that it finds in docstrings and finds none that differs; most of the others use letters for constants or arguments, such as G, c or r_G, that the code does not have. The parts `[code.NAME]` above do that comparison for 47 functions.
