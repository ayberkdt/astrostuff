# Maps of assumptions

Each file here writes down one piece of physics of this library as assumptions and the results that should follow. [YKN](https://github.com/ayberkdt/YKN) checks in exact algebra that they do, says which assumption each result needs, and what becomes of the result without it.

| File | Statement | What the map adds |
|---|---|---|
| [symmetric_dark_energy](symmetric_dark_energy.theory.toml) | For the potential with slope √(3/2), w = a^(3/2) exp(−√(3/8) φ) grows evenly in time. | For any other slope s the rate of change is exactly w″ = (3/4 − √(3/8) s) V w. The result does not need the value of the matter density, but it does need matter without pressure. |
| [galaxy_spin](galaxy_spin.theory.toml) | A force that is the same in all directions keeps the angular momentum. | With a tide diag(T1, T2, T3) it becomes l.x′ = r.y r.z (T2 − T3), and so on: only differences between the axes of the tide make a galaxy spin. |
| [light_ring](light_ring.theory.toml) | The light ring of a black hole stays at 3 m whatever the cosmological constant is. | The size of the shadow does depend on it: 1/b² = 1/(27 m²) − Λ/3. |

```
python -m pip install git+https://github.com/ayberkdt/YKN
ykn theory check theories/galaxy_spin.theory.toml
ykn theory needs theories/galaxy_spin.theory.toml conserved
```

The same statements are tested with numbers in `tests/unit/test_noether_dark_energy.py`, `tests/unit/test_angular_momentum.py` and `tests/unit/test_light_rings.py`; `tests/oracle/test_theories.py` runs YKN on the files if it is installed.
