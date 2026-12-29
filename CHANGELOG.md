# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- Tests (pytest, in `tests/`): function-level tests of each module, and regression tests of the systems of
  the examples against stored reference results (`tests/MMS/references/`). The default run takes about
  1 min; `--runslow` adds the slow systems, `--examples` the tests of the examples.
- `CITATION.cff` (citation metadata for GitHub and Zenodo).
- The changelog in the documentation.
- `oscilate.verbose()` (module `oscilate.messages`) turns the progress messages off (`verbose(False)`) or on,
  or sets their level (`verbose("DEBUG")`).

### Changed
- The project is called oscilate (no capital letters), like the package: new URLs of the repository
  (https://github.com/VinceECN/oscilate) and of the documentation (https://vinceecn.github.io/oscilate/).
- Packaging: `pyproject.toml` only. The version is written in `pyproject.toml` only; `oscilate.__version__`
  is read from the metadata of the installed package.
- Python 3.10 or later is required.
- `ipython` is no longer listed as a dependency (it is installed with `ipykernel`).
- `requirements.txt` is saved in UTF-8 (it was UTF-16).
- The logo reads "oscilate", and its text is converted to paths (displayed the same without its fonts).
- Documentation: module docstrings (notations, workflow), numpy-style docstrings completed (types, defaults,
  stored results), architecture diagram with the new class names.
- Messages: the progress messages are written with `logging` (shown by default, as before); doubtful or
  incomplete results give a warning (`warnings.warn`).
- **Breaking:** the calls that cannot give a result raise a `ValueError` instead of printing a message and
  returning: `sol_x_polar` with an order above `Ne`, `MultipleScalesComplex` on a system not in complex form,
  `solve_forced` on an oscillator that is not forced, `stability_analysis_forced` before `solve_forced`,
  `bifurcation_curves` and `trace_curves` without a stability analysis or with an unknown `sol_type`, and
  `solve_poly2` on a polynomial that is not of degree 2 (it returned `None`).
- The solution is rewritten in polar form without `simplify` (new method `polar_form`): 10 to 60 times
  faster (e.g. 25 s -> 0.6 s for the Duffing oscillator in complex form at `Ne=5`), and the result is a sum
  of harmonics (a term in `sin(omega t)**2` could appear before).
- The steps of the MMS that do not depend on the form (`apply_MMS`, `forcing_MMS`, `compute_EqO`,
  `secular_analysis`) are written once, in `MultipleScalesSystem`, the few lines depending on the form being
  written for each form; the steps made of the unknowns (`asymptotic_series`, `system_t0`, `sol_order_0`,
  `secular_equations`, `sol_higher_order`) are written in each subclass, with `x` or `z`. The names of the
  results are unchanged (`mms.sol.xO`, `mms.zO`, ...), and so are the results. The form is given by the new
  class attribute `form` (`"oscillator"` or `"complex"`).
- `apply_MMS` extracts the harmonics of the solution (`mms.sol.x_harmonics`) in oscillator form too, not only
  in complex form.
- **Breaking:** `sol_higher_order(io, ix)` reads the equations and unknowns in t0 from the object
  (`mms.EqO_t0`, `mms.xO_t0` or `mms.zO_t0`) instead of taking them as arguments.
- The long methods `stability_analysis_forced`, `solve_phase`, `secular_analysis` and `solve_BBC` are split
  into steps (`secular_equations`, `secular_term`, `BBC_equation`, and private methods); the results are
  unchanged.
- **Breaking:** `apply_MMS` and `sol_x_polar` rewrite all the orders of the solution in polar form by default
  (`orders_polar="all"`; it was 0, the leading order only), so `mms.sol.x` is the whole solution. The orders
  not rewritten are `None` in `mms.sol.xO_polar` (and in `ss.sol.xO`, `ss.sol_BBC.xO`, `ss.sol_LC.xO`) instead
  of 0.
- **Breaking:** `stability_analysis_forced` no longer adds its substitutions to `ss.sub.sub_solve_forced`: the
  substitutions of the solution it uses are stored in `ss.sub.sub_solve_stab`.
- `ss.sol_BBC` and `ss.sol_LC` no longer hold a copy of the solutions of every oscillator before
  `solve_BBC` or `solve_LC` (they were not used); their `x_harmonics` is a `SolHarmonics`.
- `solve_forced` starts a new forced response (`ss.sol_forced`), replacing the previous one and its stability
  analysis.
- **Breaking:** classes renamed in PascalCase (acronyms in capitals): `Dynamical_system` -> `DynamicalSystem`,
  `Multiple_scales_system` -> `MultipleScalesSystem`, `Multiple_scales_oscillator` -> `MultipleScalesOscillator`,
  `Multiple_scales_complex` -> `MultipleScalesComplex`, `Steady_state` -> `SteadyState`, `Backbone_curve` ->
  `BackboneCurve`, `Frequency_response_curve` -> `FrequencyResponseCurve`, `Amplitude_response_curve` ->
  `AmplitudeResponseCurve`, `Transient_response` -> `TransientResponse`, `Limit_cycle` -> `LimitCycle`, and the
  result classes (`Sol_SS` -> `SolSS`, `Sol_forced` -> `SolForced`, `Sol_bbc` -> `SolBBC`, `Sol_LC` -> `SolLC`,
  `Coord_MMS_oscillator` -> `CoordMMSOscillator`, ...).
- **Breaking:** the acronym BBC (backbone curve) is written in capitals, like LC: `solve_bbc` -> `solve_BBC`
  (and `solve_BBC_x`, `solve_BBC_xmax`), `ss.sol_bbc` -> `ss.sol_BBC`, `sol_type="bbc"` -> `sol_type="BBC"`
  (`bifurcation_curves`, `trace_curves`), `FrequencyResponseCurve.plot(bbc=...)` -> `plot(BBC=...)`.
- **Breaking:** functions renamed: `Chain_rule_dfdt` -> `chain_rule_dfdt`, `Chain_rule_d2fdt2` ->
  `chain_rule_d2fdt2`, `Jacobian_polar` -> `jacobian_polar`, `Jacobian_cartesian` -> `jacobian_cartesian`,
  `numpise_*` -> `evaluate_*` (in `visualisation`).
- **Breaking:** the argument and attribute `eps_pow_0` of `MultipleScalesOscillator` and
  `MultipleScalesComplex` (order of the leading term of the series) is renamed `amplitude_scaling`, like the
  scalings of `scale_parameters`.

### Fixed
- `solve_transient` without initial conditions: the default dict of initial conditions was shared by all the
  calls (filled by the first one). The mutable defaults of `solve_bbc` (`c`) and `stability_analysis_forced`
  (`kwargs_bif`) are replaced by `None` as well.

- `solve_forced` on an oscillator that is not forced failed with an `IndexError`; it stops after the phase if
  no analytical solution is found (it failed in `solve_sigma`).
- A second stability analysis of the same forced response failed in Cartesian coordinates (`IndexError`), and
  added the same substitutions again in polar coordinates.
- `solve_BBC` and `solve_LC` failed when called a second time (`TypeError`).
- With hard forcing, the solution at each order on the backbone curve (`sol_BBC.xO`) kept the coefficients
  `B` of the particular solution instead of their expressions.
- `orders_polar=True` rewrote the order 1 only (`True == 1`); a boolean now raises a `ValueError`.
- `mms.sol.xO_polar` had one list too many (empty).
- `solve_a` did not solve an equation linear in `a**2` (e.g. the linear oscillator: `sol_forced.a2` was
  `None`).
- `trace_curves` failed (`UnboundLocalError`) when the trace depends on `sigma` (or on `a` with `var_a=True`).
- The block analysis of `stability_analysis_forced` computed the trace curves with `bifurcation_curves`
  instead of `trace_curves`.
- The phases as functions of the time (`mms.coord.betat`) and the absolute phase of the transient
  (`mms.coord.psi`) were assumed positive; they are only real, as the other phases.
- `bifurcation_curves` with `var_a=True` solved for the amplitude of the oscillator of the forced response
  instead of that of the solution given by `sol_type`.
- On the backbone curve and the limit cycle of an oscillator, the solution (`x`, `xO`) kept the amplitudes and
  phases of the other oscillators (in the higher orders, through the couplings); they are now set to 0, as in
  the equations of the backbone curve and the limit cycle.

### Removed
- `setup.cfg`, `update_version.py` and `oscilate/__version__.py`.

## [1.0.4] - 2025-10-11
### Added
- Links in the README
- Separate readme files (md for GitHub, 2 .rst for PyPI and for the doc itself)
- Make The install guide separate from readme
- Reduce the readme size and point to the doc

## [1.0.5] - 2026-03-13
### Added in the documentation
- Figures to illustrate the oscillators
- Minor corrections in the equations and text
- A doc page to describe the MMS rather than relying on the classes doc
- The Van der Pol example was extended with a transient solution and plots
- The package tree is now in the readme

### Changes in the code
- The organisation is different: the MMS.py file was replaced by an MMS/ folder, containing the sub-modules dyn_sys.py, mms.py, steady_state.py and visualisation.py
- The sol class attributes were modified to be clearer, typically using an O when refering to lists containing solutions at each orders. Similar changes were performed in the code.
- The rewritting of solutions in polar coordinates was improved for a better visualisation
- Distinguish between actual simple bifurcation curves and trace curves

### General changes
- Add an AUTHORS file for HAL
- Add a SWHID to point to SoftwareHeritage

## [1.0.6] - 2026-06-05
### Added in the documentation
- Added a doc link at the beginning of the README files
- Added the references section
- Detailed the complex form approach, with corrections to local hyperlinks and standalone reference directives
- Added a citation for the normal form approach with the Duffing in complex MMS form
- Clarified code output in the Duffing example
- Corrected the phase expression in the steady state part of the doc

### Changes in the code
- Implemented the complex form of the MMS
- Added `Multiple_scales_system` subclasses dedicated to the MMS form, either oscillator or complex
- Split `mms.sol` into `.sol` and `.sol_transient`; introduced `sol_forced`, `sol_bbc`, `sol_LC` in steady state
- Implemented computation of transient trajectories and limit cycles
- Added harmonic decomposition of solutions
- Split the backbone curve from the FRC in the visualisation module
- In the reconstruction of x, replace missing polar form terms from the asymptotic series by zero instead of skipping. Also, `order_polar` replaces `rewrite_polar`
- Changed the representation of x and z solutions
- Made visualisation classes more flexible and intuitive
- Removed the 3rd order polynomial solver from `steady_state.solve_F` (used for the superharmonic Duffing), as it was not working reliably
- Changed prints in `mms.py` and `visualisation.py`

### Changes in the examples
- Added a complex form example for the Duffing oscillator
- Extended examples with frequency plots for the superharmonic Duffing
- Added a time signal to the Van der Pol example
- Updated all examples to use `order_polar` (replacing `rewrite_polar`) and the split FRC/BBC visualisation
- Added SVG plots for application examples
- Reviewed and improved existing examples, added high-order nonlinearity example

### General changes
- Renamed `Duffing_SupH_plots` to `Duffing_supH_plots`
- Added more description to the GitHub repo

## [1.0.7] - 2026-09-14
- Correct a bug on the visualisation of the backbone curve
- Add a logo
