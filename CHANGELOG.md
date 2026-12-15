# Changelog

All notable user-visible and verification-contract changes to `srm_1d` are
documented in this file.

## [Unreleased]

### Added
- **Issue #42 adaptive simulation termination**:
  - Added physics-based initial duration estimator `estimate_simulation_duration`
    (0-D equilibrium internal ballistics + blowdown margin) exported from
    `srm_1d` and `srm_1d.simulation`.
  - Replaced static `t_max=10.0` default in `run_simulation` with adaptive
    termination (`t_max=None` default) supporting seamless, bit-for-bit
    continuous automatic horizon & in-memory buffer extension up to a
    configurable safety limit (`t_max_safety=600.0`, `max_extensions=10`,
    `extension_factor=2.0`), while retaining explicit manual `t_max` override.
  - Added structured termination classification (`TERMINATION_NAMES`,
    `TERMINATION_CATEGORIES`, `summary['termination_category']`,
    `summary['is_complete']`, `summary['incomplete_reason']`, and adaptive
    extension provenance), NaN/Inf collapse detection (`code 4`), graceful
    failed-ignition / stall termination (`code 6`), and explicit `UserWarning`
    whenever returned results are incomplete.
  - Added regression test suite in `tests/test_adaptive_termination.py`
    covering short, extended/long, bit-for-bit continuity, nonconvergent, and
    prematurely terminated runs.
- **QA-01 (#17) property-based, metamorphic, and conservation test suite**:
  - Added deterministic seeded property-testing harness, shrinking engine, and
    bounded valid/invalid axial geometry and solver configuration generators in
    `tests/_qa01_generators.py` (`SRM1D_QA01_SEED` override supported).
  - Added fast deterministic pytest suite in
    `tests/test_qa01_property_metamorphic.py` covering unit conversions,
    nonnegative geometric measures, axial translation invariance, mass
    conservation (bore burnout, end-face partition-of-unity, pyrogen plenum
    ODE, N-species mixture, and coupled chamber inventory), identical-geometry
    equivalence, mesh refinement convergence/boundedness, deterministic replay
    across igniter topologies, consistent error behavior on invalid inputs,
    targeted regression fixtures, and failure-injection self-tests.
  - Added documented test contract and ready-to-add standalone CI workflow
    snippet in `docs/qa01_property_test_contract.md` (not committed under
    `.github/workflows/` because non-admin agent credentials intentionally
    lack `workflows` permission).
- Added setup-boundary input validation guards in `build_snapped_geometry`,
  `MotorGeometry.compile_geometry_arrays`, and `run_simulation` so physically
  invalid axial geometries and solver configurations fail deterministically
  with `ValueError` instead of dividing by zero or producing negative/NaN
  measures.

### Changed
- Thrust postprocessing computes the history once using the solver's throat
  diameters when available. It still reconstructs the throat history for legacy
  results and integrates impulse in sample order.
