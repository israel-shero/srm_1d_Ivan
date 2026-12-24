# PHY-02 (#25): Thermal, Ignition, and Erosive-Model Verification Matrix

## 1. Scope & Primary-Source Provenance
- **Baseline commit audited:** `dev` at `0ea0f59` (`srm_1d`).
- **Primary references verified against implementation:**
  - **Ma et al. (2020)**, *Int. J. Aerospace Eng.*, Eqs. 2–16: convective erosive closure $r = r_0 + \frac{T_f - T_s}{\rho_p C_{ps}(T_s - T_i)} h$, transpiration blowing factor $h/h_0 = \beta / (e^\beta - 1)$ with $\beta = \rho_p r C_p / h_0$ (Eq. 16), Haaland friction (Eq. 15), and Gnielinski Nusselt correlation (Eqs. 8–10).
  - **Gnielinski (1976; 2013)**, *Int. J. Heat Mass Transfer* 63, 134–140: variable-property gas factor $K = (T_b / T_w)^n$ ($n \approx 0.45$) applies to **gas heating** ($T_b < T_w$), whereas **gas cooling** ($T_b > T_w$, hot combustion gas heating a cooler grain wall) specifies $K = 1.0$, and turbulent-transition interpolation anchors $Nu_{\text{lam}}(2300)$ and $Nu_{\text{turb}}(4000)$.
  - **Goodman (1957) / Peretz et al. (1973)**: 1D semi-infinite solid cubic thermal-penetration integral (`srm_1d/solid_thermal.py`) up to $T_{\text{surface}} \ge T_{\text{ignition}}$.
  - **openMotor FMM Cython reference**: level-set fast-marching perimeter/area tables with a 3-pixel casing buffer (`srm_1d/fmm_grain.py`).

## 2. Closure & Implementation Verification Matrix

| Subsystem | Module / Function | Baseline (`0ea0f59`) Assumption / Discrepancy | Verification Mode / Guard Added in `#25` | Default |
|---|---|---|---|---|
| Gnielinski property ratio $K$ | `burn_rate.gnielinski_nusselt`, `simulation._bare_heat_transfer_coeff` | Applies $K = (T_g / T_s)^\kappa > 1$ during gas cooling ($T_g > T_s$), amplifying $Nu_{\text{turb}}$ by $\sim 1.62\times$ at $\kappa=0.44$. | `pre_ignition_cooling_k1`, `post_ignition_cooling_k1` (`cooling_k1=True` sets $K=1.0$ when $T_g > T_s$, retaining $(T_g/T_s)^\kappa$ for $T_g < T_s$). | `False` |
| Gnielinski transition ($2300 < Re < 4000$) | `burn_rate.gnielinski_nusselt` | Blends $Nu_{\text{lam}}(Re)$ and $Nu_{\text{turb}}(Re, f(Re))$ evaluated at local $Re$ rather than fixed anchors. | `erosive_transition_fixed_anchors` (`transition_fixed_anchors=True` interpolates fixed $Nu_{\text{lam}}(2300)$ and $Nu_{\text{turb}}(4000, f_{\text{turb}}(4000))$ with $C^0$ continuity). | `False` |
| Erosive driving gas temperature & cold-gas limit | `burn_rate.burn_rate_cell`, `compute_burn_rates` | Always uses constant propellant $T_{\text{flame}}$; if called with $T_g \le T_s$, `ebf <= 0` can invert bracket assumptions. | Unconditional guard `if T_flame <= T_surface: return r0, 0.0`; optional `erosive_use_local_gas_temp` routes per-cell `T_gas_arr=T`. | Guard ON; flag `False` |
| Uninhibited end-face ignition & pressure | `grain_geometry.update_cell_geometry`, `advance_endface_regression` | End faces inject mass at $t=0$ before local $T_s \ge T_{\text{ignition}}$; `update_cell_geometry` samples `P[0]` while `advance_endface_regression` uses `P_avg`. | `endface_require_ignition` gates each face on `is_burning[i_sample]`; `endface_local_pressure` evaluates both mass source and regression at `P[i_sample]`. | `False` |
| FMM non-circular hydraulic diameter | `grain_geometry.update_cell_geometry` | Overwrites FMM `D_hyd = D_port` ($D_{\text{eff}} = \sqrt{4 A_p/\pi}$); e.g. Zerox Finocyl $D_{\text{hyd}} = 19.05\text{ mm}$ overwritten to $37.40\text{ mm}$. | `fmm_preserve_hydraulic_diameter` preserves $4 A_{\text{port}} / P_{\text{base}}$ bounded by $\min(4 A_{\text{port}}/P_{\text{base}}, D_{\text{eff}})$ so sliver burnout ($P_{\text{base}} \to 0$) cannot diverge. | `False` |
| Flame-establishment ramp sub-stepping | `simulation._run_time_loop` | When `tau_establishment > 0` and `burn_update_interval > 1`, held substeps mutated `r_total *= phi_est` in-place, compounding $\phi_{\text{est}}^k$. | Unconditional bug fix: snapshot `r_qs_persist` / `r_ero_qs_persist` on `burn_update_interval` ticks and evaluate `r_qs_persist * phi_est` on held substeps. | Fixed unconditionally |

## 3. Reproducible Baseline & Startup Ablation Results

### 3.1 Full-Burn Baseline (`dev` `0ea0f59`, Default Flags)

| Motor | Uninhibited Faces | $P_{\text{peak}}$ [MPa] | $t_{\text{peak}}$ [s] | $P_{\le 50\text{ ms}}$ [MPa] | Exp. $P_{\text{peak}}$ [MPa] | Total Impulse [N·s] | Propellant Mass [kg] | Mass Produced [kg] | Nozzle Mass Error |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `hasegawa_a` | 0 | 6.1439 | 2.3816 | 5.7068 | 6.4360 | 22656.2 | 10.7669 | 10.7694 | 0.126% |
| `chunc` | 0 | 11.4728 | 0.0165 | 11.4728 | 8.8830 | 4944.0 | 2.1098 | 2.1104 | 0.178% |
| `zerox` | 2 | 6.7610 | 0.0246 | 6.7610 | 3.9938 | 15016.8 | 7.4699 | 7.4427 | 0.078% |
| `bates_4seg` | 8 | 3.2566 | 0.0193 | 3.2566 | — | 4354.4 | 2.0973 | 2.0981 | 0.063% |

### 3.2 Startup Window ($0 \le t \le 0.25\text{ s}$) Peak Head Pressure $P_{\text{peak}}$ [MPa] (`t_peak` [ms])

| Variant | Configuration | `hasegawa_a` | `chunc` | `zerox` | `bates_4seg` |
|---|---|---:|---:|---:|---:|
| `V0` | Baseline (`0ea0f59` defaults) | 5.7068 (29.3) | 11.4728 (16.5) | 6.7610 (24.6) | 3.2566 (19.3) |
| `V1` | `endface_require_ignition` + `endface_local_pressure` | 5.7069 (29.3) | 11.4736 (16.5) | 6.7375 (25.3) | 3.2198 (22.5) |
| `V2` | `pre_ignition_cooling_k1=True` | 5.6746 (31.1) | 11.4079 (17.0) | 6.6937 (27.1) | 3.2220 (22.3) |
| `V3` | `post_ignition_cooling_k1=True` | 3.8662 (24.3) | 6.2724 (13.6) | 4.4597 (21.7) | 3.0341 (18.8) |
| `V4` | `erosive_transition_fixed_anchors=True` | 5.7068 (29.3) | 11.4729 (16.5) | 6.7610 (24.6) | 3.2566 (19.3) |
| `V5` | `erosive_use_local_gas_temp=True` | 5.7473 (29.5) | 11.3986 (17.1) | 6.8294 (24.7) | 3.2633 (19.4) |
| `V6` | All `PHY-02` thermal/endface flags (`V1+V2+V3+V4+V5`) | 3.8517 (25.6) | 6.2147 (14.3) | 4.4112 (24.9) | 2.9910 (24.1) |
| `V7` | Diagnostic: PISO Step 3 transient mass fix only (`#24` scope) | 5.5506 (66.3) | 10.2666 (29.6) | 6.3884 (46.8) | 3.1718 (30.5) |
| `V8` | Diagnostic: `V6` + PISO Step 3 fix (`#25` + `#24`) | 3.7317 (52.8) | 5.8521 (23.5) | 4.2140 (43.3) | 2.9397 (35.1) |

### 3.3 `tau_establishment = 10\text{ ms}` Cadence Verification (`chunc`, $t \le 50\text{ ms}$)

| Implementation | `burn_update_interval` | $P(10\text{ ms})$ [MPa] | $P(20\text{ ms})$ [MPa] | $P_{\text{peak},50\text{ ms}}$ [MPa] | Mass Produced [kg] |
|---|---:|---:|---:|---:|---:|
| Prior (`0ea0f59` compounding bug) | 21 | 0.3537 (`-85.6%`) | 9.1736 | 10.6165 | 0.04787 |
| Reference (`interval=1`) | 1 | 2.4556 | 10.1835 | 10.6911 | 0.05221 |
| Fixed (`#25` `r_qs_persist` snapshot) | 21 | 2.4470 (`-0.35%`) | 10.1556 | 10.6806 | 0.05216 |

## 4. Cross-Issue Links & Governance Boundaries
- **Issue `#2` (`[Numerics] Adaptive timestep controller and verification suite`):** `burn_update_interval` sub-stepping previously corrupted `tau_establishment > 0` startup ramps via $\phi_{\text{est}}^k$ compounding; fixed here and regression-tested in `tests/test_phy02_verification_matrix.py`.
- **Issue `#7` (`T07: Candidate Decision Blocked - Fit/Holdout Roles`):** `V3`/`V6` confirm that `v0.7.5` LHS parameters (`roughness=32 µm, kappa=0.44, T_ignition=756 K`) absorbed the $\sim 1.62\times$ $(T_g/T_s)^\kappa$ factor during calibration (`hasegawa_a` RMSE rises from `0.028 MPa` to `1.702 MPa` if `post_ignition_cooling_k1=True` is enabled without recalibration). Per `#7` and `#25`, **all 7 verification switches remain `False` by default** and no empirical retuning or closure winner selection is performed until fit/holdout roles are unblocked.
- **Issue `#9` (`[Numerics] Full-burn spatial convergence verification`):** Documents the FMM hydraulic diameter overwrite (`19.05 mm -> 37.40 mm` on `zerox`) and $C^0$ fixed-anchor transition (`erosive_transition_fixed_anchors`) for spatial/regime sensitivity sweeps.
- **Issue `#24` (`[PHY-01] Conservation and boundary-condition audit`):**
  1. **PISO Step 3 (`P_prime2`) transient double-counting (`solver.py`):** In an isolated 1-cell closed chamber (`N=1, A_throat=0`), `solver.py` Step 3 re-adds the cell mass residual on top of Step 2 without updating `rho`, producing `2.000000×` the exact analytical $\Delta m \cdot R T / V$ pressurization rate (`V7` lowers Chunc's 16.5 ms ignition spike from `11.47 MPa` to `10.27 MPa`). `solver.py` is intentionally untouched in `#25` and deferred to `#24`.
  2. **Zerox `-27.15 g` solid-to-gas mass offset:** Decomposed into `-27.56 g` from the FMM 3-pixel casing buffer ($\int P_{\text{wet}}\,dr < A_{\text{casting}} - A_{\text{port},0}$, matching openMotor Cython), `-1.72 g` from `P[0]` vs `P_avg` end-face pressure mismatch (addressed by `endface_local_pressure=True`), and `+2.13 g` from axial grid snapping.

## 5. Explicit Unsupported Cases & Limitations
1. **Multi-dimensional slot/step recirculation:** 1D port-averaged closures do not resolve 2D/3D vortex shedding at BATES inter-segment slots or Finocyl fin roots.
2. **Shock-capturing during cold-bore fill:** The pressure-based PISO solver is not shock-capturing during supersonic pyrogen expansion into a cold bore (`port_mach_cap` remains an optional algebraic limiter).
3. **In-depth solid reactions & translucent radiation:** Goodman's cubic thermal integral assumes an inert, constant-property, surface-opaque solid prior to $T_s \ge T_{\text{ignition}}$.
4. **Erosive burning on transverse end faces:** End faces regress strictly at the normal Saint-Robert rate $r_0(P)$ without crossflow erosive augmentation.
5. **Uncalibrated `post_ignition_cooling_k1=True`:** Must not be treated as a drop-in predictive default until propellant/roughness parameters are re-identified under `#7`'s fit/holdout protocol.

## 6. Reproducible Verification Command
```bash
PYTHONPATH=. SRM1D_OPENMOTOR_PATH=/path/to/openMotor-compatible pytest tests/test_phy02_verification_matrix.py -q
```
