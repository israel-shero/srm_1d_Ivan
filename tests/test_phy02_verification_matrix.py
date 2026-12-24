"""PHY-02 (#25) verification matrix: thermal, ignition, end-face, FMM D_hyd, and erosive closures."""

import os
import numpy as np
import pytest

from srm_1d import run_simulation
from srm_1d.burn_rate import (
    burn_rate_cell,
    compute_burn_rates,
    gnielinski_nusselt,
    haaland_friction,
)
from srm_1d.grain_geometry import (
    advance_endface_regression,
    build_snapped_geometry,
    update_cell_geometry,
)
from srm_1d.igniter_plenum import PyrogenChamber
from srm_1d.nozzle import Nozzle
from srm_1d.openmotor_adapter import convert_geometry, load_ric
from srm_1d.propellant import Propellant, PropellantTab, Pyrogen

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _test_propellant():
    return Propellant(
        name="phy02-test",
        tabs=[
            PropellantTab(
                min_pressure=0.0,
                max_pressure=25e6,
                a=4.821e-5,
                n=0.30,
                gamma=1.19,
                T_flame=3041.0,
                molecular_weight=0.0254,
            )
        ],
        rho_propellant=1700.0,
        Cps=1500.0,
        T_surface=1000.0,
        T_initial=293.0,
        mu_gas=8.842e-5,
        k_gas=0.3685,
        Cp_gas=2060.0,
    )


def _test_chamber():
    pyro = Pyrogen(
        name="phy02-pyro",
        a=3.0e-5,
        n=0.5,
        rho=1700.0,
        T_flame=2800.0,
        M=0.030,
        gamma=1.25,
        impetus_W=5000.0,
        heat_flux_cal_cm2_s=69.4,
    )
    return PyrogenChamber(
        pyrogen=pyro,
        m_pyrogen_initial=0.003,
        A_burn_initial=5.0e-4,
        A_throat=2.0e-5,
        V_plenum=3.0e-6,
        burn_law="end_burning",
    )


def test_gnielinski_cooling_k1_vs_legacy_power_law():
    """Gnielinski (1976/2013): gas cooling (T_gas > T_surface) uses K=1 when cooling_k1=True."""
    Re, Pr, D, L = 25000.0, 0.72, 0.04, 0.40
    f = haaland_friction(Re, 32e-6, D)
    T_gas, T_surf, kappa = 3000.0, 1000.0, 0.45

    nu_legacy = gnielinski_nusselt(Re, Pr, D, L, f, T_gas, T_surf, kappa, cooling_k1=False)
    nu_k1 = gnielinski_nusselt(Re, Pr, D, L, f, T_gas, T_surf, kappa, cooling_k1=True)
    nu_kappa0 = gnielinski_nusselt(Re, Pr, D, L, f, T_gas, T_surf, 0.0, cooling_k1=False)

    assert np.isclose(nu_k1, nu_kappa0, rtol=1e-12)
    assert np.isclose(nu_legacy / nu_k1, (T_gas / T_surf) ** kappa, rtol=1e-12)

    # Gas heating regime (T_gas < T_surface): K = (T_gas / T_surface)^kappa < 1 in both modes.
    nu_heat_legacy = gnielinski_nusselt(Re, Pr, D, L, f, 600.0, T_surf, kappa, cooling_k1=False)
    nu_heat_k1 = gnielinski_nusselt(Re, Pr, D, L, f, 600.0, T_surf, kappa, cooling_k1=True)
    assert np.isclose(nu_heat_legacy, nu_heat_k1, rtol=1e-12)
    assert nu_heat_k1 < nu_kappa0


def test_gnielinski_fixed_anchor_transition_continuity():
    """Ma Eq. 10 / Gnielinski (2013) fixed-anchor transition is C0 continuous at Re=2300 and Re=4000."""
    Pr, D, L, roughness = 0.72, 0.04, 0.30, 32e-6
    T_gas, T_surf, kappa = 3000.0, 1000.0, 0.44
    f_4000 = haaland_friction(4000.0, roughness, D)

    def _eval(re_val):
        f_loc = haaland_friction(re_val, roughness, D)
        return gnielinski_nusselt(
            re_val, Pr, D, L, f_loc, T_gas, T_surf, kappa,
            cooling_k1=True, transition_fixed_anchors=True, f_turb_4000=f_4000,
        )

    assert np.isclose(_eval(2299.999), _eval(2300.001), rtol=1e-5)
    assert np.isclose(_eval(3999.999), _eval(4000.001), rtol=1e-5)
    # Monotone across transition
    re_grid = np.linspace(2300.0, 4000.0, 18)
    nu_grid = np.array([_eval(r) for r in re_grid])
    assert np.all(np.diff(nu_grid) >= -1e-12)


def test_cold_gas_crossflow_guard_prevents_negative_erosion():
    """Negative/edge case: cold crossflow (T_gas <= T_surface) yields zero erosive burn rate."""
    prop = _test_propellant()
    pr_gas = prop.mu_gas * prop.Cp_gas / prop.k_gas
    tab_arrays = prop.tab_arrays()
    P_val = 4.0e6
    r0_expected = prop.burn_rate_normal(P_val)

    for T_cold in (293.0, 800.0, prop.T_surface):
        r_tot, r_ero = burn_rate_cell(
            P_val, 8.0e4, 0.04, 0.20, 32e-6,
            pr_gas, prop.k_gas, prop.Cp_gas, T_cold, prop.T_surface,
            prop.rho_propellant, prop.Cps, prop.T_initial,
            *tab_arrays, len(prop.tabs), 0.44,
        )
        assert r_ero == 0.0
        assert np.isclose(r_tot, r0_expected, rtol=1e-12)

    # Vectorized compute_burn_rates with local T_gas_arr mixing cold and hot cells
    N = 4
    P_arr = np.full(N, P_val)
    Re_arr = np.full(N, 8.0e4)
    D_arr = np.full(N, 0.04)
    x_arr = np.array([0.05, 0.15, 0.25, 0.35])
    burning = np.array([True, True, True, False])
    T_gas_arr = np.array([350.0, 1000.0, 2900.0, 2900.0])

    r_tot_arr, r_ero_arr = compute_burn_rates(
        P_arr, Re_arr, D_arr, x_arr, burning, 32e-6,
        pr_gas, prop.k_gas, prop.Cp_gas, prop.tabs[0].T_flame, prop.T_surface,
        prop.rho_propellant, prop.Cps, prop.T_initial,
        *tab_arrays, len(prop.tabs), 0.44, N,
        T_gas_arr=T_gas_arr,
    )
    assert r_ero_arr[0] == 0.0 and np.isclose(r_tot_arr[0], r0_expected)
    assert r_ero_arr[1] == 0.0 and np.isclose(r_tot_arr[1], r0_expected)
    assert r_ero_arr[2] > 0.0 and r_tot_arr[2] > r0_expected
    assert r_tot_arr[3] == 0.0 and r_ero_arr[3] == 0.0


def test_endface_ignition_gating_and_local_pressure_sampling():
    """End-face mass injection and regression respect local ignition mask and face pressure."""
    prop = _test_propellant()
    geo = build_snapped_geometry(
        [{"D_bore_fwd": 0.040, "length": 0.240, "inhibit_fwd": False, "inhibit_aft": False}],
        D_outer=0.080,
        target_propellant_cells=24,
    )
    ga = geo.compile_geometry_arrays()
    N, dx = geo.N_cells, geo.dx

    # Linear axial pressure gradient so P[0], P[i_fwd], P[i_aft], and P_avg are all distinct
    P_grad = np.linspace(6.0e6, 2.0e6, N)
    A_port = np.zeros(N)
    C_burn = np.zeros(N)
    D_hyd = np.zeros(N)
    is_grain = np.zeros(N, dtype=np.bool_)
    ef = np.zeros(N)

    # Case 1: unignited motor -> zero end-face injection and zero end-face regression
    unignited = np.zeros(N, dtype=np.bool_)
    update_cell_geometry(
        ga["regress"], ga["D_port"].copy(), ga["x_centers"], dx, N, ga["N_seg"], ga["cell_D_outer"],
        ga["seg_x_start"], ga["seg_length"], ga["seg_fwd_regression"], ga["seg_aft_regression"],
        ga["seg_inhibit_fwd"], ga["seg_inhibit_aft"], ga["cell_segment_id"], P_grad, prop.rho_propellant,
        *prop.tab_arrays(), len(prop.tabs), A_port, C_burn, D_hyd, is_grain, ef,
        ga["cell_D_bore_init"], ga["cell_wall_web"], ga["cell_segment_type"], ga["cell_fmm_idx"],
        ga["fmm_offset"], ga["fmm_reg_flat"], ga["fmm_perim_flat"], ga["fmm_port_flat"],
        is_burning=unignited, use_local_face_pressure=True,
    )
    assert np.all(ef == 0.0)

    fwd_reg = np.zeros(1)
    aft_reg = np.zeros(1)
    advance_endface_regression(
        fwd_reg, aft_reg, ga["seg_length"], ga["seg_x_start"],
        ga["seg_inhibit_fwd"], ga["seg_inhibit_aft"], 1, float(np.mean(P_grad)),
        *prop.tab_arrays(), len(prop.tabs), 1.0e-3,
        P_arr=P_grad, is_burning=unignited, dx=dx, N=N,
    )
    assert fwd_reg[0] == 0.0 and aft_reg[0] == 0.0

    # Case 2: forward half ignited, aft half unignited -> only forward face burns at local P[i_fwd]
    half_ignited = np.zeros(N, dtype=np.bool_)
    half_ignited[: N // 2] = True
    i_fwd = min(max(int((ga["seg_x_start"][0] + 0.5 * dx) / dx), 0), N - 1)
    A_face = 0.25 * np.pi * (0.080**2 - 0.040**2)
    expected_mdot_fwd = prop.rho_propellant * prop.burn_rate_normal(P_grad[i_fwd]) * A_face

    update_cell_geometry(
        ga["regress"], ga["D_port"].copy(), ga["x_centers"], dx, N, ga["N_seg"], ga["cell_D_outer"],
        ga["seg_x_start"], ga["seg_length"], ga["seg_fwd_regression"], ga["seg_aft_regression"],
        ga["seg_inhibit_fwd"], ga["seg_inhibit_aft"], ga["cell_segment_id"], P_grad, prop.rho_propellant,
        *prop.tab_arrays(), len(prop.tabs), A_port, C_burn, D_hyd, is_grain, ef,
        ga["cell_D_bore_init"], ga["cell_wall_web"], ga["cell_segment_type"], ga["cell_fmm_idx"],
        ga["fmm_offset"], ga["fmm_reg_flat"], ga["fmm_perim_flat"], ga["fmm_port_flat"],
        is_burning=half_ignited, use_local_face_pressure=True,
    )
    assert np.isclose(np.sum(ef) * dx, expected_mdot_fwd, rtol=1e-10)

    dt = 1.0e-3
    advance_endface_regression(
        fwd_reg, aft_reg, ga["seg_length"], ga["seg_x_start"],
        ga["seg_inhibit_fwd"], ga["seg_inhibit_aft"], 1, float(np.mean(P_grad)),
        *prop.tab_arrays(), len(prop.tabs), dt,
        P_arr=P_grad, is_burning=half_ignited, dx=dx, N=N,
    )
    assert np.isclose(fwd_reg[0], prop.burn_rate_normal(P_grad[i_fwd]) * dt, rtol=1e-12)
    assert aft_reg[0] == 0.0


def test_fmm_hydraulic_diameter_preservation_and_sliver_bound():
    """Zerox Finocyl FMM cells preserve 4*A_port/P_wet < D_eff initially and stay <= D_eff near burnout."""
    ric_path = os.path.join(REPO_ROOT, "motors", "zerox_LHS.ric")
    motor = load_ric(ric_path)
    geo = convert_geometry(motor["grains"], target_propellant_cells=40)
    prop = _test_propellant()
    ga = geo.compile_geometry_arrays()
    N, dx = geo.N_cells, geo.dx
    fmm_cells = np.where(ga["cell_segment_type"] == 1)[0]
    assert fmm_cells.size > 0

    def _eval_geom(regress_arr, preserve_flag):
        D_port = ga["D_port"].copy()
        A_port = np.zeros(N)
        C_burn = np.zeros(N)
        D_hyd = np.zeros(N)
        is_grain = np.zeros(N, dtype=np.bool_)
        ef = np.zeros(N)
        update_cell_geometry(
            regress_arr, D_port, ga["x_centers"], dx, N, ga["N_seg"], ga["cell_D_outer"],
            ga["seg_x_start"], ga["seg_length"], ga["seg_fwd_regression"], ga["seg_aft_regression"],
            ga["seg_inhibit_fwd"], ga["seg_inhibit_aft"], ga["cell_segment_id"], np.full(N, 3.0e6),
            prop.rho_propellant, *prop.tab_arrays(), len(prop.tabs),
            A_port, C_burn, D_hyd, is_grain, ef,
            ga["cell_D_bore_init"], ga["cell_wall_web"], ga["cell_segment_type"], ga["cell_fmm_idx"],
            ga["fmm_offset"], ga["fmm_reg_flat"], ga["fmm_perim_flat"], ga["fmm_port_flat"],
            preserve_fmm_d_hyd=preserve_flag,
        )
        return D_port, D_hyd

    d_port_0, d_hyd_off = _eval_geom(ga["regress"].copy(), False)
    _, d_hyd_on = _eval_geom(ga["regress"].copy(), True)
    i0 = int(fmm_cells[0])
    assert np.isclose(d_hyd_off[i0], d_port_0[i0], rtol=1e-12)
    # Finocyl initial true D_hyd (~19.05 mm) is ~0.51x area-equivalent D_eff (~37.40 mm)
    assert d_hyd_on[i0] < 0.65 * d_port_0[i0]
    assert d_hyd_on[i0] > 0.010

    # Near sliver burnout (99.5% of wall_web): perimeter shrinks toward 0, so D_hyd must stay <= D_port
    reg_sliver = ga["cell_wall_web"].copy() * 0.995
    d_port_sliv, d_hyd_sliv = _eval_geom(reg_sliver, True)
    assert np.all(np.isfinite(d_hyd_sliv[fmm_cells]))
    assert np.all(d_hyd_sliv[fmm_cells] <= d_port_sliv[fmm_cells] + 1e-12)


def test_coupled_defaults_and_tau_establishment_cadence_invariance():
    """Default PHY-02 flags preserve baseline bit-for-bit; tau_establishment > 0 is interval-invariant."""
    prop = _test_propellant()
    noz = Nozzle(D_throat=0.014, D_exit=0.028)

    def _geo():
        return build_snapped_geometry(
            [{"D_bore_fwd": 0.030, "length": 0.120, "inhibit_fwd": False, "inhibit_aft": False}],
            D_outer=0.060,
            target_propellant_cells=16,
        )

    with pytest.warns(UserWarning, match="manual time limit"):
        r_def1 = run_simulation(_geo(), prop, noz, _test_chamber(), t_max=0.004, verbose=False)
    with pytest.warns(UserWarning, match="manual time limit"):
        r_def2 = run_simulation(
            _geo(), prop, noz, _test_chamber(), t_max=0.004, verbose=False,
            pre_ignition_cooling_k1=False,
            post_ignition_cooling_k1=False,
            erosive_transition_fixed_anchors=False,
            erosive_use_local_gas_temp=False,
            endface_require_ignition=False,
            endface_local_pressure=False,
            fmm_preserve_hydraulic_diameter=False,
        )
    assert np.array_equal(r_def1["P_head"], r_def2["P_head"])

    # tau_establishment cadence test: interval=1 vs interval=20 must match closely (no phi_est**20 compounding)
    with pytest.warns(UserWarning, match="manual time limit"):
        r_i1 = run_simulation(
            _geo(), prop, noz, _test_chamber(),
            t_max=0.012, tau_establishment=0.010, burn_update_interval=1, verbose=False,
        )
    with pytest.warns(UserWarning, match="manual time limit"):
        r_i20 = run_simulation(
            _geo(), prop, noz, _test_chamber(),
            t_max=0.012, tau_establishment=0.010, burn_update_interval=20, verbose=False,
        )
    p1 = float(np.max(r_i1["P_head"]))
    p20 = float(np.max(r_i20["P_head"]))
    assert abs(p1 - p20) / max(p1, 1.0) < 0.02
