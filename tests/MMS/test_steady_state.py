# -*- coding: utf-8 -*-
r"""
Tests of the steady-state analysis (:mod:`oscilate.MMS.steady_state`): forced response, backbone curve, limit
cycle and stability.

Independent references, from Nayfeh and Mook, *Nonlinear Oscillations* (1979), Section 4.1, for the Duffing
oscillator at first order (:math:`\omega = \omega_0 + \epsilon \sigma`, scaled parameters):

* **Phase and forced response**: from the modulation equations at steady state,

  .. math::
      \sin\beta = \frac{\omega_0 c a}{F}, \qquad \cos\beta = \frac{a (3 \gamma a^2 - 8 \omega_0 \sigma)}{4 F},
      \qquad \sigma = \frac{3 \gamma}{8 \omega_0} a^2 \pm \sqrt{\frac{F^2}{4 \omega_0^2 a^2} - \frac{c^2}{4}},
      \qquad F^2 = \omega_0^2 c^2 a^2 + \frac{a^2}{16} (3 \gamma a^2 - 8 \omega_0 \sigma)^2.

  For the linear oscillator (:math:`\gamma = 0`): :math:`a^2 = F^2 / (\omega_0^2 (c^2 + 4 \sigma^2))`.

* **Backbone curve**: :math:`\omega = \omega_0 + 3 \epsilon \gamma a^2 / (8 \omega_0)` at first order, and at
  second order, with :math:`a` the amplitude of the leading-order solution,
  :math:`\omega = \omega_0 + 3 \epsilon \gamma a^2 / (8 \omega_0) - 15 \epsilon^2 \gamma^2 a^4 / (256 \omega_0^3)`.
  In terms of the maximum displacement :math:`X`, from the expansion of the exact period of the free
  oscillator (elliptic integral, :math:`\lambda = \epsilon \gamma X^2 / \omega_0^2`):
  :math:`\omega = \omega_0 (1 + 3 \lambda / 8 - 21 \lambda^2 / 256)`. Unlike :math:`a`, whose definition depends
  on the form of the MMS at second order, :math:`X` is physical: both forms must give it.

* **Stability** of the forced response, in polar coordinates :math:`(a, \beta)`: on the solution, the Jacobian
  of :math:`(\dot{a}, \dot{\beta})` is

  .. math::
      J = \epsilon \begin{pmatrix}
          -c/2 & -\sigma a + 3 \gamma a^3 / (8 \omega_0) \\
          \sigma / a - 9 \gamma a / (8 \omega_0) & -c/2
          \end{pmatrix},

  of trace :math:`-\epsilon c` and determinant :math:`\epsilon^2 [c^2/4 + (\sigma - 3 \gamma a^2 / (8 \omega_0))
  (\sigma - 9 \gamma a^2 / (8 \omega_0))]`. The bifurcation curves (det = 0) are the roots in :math:`\sigma` of
  this quadratic.

* **Cartesian coordinates** :math:`p = a \cos\beta`, :math:`q = a \sin\beta`:

  .. math::
      \dot{p} = \epsilon \left( -\frac{c}{2} p - \sigma q + \frac{3 \gamma}{8 \omega_0} q (p^2 + q^2) \right),
      \qquad
      \dot{q} = \epsilon \left( -\frac{c}{2} q + \sigma p - \frac{3 \gamma}{8 \omega_0} p (p^2 + q^2)
      + \frac{F}{2 \omega_0} \right).

  The Jacobians in the two coordinate systems are similar at a fixed point: the trace and the determinant
  obtained through the Cartesian coordinates and rewritten in polar ones must equal those of the polar
  analysis (internal consistency, also at second order).

* **Limit cycle of the Van der Pol oscillator**: :math:`a = 2`, :math:`\omega = \omega_0`.
"""

#%% Imports
import copy

import pytest
from sympy import Abs, Function, Matrix, Symbol, cos, expand, series, simplify, sin, sqrt, symbols

from oscilate import MMS
from oscilate.MMS.mms import cartesian_to_polar
from oscilate.MMS.steady_state import SolForced

#%% Parameters of the tests
FORMS           = ("oscillator", "complex")   # forms of the MMS, see the fixture `duffing` of conftest.py
COORDINATES     = ("polar", "cartesian")      # coordinates of the stability analysis
NE_FIRST_ORDER  = 1                           # truncation order of the first-order tests
NE_SECOND_ORDER = 2                           # truncation order of the second-order tests


#%% Helpers
def _is_zero(expression):
    """
    Check that a symbolic expression simplifies to zero.

    Parameters
    ----------
    expression : sympy.Expr
        Expression to check, typically the difference between a result and its reference.

    Returns
    -------
    is_zero : bool
        True if :func:`sympy.simplify` reduces `expression` to 0.
    """
    return simplify(expression) == 0


def _reference_determinant(system):
    """
    Determinant of the Jacobian on the forced response of the Duffing oscillator at first order (Nayfeh).

    Parameters
    ----------
    system : types.SimpleNamespace
        Duffing oscillator analysed with the MMS (see :func:`conftest._build_duffing`).

    Returns
    -------
    det : sympy.Expr
        eps^2 [c^2/4 + (sigma - 3 gamma a^2 / (8 omega0)) (sigma - 9 gamma a^2 / (8 omega0))].
    """
    a, sigma, omega0, gamma = system.a, system.sigma, system.omega0, system.gamma
    return system.eps**2*(system.c**2/4 + (sigma - 3*gamma*a**2/(8*omega0))*(sigma - 9*gamma*a**2/(8*omega0)))


def _omega_of_xmax(system, X):
    r"""
    Backbone curve of a second-order analysis, written in terms of the maximum displacement.

    The maximum displacement on the backbone curve is :math:`X = a + \epsilon k a^3 + O(\epsilon^2)`. It is
    inverted to first order, :math:`a = X - \epsilon k X^3`, and substituted in the backbone curve, which is
    then expanded to second order in :math:`\epsilon`.

    Parameters
    ----------
    system : types.SimpleNamespace
        Duffing oscillator analysed at second order (see :func:`conftest._build_duffing`).
    X : sympy.Symbol
        Maximum displacement.

    Returns
    -------
    omega : sympy.Expr
        Frequency on the backbone curve, as a function of `X`, to second order in :math:`\epsilon`.
    """

    # Maximum displacement on the backbone curve, to first order
    xmax = system.ss.sol_BBC.xmax.subs(system.mms.omega, system.ss.sol_BBC.omega)
    xmax = expand(series(xmax, system.eps, 0, 2).removeO())
    k_a3 = xmax.coeff(system.eps)

    # Inversion a(X), and backbone curve omega(X)
    a_of_X = X - system.eps*k_a3.subs(system.a, X)
    omega  = system.ss.sol_BBC.omega.subs(system.a, a_of_X)
    return series(omega, system.eps, 0, 3).removeO()


#%% Duffing oscillator: phase and forced response
@pytest.mark.parametrize("form", FORMS)
def test_duffing_phase(duffing, form):
    """
    sin(beta) and cos(beta) on the forced response, as functions of a and sigma (Nayfeh), with both forms.
    """
    system = duffing(form, NE_FIRST_ORDER)
    a, F, omega0 = system.a, system.F, system.omega0
    sin_phase, cos_phase = system.ss.sol_forced.sin_phase, system.ss.sol_forced.cos_phase
    assert sin_phase[0] == sin(system.beta)
    assert cos_phase[0] == cos(system.beta)
    assert _is_zero(sin_phase[1] - omega0*system.c*a/F)
    assert _is_zero(cos_phase[1] - a*(3*system.gamma*a**2 - 8*omega0*system.sigma)/(4*F))


@pytest.mark.parametrize("form", FORMS)
def test_duffing_forced_response_first_order(duffing, form):
    """
    First-order forced response of the Duffing oscillator (Nayfeh): the two branches sigma(a), with both forms.
    """
    system = duffing(form, NE_FIRST_ORDER)
    a, omega0 = system.a, system.omega0
    backbone  = 3*system.gamma/(8*omega0)*a**2
    radical   = sqrt(system.F**2/(4*omega0**2*a**2) - system.c**2/4)
    references = [backbone - radical, backbone + radical]

    branches = system.ss.sol_forced.sigma
    assert len(branches) == len(references)
    for reference in references:
        assert any(_is_zero(branch - reference) for branch in branches), f"Branch {reference} not found."


@pytest.mark.parametrize("form", FORMS)
def test_duffing_forcing_amplitude(duffing, form):
    """
    Forcing amplitude F(a, sigma) on the forced response (Nayfeh), with both forms. F is returned as
    Abs(sqrt(...)) of a sum of squares: the Abs is removed before squaring (sympy cannot tell the sum is
    positive).
    """
    system = duffing(form, NE_FIRST_ORDER)
    a, omega0 = system.a, system.omega0
    reference_F2 = omega0**2*system.c**2*a**2 + a**2*(3*system.gamma*a**2 - 8*omega0*system.sigma)**2/16
    F = system.ss.sol_forced.F.replace(Abs, lambda argument: argument)
    assert _is_zero(F**2 - reference_F2)


def test_duffing_amplitude_not_solved(duffing):
    """
    For the Duffing oscillator, the equation on a^2 is cubic: a^2(sigma) is not computed.
    """
    assert duffing("oscillator", NE_FIRST_ORDER).ss.sol_forced.a2 is None


def test_linear_forced_response(linear):
    """
    Linear oscillator: sigma = +/- sqrt(F^2 - omega0^2 c^2 a^2) / (2 omega0 a).
    """
    a, omega0 = linear.a, linear.omega0
    radical   = sqrt(linear.F**2 - omega0**2*linear.c**2*a**2)/(2*omega0*a)
    branches  = linear.ss.sol_forced.sigma
    assert len(branches) == 2
    for reference in (-radical, radical):
        assert any(_is_zero(branch - reference) for branch in branches)


def test_linear_amplitude(linear):
    """
    Linear oscillator: a^2 = F^2 / (omega0^2 (c^2 + 4 sigma^2)).
    """
    reference = linear.F**2/(linear.omega0**2*(linear.c**2 + 4*linear.sigma**2))
    a2 = linear.ss.sol_forced.a2
    assert a2 is not None
    assert any(_is_zero(solution - reference) for solution in a2)


#%% Duffing oscillator: backbone curve
@pytest.mark.parametrize("form", FORMS)
def test_duffing_backbone_first_order(duffing, form):
    """
    First-order backbone curve of the Duffing oscillator (Nayfeh), with both forms.
    """
    system = duffing(form, NE_FIRST_ORDER)
    reference = system.omega0 + system.eps*3*system.gamma/(8*system.omega0)*system.a**2
    assert _is_zero(system.ss.sol_BBC.omega - reference)


def test_duffing_backbone_second_order(duffing):
    """
    Second-order backbone curve of the Duffing oscillator in terms of the leading-order amplitude a (Nayfeh).
    Only for the oscillator form, where a has the same definition as in Nayfeh.
    """
    system = duffing("oscillator", NE_SECOND_ORDER)
    gamma, omega0, eps, a = system.gamma, system.omega0, system.eps, system.a
    reference = (omega0 + eps*3*gamma/(8*omega0)*a**2
                 - eps**2*15*gamma**2/(256*omega0**3)*a**4)
    assert _is_zero(system.ss.sol_BBC.omega - reference)


@pytest.mark.parametrize("form", FORMS)
def test_duffing_backbone_second_order_xmax(duffing, form):
    """
    Second-order backbone curve of the Duffing oscillator in terms of the maximum displacement X, against the
    expansion of the exact period. Both forms must agree, although they give different omega(a).
    """
    system = duffing(form, NE_SECOND_ORDER, polar=True)   # all the orders in polar form, for x_max
    gamma, omega0, eps = system.gamma, system.omega0, system.eps
    X = Symbol("X", positive=True)
    reference = (omega0 + eps*3*gamma/(8*omega0)*X**2
                 - eps**2*21*gamma**2/(256*omega0**3)*X**4)
    assert _is_zero(_omega_of_xmax(system, X) - reference)

def test_backbone_solution_at_each_order_with_hard_forcing(request, duffing_symbols):
    r"""
    With hard forcing, the coefficients :math:`B` of the particular solution are substituted in the solution
    at each order on the backbone curve, as in the solution (dev/todo.md, 4.15). Duffing oscillator in
    subharmonic resonance of order 3, first order. Slow (a few seconds).
    """
    if not request.config.getoption("--runslow"):
        pytest.skip("slow system (subharmonic resonance): run with --runslow")
    s   = duffing_symbols
    Eq  = s.x.diff(s.t, 2) + s.omega0**2*s.x + s.gamma*s.x**3 + s.c*s.x.diff(s.t)
    dyn = MMS.DynamicalSystem(s.t, s.x, Eq, s.omega0, F=s.F)
    param_scaled, sub_scaling = MMS.scale_parameters((s.gamma, s.F, s.c), (1, 0, 1), s.eps)
    mms = MMS.MultipleScalesOscillator(dyn, s.eps, 1, s.omega0, sub_scaling, ratio_omegaMMS=3)
    mms.apply_MMS()
    ss = MMS.SteadyState(mms)
    ss.solve_BBC(solve_dof=0, c=param_scaled[2])
    B = [B_i for B_i, _ in ss.sub.sub_B]
    assert B
    assert not any(xio.has(B_i) for xio in ss.sol_BBC.xO for B_i in B)


def test_backbone_curve_of_one_of_two_oscillators(request):
    r"""
    On the backbone curve of an oscillator, the amplitudes of the other oscillators are 0, in the solution at
    each order too (dev/todo.md, 4.18). Two oscillators in 1:3 internal resonance, coupled by
    :math:`k x_0^2 x_1`, first order: the higher order of :math:`x_1` has terms in :math:`a_0`. Slow (a few
    seconds).
    """
    if not request.config.getoption("--runslow"):
        pytest.skip("slow system (two coupled oscillators): run with --runslow")
    omega0, omega1, F, c0, c1 = symbols(r"\omega_0, \omega_1, F, c_0, c_1", real=True, positive=True)
    gamma, k = symbols(r"\gamma, k", real=True)
    t   = symbols("t")
    eps = symbols(r"\epsilon", real=True, positive=True)
    x0  = Function("x_0", real=True)(t)
    x1  = Function("x_1", real=True)(t)
    Eq0 = x0.diff(t, 2) + omega0**2*x0 + c0*x0.diff(t) + gamma*x0**3
    Eq1 = x1.diff(t, 2) + omega1**2*x1 + c1*x1.diff(t) + gamma*x1**3 + k*x0**2*x1
    dyn = MMS.DynamicalSystem(t, [x0, x1], [Eq0, Eq1], [omega0, omega1], fF=[0, 1], F=F)
    param_scaled, sub_scaling = MMS.scale_parameters((gamma, k, F, c0, c1), (1, 1, 1, 1, 1), eps)
    mms = MMS.MultipleScalesOscillator(dyn, eps, 1, omega1, sub_scaling, ratio_omega_osc=[3, 1])
    mms.apply_MMS()
    ss = MMS.SteadyState(mms)
    ss.solve_BBC(solve_dof=1, c=param_scaled[3:])
    a0, beta0 = ss.coord.a[0], ss.coord.beta[0]
    assert not ss.sol_BBC.x.has(a0) and not ss.sol_BBC.x.has(beta0)
    assert not any(xio.has(a0) for xio in ss.sol_BBC.xO)


def test_steady_state_with_the_leading_order_only(duffing):
    """
    With only the leading order in polar form, the other orders are None in the steady state and on the
    backbone curve (dev/todo.md, 4.1).
    """
    ss = duffing("oscillator", NE_FIRST_ORDER).ss
    assert ss.sol.xO[0][0] is not None and ss.sol.xO[0][1] is None
    assert ss.sol_BBC.xO[0] is not None and ss.sol_BBC.xO[1] is None


#%% Duffing oscillator: stability in polar coordinates
def test_polar_jacobian_on_the_solution(duffing, duffing_stability):
    """
    Jacobian of (da/dt, dbeta/dt) on the forced response, in polar coordinates (Nayfeh).
    """
    system = duffing("oscillator", NE_FIRST_ORDER)
    stability = duffing_stability("oscillator", NE_FIRST_ORDER, "polar").sol_forced.stab
    a, sigma, omega0, gamma, c, eps = system.a, system.sigma, system.omega0, system.gamma, system.c, system.eps
    reference = eps*Matrix([[-c/2, -sigma*a + 3*gamma*a**3/(8*omega0)],
                            [sigma/a - 9*gamma*a/(8*omega0), -c/2]])
    assert stability.analysis_coord == "polar"
    assert (stability.Jsol - reference).applyfunc(simplify) == Matrix.zeros(2, 2)


@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("coord", COORDINATES)
def test_trace_and_determinant(duffing, duffing_stability, form, coord):
    """
    Trace -eps c and determinant of Nayfeh, with both forms and in both coordinates (Cartesian results rewritten
    in polar coordinates).
    """
    system = duffing(form, NE_FIRST_ORDER)
    stability = duffing_stability(form, NE_FIRST_ORDER, coord).sol_forced.stab
    assert _is_zero(stability.tr_Jsol + system.eps*system.c)
    assert _is_zero(stability.det_Jsol - _reference_determinant(system))


@pytest.mark.parametrize("coord", COORDINATES)
def test_eigenvalues(duffing, duffing_stability, coord):
    """
    Two eigenvalues, whose sum is the trace and product the determinant of Nayfeh.
    """
    system = duffing("oscillator", NE_FIRST_ORDER)
    eigenvalues = duffing_stability("oscillator", NE_FIRST_ORDER, coord).sol_forced.stab.eigvals
    assert len(eigenvalues) == 2
    assert _is_zero(eigenvalues[0] + eigenvalues[1] + system.eps*system.c)
    assert _is_zero(expand(eigenvalues[0]*eigenvalues[1]) - _reference_determinant(system))


@pytest.mark.parametrize("coord", COORDINATES)
def test_bifurcation_curves(duffing, duffing_stability, coord):
    """
    Two bifurcation curves sigma(a), roots of the determinant of Nayfeh: their sum is 3 gamma a^2 / (2 omega0)
    and their product 27 gamma^2 a^4 / (64 omega0^2) + c^2 / 4 (quadratic in sigma).
    """
    system = duffing("oscillator", NE_FIRST_ORDER)
    stability = duffing_stability("oscillator", NE_FIRST_ORDER, coord).sol_forced.stab
    a, omega0, gamma = system.a, system.omega0, system.gamma
    curves = stability.bif_sigma
    assert len(curves) == 2
    assert _is_zero(curves[0] + curves[1] - 3*gamma*a**2/(2*omega0))
    assert _is_zero(expand(curves[0]*curves[1]) - (27*gamma**2*a**4/(64*omega0**2) + system.c**2/4))


def test_bifurcation_curves_in_amplitude_of_the_backbone_curve(duffing, duffing_stability):
    """
    With var_a, the bifurcation curves are solved for the amplitude of the oscillator of the solution studied,
    not that of the forced response (dev/todo.md, 4.17). The stability analysis of the forced response is moved
    to the backbone curve, and the forced response is reset: its oscillator is unknown. The determinant of
    Nayfeh is quadratic in a^2.
    """
    system = duffing("oscillator", NE_FIRST_ORDER)
    ss = copy.deepcopy(duffing_stability("oscillator", NE_FIRST_ORDER, "polar"))
    ss.sol_BBC.solve_dof = 0
    ss.sol_BBC.stab = ss.sol_forced.stab
    ss.sol_forced = SolForced()
    bif_a, bif_sigma = ss.bifurcation_curves(ss.sol_BBC.stab.det_Jsol, sol_type="BBC", var_a=True)
    assert len(bif_a) == 2
    for a2 in bif_a:
        assert _is_zero(ss.sol_BBC.stab.det_Jsol.subs(system.a**2, a2))


def test_no_trace_curve_for_a_constant_trace(duffing_stability):
    """
    The trace -eps c does not depend on sigma: no trace curve.
    """
    assert duffing_stability("oscillator", NE_FIRST_ORDER, "polar").sol_forced.stab.tr_sigma == []


def test_trace_curves_of_a_trace_depending_on_sigma(duffing, duffing_stability):
    """
    A trace eps (sigma - c) vanishes on the trace curve sigma = c.
    """
    system = duffing("oscillator", NE_FIRST_ORDER)
    ss = copy.deepcopy(duffing_stability("oscillator", NE_FIRST_ORDER, "polar"))
    tr_a, tr_sigma = ss.trace_curves(system.eps*(system.sigma - system.c))
    assert tr_sigma == [system.c]


def test_block_analysis(duffing, duffing_stability):
    """
    With one oscillator, the Jacobian is a single 2x2 block: its determinant and trace are those of the Jacobian.
    """
    system = duffing("oscillator", NE_FIRST_ORDER)
    stability = duffing_stability("oscillator", NE_FIRST_ORDER, "polar", analyse_blocks=True).sol_forced.stab
    assert len(stability.blocks) == 1
    assert _is_zero(stability.blocks_det[0] - _reference_determinant(system))
    assert _is_zero(stability.blocks_tr[0] + system.eps*system.c)

def test_block_trace_curves(duffing, monkeypatch):
    """
    The block analysis computes the trace curves of each block with trace_curves (dev/todo.md, 4.11).
    """
    ss = MMS.SteadyState(duffing("oscillator", NE_FIRST_ORDER).mms)
    ss.solve_forced(solve_dof=0)
    traces = []
    trace_curves = ss.trace_curves
    def recorded_trace_curves(trJ, **kwargs):
        traces.append(trJ)
        return trace_curves(trJ, **kwargs)
    monkeypatch.setattr(ss, "trace_curves", recorded_trace_curves)
    ss.stability_analysis_forced(coord="polar", trace_curves=True, analyse_blocks=True)
    assert traces == ss.sol_forced.stab.blocks_tr



#%% Repeated calls
@pytest.mark.parametrize("coord", ("polar", "cartesian"))
def test_stability_analysis_twice(duffing, coord):
    """
    A second stability analysis of the same forced response gives the same determinant (dev/todo.md, 4.12).
    """
    ss = MMS.SteadyState(duffing("oscillator", NE_FIRST_ORDER).mms)
    ss.solve_forced(solve_dof=0)
    ss.stability_analysis_forced(coord=coord)
    det_first = ss.sol_forced.stab.det_Jsol
    ss.stability_analysis_forced(coord=coord)
    assert _is_zero(ss.sol_forced.stab.det_Jsol - det_first)


def test_stability_keeps_the_forced_substitutions(duffing):
    """
    The stability analysis does not change the substitutions of the forced response (dev/todo.md, 4.12).
    """
    ss = MMS.SteadyState(duffing("oscillator", NE_FIRST_ORDER).mms)
    ss.solve_forced(solve_dof=0)
    sub_solve_forced = list(ss.sub.sub_solve_forced)
    ss.stability_analysis_forced(coord="cartesian")
    assert ss.sub.sub_solve_forced == sub_solve_forced


def test_backbone_curve_twice(duffing):
    """
    A second backbone curve of the same oscillator gives the same frequency and maximum displacement
    (dev/todo.md, 4.13).
    """
    system = duffing("oscillator", NE_FIRST_ORDER)
    ss = MMS.SteadyState(system.mms)
    ss.solve_BBC(solve_dof=0, c=system.c)
    omega_first, xmax_first = ss.sol_BBC.omega, ss.sol_BBC.xmax
    ss.solve_BBC(solve_dof=0, c=system.c)
    assert _is_zero(ss.sol_BBC.omega - omega_first)
    assert _is_zero(ss.sol_BBC.xmax - xmax_first)


def test_limit_cycle_twice(duffing):
    """
    A second limit cycle of the same oscillator gives the same amplitude and maximum displacement
    (dev/todo.md, 4.13). Modulation equations with a limit cycle of amplitude 2 replace those of the Duffing
    oscillator.
    """
    system = duffing("oscillator", NE_FIRST_ORDER)
    ss = copy.deepcopy(system.ss)
    ss.sol.fa    = [system.eps*system.c*system.a*(1 - system.a**2/4)/2]
    ss.sol.fbeta = [-system.eps*system.sigma*system.a]
    ss.solve_LC(solve_dof=0)
    xmax_first = ss.sol_LC.xmax
    ss.solve_LC(solve_dof=0)
    assert _is_zero(ss.sol_LC.a - 2)
    assert _is_zero(ss.sol_LC.xmax - xmax_first)



#%% Errors and warnings
def test_oscillator_not_forced(duffing):
    """
    Forced response of an oscillator whose modulation equations have no forcing term: ValueError.
    """
    system = duffing("oscillator", NE_FIRST_ORDER)
    ss = copy.deepcopy(system.ss)
    ss.sol.fa    = [-system.eps*system.c*system.a/2]
    ss.sol.fbeta = [system.eps*system.sigma*system.a]
    with pytest.raises(ValueError, match="not forced"):
        ss.solve_forced(solve_dof=0)


def test_phase_without_analytical_solution(duffing):
    """
    Modulation equations with both sin(beta) and cos(beta) in the equation on a: a warning, and the forced
    response is not computed (no error).
    """
    system = duffing("oscillator", NE_FIRST_ORDER)
    ss = copy.deepcopy(system.ss)
    a, beta, F = system.a, system.beta, system.F
    ss.sol.fa    = [system.eps*(-system.c*a/2 + F*sin(beta) + F*cos(beta))]
    ss.sol.fbeta = [system.eps*(system.sigma*a + F*cos(beta))]
    with pytest.warns(UserWarning, match="No analytical solution"):
        ss.solve_forced(solve_dof=0)
    assert "sigma" not in vars(ss.sol_forced)


def test_stability_before_the_forced_response(duffing):
    """
    Stability analysis with no forced response computed: ValueError.
    """
    ss = MMS.SteadyState(duffing("oscillator", NE_FIRST_ORDER).mms)
    with pytest.raises(ValueError, match="solve_forced"):
        ss.stability_analysis_forced()


@pytest.mark.parametrize("curves", ("bifurcation_curves", "trace_curves"))
def test_curves_without_stability_analysis(duffing, curves):
    """
    Bifurcation or trace curves of a solution with no stability analysis: ValueError.
    """
    system = duffing("oscillator", NE_FIRST_ORDER)
    ss = copy.deepcopy(system.ss)
    with pytest.raises(ValueError, match="No stability analysis"):
        getattr(ss, curves)(system.eps*system.sigma, sol_type="BBC")


@pytest.mark.parametrize("curves", ("bifurcation_curves", "trace_curves"))
def test_curves_of_an_unknown_solution_type(duffing, duffing_stability, curves):
    """
    Bifurcation or trace curves with an unknown solution type: ValueError.
    """
    system = duffing("oscillator", NE_FIRST_ORDER)
    ss = copy.deepcopy(duffing_stability("oscillator", NE_FIRST_ORDER, "polar"))
    with pytest.raises(ValueError, match="Unknown solution type"):
        getattr(ss, curves)(system.eps*system.sigma, sol_type="unknown")


#%% Duffing oscillator: polar -> Cartesian -> polar
def test_cartesian_modulation_equations(duffing, duffing_stability):
    """
    Modulation equations in Cartesian coordinates p = a cos(beta), q = a sin(beta) (Nayfeh).
    """
    system = duffing("oscillator", NE_FIRST_ORDER)
    ss = duffing_stability("oscillator", NE_FIRST_ORDER, "cartesian")
    p, q = ss.coord.p[0], ss.coord.q[0]
    omega0, gamma, c, sigma, eps = system.omega0, system.gamma, system.c, system.sigma, system.eps
    reference_fp = eps*(-c/2*p - sigma*q + 3*gamma/(8*omega0)*q*(p**2 + q**2))
    reference_fq = eps*(-c/2*q + sigma*p - 3*gamma/(8*omega0)*p*(p**2 + q**2) + system.F/(2*omega0))
    assert _is_zero(ss.sol.fp[0] - reference_fp)
    assert _is_zero(ss.sol.fq[0] - reference_fq)


@pytest.mark.parametrize("form", FORMS)
def test_cartesian_equations_back_to_polar(duffing_stability, form):
    """
    The Cartesian equations rewritten in polar coordinates give back dp/dt = da/dt cos(beta) - a dbeta/dt sin(beta)
    and dq/dt = da/dt sin(beta) + a dbeta/dt cos(beta), from the polar modulation equations.
    """
    ss = duffing_stability(form, NE_FIRST_ORDER, "cartesian")
    a, beta = ss.coord.a[0], ss.coord.beta[0]
    fa, fbeta = ss.sol.fa[0], ss.sol.fbeta[0]
    fp_polar = cartesian_to_polar(ss.sol.fp[0], ss.sub.sub_polar)
    fq_polar = cartesian_to_polar(ss.sol.fq[0], ss.sub.sub_polar)
    assert ss.coord.a[0] == a
    assert _is_zero(fp_polar - (fa*cos(beta) - fbeta*sin(beta)))
    assert _is_zero(fq_polar - (fa*sin(beta) + fbeta*cos(beta)))


def test_cartesian_determinant_before_rewriting(duffing, duffing_stability):
    """
    Determinant in Cartesian coordinates, before its rewriting in polar ones: the determinant of Nayfeh with
    a^2 = p^2 + q^2.
    """
    system = duffing("oscillator", NE_FIRST_ORDER)
    ss = duffing_stability("oscillator", NE_FIRST_ORDER, "cartesian")
    p, q = ss.coord.p[0], ss.coord.q[0]
    reference = _reference_determinant(system).subs(system.a, sqrt(p**2 + q**2))
    assert _is_zero(ss.sol_forced.stab.det_Jsolc - reference)


@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("Ne", (NE_FIRST_ORDER, NE_SECOND_ORDER))
def test_polar_and_cartesian_analyses_agree(duffing_stability, form, Ne):
    """
    The trace and determinant from the Cartesian analysis, rewritten in polar coordinates, equal those of the
    polar analysis, at first and second order.
    """
    polar     = duffing_stability(form, Ne, "polar").sol_forced.stab
    cartesian = duffing_stability(form, Ne, "cartesian").sol_forced.stab
    assert cartesian.analysis_coord == "cartesian"
    assert _is_zero(polar.tr_Jsol - cartesian.tr_Jsol)
    assert _is_zero(polar.det_Jsol - cartesian.det_Jsol)


#%% Van der Pol oscillator
def test_van_der_pol_limit_cycle(van_der_pol):
    """
    Limit cycle of the Van der Pol oscillator at first order: amplitude 2, frequency omega0 (Nayfeh).
    """
    assert _is_zero(van_der_pol.ss.sol_LC.a - 2)
    assert _is_zero(van_der_pol.ss.sol_LC.omega - van_der_pol.omega0)
