# -*- coding: utf-8 -*-
r"""
Tests of the multiple scales system (:mod:`oscilate.MMS.mms`): what is shared by the oscillator and complex forms.

* **Building blocks** (independent references, hand derivations):

  - :func:`scale_parameters`: :math:`p = \epsilon^\lambda \tilde{p}` and back;
  - time scales :math:`t_j = \epsilon^j t`;
  - chain rule (:func:`chain_rule_dfdt`, :func:`chain_rule_d2fdt2`): compared to the derivative of
    :math:`f(t, \epsilon t, \epsilon^2 t)` computed directly by sympy;
  - frequencies of the oscillators in terms of the reference frequency (:meth:`oscillators_frequencies`);
  - harmonics (:func:`get_harmonics`, :class:`SolHarmonics`), :func:`cartesian_to_polar`, :func:`rescale`.

* **Modulation equations** (independent references, Nayfeh and Mook, *Nonlinear Oscillations*, 1979): the
  first-order results of the damped, forced Duffing oscillator (Section 4.1), with :math:`\omega = \omega_0 +
  \epsilon \sigma`,

  .. math::
      \dot{a} = \epsilon \left( -\frac{c}{2} a + \frac{F}{2 \omega_0} \sin\beta \right), \qquad
      a \dot{\beta} = \epsilon \left( \sigma a - \frac{3 \gamma}{8 \omega_0} a^3
                      + \frac{F}{2 \omega_0} \cos\beta \right),

  and of the Van der Pol oscillator (Section 3.3.4), :math:`\dot{a} = \epsilon \mu a (4 - a^2) / 8`,
  :math:`a \dot{\beta} = \epsilon \sigma a`. The MMS stores :math:`\dot{a}` in ``mms.sol.fa`` and
  :math:`a \dot{\beta}` in ``mms.sol.fbeta``. The reconstitution is also checked to be the sum of the
  modulation equations at each order (internal consistency).

* **Solution in polar form** ``mms.sol.x``:

  - at first order, against Nayfeh (Section 4.1): :math:`x = a \cos(\omega t - \beta) + \epsilon \gamma a^3
    \cos(3(\omega t - \beta)) / (32 \omega_0^2)`;
  - for both forms and orders (internal consistency), against the solution in complex form ``mms.sol.xO``,
    transformed here independently (:math:`A = a e^{\textrm{j}\phi} / 2`, :math:`\phi = \sigma t_1 - \beta`,
    :math:`t_j = \epsilon^j t`), evaluated at a numerical point;
  - choice of the orders rewritten (`orders_polar`);
  - the harmonics are kept: no power of :math:`\cos(\omega t)` or :math:`\sin(\omega t)` (system with quadratic
    nonlinearities in 1:2 internal resonance, slow).

* **Transient response** of the Van der Pol oscillator (independent reference, Nayfeh):
  :math:`a(t) = 2 / \sqrt{1 + (4 / a_i^2 - 1) e^{-\epsilon \mu t}}`, frequency :math:`\omega_0`.

The parameters :math:`\gamma, F, c, \mu` are the scaled ones, unless stated otherwise.
"""

#%% Imports
import copy
import inspect

import pytest
from sympy import Function, I, Pow, Rational, Symbol, cos, exp, expand, simplify, sin, sqrt, symbols

from oscilate import MMS
from oscilate.MMS.mms import (chain_rule_d2fdt2, chain_rule_dfdt, SolHarmonics, cartesian_to_polar,
                              get_harmonics, rescale)

#%% Parameters of the tests
FORMS           = ("oscillator", "complex")   # forms of the MMS, see the fixture `duffing` of conftest.py
NE_ORDERS       = (1, 2)                      # truncation orders tested
NE_FIRST_ORDER  = 1                           # truncation order of the first-order tests
TOL_NUMERICAL   = 1e-12                       # tolerance of the comparisons at a numerical point
NUMERICAL_POINT = dict(                       # point where the solutions are compared
    omega0=1.3, gamma=0.7, F=0.4, c=0.2, eps=0.1, omega=1.4, a=0.8, beta=0.6, t=2.1,
)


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


def _x_from_complex_solution(system, a, beta, t, omega):
    r"""
    Displacement x rebuilt from the solution in complex form, sum_j eps^j xO_j.

    The complex amplitude is written A = a exp(j phi) / 2 with phi = sigma t1 - beta (definition of the
    autonomous phase beta), the time scales are t_j = eps^j t and sigma = (omega - omega0) / eps.

    Parameters
    ----------
    system : types.SimpleNamespace
        Duffing oscillator analysed with the MMS (see :func:`conftest._build_duffing`).
    a, beta, t, omega : sympy.Expr
        Amplitude, phase, time and frequency where x is evaluated.

    Returns
    -------
    x : sympy.Expr
        The displacement.
    """
    mms = system.mms
    tS  = mms.tS
    phi = system.sigma*tS[1] - beta
    x   = sum(system.eps**order*x_order for order, x_order in enumerate(mms.sol.xO[0]))
    x   = x.subs(mms.coord.A[0], a*exp(I*phi)/2).doit()
    x   = x.subs({time_scale: system.eps**order*t for order, time_scale in enumerate(tS)})
    return x.subs(system.sigma, (omega - system.omega0)/system.eps)


def _numerical_values(system):
    """
    Substitutions of the numerical point NUMERICAL_POINT in the symbols of a Duffing oscillator.

    Parameters
    ----------
    system : types.SimpleNamespace
        Duffing oscillator analysed with the MMS (see :func:`conftest._build_duffing`).

    Returns
    -------
    values : dict
        Symbol -> value, for the parameters (scaled ones), eps, omega and t.
    """
    point = NUMERICAL_POINT
    return {system.omega0: point["omega0"], system.gamma: point["gamma"], system.F: point["F"],
            system.c: point["c"], system.eps: point["eps"], system.mms.omega: point["omega"],
            system.t: point["t"]}


#%% Scaling and time scales
def test_scale_parameters(duffing_symbols):
    """
    p = eps^lambda p~: the substitutions go both ways, and the scaled parameters keep the assumptions.
    """
    s = duffing_symbols
    expression = s.gamma*s.x**3 + s.c*s.x.diff(s.t)
    param_scaled, sub_scaling = MMS.scale_parameters((s.gamma, s.c), (1, 2), s.eps)
    gamma_scaled, c_scaled = param_scaled

    assert gamma_scaled.name == r"\tilde{\gamma}"
    assert c_scaled.is_positive
    assert sub_scaling[0] == [(s.gamma, s.eps*gamma_scaled), (s.c, s.eps**2*c_scaled)]
    assert expression.subs(sub_scaling[0]).subs(sub_scaling[1]) == expression


def test_scale_parameters_of_a_function(duffing_symbols):
    """
    A parameter given as a function of time is scaled as a function of the same variables.
    """
    s = duffing_symbols
    stiffness = Function("k", positive=True)(s.t)
    param_scaled, sub_scaling = MMS.scale_parameters((stiffness,), (1,), s.eps)
    assert param_scaled[0].args == (s.t,)
    assert sub_scaling[0] == [(stiffness, s.eps*param_scaled[0])]


@pytest.mark.parametrize("Ne", NE_ORDERS)
def test_time_scales(duffing, Ne):
    """
    Ne + 1 time scales t_j = eps^j t, substituted from the slowest one.
    """
    system = duffing("oscillator", Ne)
    tS, t, eps = system.mms.tS, system.t, system.eps
    assert [time_scale.name for time_scale in tS] == [f"t_{order}" for order in range(Ne + 1)]
    assert system.mms.sub.sub_t[0] == (eps**Ne*t, tS[Ne])
    expression = sum(eps**order*t for order in range(Ne + 1))
    assert expression.subs(system.mms.sub.sub_t) == sum(tS)


#%% Chain rule
def test_chain_rule(duffing_symbols):
    """
    d/dt and d^2/dt^2 of f(t0, t1, t2) through the chain rule, against the derivatives of f(t, eps t, eps^2 t)
    computed by sympy, for a function f mixing the three time scales.
    """
    s  = duffing_symbols
    tS = symbols("t_0 t_1 t_2", real=True)

    def f(t0, t1, t2):
        """
        A function of the three time scales.
        """
        return sin(3*t0)*t1**2*exp(-t2) + cos(t0*t1)

    on_time = {tS[0]: s.t, tS[1]: s.eps*s.t, tS[2]: s.eps**2*s.t}
    direct  = f(s.t, s.eps*s.t, s.eps**2*s.t)
    dfdt    = chain_rule_dfdt(f(*tS), list(tS), s.eps).subs(on_time)
    d2fdt2  = chain_rule_d2fdt2(f(*tS), list(tS), s.eps).subs(on_time)
    assert _is_zero(dfdt - direct.diff(s.t))
    assert _is_zero(d2fdt2 - direct.diff(s.t, 2))


#%% Frequencies of the oscillators
def test_oscillators_frequencies(duffing_symbols):
    """
    Natural frequencies omega0, 3 omega0 and omega0 / 2 are recognised as 1, 3 and 1/2 times the reference
    frequency omega0; a detuning is added to the substitution, not to the leading-order frequency.
    """
    s      = duffing_symbols
    delta  = symbols(r"\delta", real=True)
    xs     = [Function(f"x_{ix}", real=True)(s.t) for ix in range(3)]
    omegas = [s.omega0, 3*s.omega0, s.omega0/2]
    Eqs    = [xi.diff(s.t, 2) + omegai**2*xi for xi, omegai in zip(xs, omegas)]
    dyn    = MMS.DynamicalSystem(s.t, xs, Eqs, omegas)
    mms    = MMS.MultipleScalesOscillator(dyn, s.eps, 1, s.omega0, [[], []], detunings=[0, s.eps*delta, 0])

    assert mms.ratio_omega_osc == [1, 3, Rational(1, 2)]
    assert mms.omegas_O0 == [s.omega0, 3*s.omega0, s.omega0/2]
    assert mms.sub.sub_omegas[1] == (3*s.omega0, 3*s.omega0 + s.eps*delta)


#%% Modulation equations
@pytest.mark.parametrize("form", FORMS)
def test_duffing_amplitude_equation(duffing, form):
    """
    Amplitude equation of the Duffing oscillator at first order: damping and forcing terms of Nayfeh.
    Same result expected with the oscillator and the complex forms.
    """
    system = duffing(form, NE_FIRST_ORDER)
    a, beta = system.a_t, system.beta_t
    reference = system.eps*(-system.c/2*a + system.F/(2*system.omega0)*sin(beta))
    assert _is_zero(system.mms.sol.fa[0] - reference)


@pytest.mark.parametrize("form", FORMS)
def test_duffing_phase_equation(duffing, form):
    """
    Phase equation of the Duffing oscillator at first order: detuning, nonlinear frequency correction
    -3 gamma a^3 / (8 omega0) and forcing term of Nayfeh. Same result expected with both forms.
    """
    system = duffing(form, NE_FIRST_ORDER)
    a, beta = system.a_t, system.beta_t
    reference = system.eps*(system.sigma*a - 3*system.gamma/(8*system.omega0)*a**3
                            + system.F/(2*system.omega0)*cos(beta))
    assert _is_zero(system.mms.sol.fbeta[0] - reference)


def test_van_der_pol_modulation_equations(van_der_pol):
    """
    Modulation equations of the Van der Pol oscillator at first order (Nayfeh): the amplitude grows or decays
    towards a = 2, and the phase only drifts with the detuning.
    """
    a = van_der_pol.a_t
    reference_fa    = van_der_pol.eps*van_der_pol.mu/8*a*(4 - a**2)
    reference_fbeta = van_der_pol.eps*van_der_pol.sigma*a
    assert _is_zero(van_der_pol.mms.sol.fa[0] - reference_fa)
    assert _is_zero(van_der_pol.mms.sol.fbeta[0] - reference_fbeta)


@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("Ne", NE_ORDERS)
def test_reconstitution(duffing, form, Ne):
    """
    The reconstituted modulation equations are the sum of eps^j times the modulation equations at each order,
    written with the time t.
    """
    system = duffing(form, Ne)
    sol, sub = system.mms.sol, system.mms.sub
    fa    = sum(system.eps**order*fa_order for order, fa_order in enumerate(sol.faO[0]))
    fbeta = sum(system.eps**order*fbeta_order for order, fbeta_order in enumerate(sol.fbetaO[0]))
    assert _is_zero(sol.fa[0] - fa.subs(sub.sub_tS_to_t_func))
    assert _is_zero(sol.fbeta[0] - fbeta.subs(sub.sub_tS_to_t_func))


def test_phase_of_time_can_be_negative(duffing):
    """
    The phase as a function of t is real but not assumed positive, as the phases of the slow times
    (dev/todo.md, 4.7).
    """
    coord = duffing("oscillator", NE_FIRST_ORDER).mms.coord
    assert coord.betat[0].is_real
    assert coord.betat[0].is_positive is None
    assert coord.beta[0].is_positive is None


def test_absolute_phase_can_be_negative(duffing):
    """
    The absolute phase psi = omega t - beta is real but not assumed positive: it is -beta at t = 0
    (dev/todo.md, 4.19).
    """
    mms = copy.deepcopy(duffing("oscillator", NE_FIRST_ORDER).mms)
    mms.sol_transient.solve_dof = 0
    mms.sol_transient.beta = Symbol(r"\beta_i", real=True)
    mms.sub.sub_solve = []
    mms.absolute_phase()
    assert mms.coord.psi.is_real
    assert mms.coord.psi.is_positive is None


#%% Solution in polar form
def test_polar_solution_first_order(duffing):
    """
    x = a cos(omega t - beta) + eps gamma a^3 cos(3 (omega t - beta)) / (32 omega0^2) (Nayfeh), oscillator form.
    """
    system = duffing("oscillator", NE_FIRST_ORDER, polar=True)
    a, beta  = system.a_t, system.beta_t
    phase    = system.mms.omega*system.t - beta
    reference = a*cos(phase) + system.eps*system.gamma*a**3/(32*system.omega0**2)*cos(3*phase)
    assert _is_zero(expand(system.mms.sol.x[0] - reference, trig=True))


@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("Ne", NE_ORDERS)
def test_polar_solution_matches_the_complex_solution(duffing, form, Ne):
    """
    The solution rewritten in polar form equals the complex solution transformed independently, at a numerical
    point; the latter is real.
    """
    system = duffing(form, Ne, polar=True)
    point  = NUMERICAL_POINT
    values = _numerical_values(system)

    x_complex = _x_from_complex_solution(system, point["a"], point["beta"], system.t, system.mms.omega)
    x_complex = complex(x_complex.subs(values).evalf())
    x_polar   = system.mms.sol.x[0].subs({system.a_t: point["a"], system.beta_t: point["beta"]})
    x_polar   = complex(x_polar.subs(values).evalf())

    assert abs(x_complex.imag) < TOL_NUMERICAL
    assert x_polar == pytest.approx(x_complex, abs=TOL_NUMERICAL)


def test_polar_solution_keeps_the_harmonics(request):
    r"""
    The polar solution is a sum of harmonics: no power of a cosine or sine of the time remains. System of
    ``examples/quadratic_12.py`` (quadratic nonlinearities, 1:2 internal resonance), whose second oscillator has a
    term in :math:`a_0^2` that a simplification can write with :math:`\sin^2(\omega t)`. Slow (a few seconds).
    """
    if not request.config.getoption("--runslow"):
        pytest.skip("slow system (quadratic nonlinearities): run with --runslow")
    
    # System
    omega0, omega1, F, mu0, mu1 = symbols(r"\omega_0, \omega_1, F, \mu_0, \mu_1", real=True, positive=True)
    alpha0, alpha1, eta0, eta1, sigma1 = symbols(r"\alpha_0, \alpha_1, \eta_0, \eta_1, \sigma_1", real=True)
    t   = symbols("t")
    x0  = Function("x_0", real=True)(t)
    x1  = Function("x_1", real=True)(t)
    eps = symbols(r"\epsilon", real=True, positive=True)
    Eq0 = x0.diff(t, 2) + omega0**2*x0 + 2*mu0*x0.diff(t) + alpha0*x0*x1
    Eq1 = x1.diff(t, 2) + omega1**2*x1 + 2*mu1*x1.diff(t) + alpha1*x0**2
    dyn = MMS.DynamicalSystem(t, [x0, x1], [Eq0, Eq1], [omega0, omega1], fF=[eta0, eta1], F=F)
    
    # MMS, all the orders rewritten in polar form
    _, sub_scaling = MMS.scale_parameters((F, eta0, eta1, mu0, mu1, sigma1, alpha0, alpha1),
                                          (0, 1, 2, 1, 1, 1, 0, 0), eps)
    mms = MMS.MultipleScalesOscillator(dyn, eps, 1, omega0, sub_scaling, ratio_omegaMMS=2,
                                       ratio_omega_osc=[1, 2], detunings=[0, sigma1], amplitude_scaling=1)
    mms.apply_MMS(orders_polar="all")
    
    for x in mms.sol.x:
        assert not [power for power in x.atoms(Pow) if power.base.func in (cos, sin) and power.base.has(t)]


@pytest.mark.parametrize("orders_polar, expected", [("all", [0, 1]), (0, [0]), (1, [1]), ([0, 1], [0, 1])])
def test_orders_polar(duffing, orders_polar, expected):
    """
    Orders rewritten in polar form: "all", a single order, or a list. The orders not rewritten are None in
    xO_polar.
    """
    mms = copy.deepcopy(duffing("oscillator", NE_FIRST_ORDER).mms)
    mms.sol_x_polar(orders_polar=orders_polar)
    assert mms.sol.orders_polar == expected
    for order in range(mms.Ne + 1):
        assert (mms.sol.xO_polar[0][order] is not None) == (order in expected)


@pytest.mark.parametrize("orders_polar", (True, False, [0, True]))
def test_orders_polar_boolean(duffing, orders_polar):
    """
    A boolean is not an order (True == 1 for python): ValueError (dev/todo.md, 4.1).
    """
    mms = copy.deepcopy(duffing("oscillator", NE_FIRST_ORDER).mms)
    with pytest.raises(ValueError, match="boolean"):
        mms.sol_x_polar(orders_polar=orders_polar)


def test_all_orders_polar_by_default(duffing):
    """
    By default, all the orders are rewritten in polar form, by sol_x_polar and apply_MMS (dev/todo.md, 4.1).
    """
    mms = copy.deepcopy(duffing("oscillator", NE_FIRST_ORDER).mms)
    mms.sol_x_polar()
    assert mms.sol.orders_polar == [0, 1]
    assert inspect.signature(MMS.MultipleScalesSystem.apply_MMS).parameters["orders_polar"].default == "all"


def test_orders_polar_above_the_truncation_order(duffing):
    """
    Rewriting an order above Ne in polar form: ValueError.
    """
    mms = copy.deepcopy(duffing("oscillator", NE_FIRST_ORDER).mms)
    with pytest.raises(ValueError, match="truncation order"):
        mms.sol_x_polar(orders_polar=NE_FIRST_ORDER + 1)


@pytest.mark.parametrize("form", FORMS)
def test_polar_solutions_one_list_per_oscillator(duffing, form):
    """
    xO_polar has one list per oscillator, as xO.
    """
    system = duffing(form, NE_FIRST_ORDER)
    assert len(system.mms.sol.xO_polar) == system.mms.ndof


#%% Harmonics
@pytest.mark.parametrize("Ne, harmonics", [(1, [1, 3]), (2, [1, 3, 5])])
def test_find_harmonics(duffing, Ne, harmonics):
    """
    The cubic nonlinearity generates the odd harmonics up to 2 Ne + 1.
    """
    assert duffing("oscillator", Ne).mms.find_harmonics() == harmonics


@pytest.mark.parametrize("form", FORMS)
def test_harmonics_of_the_solution_in_both_forms(duffing, form):
    """
    apply_MMS extracts the harmonics of the solution in both forms, not only in complex form: the leading order
    of the Duffing oscillator oscillates at omega.
    """
    mms = duffing(form, NE_FIRST_ORDER).mms
    assert len(mms.sol.x_harmonics) == mms.ndof
    assert sorted(mms.sol.x_harmonics[0].harmonics) == [1]


def test_harmonics_of_a_signal(duffing_symbols):
    """
    x = 2 cos(omega t) + 3 sin(3 omega t) - 4 cos(3 omega t): harmonics 1 and 3, of amplitudes 2 and 5.
    """
    s     = duffing_symbols
    omega = symbols(r"\omega", positive=True)
    x     = 2*cos(omega*s.t) + 3*sin(3*omega*s.t) - 4*cos(3*omega*s.t)
    assert get_harmonics(x, omega, s.t) == {1, 3}

    harmonics  = SolHarmonics(x, omega, s.t)
    amplitudes = dict(zip(harmonics.harmonics, harmonics.ah))
    assert amplitudes == {1: 2, 3: 5}


#%% Coordinate changes and rescaling
def test_cartesian_to_polar():
    """
    p^2 + q^2 -> a^2 and p -> a cos(beta) with p = a cos(beta), q = a sin(beta).
    """
    a, beta = symbols(r"a \beta", positive=True)
    p, q    = symbols("p q", real=True)
    sub_polar = [(p, a*cos(beta)), (q, a*sin(beta))]
    assert cartesian_to_polar(p**2 + q**2, sub_polar) == a**2
    assert cartesian_to_polar(p, sub_polar) == a*cos(beta)


def test_rescale_backbone_curve(duffing):
    """
    The backbone curve rescaled with the unscaled parameters: omega = omega0 + 3 gamma a^2 / (8 omega0), no eps.
    """
    system = duffing("oscillator", NE_FIRST_ORDER)
    omega  = rescale(system.ss.sol_BBC.omega, system.mms)
    reference = system.omega0 + 3*system.unscaled.gamma*system.a**2/(8*system.omega0)
    assert system.eps not in omega.free_symbols
    assert _is_zero(omega - reference)


#%% Transient response
def test_van_der_pol_transient_amplitude(van_der_pol):
    """
    a(t) = 2 / sqrt(1 + (4 / a_i^2 - 1) exp(-eps mu t)) (Nayfeh); a(0) = a_i. Both sides are positive, so
    their squares are compared (simplify does not see through the square roots).
    """
    transient = van_der_pol.mms.sol_transient
    a_initial = list(transient.IC["a"].values())[0]
    t, eps, mu = van_der_pol.t, van_der_pol.eps, van_der_pol.mu
    reference = 2/sqrt(1 + (4/a_initial**2 - 1)*exp(-eps*mu*t))
    assert _is_zero(transient.a**2 - reference**2)
    assert _is_zero(transient.a.subs(t, 0) - a_initial)


def test_van_der_pol_transient_phase_and_frequency(van_der_pol):
    """
    Phase beta = beta_i + eps sigma t, absolute phase psi = omega0 t - beta_i, frequency omega0 (first order).
    """
    transient = van_der_pol.mms.sol_transient
    beta_initial = list(transient.IC["beta"].values())[0]
    t, eps = van_der_pol.t, van_der_pol.eps
    assert _is_zero(transient.beta - (beta_initial + eps*van_der_pol.sigma*t))
    assert _is_zero(transient.psi - (van_der_pol.omega0*t - beta_initial))
    assert _is_zero(transient.omega - van_der_pol.omega0)


def test_transient_initial_conditions_are_not_shared(van_der_pol):
    """
    Two transient computations without initial conditions get their own dict of initial conditions: the default
    value of `IC` is not a dict shared by all the calls (a mutable default would be filled by the first call and
    reused by the next ones).
    """
    mms = copy.deepcopy(van_der_pol.mms)
    mms.solve_transient(solve_dof=0)
    assert mms.sol_transient.IC is not van_der_pol.mms.sol_transient.IC
