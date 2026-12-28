# -*- coding: utf-8 -*-
r"""
Shared fixtures of the tests: the standard systems, analysed with the MMS.

Three systems are built, each with the public API only (as in the examples):

* the damped, forced Duffing oscillator

  .. math::
      \ddot{x} + \omega_0^2 x + \gamma x^3 + c \dot{x} = F \cos(\omega t),

  with :math:`\gamma` scaled by :math:`\epsilon`, and :math:`F`, :math:`c` by :math:`\epsilon^{N_e}`;

* the damped, forced linear oscillator (the Duffing oscillator with :math:`\gamma = 0`), with :math:`F`, :math:`c`
  scaled by :math:`\epsilon`;

* the Van der Pol oscillator

  .. math::
      \ddot{x} + \omega_0^2 x + \mu (x^2 - 1) \dot{x} = 0,

  with :math:`\mu` scaled by :math:`\epsilon`.

Building a system takes a few seconds (symbolic computation), so each one is built once per test session and
shared by the tests (:func:`functools.lru_cache`). By default, only the Duffing oscillator is built, in both
forms and with :math:`N_e = 1` and 2. As in the examples, only the leading order of its solution is rewritten in
polar form (the rewriting of all the orders is slow, mostly in complex form); the tests of the polar solution
ask for a variant with all the orders rewritten (``polar=True``). The linear and Van der Pol oscillators are
slow: a test that uses one of them is skipped unless ``--runslow`` is given. **The tests must not modify the
objects they receive**: a test that calls a method storing results works on a copy (:func:`copy.deepcopy`).

The matplotlib backend is set to ``Agg``, so that no window opens.
"""

#%% Imports
import copy
import functools
import types

import matplotlib
import pytest
from sympy import Function, symbols

from oscilate import MMS

matplotlib.use("Agg")

#%% Parameters of the systems
FORMS = {
    "oscillator": MMS.MultipleScalesOscillator,   # MMS on the second-order (oscillator) form
    "complex":    MMS.MultipleScalesComplex,      # MMS on the complex first-order form
}


#%% Systems slow to build (only with --runslow)
def _skip_if_slow(request, description):
    """
    Skip the current test, which uses a system slow to build, if ``--runslow`` is not given.

    Parameters
    ----------
    request : pytest.FixtureRequest
        Request of the fixture, to read the options of the command line.
    description : str
        Description of the system, for the reason of the skip.

    Returns
    -------
    None
    """
    if not request.config.getoption("--runslow"):
        pytest.skip(f"slow system ({description}): run with --runslow")


#%% Builders
def _duffing_symbols():
    r"""
    Symbols of the Duffing oscillator.

    Returns
    -------
    symbols : types.SimpleNamespace
        `t`, `x` (function of t), `eps` and the unscaled parameters `omega0`, `gamma`, `F`, `c`.
    """
    omega0, F, c = symbols(r"\omega_0, F, c", real=True, positive=True)
    gamma        = symbols(r"\gamma", real=True)
    t            = symbols("t")
    x            = Function("x", real=True)(t)
    eps          = symbols(r"\epsilon", real=True, positive=True)
    return types.SimpleNamespace(t=t, x=x, eps=eps, omega0=omega0, gamma=gamma, F=F, c=c)


@functools.lru_cache(maxsize=None)
def _build_duffing(form, Ne, polar=False):
    r"""
    Duffing oscillator analysed with the MMS, with its forced response and backbone curve.

    Parameters
    ----------
    form : str
        Form of the equations the MMS is applied to: ``"oscillator"`` or ``"complex"``.
    Ne : int
        Truncation order of the asymptotic series.
    polar : bool, optional
        Rewrite all the orders of the solution in polar form (slow), instead of the leading order only.
        The system is then a copy of the one with ``polar=False``, whose solution is rewritten, and whose
        backbone curve is computed again.
        Default is False.

    Returns
    -------
    system : types.SimpleNamespace
        The objects of the analysis (`dyn`, `mms`, `ss`) and the symbols needed to write reference results:
        `t`, `omega0`, `eps`, the scaled parameters `gamma`, `F`, `c`, the unscaled ones in `unscaled`, the
        detuning `sigma`, the amplitude and phase `a_t`, `beta_t` (functions of the time t, as in the
        modulation equations after reconstitution) and their steady-state symbols `a`, `beta`.
    """

    # Variant with all the orders in polar form: rewriting of a copy of the system
    if polar:
        system = _build_duffing(form, Ne)
        mms = copy.deepcopy(system.mms)
        mms.sol_x_polar(orders_polar="all")
        ss = MMS.SteadyState(mms)
        ss.solve_BBC(solve_dof=0, c=system.c)
        return types.SimpleNamespace(**{**vars(system), "mms": mms, "ss": ss})

    # Dynamical system
    s   = _duffing_symbols()
    Eq  = s.x.diff(s.t, 2) + s.omega0**2*s.x + s.gamma*s.x**3 + s.c*s.x.diff(s.t)
    dyn = MMS.DynamicalSystem(s.t, s.x, Eq, s.omega0, F=s.F)
    if form == "complex":
        dyn.complex_form()

    # Scaling and MMS (leading order of the solution rewritten in polar form)
    param_scaled, sub_scaling = MMS.scale_parameters((s.gamma, s.F, s.c), (1, Ne, Ne), s.eps)
    mms = FORMS[form](dyn, s.eps, Ne, s.omega0, sub_scaling)
    mms.apply_MMS(orders_polar=0)

    # Steady state: forced response and backbone curve
    ss = MMS.SteadyState(mms)
    ss.solve_forced(solve_dof=0)
    ss.solve_BBC(solve_dof=0, c=param_scaled[2])

    return types.SimpleNamespace(
        dyn=dyn, mms=mms, ss=ss, t=s.t, omega0=s.omega0, eps=s.eps,
        gamma=param_scaled[0], F=param_scaled[1], c=param_scaled[2], sigma=mms.sigma,
        unscaled=types.SimpleNamespace(gamma=s.gamma, F=s.F, c=s.c),
        a_t=mms.coord.at[0], beta_t=mms.coord.betat[0], a=ss.coord.a[0], beta=ss.coord.beta[0],
    )


@functools.lru_cache(maxsize=None)
def _build_duffing_stability(form, Ne, coord, analyse_blocks=False):
    r"""
    Stability analysis of the forced response of the Duffing oscillator.

    A new :class:`~oscilate.MMS.steady_state.SteadyState` is built from the MMS of :func:`_build_duffing`, so
    that each analysis starts from the same state.

    Parameters
    ----------
    form : str
        Form of the equations the MMS is applied to: ``"oscillator"`` or ``"complex"``.
    Ne : int
        Truncation order of the asymptotic series.
    coord : str
        Coordinates of the stability analysis: ``"polar"`` or ``"cartesian"``.
    analyse_blocks : bool, optional
        Analyse the diagonal blocks of the Jacobian.
        Default is False.

    Returns
    -------
    ss : SteadyState
        Steady state with the forced response and its stability analysis (eigenvalues, bifurcation curves and
        trace curves).
    """
    system = _build_duffing(form, Ne)
    ss = MMS.SteadyState(system.mms)
    ss.solve_forced(solve_dof=0)
    ss.stability_analysis_forced(coord=coord, eigenvalues=True, bifurcation_curves=True, trace_curves=True,
                                 analyse_blocks=analyse_blocks)
    return ss


@functools.lru_cache(maxsize=None)
def _build_linear():
    r"""
    Linear oscillator analysed with the MMS at first order, with its forced response.

    Returns
    -------
    system : types.SimpleNamespace
        The objects of the analysis (`dyn`, `mms`, `ss`) and the symbols needed to write reference results:
        `omega0`, `eps`, the scaled parameters `F`, `c`, the detuning `sigma` and the steady-state amplitude `a`.
    """
    s   = _duffing_symbols()
    Eq  = s.x.diff(s.t, 2) + s.omega0**2*s.x + s.c*s.x.diff(s.t)
    dyn = MMS.DynamicalSystem(s.t, s.x, Eq, s.omega0, F=s.F)
    param_scaled, sub_scaling = MMS.scale_parameters((s.F, s.c), (1, 1), s.eps)
    mms = MMS.MultipleScalesOscillator(dyn, s.eps, 1, s.omega0, sub_scaling)
    mms.apply_MMS(orders_polar=0)
    ss = MMS.SteadyState(mms)
    ss.solve_forced(solve_dof=0)
    return types.SimpleNamespace(
        dyn=dyn, mms=mms, ss=ss, omega0=s.omega0, eps=s.eps, F=param_scaled[0], c=param_scaled[1],
        sigma=mms.sigma, a=ss.coord.a[0],
    )


@functools.lru_cache(maxsize=None)
def _build_van_der_pol():
    r"""
    Van der Pol oscillator analysed with the MMS at first order, with its transient response and limit cycle.

    Returns
    -------
    system : types.SimpleNamespace
        The objects of the analysis (`dyn`, `mms`, `ss`) and the symbols needed to write reference results:
        `t`, `omega0`, `eps`, the scaled parameter `mu` and the unscaled one `mu_unscaled`, the detuning
        `sigma`, the amplitude `a_t` (function of the time t) and its steady-state symbol `a`.
    """

    # Parameters and variables
    omega0 = symbols(r"\omega_0", real=True, positive=True)
    mu     = symbols(r"\mu", real=True, positive=True)
    t      = symbols("t")
    x      = Function("x", real=True)(t)
    eps    = symbols(r"\epsilon", real=True, positive=True)

    # Dynamical system, scaling and MMS
    Eq  = x.diff(t, 2) + omega0**2*x + mu*(x**2 - 1)*x.diff(t)
    dyn = MMS.DynamicalSystem(t, x, Eq, omega0, F=0)
    param_scaled, sub_scaling = MMS.scale_parameters((mu,), (1,), eps)
    mms = MMS.MultipleScalesOscillator(dyn, eps, 1, omega0, sub_scaling)
    mms.apply_MMS(orders_polar=0)

    # Transient response
    mms.solve_transient(solve_dof=0)

    # Steady state: limit cycle
    ss = MMS.SteadyState(mms)
    ss.solve_LC(solve_dof=0)

    return types.SimpleNamespace(
        dyn=dyn, mms=mms, ss=ss, t=t, omega0=omega0, eps=eps, mu=param_scaled[0], mu_unscaled=mu,
        sigma=mms.sigma, a_t=mms.coord.at[0], a=ss.coord.a[0],
    )


#%% Options of the command line
def pytest_addoption(parser):
    """
    Options of the command line:

    * ``--runslow``: also run the slow tests (slow systems, a few minutes);
    * ``--examples``: also run the tests of the examples (their results compared with the references, and the
      scripts themselves; about 45 min);
    * ``--update-references``: with ``--examples``, rewrite the reference results of the examples from the
      current code.
    """
    parser.addoption("--runslow", action="store_true", default=False,
                     help="also run the slow tests (slow systems, a few minutes)")
    parser.addoption("--examples", action="store_true", default=False,
                     help="also run the tests of the examples (about 45 min)")
    parser.addoption("--update-references", action="store_true", default=False,
                     help="with --examples, rewrite the reference results of tests/MMS/test_examples.py")


#: Markers skipped by default: marker -> option that runs the tests with this marker.
OPTIONAL_MARKERS = {
    "slow":     "--runslow",
    "examples": "--examples",
}


def pytest_collection_modifyitems(config, items):
    """
    Skip the tests marked ``slow`` unless ``--runslow`` is given, and those marked ``examples`` unless
    ``--examples`` is given.
    """
    for marker, option in OPTIONAL_MARKERS.items():
        if config.getoption(option):
            continue
        skip = pytest.mark.skip(reason=f"{marker} test: run with {option}")
        for item in items:
            if marker in item.keywords:
                item.add_marker(skip)


#%% Fixtures
@pytest.fixture
def duffing():
    """
    Factory of Duffing oscillators analysed with the MMS.

    Returns
    -------
    build : callable
        ``build(form, Ne, polar=False)``, see :func:`_build_duffing`. Each system is built once per session.
    """
    return _build_duffing


@pytest.fixture
def duffing_stability():
    """
    Factory of stability analyses of the Duffing oscillator.

    Returns
    -------
    build : callable
        ``build(form, Ne, coord, analyse_blocks=False)``, see :func:`_build_duffing_stability`. Each analysis
        is built once per session.
    """
    return _build_duffing_stability


@pytest.fixture
def linear(request):
    """
    Linear oscillator analysed with the MMS at first order.

    Parameters
    ----------
    request : pytest.FixtureRequest
        Request of the fixture (options of the command line).

    Returns
    -------
    system : types.SimpleNamespace
        See :func:`_build_linear`. Built once per session. Skips the test unless ``--runslow`` is given.
    """
    _skip_if_slow(request, "linear oscillator")
    return _build_linear()


@pytest.fixture
def van_der_pol(request):
    """
    Van der Pol oscillator analysed with the MMS at first order.

    Parameters
    ----------
    request : pytest.FixtureRequest
        Request of the fixture (options of the command line).

    Returns
    -------
    system : types.SimpleNamespace
        See :func:`_build_van_der_pol`. Built once per session. Slow (transient response): skips the test
        unless ``--runslow`` is given.
    """
    _skip_if_slow(request, "Van der Pol, with its transient response")
    return _build_van_der_pol()


@pytest.fixture
def duffing_symbols():
    """
    Symbols of the Duffing oscillator, for the tests that build their own objects.

    Returns
    -------
    symbols : types.SimpleNamespace
        See :func:`_duffing_symbols`.
    """
    return _duffing_symbols()
