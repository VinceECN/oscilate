# -*- coding: utf-8 -*-
r"""
Method of Multiple Scales (MMS) applied to systems of coupled nonlinear oscillators, and analysis of its results.

Modules:

* :mod:`oscilate.MMS.dyn_sys`: :class:`DynamicalSystem`, the system of equations (oscillator or complex form);
* :mod:`oscilate.MMS.mms`: :class:`MultipleScalesSystem`, the base class of the MMS, and
  :func:`scale_parameters`;
* :mod:`oscilate.MMS.mms_oscillator`: :class:`MultipleScalesOscillator`, the MMS on the oscillator form;
* :mod:`oscilate.MMS.mms_complex`: :class:`MultipleScalesComplex`, the MMS on the complex form;
* :mod:`oscilate.MMS.steady_state`: :class:`SteadyState`, the forced response, backbone curve, limit cycles
  and stability;
* :mod:`oscilate.MMS.visualisation`: numerical evaluation and figures.

Typical use::

    from oscilate import MMS
    dyn = MMS.DynamicalSystem(t, x, Eq, omega0, F=F)
    param_scaled, sub_scaling = MMS.scale_parameters(param, scaling, eps)
    mms = MMS.MultipleScalesOscillator(dyn, eps, Ne, omega0, sub_scaling)
    mms.apply_MMS()
    ss = MMS.SteadyState(mms)
    ss.solve_forced(solve_dof=0)
"""

#%% Public API
from .dyn_sys import DynamicalSystem
from .mms import MultipleScalesSystem, scale_parameters
from .mms_oscillator import MultipleScalesOscillator
from .mms_complex import MultipleScalesComplex
from .steady_state import SteadyState
from . import dyn_sys, mms, steady_state, visualisation
