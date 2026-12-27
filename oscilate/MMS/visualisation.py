# -*- coding: utf-8 -*-
r"""
Numerical evaluation and figures of the results of the Method of Multiple Scales (MMS).

The symbolic results of :class:`~oscilate.MMS.mms.MultipleScalesSystem` and
:class:`~oscilate.MMS.steady_state.SteadyState` are evaluated for numerical values of the parameters (`param`,
a list of (symbol, value) tuples), after the scaling is undone (:func:`~oscilate.MMS.mms.rescale`). Each class
evaluates one kind of curve at construction, and plots it with its ``plot`` method(s):

* :class:`BackboneCurve`: frequency and maximum displacement of the free response;
* :class:`FrequencyResponseCurve`: forced response as a function of the frequency, with its stability and the
  bifurcation curves;
* :class:`AmplitudeResponseCurve`: forced response as a function of the forcing amplitude;
* :class:`TransientResponse`: transient response (phase portrait and time series);
* :class:`LimitCycle`: limit cycle (phase portrait and time series).

The ``evaluate_*`` functions do the evaluations used by these classes.

Typical use::

    FRC = FrequencyResponseCurve(mms, ss, dyn, param)
    FRC.plot(ss=ss)
"""

#%% Imports
import logging
from typing import TYPE_CHECKING, Union

import matplotlib.pyplot as plt
import numpy as np
from numpy import ndarray
from sympy.physics.vector.printing import vlatex

from .. import sympy_functions as sfun
from .mms import rescale

logger = logging.getLogger(__name__)   # progress messages (see oscilate.messages)

#%% Backbone curve class
class BackboneCurve:
    """
    Evaluate the backbone curve for given numerical parameters. This transforms the sympy expressions to numpy arrays. They can then be plotted.

    Parameters
    ----------
    mms : MultipleScalesSystem
        The MMS object.
    ss : SteadyState
        The MMS results evaluated at steady state.
    dyn : DynamicalSystem
        The initial dynamical system.
    param : list[tuple]
        A list whose values are tuples with 2 elements:

        1. The sympy symbol of a parameter,

        2. The numerical value(s) taken by that parameter.
    
    """

    # Class-level annotations for pyreverse
    if TYPE_CHECKING:
        a           : np.ndarray
        omegaMMS    : float
        omega       : np.ndarray
        param       : dict

    def __init__(self, mms, ss, dyn, param):
        
        # Information
        logger.info("Converting sympy BBC expressions to numpy")

        # Construct a dictionary of substitutions
        param_dic = {}
        for ii in range(len(param)):
            if param[ii][0] == ss.coord.a[ss.sol_BBC.solve_dof]:
                param_dic["a"] = param[ii]
            elif param[ii][0] == dyn.forcing.F:
                param_dic["F"] = param[ii]
            else:
                param_dic[f"param_{ii}"] = param[ii]
                
        # Initialisation
        self.a        = param_dic["a"][1]
        self.param    = param_dic
        self.omegaMMS = evaluate_omegaMMS(mms, param_dic)

        # Evaluation of the BBC
        self.omega = evaluate_omega_BBC(mms, ss, param_dic)
        if ss.sol_BBC.xmax != None:
            self.xmax = evaluate_xmax_BBC(mms, ss, param_dic)
    
    def plot(self, **kwargs):
        r"""
        Plots the backbone curve.

        Parameters
        ----------
        **kwargs
            Options of the figure:

            * ``fig_param`` (dict): passed to :func:`matplotlib.pyplot.subplots`. Default is an empty dict.
            * ``ss`` (SteadyState): steady state, used to name the axes. Default is None, i.e. generic names.
            * ``amp_name`` (str): LaTeX name of the amplitude axis. Default is the amplitude of `ss`.
            * ``xlim`` (list of 2 float): limits of the frequency axis. Default is :math:`[0.9, 1.1]
              \omega_{\textrm{MMS}}`.

        Returns
        -------
        fig : Figure
            The amplitude plot :math:`a(\omega)`.
        """

        # Extract the BBC data
        a        = self.__dict__.get("a",        np.full(10, np.nan))
        omega    = self.__dict__.get("omega",    np.full_like(a, np.nan))
        omegaMMS = self.__dict__.get("omegaMMS", np.nan)
        
        # Extract the keyword arguments
        fig_param  = kwargs.get("fig_param", dict())
        if "ss" in kwargs.keys():
            ss = kwargs.get("ss")
            amp_name   = kwargs.get("amp_name", vlatex(ss.coord.a[ss.sol_forced.solve_dof]))
        else:
            amp_name   = kwargs.get("amp_name", "amplitude")

        xlim = kwargs.get("xlim", [coeff*omegaMMS for coeff in (0.9, 1.1)])
        if np.isnan(xlim).any():
            xlim = [None, None]

        # Backbone curve 
        fig, ax = plt.subplots(**fig_param)
        ax.plot(omega, a, c="tab:grey", lw=0.7)
        ax.axvline(omegaMMS, c="k")
        
        ax.set_xlim(xlim)
        ax.set_xlabel(r"$\omega_{\text{nl}}$")
        ax.set_ylabel(r"${}$".format(amp_name))
        ax.margins(y=0)

        # Return
        return fig


#%% Frequency response curve class
class FrequencyResponseCurve:
    """
    Evaluate the frequency response curves (FRC) and bifurcation curves (if computed) for given numerical parameters. This transforms the sympy expressions to numpy arrays. They can then be plotted.

    Parameters
    ----------
    mms : MultipleScalesSystem
        The MMS object.
    ss : SteadyState
        The MMS results evaluated at steady state.
    dyn : DynamicalSystem
        The initial dynamical system.
    param : list[tuple]
        A list whose values are tuples with 2 elements:

        1. The sympy symbol of a parameter,

        2. The numerical value(s) taken by that parameter.

    bif : bool, optional
        Evaluate the bifurcation curves. 
        Default is `True`.
    """

    # Class-level annotations for pyreverse
    if TYPE_CHECKING:
        a           : np.ndarray
        omega       : list[ndarray]
        omegaMMS    : float
        omega_bif   : list[ndarray]
        param       : dict
        phase       : list[ndarray]
        phase_bif   : list[ndarray]

    def __init__(self, mms, ss, dyn, param, bif=True):
        
        # Information
        logger.info("Converting sympy FRC expressions to numpy")

        # Construct a dictionary of substitutions
        param_dic = {}
        for ii in range(len(param)):
            if param[ii][0] == ss.coord.a[ss.sol_forced.solve_dof]:
                param_dic["a"] = param[ii]
            elif param[ii][0] == dyn.forcing.F:
                param_dic["F"] = param[ii]
            else:
                param_dic[f"param_{ii}"] = param[ii]
                
        # Initialisation
        self.a        = param_dic["a"][1]
        self.param    = param_dic
        self.omegaMMS = evaluate_omegaMMS(mms, param_dic)

        # Evaluation of the FRC
        self.omega = evaluate_omega_FRC(mms, ss, param_dic)
        self.phase = []
        for omegai in self.omega:
            self.phase.append(evaluate_phase(mms, ss, dyn, param_dic, omegai, self.param["F"][1]))

        if bif:
            self.omega_bif = evaluate_omega_bif(mms, ss, param_dic)
            if isinstance(self.omega_bif, np.ndarray):
                self.phase_bif = evaluate_phase(mms, ss, dyn, param_dic, self.omega_bif, self.param["F"][1])
            elif isinstance(self.omega_bif, list):
                self.phase_bif = []
                for omegai in self.omega_bif:
                    self.phase_bif.append(evaluate_phase(mms, ss, dyn, param_dic, omegai, self.param["F"][1]))
    
    def plot(self, BBC=None, **kwargs):
        r"""
        Plots the frequency response curves (FRC), both frequency-amplitude and frequency-phase.
        Also includes the stability information if computed, and the backbone curve if given.

        Parameters
        ----------
        BBC : BackboneCurve, optional
            The evaluated backbone curve, plotted with the response.
            Default is None, i.e. no backbone curve.
        **kwargs
            Options of the figure:

            * ``fig_param`` (dict): passed to :func:`matplotlib.pyplot.subplots`. Default is an empty dict.
            * ``ss`` (SteadyState): steady state, used to name the axes. Default is None, i.e. generic names.
            * ``amp_name`` (str): LaTeX name of the amplitude axis. Default is the amplitude of `ss`.
            * ``phase_name`` (str): LaTeX name of the phase axis. Default is the phase of `ss`.
            * ``xlim`` (list of 2 float): limits of the frequency axis. Default is :math:`[0.9, 1.1]
              \omega_{\textrm{MMS}}`.

        Returns
        -------
        fig1 : Figure
            The amplitude plot :math:`a(\omega)`.
        fig2 : Figure
            The phase plot :math:`\beta(\omega)`.
        """

        # Extract the FRC data
        a         = self.__dict__.get("a",          np.full(10, np.nan))
        omega     = self.__dict__.get("omega",      [np.full_like(a, np.nan)])
        omegaMMS  = self.__dict__.get("omegaMMS",   np.nan)
        phase     = self.__dict__.get("phase",      [np.full_like(a, np.nan)])
        omega_bif = self.__dict__.get("omega_bif",  [np.full_like(a, np.nan)])
        phase_bif = self.__dict__.get("phase_bif",  [np.full_like(a, np.nan)])

        # Extract the backbone curve data if any
        if BBC != None:
            a_BBC     = BBC.__dict__.get("a"    ,  np.full_like(a, np.nan))
            omega_BBC = BBC.__dict__.get("omega",  np.full_like(a, np.nan))
            if not isinstance(omega_BBC, np.ndarray):
                omega_BBC = np.full_like(a_BBC, omega_BBC)
        
        # Extract the keyword arguments
        fig_param  = kwargs.get("fig_param", dict())
        if "ss" in kwargs.keys():
            ss = kwargs.get("ss")
            amp_name   = kwargs.get("amp_name", vlatex(ss.coord.a[ss.sol_forced.solve_dof]))
            phase_name = kwargs.get("phase_name", vlatex(ss.sol_forced.cos_phase[0].args[0]))
        else:
            amp_name   = kwargs.get("amp_name", "amplitude")
            phase_name = kwargs.get("phase_name", "phase")

        xlim = kwargs.get("xlim", [coeff*omegaMMS for coeff in (0.9, 1.1)])
        if np.isnan(xlim).any():
            xlim = [None, None]

        # FRC - amplitude 
        fig1, ax = plt.subplots(**fig_param)
        if BBC != None: 
            ax.plot(omega_BBC, a_BBC, c="tab:grey", lw=0.7)
        ax.axvline(omegaMMS, c="k")
        [ax.plot(omegai, a, c="tab:blue") for omegai in omega]
        [ax.plot(omegai, a, c="tab:red", lw=0.7) for omegai in omega_bif]
        
        ax.set_xlim(xlim)
        ax.set_xlabel(r"$\omega$")
        ax.set_ylabel(r"${}$".format(amp_name))
        ax.margins(y=0)

        if BBC == None:
            ax.set_ylim(0, 1.2*np.max(a))
        
        # FRC - phase
        fig2, ax = plt.subplots(**fig_param)
        ax.axvline(omegaMMS, c="k")
        ax.axhline(0.5, c="k", lw=0.7)
        [ax.plot(omegai, phasei/np.pi, c="tab:blue") for (omegai, phasei) in zip(omega, phase)]
        [ax.plot(omegai, phasei/np.pi, c="tab:red", lw=0.7) for (omegai, phasei) in zip(omega_bif, phase_bif)]
        
        ax.set_xlim(xlim)
        ax.set_xlabel(r"$\omega$")
        ax.set_ylabel(r"${} \; [\pi]$".format(phase_name))
        
        # Return
        return fig1, fig2


#%% Amplitude response curve class
class AmplitudeResponseCurve:
    """
    Evaluate the amplitude response curves (ARC) for given numerical parameters. 
    'Amplitude' refers to the forcing amplitude.
    This transforms the sympy expressions to numpy arrays.
    They can then be plotted.

    Parameters
    ----------
    mms : MultipleScalesSystem
        The MMS object.
    ss : SteadyState
        The MMS results evaluated at steady state.
    dyn : DynamicalSystem
        The initial dynamical system.
    param : list[tuple]
        A list whose values are tuples with 2 elements:

        1. The sympy symbol of a parameter,

        2. The numerical value(s) taken by that parameter.
    """

    # Class-level annotations for pyreverse
    if TYPE_CHECKING:
        F           : Union[list[ndarray], ndarray]
        a           : np.ndarray
        omegaMMS    : float
        param       : dict
        phase       : list[ndarray]

    def __init__(self, mms, ss, dyn, param):
        
        # Information
        logger.info("Converting sympy ARC expressions to numpy")

        # Construct a dictionary of substitutions
        param_dic = {}
        for ii in range(len(param)):
            if param[ii][0] == ss.coord.a[ss.sol_forced.solve_dof]:
                param_dic["a"] = param[ii]
            elif param[ii][0] == mms.omega:
                param_dic["omega"] = param[ii]
            else:
                param_dic[f"param_{ii}"] = param[ii]
                
        # Initialisation
        self.a        = param_dic["a"][1]
        self.param    = param_dic
        self.omegaMMS = evaluate_omegaMMS(mms, param_dic)

        # Evaluation of the ARC
        self.F     = evaluate_F_ARC(mms, ss, self.param)
        if isinstance(self.F, np.ndarray):
            self.phase = evaluate_phase(mms, ss, dyn, self.param, self.param["omega"][1], self.F)
        elif isinstance(self.F, list):
            self.phase = []
            for Fi in self.F:
                self.phase.append(evaluate_phase(mms, ss, dyn, self.param, self.param["omega"][1], Fi))


    def plot(self, **kwargs):
        r"""
        Plots the amplitude-response curves (ARC), both forcing amplitude-amplitude and forcing amplitude-phase.

        Parameters
        ----------
        **kwargs
            Options of the figure:

            * ``fig_param`` (dict): passed to :func:`matplotlib.pyplot.subplots`. Default is an empty dict.
            * ``ss`` (SteadyState): steady state, used to name the axes. Default is None, i.e. generic names.
            * ``amp_name`` (str): LaTeX name of the amplitude axis. Default is the amplitude of `ss`.
            * ``phase_name`` (str): LaTeX name of the phase axis. Default is the phase of `ss`.
            * ``xlim`` (list of 2 float): limits of the forcing axis. Default is :math:`[0, \max(F)]`.

        Returns
        -------
        fig1 : Figure
            The amplitude plot :math:`a(F)`.
        fig2 : Figure
            The phase plot :math:`\beta(F)`.
        """

        # Extract the FRC data and keyword arguments
        a     = self.__dict__.get("a", np.full(10, np.nan))
        F     = self.__dict__.get("F", np.full_like(a, np.nan))
        phase = self.__dict__.get("phase", np.full_like(a, np.nan))
        
        # Extract the keyword arguments
        fig_param  = kwargs.get("fig_param", dict())
        if "ss" in kwargs.keys():
            ss = kwargs.get("ss")
            amp_name   = kwargs.get("amp_name", vlatex(ss.coord.a[ss.sol_forced.solve_dof]))
            phase_name = kwargs.get("phase_name", vlatex(ss.sol_forced.cos_phase[0].args[0]))
        else:
            amp_name   = kwargs.get("amp_name", "amplitude")
            phase_name = kwargs.get("phase_name", "phase")

        if isinstance(F, np.ndarray):
            xlim = kwargs.get("xlim", [0, np.nanmax(F)])
        elif isinstance(F, list):
            xlim = kwargs.get("xlim", [0, np.nanmax(np.hstack(F))])
        if np.isinf(xlim).any():
            xlim = [None, None]

        # ARC - amplitude 
        fig1, ax = plt.subplots(**fig_param)
        if isinstance(F, np.ndarray):
            ax.plot(F, a, c="tab:blue")
        elif isinstance(F, list):
            [ax.plot(Fi, a, c="tab:blue") for Fi in F]
        
        ax.set_xlim(xlim)
        ax.set_xlabel(r"$F$")
        ax.set_ylabel(r"${}$".format(amp_name))
        ax.margins(x=0, y=0)

        # ARC - phase
        fig2, ax = plt.subplots(**fig_param)
        ax.axhline(0.5, c="k", lw=0.7)
        if isinstance(F, np.ndarray):
            ax.plot(F, phase/np.pi, c="tab:blue")
        elif isinstance(F, list):
            [ax.plot(Fi, phasei/np.pi, c="tab:blue") for (Fi, phasei) in zip(F, phase)]
        
        ax.set_xlim(xlim)
        ax.set_xlabel(r"$F$")
        ax.set_ylabel(r"${} \; [\pi]$".format(phase_name))
        ax.margins(x=0)
        
        # Return
        return fig1, fig2


#%% Transient response class
class TransientResponse:
    """
    Evaluate the transient response for given numerical parameters. 
    This transforms the sympy expressions to numpy arrays.
    They can then be plotted in the phase portrait and as time signals.

    Parameters
    ----------
    mms : MultipleScalesSystem
        The MMS object.
    param : list[tuple]
        A list whose values are tuples with 2 elements:

        1. The sympy symbol of a parameter,

        2. The numerical value(s) taken by that parameter.
    """

    # Class-level annotations for pyreverse
    if TYPE_CHECKING:
        a           : np.ndarray
        dxdt        : np.ndarray
        param       : dict
        psi         : np.ndarray
        solve_dof   : int
        t           : np.ndarray
        x           : np.ndarray

    def __init__(self, mms, param):
        
        # Information
        logger.info("Converting sympy transient response expressions to numpy")

        # Construct a dictionary of substitutions
        param_dic = {}
        for ii in range(len(param)):
            if param[ii][0] == mms.t:
                param_dic["t"] = param[ii]
            elif param[ii][0] in mms.sol_transient.IC["a"].values():
                param_dic["ai"] = param[ii]
            elif param[ii][0] in mms.sol_transient.IC["a"].values():
                param_dic["betai"] = param[ii]
            else:
                param_dic[f"param_{ii}"] = param[ii]

        # Compute the slow time solutions
        a, psi, dadt, dpsidt = evaluate_transient_slow_time(mms, param_dic)

        slow_sol           = dict()
        slow_sol["a"]      = (mms.coord.at[mms.sol_transient.solve_dof], a)
        slow_sol["psi"]    = (mms.coord.psi, psi)
        slow_sol["dadt"]   = (mms.coord.at[mms.sol_transient.solve_dof].diff(mms.t), dadt)
        slow_sol["dpsidt"] = (mms.coord.psi.diff(mms.t), dpsidt)

        # Compute the time signals
        x, dxdt = evaluate_transient_trajectory(mms, param_dic | slow_sol)

        # Store the results
        self.param = param_dic
        self.t     = param_dic["t"][1]
        self.a     = a
        self.psi   = psi
        self.x     = x
        self.dxdt  = dxdt
        self.solve_dof = mms.sol_transient.solve_dof

    def plot_PP(self, c="tab:blue", **kwargs):
        r"""
        Plots the transient trajectory in the phase portrait.

        Parameters
        ----------
        c : str, optional
            The color of the line.
            Default is ``"tab:blue"``.
        **kwargs
            Options of the figure:

            * ``fig_param`` (dict): passed to :func:`matplotlib.pyplot.subplots`. Default is an empty dict.

        Returns
        -------
        fig : Figure
            The phase portrait plot.
        """

        # Extract the keyword arguments
        fig_param  = kwargs.get("fig_param", dict())
        
        # Trajectory plot
        fig, ax = plt.subplots(**fig_param)
        ax.plot(self.x, self.dxdt, c=c)
        ax.plot(self.x[0], self.dxdt[0], marker="o", mfc=c, mec="none", ms=4)
        
        # Labels
        ax.set_xlabel(r"$x_{}$".format(self.solve_dof))
        ax.set_ylabel(r"$\dot{{x}}_{}$".format(self.solve_dof))

        # Return
        return fig
    
    def plot_time(self, c="tab:blue", **kwargs):
        r"""
        Plots the transient time response.

        Parameters
        ----------
        c : str, optional
            The color of the line.
            Default is ``"tab:blue"``.
        **kwargs
            Options of the figure:

            * ``fig_param`` (dict): passed to :func:`matplotlib.pyplot.subplots`. Default is an empty dict.

        Returns
        -------
        fig : Figure
            The time plot.
        """

        # Extract the keyword arguments
        fig_param  = kwargs.get("fig_param", dict())
        
        # Time plot
        fig, ax = plt.subplots(**fig_param)
        ax.plot(self.t, self.x, c=c)
        
        # Labels
        ax.set_xlabel(r"$t$")
        ax.set_ylabel(r"$x_{}$".format(self.solve_dof))

        # Return
        return fig


#%% Limit cycle class
class LimitCycle:
    """
    Evaluate the limit cycle for given numerical parameters. 
    This transforms the sympy expressions to numpy arrays.
    They can then be plotted in the phase portrait and as time signals.

    Parameters
    ----------
    mms : MultipleScalesSystem
        The MMS object.
    ss : SteadyState
        The SS object.
    param : list[tuple]
        A list whose values are tuples with 2 elements:

        1. The sympy symbol of a parameter,

        2. The numerical value(s) taken by that parameter.
    Npts : int, optional
        Number of time points.
        Default is 1000.
    """

    # Class-level annotations for pyreverse
    if TYPE_CHECKING:
        a           : float
        beta        : float
        dxdt        : np.ndarray
        param       : dict
        solve_dof   : int
        t           : np.ndarray
        x           : np.ndarray

    def __init__(self, mms, ss, param, Npts=1000):
        
        # Information
        logger.info("Converting sympy limit cycle expressions to numpy")

        # Construct a dictionary of substitutions
        param_dic = {}
        for ii in range(len(param)):
            param_dic[f"param_{ii}"] = param[ii]

        # Compute the LC amplitude, phase and frequency.
        a, beta, omega = evaluate_LC(mms, ss, param_dic)
        LC_sol          = dict()
        LC_sol["a"]     = (ss.coord.a[ss.sol_LC.solve_dof], a)
        LC_sol["beta"]  = (ss.coord.beta[ss.sol_LC.solve_dof], beta)
        LC_sol["omega"] = (ss.omega, omega)

        # Compute the time signals
        param_dic["t"] = (mms.t, np.linspace(0, 2*np.pi/omega, Npts))
        x, dxdt = evaluate_LC_trajectory(mms, ss, param_dic | LC_sol)

        # Store the results
        self.param = param_dic
        self.t     = param_dic["t"][1]
        self.a     = a
        self.beta  = beta
        self.x     = x
        self.dxdt  = dxdt
        self.solve_dof = ss.sol_LC.solve_dof

    def plot_PP(self, c="tab:blue", lw=2, **kwargs):
        r"""
        Plots the limit cycle in the phase portrait.

        Parameters
        ----------
        c : str, optional
            The color of the line.
            Default is ``"tab:blue"``.
        lw : float, optional
            The linewidth.
            Default is 2.
        **kwargs
            Options of the figure:

            * ``fig_param`` (dict): passed to :func:`matplotlib.pyplot.subplots`. Default is an empty dict.

        Returns
        -------
        fig : Figure
            The phase portrait plot.
        """

        # Extract the keyword arguments
        fig_param  = kwargs.get("fig_param", dict())
        
        # Trajectory plot
        fig, ax = plt.subplots(**fig_param)
        ax.plot(self.x, self.dxdt, c=c, lw=lw, zorder=10)
        
        # Labels
        ax.set_xlabel(r"$x_{}$".format(self.solve_dof))
        ax.set_ylabel(r"$\dot{{x}}_{}$".format(self.solve_dof))

        # Return
        return fig
    
    def plot_time(self, c="tab:blue", **kwargs):
        r"""
        Plots the limit cycle as a time signal.

        Parameters
        ----------
        c : str, optional
            The color of the line.
            Default is ``"tab:blue"``.
        **kwargs
            Options of the figure:

            * ``fig_param`` (dict): passed to :func:`matplotlib.pyplot.subplots`. Default is an empty dict.

        Returns
        -------
        fig : Figure
            The time plot.
        """

        # Extract the keyword arguments
        fig_param  = kwargs.get("fig_param", dict())
        
        # Time plot
        fig, ax = plt.subplots(**fig_param)
        ax.plot(self.t, self.x, c=c)
        
        # Labels
        ax.set_xlabel(r"$t$")
        ax.set_ylabel(r"$x_{}$".format(self.solve_dof))

        # Return
        return fig


#%% Evaluation of the steady-state results
def evaluate_omegaMMS(mms, param):
    r"""
    Evaluate the frequency around which a solution is sought.

    Parameters
    ----------
    mms : MultipleScalesSystem
    param : dict
        See :func:`~oscilate.sympy_functions.sympy_to_numpy`.

    Returns
    -------
    omegaMMS : float
        Evaluated MMS frequency.
    """
    omegaMMS  = sfun.sympy_to_numpy(mms.omegaMMS, param)
    return omegaMMS

def evaluate_omega_BBC(mms, ss, param):
    r"""
    Evaluate the backbone curve's frequency :math:`\omega_{\textrm{BBC}}`.

    Parameters
    ----------
    mms : MultipleScalesSystem
    ss : SteadyState
    param : dict
        See :func:`~oscilate.sympy_functions.sympy_to_numpy`.

    Returns
    -------
    omega_BBC : numpy.ndarray
        Evaluated backbone curve's frequency.
    """
    omega_BBC  = sfun.sympy_to_numpy(rescale(ss.sol_BBC.omega, mms), param)
    return omega_BBC

def evaluate_xmax_BBC(mms, ss, param):
    r"""
    Evaluate the peak oscillator's amplitude :math:`x_{\textrm{max}}` on the backbone curve.

    Parameters
    ----------
    mms : MultipleScalesSystem
    ss : SteadyState
    param : dict
        See :func:`~oscilate.sympy_functions.sympy_to_numpy`.

    Returns
    -------
    xmax : numpy.ndarray
        Evaluated peak amplitude on the backbone curve.
    """
    xmax  = sfun.sympy_to_numpy(rescale(ss.sol_BBC.xmax, mms), param)
    return xmax

def evaluate_omega_FRC(mms, ss, param):
    r"""
    Evaluate the forced response's frequency :math:`\omega`.

    Parameters
    ----------
    mms : MultipleScalesSystem
    ss : SteadyState
    param : dict
        See :func:`~oscilate.sympy_functions.sympy_to_numpy`.

    Returns
    -------
    omega : numpy.ndarray
        Evaluated forced response's frequency.
    """
    omega = [np.real(sfun.sympy_to_numpy(mms.omegaMMS + rescale(mms.eps*sigmai, mms), param)) for sigmai in ss.sol_forced.sigma]
    return omega

def evaluate_omega_bif(mms, ss, param):
    r"""
    Evaluate the bifurcation curves' frequency :math:`\omega_{\textrm{bif}}`.

    Parameters
    ----------
    mms : MultipleScalesSystem
    ss : SteadyState
    param : dict
        See :func:`~oscilate.sympy_functions.sympy_to_numpy`.

    Returns
    -------
    omega_bif : list of numpy.ndarray
        Evaluated bifurcation curves' frequency.
    """
    omega_bif = [np.real(sfun.sympy_to_numpy(mms.omegaMMS + rescale(mms.eps*sigmai, mms), param)) for sigmai in ss.sol_forced.stab.bif_sigma]
    return omega_bif

def evaluate_phase(mms, ss, dyn, param, omega, F):
    r"""
    Evaluate the phase :math:`\beta_i`.

    Parameters
    ----------
    mms : MultipleScalesSystem
    ss : SteadyState
    dyn : DynamicalSystem
    param : dict
        See :func:`~oscilate.sympy_functions.sympy_to_numpy`.
    omega : numpy.ndarray
        The frequency array.
    F : numpy.ndarray
        The forcing amplitude array.

    Returns
    -------
    phase : numpy.ndarray
        Evaluated phase.
    """
    
    param_phase = param | dict(omega=(mms.omega, omega), F=(dyn.forcing.F, F))
    sin_phase = sfun.sympy_to_numpy( rescale(ss.sol_forced.sin_phase[1], mms), param_phase)
    cos_phase = sfun.sympy_to_numpy( rescale(ss.sol_forced.cos_phase[1], mms), param_phase)
    phase = np.arctan2(sin_phase, cos_phase)

    return phase

def evaluate_F_ARC(mms, ss, param):
    r"""
    Evaluate the forced response's forcing amplitude :math:`F`.

    Parameters
    ----------
    mms : MultipleScalesSystem
    ss : SteadyState
    param : dict
        See :func:`~oscilate.sympy_functions.sympy_to_numpy`.

    Returns
    -------
    F : numpy.ndarray
        Evaluated forced response's forcing amplitude.
    """
    if not isinstance(ss.sol_forced.F, list):
        F = sfun.sympy_to_numpy(rescale(mms.eps**mms.forcing.f_order * ss.sol_forced.F, mms), param)
    else:
        F = [sfun.sympy_to_numpy(rescale(mms.eps**mms.forcing.f_order * Fi, mms), param) for Fi in ss.sol_forced.F]
    return F


#%% Evaluation of the transient response
def evaluate_transient_slow_time(mms, param):
    r"""
    Evaluate the slow time transient response.

    Parameters
    ----------
    mms : MultipleScalesSystem
    param : dict
        See :func:`~oscilate.sympy_functions.sympy_to_numpy`.

    Returns
    -------
    a : numpy.ndarray
        Evaluated transient amplitude.
    psi : numpy.ndarray
        Evaluated transient absolute phase.
    dadt : numpy.ndarray
        Evaluated time derivative of the transient amplitude.
    dpsidt : numpy.ndarray
        Evaluated time derivative of the transient absolute phase.
    """

    a      = sfun.sympy_to_numpy(rescale(mms.sol_transient.a, mms), param)
    psi    = sfun.sympy_to_numpy(rescale(mms.sol_transient.psi, mms), param)
    dadt   = sfun.sympy_to_numpy(rescale(mms.sol_transient.a.diff(mms.t), mms), param)
    dpsidt = sfun.sympy_to_numpy(rescale(mms.sol_transient.psi.diff(mms.t), mms), param)

    return a, psi, dadt, dpsidt

def evaluate_transient_trajectory(mms, param):
    r"""
    Evaluate the transient oscillator's trajectory

    Parameters
    ----------
    mms : MultipleScalesSystem
    param : dict
        See :func:`~oscilate.sympy_functions.sympy_to_numpy`.

    Returns
    -------
    x : numpy.ndarray
        Evaluated transient motion.
    dxdt : numpy.ndarray
        Evaluated transient velocity.
    """

    x    = sfun.sympy_to_numpy(rescale(mms.sol_transient.x, mms), param)
    dxdt = sfun.sympy_to_numpy(rescale(mms.sol_transient.x.diff(mms.t), mms), param)

    return x, dxdt


#%% Evaluation of the limit cycles
def evaluate_LC(mms, ss, param):
    r"""
    Evaluate the limit cycle solution.

    Parameters
    ----------
    mms : MultipleScalesSystem
    ss : SteadyState
    param : dict
        See :func:`~oscilate.sympy_functions.sympy_to_numpy`.

    Returns
    -------
    a : float
        Evaluated LC amplitude.
    beta : float
        Evaluated LC initial phase.
    omega : float
        Evaluated LC frequency.
    """

    a     = sfun.sympy_to_numpy(rescale(ss.sol_LC.a, mms), param)
    beta  = sfun.sympy_to_numpy(rescale(ss.sol_LC.beta, mms), param)
    omega = sfun.sympy_to_numpy(rescale(ss.sol_LC.omega, mms), param)

    return a, beta, omega

def evaluate_LC_trajectory(mms, ss, param):
    r"""
    Evaluate the oscillator's LC trajectory

    Parameters
    ----------
    mms : MultipleScalesSystem
    ss : SteadyState
    param : dict
        See :func:`~oscilate.sympy_functions.sympy_to_numpy`.

    Returns
    -------
    x : numpy.ndarray
        Evaluated LC motion.
    dxdt : numpy.ndarray
        Evaluated LC velocity.
    """

    x    = sfun.sympy_to_numpy(rescale(ss.sol_LC.x, mms), param)
    dxdt = sfun.sympy_to_numpy(rescale(ss.sol_LC.x.diff(mms.t), mms), param)

    return x, dxdt
