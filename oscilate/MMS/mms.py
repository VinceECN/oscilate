# -*- coding: utf-8 -*-
r"""
Base class of the Method of Multiple Scales (MMS), shared by its oscillator and complex forms.

The MMS seeks the response of the :class:`~oscilate.MMS.dyn_sys.DynamicalSystem` as an asymptotic series in the
small parameter :math:`\epsilon`, truncated at the order :math:`N_e`, with the time scales
:math:`t_n = \epsilon^n t`, :math:`n = 0, \dots, N_e`. Secular terms are removed at each order, which gives the
modulation equations of the amplitudes and phases. See :ref:`mms`.

Notations
---------
* :math:`\omega_{\textrm{ref}}`: reference frequency; :math:`\omega_{\textrm{MMS}} = r_{\textrm{MMS}}
  \omega_{\textrm{ref}}`: frequency around which the MMS is applied; :math:`\omega = \omega_{\textrm{MMS}} +
  \epsilon \sigma`: response frequency, with the detuning :math:`\sigma`.
* :math:`\omega_i \approx r_i \omega_{\textrm{ref}}`: internal resonances (`ratio_omega_osc`), with the
  detunings :math:`\delta_i`.
* :math:`A_i`: complex amplitudes; :math:`a_i`, :math:`\beta_i`: polar amplitudes and (autonomous) phases.
  They are functions of the slow times in ``coord.a``, ``coord.beta``, and of :math:`t` after reconstitution
  in ``coord.at``, ``coord.betat``, used by the modulation equations ``sol.fa`` (:math:`\dot{a}_i`) and
  ``sol.fbeta`` (:math:`a_i \dot{\beta}_i`).
* Solutions per order in ``sol.xO[dof][order]``, rewritten in polar form in ``sol.xO_polar`` and ``sol.x``.

Workflow
--------
1. :func:`scale_parameters`: scaling of the small parameters by :math:`\epsilon`.
2. :class:`MultipleScalesSystem` (through its subclasses
   :class:`~oscilate.MMS.mms_oscillator.MultipleScalesOscillator` and
   :class:`~oscilate.MMS.mms_complex.MultipleScalesComplex`): time scales and frequencies.
3. :meth:`MultipleScalesSystem.apply_MMS`: equations at each order, secular conditions, then
   :meth:`MultipleScalesSystem.apply_MMS_shared` (polar coordinates, modulation equations, reconstitution)
   and the polar form of the solution (:meth:`MultipleScalesSystem.sol_x_polar`). The steps that depend on
   the form (leading-order solutions, and the transformation from :math:`z` to :math:`x` in complex form) are
   in the subclasses, which also give the hooks of their form (see the Notes of :class:`MultipleScalesSystem`).
4. :meth:`MultipleScalesSystem.solve_transient`: transient response, optional.
"""

#%% Imports
import itertools
import logging
from typing import TYPE_CHECKING, Union

from sympy import (Add, Expr, Function, I, Mod, Mul, Rational, Symbol, atan, cos, dsolve, exp, im, re, simplify,
                   sin, solve, sqrt, symbols, sympify, tan)
from sympy.simplify.fu import TR5, TR8, TR10

from .. import sympy_functions as sfun

logger = logging.getLogger(__name__)   # progress messages (see oscilate.messages)

#%% Scaling of the parameters
def scale_parameters(param, scaling, eps):
    r"""
    Scale parameters with the scaling parameter :math:`\epsilon`.

    Parameters
    ----------
    param : list of sympy.Symbol and/or sympy.Function
        Unscaled parameters.
    scaling : list of int or float
        The scaling for each parameter.
    eps : sympy.Symbol
        Small parameter :math:`\epsilon`.

    Returns
    -------
    param_scaled : list of sympy.Symbol and/or sympy.Function
        Scaled parameters.
    sub_scaling : list of 2 lists of tuple
        Substitutions from scaled to unscaled parameters and vice-versa. 

        - :math:`1^{\text{st}}` list: The substitutions to do to introduce the scaled parameters in an expression.
        
        - :math:`2^{\text{nd}}` list: The substitutions to do to reintroduce the unscaled parameters in a scaled expression.
    
    Notes
    -----
    For a given parameter :math:`p` and a scaling order :math:`\lambda`, the associated scaled parameter :math:`\tilde{p}` is 

    .. math::
        p = \epsilon^{\lambda} \tilde{p} .
    """
    
    param_scaled     = []
    sub_scaling      = [[], []]
    
    for ii, (p, pow_p) in enumerate(zip(param, scaling)):
        if isinstance(p, Symbol):
            param_scaled.append(symbols(r"\tilde{{{}}}".format(p.name), **p.assumptions0))
        elif isinstance(p, Function):
            param_scaled.append(Function(r"\tilde{{{}}}".format(p.name), **p.assumptions0)(*p.args))
            
        sub_scaling[0].append( (p, param_scaled[ii] * eps**pow_p) )
        sub_scaling[1].append( (param_scaled[ii], p / eps**pow_p) )
        
    return param_scaled, sub_scaling


#%% Containers of the substitutions, forcing and solutions
class SubstitutionsMMS:
    r"""
    Substitutions used in the MMS.

    Parameters
    ----------
    sub_t : list of tuple
        Substitutions :math:`\epsilon^n t \to t_n`, see :meth:`MultipleScalesSystem.time_scales`.
    sub_scaling : list of 2 lists of tuple
        Substitutions introducing the scaled parameters, and back to the unscaled ones (see
        :func:`scale_parameters`).
    sub_omega : tuple
        Substitution :math:`\omega \to \omega_{\textrm{MMS}} + \epsilon \sigma`.
    sub_sigma : tuple
        Substitution :math:`\sigma \to (\omega - \omega_{\textrm{MMS}}) / \epsilon`.

    Attributes
    ----------
    sub_t, sub_omega, sub_sigma
        The parameters.
    sub_scaling, sub_scaling_back : list of tuple
        The two lists of `sub_scaling`.
    sub_omegas : list of tuple
        Natural frequencies :math:`\omega_i` in terms of :math:`\omega_{\textrm{ref}}`, see
        :meth:`MultipleScalesSystem.oscillators_frequencies`.
    sub_x, sub_xO_t : list of tuple
        Asymptotic series of the coordinates, see the ``asymptotic_series`` methods of the subclasses.
    sub_xO : list of tuple
        Solutions at each order.
    sub_B : list
        Amplitudes of the particular leading-order solutions.
    sub_A, sub_phi, sub_beta : list of tuple
        Polar coordinates :math:`A_i = a_i e^{\textrm{j} \phi_i} / 2`, and the autonomous phases (see
        :meth:`MultipleScalesSystem.polar_coordinates` and :meth:`MultipleScalesSystem.autonomous_phases`).
    sub_tS_to_t_func : list of tuple
        Amplitudes and phases of the slow times to their functions of :math:`t` (reconstitution).
    """

    # Class-level annotations for pyreverse
    if TYPE_CHECKING:
        sub_A: list[tuple[Expr]]
        sub_B: list 
        sub_beta: list[tuple[Expr]]
        sub_omega: tuple[Expr]
        sub_omegas: list[tuple[Expr]] 
        sub_phi: list[tuple[Expr]] 
        sub_scaling: list[tuple[Expr]] 
        sub_scaling_back: list[tuple[Expr]] 
        sub_sigma: tuple[Expr] 
        sub_t: list[tuple[Expr]]  
        sub_tS_to_t_func: list[tuple[Function]]   
        sub_x: list[tuple[Expr]]   
        sub_xO : list[tuple[Expr]]   
        sub_xO_t: list[tuple[Expr]]   
    
    def __init__(self, sub_t, sub_scaling, sub_omega, sub_sigma): 
        self.sub_t            = sub_t
        self.sub_scaling      = sub_scaling[0]
        self.sub_scaling_back = sub_scaling[1]
        self.sub_omega        = sub_omega
        self.sub_sigma        = sub_sigma
        
class ForcingMMS:
    r"""
    Forcing of the multiple scales system.

    Parameters
    ----------
    F : sympy.Symbol or 0
        Forcing amplitude :math:`F`.
    f_order : int
        Order of the forcing in :math:`\epsilon`, from the scaling of :math:`F`.
    fF : list of sympy.Expr
        Forcing coefficients :math:`f_{F,i}`, expanded in :math:`\epsilon`.
    forcing_term : list of sympy.Expr
        Forcing terms of each equation (direct or parametric), with :math:`\cos(\omega t)` written with complex
        exponentials of the time scales.

    Attributes
    ----------
    F, f_order, fF, forcing_term
        The parameters.
    """

    # Class-level annotations for pyreverse
    if TYPE_CHECKING:
        F           : Symbol
        fF          : list[Union[Expr, int]]
        f_order     : list[int]
        forcing_term: list[Expr]
    
    def __init__(self, F, f_order, fF, forcing_term):
        self.F       = F
        self.f_order = f_order
        self.fF      = fF
        self.forcing_term = forcing_term
        
class SolMMS:
    r"""
    Solutions of the MMS.

    Attributes
    ----------
    xO : list of list of sympy.Expr
        Solutions :math:`x_{i,n}` at each order :math:`n`, for each oscillator :math:`i`.
    zO : list of list of sympy.Expr
        Solutions :math:`z_{i,n}` at each order (complex form only).
    z : list of sympy.Expr
        Complex solutions :math:`z_i` (complex form only).
    sec : list of list of sympy.Expr
        Secular terms at each order.
    DA : list of list of sympy.Expr
        Derivatives of the complex amplitudes :math:`A_i` with respect to the slow times, from the secular
        conditions.
    faO, fbetaO : list of list of sympy.Expr
        Modulation equations at each order, of the amplitudes and of the autonomous phases.
    fa, fbeta : list of sympy.Expr
        Modulation equations after reconstitution: :math:`\dot{a}_i` and :math:`a_i \dot{\beta}_i`.
    xO_polar : list of list of sympy.Expr or None
        Solutions at each order in polar form (None for the orders not rewritten).
    x : list of sympy.Expr
        Solutions :math:`x_i` in polar form, sum of the orders rewritten.
    orders_polar : list of int
        Orders rewritten in polar form.
    x_harmonics : list of SolHarmonics
        Harmonics of the solutions (complex form).
    """

    # Class-level annotations for pyreverse
    if TYPE_CHECKING:
        DA          : list[list[Expr]]
        fa          : list[Expr]
        faO         : list[list[Expr]]
        fbeta       : list[Expr]
        fbetaO      : list[list[Expr]]
        orders_polar: list[int]
        sec         : list[list[Expr]]
        x           : list[Expr]
        xO          : list[list[Expr]]
        xO_polar    : list[list[Expr]]
        z           : list[Expr]
        zO          : list[list[Expr]]
    
    def __init__(self):
        pass


class SolTransient:
    r"""
    Transient response of one oscillator, the others having a zero amplitude.

    Attributes
    ----------
    solve_dof : int
        The oscillator solved for.
    IC : dict
        Initial conditions on :math:`a` and :math:`\beta`.
    a, beta : sympy.Expr
        Amplitude and autonomous phase as functions of :math:`t`.
    psi : sympy.Expr
        Absolute phase.
    omega : sympy.Expr
        Instantaneous frequency.
    x : sympy.Expr
        Response :math:`x(t)`.
    """

    # Class-level annotations for pyreverse
    if TYPE_CHECKING:
        solve_dof   : int
        IC          : dict
        a           : Expr
        beta        : Expr
        psi         : Expr
        omega       : Expr
        x           : Expr
    
    def __init__(self):
        pass

class SolHarmonics:
    r"""
    Harmonic decomposition of a solution :math:`x(t)`.

    Parameters
    ----------
    x : sympy.Expr
        The solution :math:`x(t)` of an oscillator.
    omega : sympy.Symbol
        Frequency :math:`\omega` of the response.
    t : sympy.Symbol
        Time :math:`t`.

    Attributes
    ----------
    harmonics : list of int
        Harmonics :math:`h` of :math:`\omega` in `x`.
    fourier_coeff : list of tuple of sympy.Expr
        Coefficients of :math:`\cos(h \omega t)` and :math:`\sin(h \omega t)` for each harmonic.
    ah, betah : list of sympy.Expr
        Amplitude and phase of each harmonic.
    """

    # Class-level annotations for pyreverse
    if TYPE_CHECKING:
        harmonics     : list[int]
        fourier_coeff : list[tuple[Expr]]
        ah            : list[Expr]
        betah         : list[Expr]

    def __init__(self, x, omega, t):

        # Initialisation
        harmonics = get_harmonics(x, omega, t)
        collect_h = [sin(h*omega*t) for h in harmonics] + [cos(h*omega*t) for h in harmonics]
        fourier_coeff = []
        ah    = []
        betah = []

        # Harmonics extraction
        dic_h = x.collect(collect_h, evaluate=False)
        keys = dic_h.keys()
        for h in harmonics:
            fourier_coeff.append( (x.coeff(cos(h*omega*t)), x.coeff(sin(h*omega*t))) )
            ah.append( sqrt(fourier_coeff[-1][0]**2 + fourier_coeff[-1][1]**2).simplify() )
            betah.append( atan(fourier_coeff[-1][1]/fourier_coeff[-1][0]).simplify() )

        # Store the results
        self.harmonics      = harmonics
        self.fourier_coeff  = fourier_coeff
        self.ah             = ah
        self.betah          = betah


#%% Multiple scales system class
class MultipleScalesSystem:
    r"""
    The multiple scales system.
    See :ref:`mms` for a detailed description of the dynamical system.

    Parameters
    ----------
    dynamical_system : DynamicalSystem
        The dynamical system.

    eps : sympy.Symbol
        Small perturbation parameter :math:`\epsilon`.

    Ne : int
        Truncation order of the asymptotic series and order of the slowest time scale.

    omega_ref : sympy.Symbol
        Reference frequency :math:`\omega_{\textrm{ref}}` of the MMS.
        Not necessarily the frequency around which the MMS is going to be applied, see `ratio_omegaMMS`.

    sub_scaling : list of tuples
        Substitutions to do to scale the equations.
        Links small parameters to their scaled counterpart through :math:`\epsilon`.

    ratio_omegaMMS : int or sympy.Rational, optional
        Specify the frequency `omegaMMS` around which the MMS is going to be applied in terms of :math:`\omega_{\textrm{ref}}`.
        Denoting `ratio_omegaMMS` as :math:`r_{\textrm{MMS}}`, this means that

        .. math::
            \omega_{\textrm{MMS}} = r_{\textrm{MMS}} \omega_{\textrm{ref}}.

        Use ``ratio_omegaMMS=Rational(p,q)`` for

        .. math::
            q \omega_{\textrm{MMS}} = p \omega_{\textrm{ref}}

        to get better-looking results than the float :math:`p/q`.
        Default is 1.

    amplitude_scaling : int, optional
        Scaling of the response: order :math:`\lambda_0` of the leading term of the asymptotic series of each
        oscillator's response (a power of :math:`\epsilon`, as the scalings of :func:`scale_parameters`). For the
        :math:`i^{\textrm{th}}` oscillator,

        .. math::
            x_i = \epsilon^{\lambda_0} x_{i,0} + \epsilon^{\lambda_0+1} x_{i,1} + \cdots.

        Default is 0.

    ratio_omega_osc : list of int or sympy.Rational or None, optional
        Specify the natural frequencies of the oscillators :math:`\omega_i` in terms of the reference frequency :math:`\omega_{\textrm{ref}}`.
        Denoting ``ratio_omega_osc[i]`` as :math:`r_i`, this means that

        .. math::
            \omega_i \approx r_i \omega_{\textrm{ref}}.

        Use ``ratio_omega_osc[i]=Rational(p,q)`` for

        .. math::
            q \omega_{i} \approx p \omega_{\textrm{ref}}

        to get better-looking results than the float :math:`p/q`.
        Default is `None` for each oscillator, so the :math:`\omega_i` are arbitrary and there are no internal resonances.
        Detuning can be introduced through the `detunings` keyword argument.

    detunings : list of sympy.Symbol or int, optional
        The detuning of each oscillator. Denoting ``detunings[i]`` as :math:`\delta_i`, this means that

        .. math::
            \omega_i = r_i \omega_{\textrm{ref}} + \delta_i.

        Default is 0 for each oscillator.

    Notes
    -----
    The steps of the MMS common to the oscillator and complex forms are written here once, in terms of generic
    unknowns :math:`u`: :math:`x` in oscillator form, :math:`z` in complex form. The subclasses give what depends
    on the form through the following hooks. The Notes of each of these methods say where the two forms differ.

    * Class attributes: ``_NAME`` (``"x"`` or ``"z"``), ``_ASSUMPTION`` (real or complex unknowns),
      ``_DERIVATIVE_ORDER`` (order of the time derivatives in the equations: 2 or 1), ``_SECULAR_FACTOR``
      (factor of the secular terms: 1 or :math:`\textrm{j}`) and ``_HARMONICS`` (harmonics extracted by
      :meth:`apply_MMS`).
    * Properties of this class giving the unknowns and substitutions stored under their public names, built
      from ``_NAME`` (see the docstring of ``_uO``): ``_uO`` (``xO`` or ``zO``), ``_uO_t0`` (``xO_t0`` or ``zO_t0``), ``_sol_uO`` (``sol.xO`` or ``sol.zO``), ``_sub_u``,
      ``_sub_uO_t`` and ``_sub_uO`` (``sub.sub_x``, ``sub.sub_xO_t``, ``sub.sub_xO`` or their ``z`` counterparts).
    * Methods: ``_variables``, ``_equations`` and ``_forcing_coeffs`` (coordinates, equations and forcing
      coefficients of the dynamical system in the form), ``_operator_O0`` (operator of the leading-order
      equation, without forcing) and ``_sol_x_from_form`` (solutions in :math:`x` from those of the form).
    """

    # Class-level annotations for pyreverse
    if TYPE_CHECKING:
        Ne:                int
        amplitude_scaling: int
        detunings:         list
        eps:               Symbol
        ndof:              int
        omega:             Symbol
        omega_ref:         Symbol
        omegaMMS:          Expr
        omegas:            list[Symbol]
        omegas_O0:         list[Expr]
        ratio_omega_osc:   list[Union[int, Rational]]
        ratio_omegaMMS:    Union[int, Rational]
        sigma:             Symbol
        sol:               SolMMS
        sol_transient:     SolTransient
        sub:               SubstitutionsMMS
        t:                 Symbol
        tS:                list[Symbol]
    
    def __init__(self,
             dynamical_system, eps, Ne, omega_ref, sub_scaling,
             ratio_omegaMMS = 1, amplitude_scaling = 0, ratio_omega_osc = None,
             detunings = 0
             ):
        """
        Transform the dynamical system introducing multiple time scales and frequency relations. 
        For a complete transformation, asymptotic series must also be introduced. This is done in the children classes :class:`~oscilate.MMS.mms_oscillator.MultipleScalesOscillator` and :class:`~oscilate.MMS.mms_complex.MultipleScalesComplex`, which make use of an oscillator or complex form of the equations, respectively.
        """
        
        # Information
        logger.info('Initialisation of the multiple scales system')
        
        # Order of the method
        self.eps = eps
        self.Ne  = Ne
        self.amplitude_scaling = amplitude_scaling
        
        # MMS reference frequency
        self.omega_ref = omega_ref
        
        # MMS frequencies of interest
        self.ratio_omegaMMS = ratio_omegaMMS
        self.omegaMMS       = self.ratio_omegaMMS * self.omega_ref
        self.sigma          = symbols(r'\sigma',real=True) # Detuning to investigate the response around omegaMMS
        self.omega          = symbols(r'\omega',real=True) # Frequencies investigated 
        sub_omega           = (self.omega, self.omegaMMS + self.eps*self.sigma) # Definition of omega
        sub_sigma           = (self.sigma, (self.omega - self.omegaMMS)/self.eps) # Definition of sigma (equivalent to that of omega)
        
        # Number of dof
        self.ndof = dynamical_system.ndof
        
        # Multiple time scales
        self.t = dynamical_system.t
        self.tS, sub_t = self.time_scales()
        
        # Substitutions
        self.sub = SubstitutionsMMS(sub_t, sub_scaling, sub_omega, sub_sigma)
        
        # Oscillators' frequencies (internal resonances and detuning)
        self.omegas          = dynamical_system.omegas
        self.ratio_omega_osc = ratio_omega_osc
        self.detunings       = detunings
        if self.ratio_omega_osc == None:
            self.ratio_omega_osc = [None]*self.ndof
        if self.detunings == 0:
            self.detunings = [0]*self.ndof
        self.oscillators_frequencies()        
        
        # Solutions
        self.sol           = SolMMS()
        self.sol_transient = SolTransient()
        
        
    def time_scales(self):
        r"""
        Define the time scales.

        Returns
        -------
        tS : list of sympy.Symbol
            Time scales :math:`t_0, t_1, \dots, t_{N_e}`.
        sub_t : list of tuple
            Substitutions :math:`\epsilon^n t \to t_n`, starting with the slowest time scale.

        Notes
        -----
        The time scales are defined as (see :ref:`mms`)
        
        .. math::
            t_0 = t, \quad t_1 = \epsilon t, \quad \cdots, \quad t_{N_e} = \epsilon^{N_e} t.
        
        Substitutions from the physical time :math:`t` to the time scales :math:`t_i, \; i=0, ..., N_e` are also prepared.
        Note that :math:`t_0` is refered-to as the fast time as it captures the oscillations. 
        Other time scales are refered-to as slow time as they capture the modulations.
        """
        
        tS  = []
        sub_t = []
        for it in range(self.Ne+1):
            tS.append(symbols(r't_{}'.format(it), real=True, positive=True))
            sub_t.append((self.eps**it * self.t, tS[it]))
            
        sub_t.reverse() # Start substitutions with the slowest time scale
        
        return tS, sub_t
    
    
    def oscillators_frequencies(self):
        r"""
        Gives the expression of every oscillator frequency in terms of the reference frequency, possibly with a detuning.
        
        Returns
        -------
        None
            Stores ``sub.sub_omegas``, ``omegas_O0`` and ``ratio_omega_osc``.

        Notes
        -----
        For the :math:`i^\textrm{th}` oscillator, this leads to 
        
        .. math::
            \omega_i = r_i \omega_{\textrm{ref}} + \delta_i .
        
        An associated first-order natural frequency :math:`\omega_{i,0}` is defined by neglecting the detuning :math:`\delta_i`, which is at least of order :math:`\epsilon`, resulting in
        
        .. math::
            \omega_{i,0} = r_i \omega_{\textrm{ref}}.
        """
        
        self.sub.sub_omegas = [] # Substitutions from the omegas to their expression in terms of omega_ref
        self.omegas_O0      = [] # Leading order oscillators' natural frequencies
        for ix in range(self.ndof):
            
            # Check if ratio_omega_osc should be modified
            if self.ratio_omega_osc[ix] is None:
                if Mod(self.omegas[ix], self.omega_ref)==0:
                    self.ratio_omega_osc[ix] = self.omegas[ix] // self.omega_ref
                elif Mod(self.omega_ref, self.omegas[ix])==0:
                    self.ratio_omega_osc[ix] = Rational(1, self.omega_ref // self.omegas[ix])
            
            if self.ratio_omega_osc[ix] is not None:
                self.sub.sub_omegas.append( (self.omegas[ix], self.ratio_omega_osc[ix]*self.omega_ref + self.detunings[ix]) )
                self.omegas_O0.append( self.ratio_omega_osc[ix] * self.omega_ref )
            else:
                self.sub.sub_omegas.append( (self.omegas[ix], self.omegas[ix]) )
                self.omegas_O0.append( self.omegas[ix] )
        
    @property
    def _uO(self):
        r"""
        Terms of the series of the unknowns: ``xO`` in oscillator form, ``zO`` in complex form.

        Notes
        -----
        This property and the following ones give the methods written here access to the attributes of the
        form under their public names. ``getattr(self, self._NAME + "O")`` returns the attribute whose name is
        ``self._NAME + "O"``, i.e. ``self.xO`` if ``_NAME`` is ``"x"`` and ``self.zO`` if it is ``"z"``.
        The object returned is the attribute itself, not a copy, so appending to it modifies the attribute.
        ``setattr`` stores a new attribute the same way. This relies on the names of the attributes following
        the same pattern in both forms.
        """
        return getattr(self, self._NAME + "O")

    @property
    def _uO_t0(self):   # self.xO_t0 or self.zO_t0
        return getattr(self, self._NAME + "O_t0")

    @_uO_t0.setter
    def _uO_t0(self, value):
        setattr(self, self._NAME + "O_t0", value)

    @property
    def _sol_uO(self):   # self.sol.xO or self.sol.zO
        return getattr(self.sol, self._NAME + "O")

    @property
    def _sub_u(self):   # self.sub.sub_x or self.sub.sub_z
        return getattr(self.sub, "sub_" + self._NAME)

    @property
    def _sub_uO_t(self):   # self.sub.sub_xO_t or self.sub.sub_zO_t
        return getattr(self.sub, "sub_" + self._NAME + "O_t")

    @property
    def _sub_uO(self):   # self.sub.sub_xO or self.sub.sub_zO
        return getattr(self.sub, "sub_" + self._NAME + "O")

    def apply_MMS(self, orders_polar="all"):
        r"""
        Apply the MMS. 

        Parameters
        ----------
        orders_polar : str, int or list of int, optional
            Passed to :meth:`~oscilate.MMS.mms.MultipleScalesSystem.sol_x_polar`, see its description there.
            Default is ``"all"``.
        
        Returns
        -------
        None
            Stores the results of :meth:`system_t0`, :meth:`sol_order_0`, :meth:`secular_analysis`,
            :meth:`apply_MMS_shared` and :meth:`sol_x_polar`, and in complex form those of
            :meth:`~oscilate.MMS.mms_complex.MultipleScalesComplex.sol_xO`,
            :meth:`~oscilate.MMS.mms_complex.MultipleScalesComplex.sol_z_complex`,
            :meth:`~oscilate.MMS.mms_complex.MultipleScalesComplex.sol_z_polar` and :meth:`sol_x_harmonics`.

        Notes
        -----
        The application of the MMS is operated by successively calling the following methods.
        In complex form, the unknowns are the complex coordinates :math:`z_{i,j}` in place of the oscilators' coordinates :math:`x_{i,j}`.

        #. :meth:`~oscilate.MMS.mms.MultipleScalesSystem.system_t0`: An equivalent system is written in terms of the fast time scale :math:`t_0`. 
           This introduces the temporary unknowns :math:`\tilde{x}_{i,j}(t_0)` and allows the use of :func:`~sympy.solvers.ode.dsolve`.

        #. ``sol_order_0`` (:meth:`~oscilate.MMS.mms_oscillator.MultipleScalesOscillator.sol_order_0` or :meth:`~oscilate.MMS.mms_complex.MultipleScalesComplex.sol_order_0`): Leading order solutions :math:`x_{i,0}(\boldsymbol{t})` are defined.

        #. :meth:`~oscilate.MMS.mms.MultipleScalesSystem.secular_analysis`: The leading order solutions are introduced in the equations and the secular terms at each order are identified. 
           Cancelling those secular terms is a condition for bounded solutions. 
           It leads to a system of complex modulation equations governing the slow time evolution of the complex amplitude of the homogeneous leading order solutions. 
           Each equation takes the form 
           
           .. math::
            \textrm{D}_{j} A_i(\boldsymbol{t}_s) = f_{A_i}^{(j)}(\boldsymbol{A}, t_1).

           After cancelling the secular terms the higher order equations are solved successively to express the higher order solutions :math:`x_{i,j}(\boldsymbol{t}),\; j>0` in terms of the leading order ones.

        #. :meth:`~oscilate.MMS.mms.MultipleScalesSystem.apply_MMS_shared`: The functions that are shared among various MMS forms (oscillator and complex). This calls

            #.  :meth:`~oscilate.MMS.mms.MultipleScalesSystem.autonomous_phases`: The phase coordinates are changed from :math:`\phi_i(\boldsymbol{t}_s)` to :math:`\beta_i(\boldsymbol{t}_s)` to eliminate the slow time :math:`t_1` from the secular terms. This will be used afterwards to obtain an autonomous system.

            #.  :meth:`~oscilate.MMS.mms.MultipleScalesSystem.modulation_equations`: The secular conditions are split into real and imaginary parts, polar coordinates are used and the autonomous phases are introduced, resulting in an autonomous system of modulation equations on polar coordinates. Equations come by two, one representing the amplitude modulation while the other represents the phase's, such that
            
                .. math::
                    \begin{cases}
                    \textrm{D}_{j} a_i(\boldsymbol{t}_s) & = f_{a_i}^{(j)}(\boldsymbol{a}, \boldsymbol{\beta}), \\
                    a_i \textrm{D}_{j} \beta_i(\boldsymbol{t}_s) & = f_{\beta_i}^{(j)}(\boldsymbol{a}, \boldsymbol{\beta}).
                    \end{cases}
                    
                This is the key result of the MMS. 

            #.  :meth:`~oscilate.MMS.mms.MultipleScalesSystem.reconstitution`: The modulations on each time scale are now combined to reintroduce the physical time, resulting in a system of the form

                .. math::
                    \begin{cases}
                    \dfrac{\textrm{d}}{dt} a_i(t) & = f_{a_i}(\boldsymbol{a}, \boldsymbol{\beta}), \\
                    a_i \dfrac{\textrm{d}}{dt} \beta_i(t) & = f_{\beta_i}(\boldsymbol{a}, \boldsymbol{\beta}).
                    \end{cases}

                This is known as the reconstitution method.

        #. In complex form only, :meth:`~oscilate.MMS.mms_complex.MultipleScalesComplex.sol_xO`, :meth:`~oscilate.MMS.mms_complex.MultipleScalesComplex.sol_z_complex` and :meth:`~oscilate.MMS.mms_complex.MultipleScalesComplex.sol_z_polar`: The solutions :math:`x_{i,j} = z_{i,j} + \bar{z}_{i,j}` are computed from the complex ones, and the complex solutions :math:`z_i` are written with the complex amplitudes and in polar form.

        #. :meth:`~oscilate.MMS.mms.MultipleScalesSystem.sol_x_polar`: The leading and higher order solutions are rewritten in terms of polar coordinates using :math:`\cos` and :math:`\sin` functions.

        #. In complex form only, :meth:`~oscilate.MMS.mms.MultipleScalesSystem.sol_x_harmonics`: The harmonics are extracted from the solutions.
        """
        
        # Write a temporary equivalent system depending only on t0
        self.system_t0()
        
        # Compute the solutions at order 0
        self.sol_order_0()

        # Analyse the secular terms
        self.secular_analysis()

        # Change phase coordinate and derive the modulation equations
        self.apply_MMS_shared() 
        
        # Compute the x solutions from those of the form (complex form: from the z solutions)
        self._sol_x_from_form()
        
        # Write the x solutions in terms of polar coordinates
        self.sol_x_polar(orders_polar=orders_polar)
        
        # Extract the harmonics from the oscillators' response (complex form)
        if self._HARMONICS:
            self.sol_x_harmonics()


    def asymptotic_series(self, dynamical_system, amplitude_scaling=0):
        r"""
        Define the asymptotic series on the oscillators' coordinates x (on the complex coordinates z in complex
        form, written below with the same notations).

        Parameters
        ----------
        dynamical_system : DynamicalSystem
            The dynamical system.
        amplitude_scaling : int, optional
            Order :math:`\lambda_0` of the leading term of the series.
            Default is 0.

        Returns
        -------
        xO : list of list of sympy.Function
            Terms :math:`x_{i,n}` of the series, functions of the time scales, for each oscillator :math:`i`
            and order
            :math:`n`.
        sub_xO_t : list of tuple
            Substitutions from the terms :math:`x_{i,n}(t)` and their time derivatives to the terms
            :math:`x_{i,n}(\boldsymbol{t})` and their derivatives with respect to the time scales (first and second
            derivatives in oscillator form, first ones in complex form).
        sub_x : list of tuple
            Substitutions from each :math:`x_i(t)` to its series of terms :math:`x_{i,n}(t)`.

        Notes
        -----
        The series expansion for oscillator :math:`i` (and for a leading order term :math:`\epsilon^0 = 1`) takes the form (see :ref:`mms`)

        .. math::
            x_i(t) = x_{i,0}(t) + \epsilon x_{i,1}(t) + \epsilon^2 x_{i,2}(t) + \cdots + \epsilon^{N_e} x_{i,N_e}(t) + \mathcal{O}(\epsilon^{N_e+1}).

        On top of introducing the terms of the asymptotic series, this function prepares substitutions from

        1. dof :math:`x_i(t)` to temporary :math:`t`-dependent asymptotic terms :math:`x_{i,j}(t)`, such that

           .. math::
            x_i(t) = x_{i,0}(t) + \epsilon x_{i,1}(t) + \epsilon^2 x_{i,2}(t) + \cdots + \epsilon^{N_e} x_{i,N_e}(t), 

        2. Temporary :math:`x_{i,j}(t)` to the time scales-dependent terms :math:`x_{i,j}(\boldsymbol{t})`, such that
         
           .. math::
            x_i(\boldsymbol{t}) = x_{i,0}(\boldsymbol{t}) + \epsilon x_{i,1}(\boldsymbol{t}) + \epsilon^2 x_{i,2}(\boldsymbol{t}) + \cdots + \epsilon^{N_e} x_{i,N_e}(\boldsymbol{t}). 

        Oscillator form: real terms :math:`x_{i,j}` replacing ``dynamical_system.x``, and chain rule on the first
        and second time derivatives. Complex form: complex terms :math:`z_{i,j}` replacing ``dynamical_system.z``,
        and first derivatives only.
        """
        
        # Initialisation (unknowns u: x in oscillator form, z in complex form)
        uO         = [] # Terms u00, u01, ..., u10, u11, ... of the asymptotic series of the ui
        sub_uO_t   = [] # Substitutions from uO(t) to uO(*tS)
        u_expanded = [] # u in terms of uO(t)
        sub_u      = [] # Substitutions from u to uO(t)
        
        for ix in range(self.ndof):
            
            # Initialisations 
            uO.append([])        # A list that will contain the different expansion orders of the current u
            uO_t = []            # Temporary uO(t) -> depend on the physical time t
            u_expanded.append(0) # Initialise the current u to 0
            
            for io in range(self.Ne+1):
            
                # Define time-dependent asymptotic terms
                uO_t.append(Function(self._NAME + r'_{{{},{}}}'.format(ix,io), **self._ASSUMPTION)(self.t))
                u_expanded[ix] += self.eps**(io+amplitude_scaling) * uO_t[io]
                
                # Define time scales-dependent asymptotic terms
                uO[ix].append(Function(uO_t[io].name, **self._ASSUMPTION)(*self.tS))
                
                # Substitutions from uO(t) and its time derivatives to uO(*tS) and its time scales derivatives
                if self._DERIVATIVE_ORDER == 2:
                    sub_uO_t.append( (uO_t[io].diff(self.t,2), chain_rule_d2fdt2(uO[ix][io], self.tS, self.eps)) )
                sub_uO_t.extend( [(uO_t[io].diff(self.t,1), chain_rule_dfdt  (uO[ix][io], self.tS, self.eps)), 
                                  (uO_t[io]               , uO[ix][io])] )
            
            # Substitutions from u to uO(t)
            sub_u.append((self._variables(dynamical_system)[ix], u_expanded[ix]))
        
        return uO, sub_uO_t, sub_u
        
    def forcing_MMS(self, dynamical_system):
        r"""
        Rewrite the forcing terms.

        Parameters
        ----------
        dynamical_system : DynamicalSystem
            The dynamical system.

        Returns
        -------
        forcing : ForcingMMS
            Forcing amplitude, its order, the forcing coefficients and the forcing terms of each equation.

        Notes
        -----
        The initial forcing terms are 
        
        .. math::
            f_{F,i}(\boldsymbol{x}(t), \dot{\boldsymbol{x}}(t), \ddot{\boldsymbol{x}}(t)) F \cos(\omega t), \quad i=1,...,N.

        In complex form, the coefficients are :math:`f_{F_z,i}(\boldsymbol{z}(t), \dot{\boldsymbol{z}}(t))`,
        computed by :meth:`~oscilate.MMS.dyn_sys.DynamicalSystem.complex_coordinates`.
        
        Rewriting them involves

        1. Replacing the :math:`x_i(t)` (or :math:`z_i(t)`) by their series expansions written in terms of time scales,
        
        2. Scaling the forcing and the parameters in :math:`f_{F,i}` (or :math:`f_{F_z,i}`) if any,
        
        3. Truncating terms whose order is larger than the largest order retained in the MMS,
        
        4. Rewrite :math:`\cos(\omega t)` as 
        
           .. math::
            \cos(\omega t) = \frac{1}{2} e^{\mathrm{j}(\omega_{\textrm{MMS}} + \epsilon \sigma)t} + cc = \frac{1}{2} e^{\mathrm{j}(\omega_{\textrm{MMS}}t_0 + \sigma t_1)} + cc.

        Oscillator form: coefficients ``forcing.fF``, series of :math:`x`. Complex form: coefficients
        ``forcing.fFz``, series of :math:`z`.
        """
        
        # Get the expression of the forcing frequency
        omega = self.sub.sub_omega[1]
        
        # Get the forcing amplitude and order for the substitutions
        forcing = False
        for item in self.sub.sub_scaling:
            if dynamical_system.forcing.F in item:
                dic_F_MMS = item[1].collect(self.eps, evaluate=False)
                scaling_coeff = list(dic_F_MMS.keys())[0]
                forcing = True
                if scaling_coeff == 1:
                    f_order = 0
                elif scaling_coeff == self.eps:
                    f_order = 1 
                else:
                    f_order = scaling_coeff.args[1]
                    
                F       = list(dic_F_MMS.values())[0]
                forcing = True
                
        if not forcing:
            F       = 0
            f_order = self.amplitude_scaling+self.Ne
            
        # Get the forcing term for each oscillator
        forcing_term = []
        fF           = []
        sub_t           = self.sub.sub_t
        sub_u, sub_uO_t = self._sub_u, self._sub_uO_t   # sub_x, sub_xO_t (oscillator form) or sub_z, sub_zO_t (complex)

        for ix in range(self.ndof):
            fF.append( (self._forcing_coeffs(dynamical_system)[ix].subs(self.sub.sub_scaling)
                        .subs(sub_u).doit().subs(sub_uO_t).expand().subs(sub_t).doit())
                        .series(self.eps, n=self.amplitude_scaling+self.Ne+1).removeO())
            
            forcing_term.append( (fF[ix] * Rational(1,2)*F*self.eps**f_order)
                                .series(self.eps, n=self.amplitude_scaling+self.Ne+1).removeO() * 
                                (exp( I*((omega*self.t).expand().subs(sub_t).doit())) + 
                                 exp(-I*((omega*self.t).expand().subs(sub_t).doit())) ) 
                                )
        
        forcing = ForcingMMS(F, f_order, fF, forcing_term)
    
        return forcing
    
    def compute_EqO(self, dynamical_system):
        r"""
        Compute the system of equations for each oscillator at each order of :math:`\epsilon`. This system is described in :ref:`mms`.
        In complex form, these are the equations of the complex coordinates :math:`z_i` (``Eqz``).

        The output `EqO` is a list of lists:

        - The :math:`1^{\text{st}}` level lists are associated to the equations for each oscillator,
        
        - The :math:`2^{\text{nd}}` level lists are associated to the orders of :math:`\epsilon` from the lowest to the highest order.

        Parameters
        ----------
        dynamical_system : DynamicalSystem
            The dynamical system.

        Returns
        -------
        None
            Stores ``EqO``.

        Notes
        -----
        Oscillator form: equations ``dynamical_system.Eq``, series of :math:`x`. Complex form: equations
        ``dynamical_system.Eqz``, series of :math:`z`.
        """
    
        # Equations with every epsilon appearing
        sub_t, sub_scaling, sub_omegas = list(map(self.sub.__dict__.get,["sub_t", "sub_scaling", "sub_omegas"]))
        sub_u, sub_uO_t = self._sub_u, self._sub_uO_t   # sub_x, sub_xO_t (oscillator form) or sub_z, sub_zO_t (complex)
    
        Eq_eps = []
        for ix in range(self.ndof):
            Eq_eps.append( ((self._equations(dynamical_system)[ix].expand().subs(sub_omegas).doit().subs(sub_scaling).doit()
                             .subs(sub_u).doit().subs(sub_uO_t).doit().expand().subs(sub_t).doit())
                          .series(self.eps, n=self.amplitude_scaling+self.Ne+1).removeO() 
                          - self.forcing.forcing_term[ix]).expand())
            
            if self.amplitude_scaling != 0: # Set the leading order to eps**0 = 1
                Eq_eps[-1] = (Eq_eps[-1] / self.eps**(self.amplitude_scaling)).expand()
                
        # MMS equations system
        EqO = []
        for ix in range(self.ndof):
            
            # Initialise a list of the equations at each order. Start with the lowest order
            EqOx = [Eq_eps[ix].series(self.eps, n=1).removeO()] 
            
            # What has to be substracted to keep only the terms of order eps**io in equation at order io.
            retrieve_EqOx = EqOx[0] 
            
            # Feed EqOx with higher orders of epsilon
            for io in range(1, self.Ne+1):
                EqOx.append( ((Eq_eps[ix].series(self.eps, n=io+1).removeO() - retrieve_EqOx) / self.eps**io).simplify().expand() )
                
                # Update the terms that are to be substracted at order io+1
                retrieve_EqOx += self.eps**io * EqOx[io]
                
            EqO.append(EqOx)
            
        self.EqO = EqO
        
    def system_t0(self):
        r"""
        Rewrite the system with the fast time scale as the only independent variable.

        Returns
        -------
        None
            Stores ``EqO_t0`` and ``xO_t0`` (``zO_t0`` in complex form).

        Notes
        -----
        This is a trick to use :func:`~sympy.solvers.ode.dsolve`, which only accepts functions of 1 variable, to solve higher order equations. 
        The higher order equations are rewritten in terms of temporary coordinates :math:`\tilde{x}_{i,j}(t_0)` in place of :math:`x_{i,j}(\boldsymbol{t})`, with :math:`i,j` denoting the oscillator number and :math:`\epsilon` order, respectively (:math:`\tilde{z}_{i,j}(t_0)` in complex form). 
        This is equivalent to temporary considering that :math:`\boldsymbol{A}(\boldsymbol{t}_s)` does not depend on the slow times, which is of no consequence as there are no slow time derivatives appearing in the higher order equations at this stage. 
        Indeed, they were either substituted using the complex modulation equations, or they disappeared when eliminating the secular terms. 

        Oscillator form: real :math:`\tilde{x}_{i,j}(t_0)`, stored in ``xO_t0``. Complex form: complex
        :math:`\tilde{z}_{i,j}(t_0)`, stored in ``zO_t0``.
        """
        
        uO_t0  = [] # t0-dependent variables uij(t0) (u: x or z). Higher time scales dependency is ignored.
        EqO_t0 = [] # Equations at each order with only t0 as an explicit variable. Leads to a harmonic oscillator at each order with a t0-periodic forcing coming from lower order solutions.
        
        for ix in range(self.ndof):
            uO_t0 .append([ Function(r'\tilde{'+self._NAME+'_'+'{{{},{}}}'.format(ix,io)+'}', **self._ASSUMPTION)(self.tS[0]) for io in range(0, 1+self.Ne) ]) 
            EqO_t0.append([ self.EqO[ix][0].subs(self._uO[ix][0], uO_t0[ix][0]).doit() ])
            
        self.EqO_t0 = EqO_t0
        self._uO_t0 = uO_t0   # stored in xO_t0 (oscillator form) or zO_t0 (complex form)
        
        
    def secular_analysis(self):
        r"""
        Identify the secular terms in the MMS equations. 
        This allows to:

        1. Compute the modulation equations of the complex amplitudes :math:`A_i(\boldsymbol{t}_s)`, coming from the elimination of the secular terms,
        
        2. Derive nonsecular MMS equations, i.e. MMS equations with the secular terms cancelled,
        
        3. Use the nonsecular equations to express the higher order solutions :math:`x_{i,j}(\boldsymbol{t}),\; j>0` in terms of the :math:`\boldsymbol{A}(\boldsymbol{t}_s)` (complex solutions :math:`z_{i,j}` in complex form).

        Returns
        -------
        None
            Stores ``sol.sec``, ``sol.DA`` and ``EqO_t0``, and the results of :meth:`sol_higher_order`.

        Notes
        -----
        At each order :math:`j`, ``secular_equations`` writes the equations containing the secular terms,
        ``secular_term`` extracts them, the :math:`\textrm{D}_j A_i` cancelling them are solved for, and
        :meth:`sol_higher_order` solves the nonsecular equations.

        Oscillator form: the secular term is the coefficient of :math:`e^{\mathrm{j}\omega_i t_0}`, unknowns ``xO``.
        Complex form: it is :math:`\mathrm{j}` times this coefficient, so that its real and imaginary parts are
        those of the oscillator form, unknowns ``zO``.
        """
        
        # Information
        logger.info("Secular analysis")
        
        # Initialisations - secular analysis
        DA_sol     = [] # Solutions Di(Aj) cancelling the secular terms for each oscillator j, in terms of Aj 
        sub_DA_sol = [] # Substitutions from DiAj to its solution 
        sec        = [] # The ith secular term in the equations of the jth oscillator is written only in terms of Di(Aj) and Aj (i.e. Dk(Aj) with k<i are substituted for their solution)
        
        for ix in range(self.ndof):
            DA_sol    .append([ 0 ]) # dAi/dt0 = 0 
            sub_DA_sol.append([ (self.coord.A[ix].diff(self.tS[0]), 0) ] )
            sec       .append([ 0 ])
        
        # Computation of the secular terms, DA solutions, equations with the secular terms cancelled and u solutions in terms of A
        for io in range(1,self.Ne+1):
            
            logger.info('   Analysing the secular terms at order {}'.format(io))
            
            # Equations at order io, containing the secular terms
            EqO_t0_sec = self.secular_equations(io, sub_DA_sol)
            
            # Find the secular terms and deduce the D(A) that cancel them
            for ix in range(self.ndof):
                sec_ix = self.secular_term(EqO_t0_sec[ix], ix)
                DA_sol[ix].append( solve(sec_ix, self.coord.A[ix].diff(self.tS[io]))[0] ) # Solution for the current D(A) cancelling the secular terms
                sub_DA_sol[ix].append( (self.coord.A[ix].diff(self.tS[io]), DA_sol[ix][io].expand()) )
                sec[ix].append(sec_ix)
                
            # Substitute the expression of the just computed DA in EqO_t0_sec to obtain nonsecular equations governing uO_t0 at the current order
            for ix in range(self.ndof):
                self.EqO_t0[ix].append(EqO_t0_sec[ix].subs(sub_DA_sol[ix]).doit().simplify())
            
            # Compute the u solution at order io in terms of the amplitudes A
            logger.info('   Computing the higher order solutions at order {}'.format(io))
            for ix in range(self.ndof): 
                self.sol_higher_order(self.EqO_t0, self._uO_t0, io, ix)
            
        # Store the solutions
        self.sol.sec = sec      # Secular terms
        self.sol.DA  = DA_sol   # Solutions that cancel the secular terms

    def secular_equations(self, io, sub_DA_sol):
        r"""
        Write the MMS equations at an order :math:`j` in terms of :math:`t_0` only, with the lower-order solutions
        substituted: they contain the secular terms of this order.

        Parameters
        ----------
        io : int
            The order :math:`j` of :math:`\epsilon`.
        sub_DA_sol : list of list of tuple
            For each oscillator, the substitutions from the :math:`\textrm{D}_k A_i`, :math:`k<j`, to their
            solutions.

        Returns
        -------
        EqO_t0_sec : list of sympy.Expr
            The equation of each oscillator at order :math:`j`, whose only derivative of :math:`A_i` with respect
            to the slow times is :math:`\textrm{D}_j A_i`.
        """
        
        # Substitutions from u(t0, t1, ...) to u(t0) at order io to use sy.dsolve() in the following (u: x or z)
        sub_uO_t0 = [ (self._uO[ix][io], self._uO_t0[ix][io]) for ix in range(self.ndof) ]
        
        # Substitute the solutions at previous orders in the MMS equations and make it t0-dependent
        EqO_t0_sec = [ self.EqO[ix][io].subs(self._sub_uO).subs(sub_uO_t0).doit() for ix in range(self.ndof) ] 
        
        # Substitute the low order DA to get rid of all A derivatives except the current one
        EqO_t0_sec = [ sfun.sub_deep(EqO_t0_sec[ix], sub_DA_sol[ix]) for ix in range(self.ndof) ]
        
        return EqO_t0_sec

    def secular_term(self, EqO_t0_sec_ix, ix):
        r"""
        Extract the secular term of an equation: the coefficient of :math:`e^{\mathrm{j}\omega_i t_0}`.

        Parameters
        ----------
        EqO_t0_sec_ix : sympy.Expr
            The equation of oscillator :math:`i` at an order :math:`j`, see :meth:`secular_equations`.
        ix : int
            The dof number :math:`i`.

        Returns
        -------
        sec_ix : sympy.Expr
            The secular term, 0 if there is none. It is multiplied by ``_SECULAR_FACTOR`` (1, or
            :math:`\mathrm{j}` in complex form, so that its real and imaginary parts are those of the oscillator
            form).
        """
        
        # Substitute exp(I*omegas_O0*t0) by a symbol E to use collect()
        E       = symbols('E')
        sub_exp = [(exp(I*self.omegas_O0[ix]*self.tS[0]), E)]
        dicE_ix = EqO_t0_sec_ix.expand().subs(sub_exp).doit().expand().collect(E, evaluate=False)
        
        if E in dicE_ix.keys():
            return dicE_ix[E] * self._SECULAR_FACTOR
        return sympify(0)
    
    def sol_higher_order(self, EqO_t0, uO_t0, io, ix):
        r"""
        Compute the higher order solutions :math:`x_{i,j}(\boldsymbol{t}_s),\; j>0` (:math:`z_{i,j}` in complex form).

        Parameters
        ----------
        EqO_t0 : list of list of sympy.Expr
            The MMS equations at each order and for each oscillator written with :math:`t_0` as the only independent variable. 
        uO_t0 : list of list of sympy.Function
            Oscillators' response at each order written in terms of :math:`t_0` only, :math:`\tilde{x}_{i,j}(t_0)`
            (:math:`\tilde{z}_{i,j}(t_0)` in complex form).
        io : int
            The order of :math:`\epsilon`.
        ix : int
            The dof number.

        Returns
        -------
        None
            Stores ``sol.xO`` and ``sub.sub_xO`` (``sol.zO`` and ``sub.sub_zO`` in complex form).

        Notes
        -----
        The leading-order operator, used to choose the hint of :func:`~sympy.solvers.ode.dsolve`, is
        :math:`\textrm{D}_0^2 + \omega_i^2` in oscillator form and :math:`\textrm{D}_0 - \mathrm{j}\omega_i` in
        complex form.
        """
        
        # Hint for dsolve()
        if not EqO_t0[ix][io] == self._operator_O0(uO_t0[ix][io], ix):
            hint="nth_linear_constant_coeff_undetermined_coefficients"
        else:
            hint="default"
        
        # General solution, containing both homogeneous and particular solutions
        uO_sol_general = ( dsolve(EqO_t0[ix][io], uO_t0[ix][io], hint=hint) ).rhs
        
        # Cancel the homogeneous solutions to prevent initial-conditions leakage to higher orders
        C      = list(uO_sol_general.atoms(Symbol).difference(EqO_t0[ix][-1].atoms(Symbol)))
        sub_IC = [(Ci, 0) for Ci in C]
        
        # Append the solution for dof ix at order io
        self._sol_uO[ix].append(uO_sol_general.subs(sub_IC).doit())
        
        # Update the list of substitutions from the u to their expression
        self._sub_uO.append( (self._uO[ix][io], self._sol_uO[ix][io]) )

    def apply_MMS_shared(self):
        r"""
        Apply the MMS. 
        This method contains the operations that are common to the oscillator and complex form. These include a change of phase variables to make the system autonomous, a separation of solvability conditions into real and imaginary parts, and their reconstitution, resulting in the modulation equations.
        See :meth:`~oscilate.MMS.mms.MultipleScalesSystem.apply_MMS` for details.

        Returns
        -------
        None
            Stores the results of :meth:`autonomous_phases`, :meth:`modulation_equations` and
            :meth:`reconstitution`.
        """
        
        # Change the phase coordinates for autonomous purposes
        self.autonomous_phases()

        # Derive the modulation equations
        self.modulation_equations()

        # Reconstitution
        self.reconstitution() 
        

    def polar_coordinates(self):
        r"""
        Define the polar coordinates.

        Returns
        -------
        None
            Stores ``coord.a``, ``coord.phi`` and ``sub.sub_A``.

        Notes
        -----
        Define polar coordinates such that, for oscillator :math:`i`, the complex amplitude of the homogeneous leading order solution is defined as
        
        .. math::
            A_i(\boldsymbol{t}_s) = \frac{1}{2} a_i(\boldsymbol{t}_s) e^{\textrm{j} \phi_i(\boldsymbol{t}_s)},

        where :math:`a_i(\boldsymbol{t}_s)` and :math:`\phi_i(\boldsymbol{t}_s)` are the solution's amplitude and phase, respectively. 
        """
        
        self.coord.a   = [ Function(r'a_{}'.format(ix)   , real=True, positive=True)(*self.tS[1:]) for ix in range(self.ndof) ]
        self.coord.phi = [ Function(r'\phi_{}'.format(ix), real=True)               (*self.tS[1:]) for ix in range(self.ndof) ]
        self.sub.sub_A = [ ( self.coord.A[ix], Rational(1/2)*self.coord.a[ix]*exp(I*self.coord.phi[ix]) ) for ix in range(self.ndof)]
        
    def autonomous_phases(self):
        r"""
        Define phase coordinates that render an autonomous system.

        Returns
        -------
        None
            Stores ``coord.beta``, ``sub.sub_phi`` and ``sub.sub_beta``.

        Notes
        -----
        Define new phase coordinates :math:`\beta_i` to transform nonautonomous equations into autonomous ones. 
        The :math:`\beta_i` are defined as
        
        .. math::
            \beta_i = \frac{r_i}{r_{\textrm{MMS}}} \sigma t_1 - \phi_i,
        
        where we recall that
        :math:`\omega = r_{\textrm{MMS}} \omega_{\textrm{ref}} + \epsilon \sigma` and :math:`\omega_{i,0} = r_i \omega_{\textrm{ref}}`. 
        See details on this choice in :ref:`mms`.
        """
        
        self.coord.beta   = [ Function(r'\beta_{}'.format(ix), real=True)(*self.tS[1:])                                            for ix in range(self.ndof) ]
        def_beta          = [ Rational(self.ratio_omega_osc[ix], self.ratio_omegaMMS) * self.sigma*self.tS[1] - self.coord.phi[ix] for ix in range(self.ndof) ]
        def_phi           = [ solve(def_beta[ix]-self.coord.beta[ix], self.coord.phi[ix])[0]                                       for ix in range(self.ndof) ]
        self.sub.sub_phi  = [ (self.coord.phi[ix], def_phi[ix])                                                                    for ix in range(self.ndof) ]
        self.sub.sub_beta = [ (self.coord.beta[ix], def_beta[ix])                                                                  for ix in range(self.ndof) ]

    def modulation_equations(self):
        r"""
        Derive the modulation equations of the polar coordinates system.
        
        Returns
        -------
        None
            Stores ``sol.faO`` and ``sol.fbetaO``.

        Notes
        -----
        Derive the modulation equations of the polar coordinates system (defined in :meth:`~oscilate.MMS.mms.MultipleScalesSystem.polar_coordinates` and :meth:`~oscilate.MMS.mms.MultipleScalesSystem.autonomous_phases`) from the secular conditions. 
        For oscillator :math:`i` and at order :math:`j`, these are defined as
        
        .. math::
            \begin{cases}
            \textrm{D}_{j} a_i        & = f_{a_i}^{(j)}(\boldsymbol{a}, \boldsymbol{\beta}), \\
            a_i \textrm{D}_{j}\beta_i & = f_{\beta_i}^{(j)}(\boldsymbol{a}, \boldsymbol{\beta}),
            \end{cases}
        
        where :math:`\boldsymbol{a}` and :math:`\boldsymbol{\beta}` are vectors containing the polar amplitudes and phases.

        The aim here is to compute all the :math:`f_{a_i}^{(j)}` and :math:`f_{\beta_i}^{(j)}`.
        This is done by:
        
        #. Introducing polar coordinates in the secular terms
        
        #. Splitting the real and imaginary parts of the (complex) secular terms
        
        #. Using the autonomous phase coordinates
        
        #. Collecting the terms governing the slow amplitude and phase dynamics.
        """
        
        # Information
        logger.info('Computing the modulation equations')

        # Initialisation
        sec_re    = [[] for dummy in range(self.ndof)] # Real part of the secular terms
        sec_im    = [[] for dummy in range(self.ndof)] # Imaginary part of the secular terms
        sub_re_im = [] # To overcome a sympy limitation: derivatives of real functions w.r.t. a real variable are not recognised as real
        
        faO    = [[] for dummy in range(self.ndof)] # Defined as      Di(a) = faO[i](a,beta)
        fbetaO = [[] for dummy in range(self.ndof)] # Defined as a*Di(beta) = fbetaO[i](a,beta)
        
        for io in range(0, self.Ne+1):
            
            for ix in range(self.ndof):

                # Order 0 -> there are no secular terms
                if io==0:
                    sec_re[ix].append(0)
                    sec_im[ix].append(0)
                    faO[ix].append(sympify(0))
                    fbetaO[ix].append(sympify(0))
                
                # Deal with the secular terms at order eps**io
                else:        
                    
                    # State that da/dti and dphi/dti are real
                    sub_re_im.extend( [(re(self.coord.a[ix].diff(self.tS[io]))  , self.coord.a[ix].diff(self.tS[io])  ),
                                       (im(self.coord.a[ix].diff(self.tS[io]))  , 0                                   ),
                                       (re(self.coord.phi[ix].diff(self.tS[io])), self.coord.phi[ix].diff(self.tS[io])),
                                       (im(self.coord.phi[ix].diff(self.tS[io])), 0                                   )] )
                    
                    # Split sec into real and imaginary parts and change phase coordinates from phi to beta
                    sec_re[ix].append( re( (self.sol.sec[ix][io]*4*exp(-I*self.coord.phi[ix]))
                                          .expand().subs(self.sub.sub_A).doit().expand() )
                                      .simplify().subs(sub_re_im).subs(self.sub.sub_phi).doit().expand() )
                    
                    sec_im[ix].append( im( (self.sol.sec[ix][io]*4*exp(-I*self.coord.phi[ix]))
                                          .expand().subs(self.sub.sub_A).doit().expand() )
                                      .simplify().subs(sub_re_im).subs(self.sub.sub_phi).doit().expand() )
                    
                    # Derive the modulation equations at each order
                    faO[ix]   .append( solve(sec_im[ix][io].subs(self.sub.sub_B), self.coord.a[ix]   .diff(self.tS[io]))[0]                  )
                    fbetaO[ix].append( solve(sec_re[ix][io].subs(self.sub.sub_B), self.coord.beta[ix].diff(self.tS[io]))[0]*self.coord.a[ix] )
                    
        # Store the results
        self.sol.faO    = faO
        self.sol.fbetaO = fbetaO
                    
    def reconstitution(self):
        r"""
        Use the reconstitution method to combine the modulation equations at each order. This reconstitution is based on the chain rule relation

        .. math::
            \dfrac{\textrm{d}(\bullet)}{\textrm{d}t} = \sum_{i=0}^{N_e} \epsilon^{i} \mathrm{D}_i (\bullet) + \mathcal{O}(\epsilon^{N_e+1}).

        For oscillator :math:`i`, this results in the reconstituted modulation equations

        .. math::
            \begin{cases}
            \dfrac{\textrm{d} a_i}{\textrm{d} t}         & = f_{a_i}(\boldsymbol{a}, \boldsymbol{\beta}), \\
            a_i \dfrac{\textrm{d} \beta_i}{\textrm{d} t} & = f_{\beta_i}(\boldsymbol{a}, \boldsymbol{\beta}),
            \end{cases}

        Note that some MMS approaches do not apply this reconstitution step.

        Returns
        -------
        None
            Stores ``coord.at``, ``coord.betat``, ``sub.sub_tS_to_t_func``, ``sol.fa`` and ``sol.fbeta``.
        """

        # Introduce amplitudes and phases as functions of the physical time
        self.coord.at    = [ Function(r'a_{}'.format(ix), real=True, positive=True)(self.t) for ix in range(self.ndof) ]
        self.coord.betat = [ Function(r'\beta_{}'.format(ix), real=True)(self.t) for ix in range(self.ndof) ]

        # Substitutions from functions of the tS (time scales) to t (physical time)
        self.sub.sub_tS_to_t_func = sum([[(a, at), (beta, betat)] for (a, at, beta, betat) in zip(*list(map(self.coord.__dict__.get, ["a","at","beta","betat"])))], [])

        # Reconstitute the modulation equations
        fa    = [0 for dummy in range(self.ndof)]  # Defined as      da/dt = fa(a,beta)
        fbeta = [0 for dummy in range(self.ndof)]  # Defined as a*dbeta/dt = fbeta(a,beta)
        for ix in range(self.ndof):
            for io in range(self.Ne+1):
                fa[ix]    += self.eps**io * self.sol.faO[ix][io]
                fbeta[ix] += self.eps**io * self.sol.fbetaO[ix][io]
            
        self.sol.fa    = [ fai.subs(self.sub.sub_tS_to_t_func) for fai in fa ]
        self.sol.fbeta = [ fbetai.subs(self.sub.sub_tS_to_t_func) for fbetai in fbeta ]

    def sol_x_polar(self, orders_polar="all"):
        r"""
        Write the solutions using the polar coordinates and :math:`\cos` and :math:`\sin` functions.

        Parameters
        ----------
        orders_polar : str, int or list of int, optional
            The orders at which the solutions will be rewritten in polar form.
            If ``"all"``, then all solution orders will be rewritten.
            If `int`, then only a single order will be rewritten.
            If `list` of `int`, then the listed orders will be rewritten.
            Default is ``"all"``.

        Returns
        -------
        None
            Stores ``sol.xO_polar`` (None for the orders not rewritten), ``sol.x`` (sum of the orders
            rewritten) and ``sol.orders_polar``.

        Raises
        ------
        ValueError
            If an order to rewrite is a boolean or exceeds the truncation order ``Ne``.
        """
        
        # Information
        logger.info("Rewriting the solutions in polar form")
        
        # Orders to rewrite
        if orders_polar=="all":
            orders_polar = list(range(self.Ne+1))
        elif not isinstance(orders_polar, list):
            orders_polar = [orders_polar]
        if any(isinstance(order, bool) for order in orders_polar):   # True == 1: not an order
            raise ValueError(f"The orders to rewrite in polar form, {orders_polar}, must be \"all\", an int or a "
                             "list of int, not a boolean.")
        if max(orders_polar)>self.Ne:
            raise ValueError(f"The orders to rewrite in polar form, {orders_polar}, exceed the truncation order "
                             f"Ne = {self.Ne}.")
        
        # Test if all solution orders are rewritten
        if orders_polar != list(range(self.Ne+1)):
            logger.info(f"   Orders rewritten in polar form: {orders_polar} (the other orders are not)")

        # Prepare the collection of sin and cos terms
        harmonics = self.find_harmonics()
        collect_h = [sin(h*self.omega*self.t) for h in harmonics] + [cos(h*self.omega*self.t) for h in harmonics]
        
        # Rewrite the solutions
        xO_polar = [[None] * (self.Ne + 1) for dof in range(self.ndof)]
        x        = [0 for dummy in range(self.ndof)]
        for ix in range(self.ndof):
            for io in orders_polar:
                xO_polar[ix][io] = self.polar_form(self.sol.xO[ix][io]).collect(collect_h)
                                      
            x[ix] = sum([self.eps**(io+self.amplitude_scaling) * xO_polar[ix][io] for io in orders_polar])
            x[ix] = x[ix].expand().collect(collect_h) # Factor by the cos and sin terms
            
        # Store
        self.sol.xO_polar  = xO_polar
        self.sol.x         = x
        self.sol.orders_polar = orders_polar
    
    def polar_form(self, xO):
        r"""
        Rewrite a solution order in polar coordinates, with :math:`\cos` and :math:`\sin` functions of :math:`t`.

        Parameters
        ----------
        xO : sympy.Expr
            A solution order, real sum of terms :math:`C e^{\textrm{j} \theta}` of the complex amplitudes.

        Returns
        -------
        xO_polar : sympy.Expr
            The solution order in terms of the polar amplitudes and phases, functions of :math:`t`.

        Notes
        -----
        The complex amplitudes are written in polar form, then each term :math:`C e^{\textrm{j} \theta}` is
        replaced by its real part :math:`\Re(C) \cos\theta - \Im(C) \sin\theta`, which is exact as `xO` is
        real. The time scales and the detuning are then written in terms of :math:`t` and :math:`\omega`, and
        the cosines and sines of sums are expanded. This avoids :func:`sympy.simplify`, which is slow on the
        higher orders.
        """
        
        # Substitutions to the physical time and frequency
        sub_t_back = [(item[1], item[0]) for item in self.sub.sub_t]
        sub_sigma  = [(self.eps*self.sigma, self.omega-self.omegaMMS)]
        def to_time(expr):
            return expr.subs(self.sub.sub_tS_to_t_func).subs(sub_t_back).subs(sub_sigma)
        
        # Polar amplitudes and phases
        xO = xO.subs(self.sub.sub_A).doit().expand().subs(self.sub.sub_phi).doit().expand()
        
        # Real part of each complex term C exp(j theta)
        terms = []
        for term in Add.make_args(xO): # terms making up a sum in xO
            coeff, theta = [], 0
            for factor in Mul.make_args(term): # factors making up a product in term
                if factor.func == exp: # If the factor is an exponential, take its real part
                    # Treat the argument of the exponential as a sum and split it into terms that contain/don't contain I
                    arg_real, arg_imag = factor.args[0].expand().as_independent(I, as_Add=True) 
                    coeff.append(exp(arg_real)) # The real part goes to the coefficient
                    theta += arg_imag/I         # The imaginary part increments the argument
                else:
                    coeff.append(factor)
            
            coeff_re, coeff_im = Mul(*coeff).as_real_imag()                           # Multiply all coefficients and split into Re(coeff) and Im(coeff)
            theta = to_time(theta.expand()).expand() if theta != 0 else theta         # Inject physical time back into theta
            terms.append(to_time(coeff_re)*cos(theta) - to_time(coeff_im)*sin(theta)) # Re(C) cos(theta) - Im(C) sin(theta)

        # Add all terms and separate sums in the arguments of sine and cosine
        return TR10(Add(*terms)).expand()
    
    def find_harmonics(self):
        """
        Determine the harmonics contained in the MMS solutions. 

        Returns
        -------
        harmonics : list
            list of the harmonics appearing in the MMS solutions.
        """
        list_xO = list(itertools.chain.from_iterable(self.sol.xO))
        harmonics = []
        for xO_ix in list_xO:
            exponents = [exp_term.args[0].subs(self.tS[1],0) for exp_term in xO_ix.atoms(exp)]
            for exponent in exponents:
                if self.tS[0] in exponent.atoms() and im(exponent)>0:
                    harmonics.append( exponent/(I*self.omega_ref*self.tS[0]) / self.ratio_omegaMMS )
            
        harmonics = list(dict.fromkeys(harmonics))
        harmonics.sort()
        return harmonics
    
    def sol_x_harmonics(self):
        r"""
        Extract the harmonics caracteristics from the x solution.

        Returns
        -------
        None
            Stores ``sol.x_harmonics``.
        """

        # Initialisation        
        self.sol.x_harmonics = []

        # Harmonics extraction
        for ix in range(self.ndof):
            self.sol.x_harmonics.append( SolHarmonics(self.sol.x[ix], self.omega, self.t) )

    def solve_transient(self, solve_dof=None, IC=None):
        r"""
        Solve the transient response of an oscillator.

        Parameters
        ----------
        solve_dof : None or int, optional
            The oscillator to solve for. 
            If `None`, no oscillator is solved for.
            Default is `None`.
        IC : dict or None, optional
            See :meth:`~oscilate.MMS.mms.MultipleScalesSystem.solve_slow_time`.
            Default is `None`.
            
        Returns
        -------
        None
            Stores ``sol_transient.solve_dof``, and the results of :meth:`substitution_solve_dof`,
            :meth:`solve_slow_time`, :meth:`absolute_phase`, :meth:`solve_instantaneous_frequency` and
            :meth:`solve_x_transient`.

        Notes
        -----
        Find the transient solution for a given oscillator with the other oscillators' amplitude set to 0. Setting the other oscillators' amplitude to zero is done using the method :meth:`~oscilate.MMS.mms.MultipleScalesSystem.substitution_solve_dof`.
        """

        # Conditions for not solving the forced response
        if solve_dof==None:
            return
        
        # Information
        logger.info('Computing the transient response for oscillator {}'.format(solve_dof))
        
        # Store the oscillator that is solved for
        self.sol_transient.solve_dof = solve_dof
        
        # Set the other oscillator's amplitudes to zero
        self.substitution_solve_dof(solve_dof)

        # Compute the slow time evolutions
        self.solve_slow_time(IC=IC)

        # Introduce an absolute phase
        self.absolute_phase()

        # Compute the instantaneous frequency
        self.solve_instantaneous_frequency()

        #Compute the oscillator's motion
        self.solve_x_transient()

    def substitution_solve_dof(self, solve_dof):
        r"""
        Set every oscillator amplitude to 0 except the one to solve for.

        Parameters
        ----------
        solve_dof : int
            The oscillator solved for.

        Returns
        -------
        None
            Stores ``sub.sub_solve``, the substitutions :math:`a_j \to 0` for :math:`j \neq` `solve_dof`.

        Notes
        -----
        If one wants to solve for :math:`a_i`, then the system is evaluated for :math:`a_j=0, \; \forall j \neq i`.
        """
        sub_solve = []
        for ix in range(self.ndof):
            if ix != solve_dof:
                sub_solve.append( (self.coord.a[ix], 0) )
                
        self.sub.sub_solve = sub_solve   

    def solve_slow_time(self, IC=None):
        r"""
        Compute the slow time evolution of the amplitude and phase of an oscillator.

        Parameters
        ----------
        IC : dict or None, optional
            Initial conditions on :math:`a` and :math:`\beta`, given as a `dict` with keys `a` and `beta`.
            The values associated to these keys are `dict` of the form :math:`\{\dot{a}(0), a_{\text{IC}} \}` and :math:`\{\dot{\beta}(0), \beta_{\text{IC}} \}`
            Default is `None`, i.e. symbols :math:`a_{\text{IC}}` and :math:`\beta_{\text{IC}}` are used.

        Returns
        -------
        None
            Stores ``sol_transient.IC``, ``sol_transient.a``, ``sol_transient.beta`` and ``sub.sub_solve``.
        """

        # Construct the equations to solve
        solve_dof = self.sol_transient.solve_dof
        Eqa    = self.coord.at[solve_dof].diff(self.t)                             - self.sol.fa[solve_dof]    # Equation on a
        Eqbeta = self.coord.at[solve_dof]*self.coord.betat[solve_dof].diff(self.t) - self.sol.fbeta[solve_dof] # Equation on beta

        # Get the initial conditions
        if not IC:
            IC = dict()
            ai    = symbols(r"a_i", real=True, positive=True) # Initial amplitude
            betai = symbols(r"\beta_i", real=True)            # Initial phase
            IC["a"]    = {self.coord.at[solve_dof].subs(self.t,0) : ai}         # Initial condition on a
            IC["beta"] = {self.coord.betat[solve_dof].subs(self.t,0) : betai}   # Initial condition on beta

        # Solve the transient
        a_sol    = dsolve(Eqa, self.coord.at[solve_dof], ics=IC["a"]).rhs 
        beta_sol = dsolve(Eqbeta, self.coord.betat[solve_dof], ics=IC["beta"]).rhs.subs(self.coord.at[solve_dof], a_sol).doit().expand().simplify()

        # Store results
        self.sol_transient.IC   = IC
        self.sol_transient.a    = a_sol
        self.sol_transient.beta = beta_sol
        self.sub.sub_solve += [(self.coord.a[solve_dof], self.sol_transient.a),
                               (self.coord.beta[solve_dof], self.sol_transient.beta)]

    def absolute_phase(self):
        r"""
        Introduce an absolute phase :math:`\psi` defined as (for oscillator :math:`i`)

        .. math::
            \psi = \frac{r_i}{r_{\textrm{MMS}}} \omega t - \beta_i,

        such that the leading order, homogeneous solution for oscillator :math:`i` takes the form 

        .. math::
            x^{\textrm{h}}_{i,0}(t) = a_i(t) \cos(\psi).

        Then, deduce the solution on :math:`\psi` from that on :math:`\beta`.
        The introduction of that absolute phase is useful to write the time response in a more compact way, and to derive the instantaneous frequency of oscillation.

        Returns
        -------
        None
            Stores ``coord.psi``, ``sub.sub_psi``, ``sol_transient.psi`` and ``sub.sub_solve``.
        """
        solve_dof = self.sol_transient.solve_dof

        # Introduce psi and its relation with beta and omega
        psi = Function(r"\psi", real=True)(self.t) # Absolute phase
        sub_psi = [(Rational(self.ratio_omega_osc[solve_dof], self.ratio_omegaMMS)*self.omega*self.t, psi+self.coord.betat[solve_dof])]                    # Substitution from the relative phase beta to the absolute one psi
        psi_sol = (Rational(self.ratio_omega_osc[solve_dof], self.ratio_omegaMMS)*self.omega*self.t - self.sol_transient.beta).subs([self.sub.sub_omega]).expand().simplify() # From the beta solution to the psi one

        # Store the results
        self.coord.psi   = psi
        self.sub.sub_psi = sub_psi
        self.sol_transient.psi = psi_sol
        self.sub.sub_solve.append( (self.coord.psi, self.sol_transient.psi) )

    def solve_instantaneous_frequency(self):
        r"""
        Compute the instantaneous frequency from the absolute phase through :math:`\omega_\text{NL} = \dot{\psi}`.

        Returns
        -------
        None
            Stores ``sol_transient.omega`` and ``sub.sub_solve``.
        """
        self.sol_transient.omega = self.sol_transient.psi.diff(self.t).simplify().factor() # Instantaneous oscillation frequency
        self.sub.sub_solve.append( (self.omega, self.sol_transient.omega) )

    def solve_x_transient(self):
        r"""
        Compute the displacement :math:`x` associated to a transient trajectory.

        Returns
        -------
        None
            Stores ``sol_transient.x``.
        """
        self.sol_transient.x = self.sol.x[self.sol_transient.solve_dof].subs(self.sub.sub_psi).simplify() # Adding .subs(self.sub.sub_solve) would result in too complex expressions


#%% Time derivatives with the multiple time scales
def chain_rule_dfdt(f, tS, eps):
    r"""
    Apply the chain rule to express first order time derivatives in terms of the time scales' derivatives.
    
    Parameters
    ----------
    f : sympy.Function  
        Time scales-dependent function :math:`f(\boldsymbol{t})`.
    tS : list 
        Time scales :math:`\boldsymbol{t}^\intercal = [t_0, \cdots, t_{N_e}]`.
    eps : sympy.Symbol
        Small parameter :math:`\epsilon`.
    
    Returns
    -------
    dfdt : sympy.Function
        :math:`\mathrm{d} f/ \mathrm{d}t` expressed in terms of the time scales.
    
    Notes
    -----
    Consider a time scales-dependent function :math:`f(t_0, t_1, ...)`, where :math:`t_0` is the fast time and :math:`t_1, ...` are the slow times. 
    The Chain Rule is applied to give the expression of :math:`\mathrm{d} f/ \mathrm{d}t` in terms of the time scales.
    """
    
    Nt = len(tS)
    dfdt = 0
    for ii in range(Nt):
        dfdt += eps**ii * f.diff(tS[ii])
    
    return dfdt

def chain_rule_d2fdt2(f, tS, eps):
    r"""
    Apply the chain rule to express second order time derivatives in terms of the time scales' derivatives.

    Parameters
    ----------
    f : sympy.Function  
        Time scales-dependent function :math:`f(\boldsymbol{t})`.
    tS : list 
        Time scales :math:`\boldsymbol{t}^\intercal = [t_0, \cdots, t_{N_e}]`.
    eps : sympy.Symbol
        Small parameter :math:`\epsilon`.
    
    Returns
    -------
    d2fdt2 : sympy.Function
        :math:`\mathrm{d}^2 f/ \mathrm{d}t^2` expressed in terms of the time scales.
    
    Notes
    -----
    Consider a time scales-dependent function :math:`f(t_0, t_1, ...)`, where :math:`t_0` is the fast time and :math:`t_1, ...` are the slow times. 
    The Chain Rule is applied to give the expression of :math:`\mathrm{d}^2 f/ \mathrm{d}t^2` in terms of the time scales.
    """
    
    Nt = len(tS)
    d2fdt2 = 0
    for jj in range(Nt):
        for ii in range(Nt):
            d2fdt2 += eps**(jj+ii) * f.diff(tS[ii]).diff(tS[jj])
    
    return d2fdt2


#%% Polar coordinates and harmonics
def cartesian_to_polar(y, sub_polar, sub_phase=None):
    r"""
    Rewrites an expression or a matrix `y` from cartesian to polar coordinates.

    Parameters
    ----------
    y : sympy.Expr or sympy.Matrix
        A sympy expression or matrix written in cartesian coordinates.
    sub_polar : list
        A list of substitutions to perform to go from cartesian to polar coordinates. 
    sub_phase : list, optional
        Additional substitutions to try and get rid of phases, so that only the amplitude remains in the expression.
        Default is `None`.

    Returns
    -------
    yp : sympy.Expr or sympy.Matrix
        The initial expression or matrix written in polar coordinates.
    """

    if y.is_Matrix:
        yp = simplify(y.subs(sub_polar))
    else:
        if sub_phase == None:
            yp = y.subs(sub_polar).expand().simplify()
        else:
            phase     = sub_phase[0][0].args[0]
            sub_tan   = [(tan(phase/2), sin(phase)/(cos(phase)+1))]
            yp = TR8((TR5(y.subs(sub_polar)).expand())).subs(sub_phase).simplify().subs(sub_tan).subs(sub_phase).expand().simplify()
    return yp

def get_harmonics(x, omega, t):
    """
    Extract the harmonic numbers from x(t).

    Parameters
    ----------
    x : Expr
        A periodic signal.
    omega : Symbol
        Oscillation frequency.
    t : Symbol
        Time.

    Returns
    -------
    harmonics : list
        The harmonics contained in x.
    """
    
    trig_terms = x.atoms(cos, sin)

    harmonics = set()
    for term in trig_terms:
        arg = term.args[0]  # argument of cos or sin
    
        # coefficient in front of omega*t
        coeff = arg.coeff(omega * t)
        if coeff != 0:
            harmonics.add(coeff)

    return harmonics


#%% Rescaling
def rescale(expr, mms):
    r"""
    Rescales a scaled expression.
    
    Parameters
    ----------
    expr : sympy.Expr
        An unscaled expression, i.e. an expression appearing at some order of :math:`\epsilon`.
    mms : MultipleScalesSystem
        The mms system, containing substitutions to scale an expression.

    Returns
    -------
    expr_scaled : sympy.Expr
        The scaled expression.
    """
    expr_rescaled = expr.subs(*mms.sub.sub_sigma).subs(mms.sub.sub_scaling_back).simplify()
    return expr_rescaled
# %%
