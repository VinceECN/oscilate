# -*- coding: utf-8 -*-
r"""
Method of Multiple Scales (MMS) applied to the oscillator form of the equations (second-order, real).

The coordinates are expanded as :math:`x_i = \sum_{n} \epsilon^{\lambda_0 + n} x_{i,n}(t_0, t_1, \dots)`, with
:math:`\lambda_0` the order of the leading term (`eps_pow_0`), and the time derivatives are expanded with the
chain rule over the time scales. See :ref:`mms`.

The steps shared with the complex form are methods of :class:`~oscilate.MMS.mms.MultipleScalesSystem`; this module
gives the leading-order solutions and the hooks of the oscillator form (see the Notes of
:class:`~oscilate.MMS.mms.MultipleScalesSystem`).

Workflow of :meth:`~oscilate.MMS.mms.MultipleScalesSystem.apply_MMS`
--------------------------------------------------------------------
1. :meth:`~oscilate.MMS.mms.MultipleScalesSystem.system_t0`: equations at each order, written with :math:`t_0`
   only.
2. :meth:`~MultipleScalesOscillator.sol_order_0`: leading-order solutions.
3. :meth:`~oscilate.MMS.mms.MultipleScalesSystem.secular_analysis`: secular conditions and higher-order solutions.
4. :meth:`~oscilate.MMS.mms.MultipleScalesSystem.apply_MMS_shared`: polar coordinates, modulation equations,
   reconstitution.
5. :meth:`~oscilate.MMS.mms.MultipleScalesSystem.sol_x_polar`: solution in polar form.

Typical use::

    mms = MultipleScalesOscillator(dyn, eps, Ne, omega_ref, sub_scaling)
    mms.apply_MMS()
"""

#%% Imports
import logging
import warnings
from typing import TYPE_CHECKING

from sympy import Expr, Function, I, Symbol, conjugate, dsolve, exp, symbols, sympify

from .mms import ForcingMMS, MultipleScalesSystem

logger = logging.getLogger(__name__)   # progress messages (see oscilate.messages)

#%% Coordinates container
class CoordMMSOscillator:
    r"""
    Coordinates of the MMS in oscillator form.

    Parameters
    ----------
    mms : MultipleScalesSystem
        The multiple scales system (number of oscillators, time scales).

    Attributes
    ----------
    A : list of sympy.Function
        Complex amplitudes :math:`A_i` of the homogeneous leading-order solutions, functions of the slow times.
    B : list of sympy.Symbol
        Amplitudes :math:`B_i` of the particular leading-order solutions (nonzero only for a hard forcing).
    a : list of sympy.Function
        Amplitudes :math:`a_i`, functions of the slow times, such that
        :math:`A_i = a_i e^{\textrm{j} \phi_i} / 2`.
    phi : list of sympy.Function
        Phases :math:`\phi_i`, functions of the slow times.
    beta : list of sympy.Function
        Autonomous phases :math:`\beta_i`, functions of the slow times.
    at, betat : list of sympy.Function
        Amplitudes and autonomous phases as functions of the time :math:`t` (after reconstitution).
    """

    # Class-level annotations for pyreverse
    if TYPE_CHECKING:
        A:     list[Symbol]
        B:     list[Symbol]
        a:     list[Symbol]
        at:    list[Symbol]
        beta:  list[Symbol]
        betat: list[Symbol]
        phi:   list[Symbol]
    
    def __init__(self, mms):
    
        self.A = [] # Complex amplitudes of the homogeneous leading order solutions
        self.B = [] # Real amplitudes of the particular leading order solutions (nonzero only if the forcing is hard)
        
        for ix in range(mms.ndof):
            self.A.append( Function(r'A_{}'.format(ix), complex=True)(*mms.tS[1:]) ) 
            self.B.append( symbols(r'B_{}'.format(ix), real=True) ) 


#%% Multiple scales oscillator class
class MultipleScalesOscillator(MultipleScalesSystem):
    r"""
    The multiple scales system in oscillator form, i.e. 2nd order differential equations.

    Parameters
    ----------
    dynamical_system, eps, Ne, omega_ref, sub_scaling, ratio_omegaMMS, eps_pow_0, ratio_omega_osc, detunings
        See :class:`~oscilate.MMS.mms.MultipleScalesSystem`.
    """

    # Class-level annotations for pyreverse
    if TYPE_CHECKING:
        coord   : CoordMMSOscillator
        EqO     : list[list[Expr]]
        EqO_t0  : list[list[Expr]]
        forcing : ForcingMMS
        xO      : list[list[Function]]
        xO_t0   : list[list[Function]]

    def __init__(self,
             dynamical_system, eps, Ne, omega_ref, sub_scaling,
             ratio_omegaMMS = 1, eps_pow_0 = 0, ratio_omega_osc = None, detunings = 0
             ):
        """
        Transform the dynamical system introducing asymptotic series of the oscillators' coordinates. 
        """

        # Initialise the parent class
        super().__init__(dynamical_system, eps, Ne, omega_ref, sub_scaling, ratio_omegaMMS=ratio_omegaMMS, eps_pow_0=eps_pow_0, ratio_omega_osc=ratio_omega_osc, detunings=detunings)
        
        # Information
        logger.info('   Oscillator form (2nd order differential equations)')

        # Coordinates
        self.coord = CoordMMSOscillator(self)
        self.polar_coordinates()
        
        # Asymptotic series of x
        self.xO, sub_xO_t, sub_x = self.asymptotic_series(dynamical_system, eps_pow_0=self.eps_pow_0)
        self.sub.sub_xO_t = sub_xO_t
        self.sub.sub_x    = sub_x

        # Forcing
        self.forcing = self.forcing_MMS(dynamical_system)
        
        # Compute the MMS equations
        self.compute_EqO(dynamical_system)
        
    # Hooks of the oscillator form, used by the methods of MultipleScalesSystem (unknowns u = x)
    _NAME             = "x"                # name of the unknowns
    _ASSUMPTION       = {"real": True}     # assumption on the unknowns
    _DERIVATIVE_ORDER = 2                  # order of the time derivatives in the equations
    _SECULAR_FACTOR   = 1                  # factor of the secular terms
    _HARMONICS        = False              # harmonics extracted by apply_MMS

    @property
    def _uO(self):
        return self.xO

    @property
    def _uO_t0(self):
        return self.xO_t0

    @_uO_t0.setter
    def _uO_t0(self, value):
        self.xO_t0 = value

    @property
    def _sol_uO(self):
        return self.sol.xO

    @property
    def _sub_u(self):
        return self.sub.sub_x

    @property
    def _sub_uO_t(self):
        return self.sub.sub_xO_t

    @property
    def _sub_uO(self):
        return self.sub.sub_xO

    def _variables(self, dynamical_system):
        return dynamical_system.x

    def _equations(self, dynamical_system):
        return dynamical_system.Eq

    def _forcing_coeffs(self, dynamical_system):
        return dynamical_system.forcing.fF

    def _operator_O0(self, u, ix):
        return u.diff(self.tS[0], 2) + self.omegas_O0[ix]**2 * u

    def _sol_x_from_form(self):
        pass   # the MMS gives the solutions in x directly

    def sol_order_0(self):
        r"""
        Compute the leading-order solutions for each oscillator. 

        Returns
        -------
        None
            Stores ``sol.xO``, ``sub.sub_xO`` and ``sub.sub_B``.

        Notes
        -----
        For oscillator :math:`i`, the homogeneous solution takes the general form
        
        .. math::
            x_{i,0}^{\textrm{h}}(\boldsymbol{t}) = A_i(\boldsymbol{t}_s) e^{\textrm{j} \omega_{i,0} t_0} + cc,
        
        where :math:`A_i(\boldsymbol{t}_s)` is an unknown complex amplitude.
        
        If the oscillator is subject to hard forcing (i.e. forcing appears at leading order), then the particular solution
        
        .. math::
            x_{i,0}^{\textrm{p}}(t_0, t_1) = B_i e^{\textrm{j} \omega t} + cc = B_i e^{\textrm{j} (\omega_{\textrm{MMS}} t_0 + \sigma t_1)} + cc
        
        is also taken into account. :math:`B_i` is a time-independent function of the forcing parameters.
        """
        
        # Information
        logger.info('Definition of leading order multiple scales solutions')
        
        # Initialisation
        xO0    = [] # leading order solutions
        sub_xO = [] # Substitutions from xij to its solution
        sub_B  = [] # Substitutions from the particular solution amplitude Bi to its expression
        
        # Compute the solutions
        for ix in range(self.ndof):
            
            # Homogeneous leading order solution 
            xO0_h_ix = (            self.coord.A[ix]*exp(I*self.omegas_O0[ix]*self.tS[0]) 
                        + conjugate(self.coord.A[ix]*exp(I*self.omegas_O0[ix]*self.tS[0])) )
            
            # Particular leading order solution - if the equation is not homogeneous (due to hard forcing)
            if not self.EqO[ix][0] == self.xO[ix][0].diff(self.tS[0],2) + (self.omegas_O0[ix])**2 * self.xO[ix][0]:
                hint="nth_linear_constant_coeff_undetermined_coefficients"
                
                # General solution, containing both homogeneous and particular solutions
                xO0_sol_general = ( dsolve(self.EqO_t0[ix][0], self.xO_t0[ix][0], hint=hint) ).rhs
                
                # Cancel the homogeneous solutions
                C      = list(xO0_sol_general.atoms(Symbol).difference(self.EqO[ix][0].atoms(Symbol)))
                sub_IC = [(Ci, 0) for Ci in C]
                xO0_p_ix = xO0_sol_general.subs(sub_IC).doit()
                
                # Get the real amplitude of the particular solution
                exp_keys = list(xO0_p_ix.atoms(exp))
                if exp_keys:
                    sub_B.append( (self.coord.B[ix], xO0_p_ix.coeff(exp_keys[0])) )
                else:
                    warnings.warn(f"Static hard forcing is currently not handled (oscillator {ix}).")
                
                # Rewrite the particular solution in terms of B for the sake of readability and computational efficiency
                xO0_p_ix = (          self.coord.B[ix]*exp(I*self.omega*self.t).subs([self.sub.sub_omega]).expand().subs(self.sub.sub_t).expand() + 
                            conjugate(self.coord.B[ix]*exp(I*self.omega*self.t).subs([self.sub.sub_omega]).expand().subs(self.sub.sub_t).expand()))
                    
            else:
                xO0_p_ix = sympify(0)
                
            # Total leading order solution
            xO0.append( xO0_h_ix + xO0_p_ix ) 
            sub_xO.append( ( self.xO[ix][0], xO0[ix] ) )
        
        # Store the solutions
        self.sol.xO = [[xO0_dof] for xO0_dof in xO0]
        self.sub.sub_xO = sub_xO
        self.sub.sub_B  = sub_B
        
