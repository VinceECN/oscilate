# -*- coding: utf-8 -*-
r"""
Method of Multiple Scales (MMS) applied to the oscillator form of the equations (second-order, real).

The coordinates are expanded as :math:`x_i = \sum_{n} \epsilon^{\lambda_0 + n} x_{i,n}(t_0, t_1, \dots)`, with
:math:`\lambda_0` the order of the leading term (`amplitude_scaling`), and the time derivatives are expanded with
the chain rule over the time scales. See :ref:`mms`.

The steps shared with the complex form are methods of :class:`~oscilate.MMS.mms.MultipleScalesSystem`; this module
gives the steps written with the unknowns :math:`x` (asymptotic series, system in :math:`t_0`, leading-order and
higher-order solutions, equations of the secular analysis), see the Notes of
:class:`~oscilate.MMS.mms.MultipleScalesSystem`.

Workflow of :meth:`~oscilate.MMS.mms.MultipleScalesSystem.apply_MMS`
--------------------------------------------------------------------
1. :meth:`~MultipleScalesOscillator.system_t0`: equations at each order, written with :math:`t_0` only.
2. :meth:`~MultipleScalesOscillator.sol_order_0`: leading-order solutions.
3. :meth:`~oscilate.MMS.mms.MultipleScalesSystem.secular_analysis`: secular conditions and higher-order solutions.
4. :meth:`~oscilate.MMS.mms.MultipleScalesSystem.apply_MMS_shared`: polar coordinates, modulation equations,
   reconstitution.
5. :meth:`~oscilate.MMS.mms.MultipleScalesSystem.sol_x_polar` and
   :meth:`~oscilate.MMS.mms.MultipleScalesSystem.sol_x_harmonics`: solution in polar form, and its harmonics.

Typical use::

    mms = MultipleScalesOscillator(dyn, eps, Ne, omega_ref, sub_scaling)
    mms.apply_MMS()
"""

#%% Imports
import logging
import warnings
from typing import TYPE_CHECKING

from sympy import Expr, Function, I, Symbol, conjugate, dsolve, exp, symbols, sympify

from .. import sympy_functions as sfun
from .mms import ForcingMMS, MultipleScalesSystem, chain_rule_d2fdt2, chain_rule_dfdt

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
    dynamical_system, eps, Ne, omega_ref, sub_scaling, ratio_omegaMMS, amplitude_scaling, ratio_omega_osc, detunings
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
             ratio_omegaMMS = 1, amplitude_scaling = 0, ratio_omega_osc = None, detunings = 0
             ):
        """
        Transform the dynamical system introducing asymptotic series of the oscillators' coordinates. 
        """

        # Initialise the parent class
        super().__init__(dynamical_system, eps, Ne, omega_ref, sub_scaling, ratio_omegaMMS=ratio_omegaMMS, amplitude_scaling=amplitude_scaling, ratio_omega_osc=ratio_omega_osc, detunings=detunings)
        
        # Information
        logger.info('   Oscillator form (2nd order differential equations)')

        # Coordinates
        self.coord = CoordMMSOscillator(self)
        self.polar_coordinates()
        
        # Asymptotic series of x
        self.xO, sub_xO_t, sub_x = self.asymptotic_series(dynamical_system, amplitude_scaling=self.amplitude_scaling)
        self.sub.sub_xO_t = sub_xO_t
        self.sub.sub_x    = sub_x

        # Forcing
        self.forcing = self.forcing_MMS(dynamical_system)
        
        # Compute the MMS equations
        self.compute_EqO(dynamical_system)
        
    # Hooks of the oscillator form, used by the methods of MultipleScalesSystem
    form            = "oscillator"   # form of the equations
    _SECULAR_FACTOR = 1              # factor of the secular terms

    def _sol_x_from_form(self):
        pass   # the MMS gives the solutions in x directly

    def asymptotic_series(self, dynamical_system, amplitude_scaling=0):
        r"""
        Define the asymptotic series on the oscillators' coordinates :math:`x_i`.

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
            and order :math:`n`.
        sub_xO_t : list of tuple
            Substitutions from the terms :math:`x_{i,n}(t)` and their first and second time derivatives to the
            terms :math:`x_{i,n}(\boldsymbol{t})` and their derivatives with respect to the time scales (chain
            rule).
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
        """
        
        # Initialisation
        xO         = [] # Terms x00, x01, ..., x10, x11, ... of the asymptotic series of the xi
        sub_xO_t   = [] # Substitutions from xO(t) to xO(*tS)
        x_expanded = [] # x in terms of xO(t)
        sub_x      = [] # Substitutions from x to xO(t)
        
        for ix in range(self.ndof):
            
            # Initialisations 
            xO.append([])        # A list that will contain the different expansion orders of the current x
            xO_t = []            # Temporary xO(t) -> depend on the physical time t
            x_expanded.append(0) # Initialise the current x to 0
            
            for io in range(self.Ne+1):
            
                # Define time-dependent asymptotic terms
                xO_t.append(Function(r'x_{{{},{}}}'.format(ix,io), real=True)(self.t))
                x_expanded[ix] += self.eps**(io+amplitude_scaling) * xO_t[io]
                
                # Define time scales-dependent asymptotic terms
                xO[ix].append(Function(xO_t[io].name, real=True)(*self.tS))
                
                # Substitutions from xO(t) and its time derivatives to xO(*tS) and its time scales derivatives
                sub_xO_t.extend( [(xO_t[io].diff(self.t,2), chain_rule_d2fdt2(xO[ix][io], self.tS, self.eps)),
                                  (xO_t[io].diff(self.t,1), chain_rule_dfdt  (xO[ix][io], self.tS, self.eps)), 
                                  (xO_t[io]               , xO[ix][io])] )
            
            # Substitutions from x to xO(t)
            sub_x.append((dynamical_system.x[ix], x_expanded[ix]))
        
        return xO, sub_xO_t, sub_x

    def system_t0(self):
        r"""
        Rewrite the system with the fast time scale as the only independent variable.

        Returns
        -------
        None
            Stores ``EqO_t0`` and ``xO_t0``.

        Notes
        -----
        This is a trick to use :func:`~sympy.solvers.ode.dsolve`, which only accepts functions of 1 variable, to solve higher order equations. 
        The higher order equations are rewritten in terms of temporary coordinates :math:`\tilde{x}_{i,j}(t_0)` in place of :math:`x_{i,j}(\boldsymbol{t})`, with :math:`i,j` denoting the oscillator number and :math:`\epsilon` order, respectively. 
        This is equivalent to temporary considering that :math:`\boldsymbol{A}(\boldsymbol{t}_s)` does not depend on the slow times, which is of no consequence as there are no slow time derivatives appearing in the higher order equations at this stage. 
        Indeed, they were either substituted using the complex modulation equations, or they disappeared when eliminating the secular terms. 
        """
        
        xO_t0  = [] # t0-dependent variables xij(t0). Higher time scales dependency is ignored.
        EqO_t0 = [] # Equations at each order with only t0 as an explicit variable. Leads to a harmonic oscillator at each order with a t0-periodic forcing coming from lower order solutions.
        
        for ix in range(self.ndof):
            xO_t0 .append([ Function(r'\tilde{x_'+'{{{},{}}}'.format(ix,io)+'}', real=True)(self.tS[0]) for io in range(0, 1+self.Ne) ]) 
            EqO_t0.append([ self.EqO[ix][0].subs(self.xO[ix][0], xO_t0[ix][0]).doit() ])
            
        self.EqO_t0 = EqO_t0
        self.xO_t0  = xO_t0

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
        
        # Substitutions from x(t0, t1, ...) to x(t0) at order io to use sy.dsolve() in the following
        sub_xO_t0 = [ (self.xO[ix][io], self.xO_t0[ix][io]) for ix in range(self.ndof) ]
        
        # Substitute the solutions at previous orders in the MMS equations and make it t0-dependent
        EqO_t0_sec = [ self.EqO[ix][io].subs(self.sub.sub_xO).subs(sub_xO_t0).doit() for ix in range(self.ndof) ] 
        
        # Substitute the low order DA to get rid of all A derivatives except the current one
        EqO_t0_sec = [ sfun.sub_deep(EqO_t0_sec[ix], sub_DA_sol[ix]) for ix in range(self.ndof) ]
        
        return EqO_t0_sec

    def sol_higher_order(self, io, ix):
        r"""
        Compute the higher order solutions :math:`x_{i,j}(\boldsymbol{t}_s),\; j>0`, from the equations
        ``EqO_t0`` written with the terms :math:`\tilde{x}_{i,j}(t_0)` (``xO_t0``) of :meth:`system_t0`.

        Parameters
        ----------
        io : int
            The order of :math:`\epsilon`.
        ix : int
            The dof number.

        Returns
        -------
        None
            Stores ``sol.xO`` and ``sub.sub_xO``.

        Notes
        -----
        The leading-order operator :math:`\textrm{D}_0^2 + \omega_i^2` is used to choose the hint of
        :func:`~sympy.solvers.ode.dsolve`.
        """
        
        # Hint for dsolve()
        if not self.EqO_t0[ix][io] == self.xO_t0[ix][io].diff(self.tS[0], 2) + self.omegas_O0[ix]**2 * self.xO_t0[ix][io]:
            hint="nth_linear_constant_coeff_undetermined_coefficients"
        else:
            hint="default"
        
        # General solution, containing both homogeneous and particular solutions
        xO_sol_general = ( dsolve(self.EqO_t0[ix][io], self.xO_t0[ix][io], hint=hint) ).rhs
        
        # Cancel the homogeneous solutions to prevent initial-conditions leakage to higher orders
        C      = list(xO_sol_general.atoms(Symbol).difference(self.EqO_t0[ix][-1].atoms(Symbol)))
        sub_IC = [(Ci, 0) for Ci in C]
        
        # Append the solution for dof ix at order io, and the substitution from x to it
        self.sol.xO[ix].append(xO_sol_general.subs(sub_IC).doit())
        self.sub.sub_xO.append( (self.xO[ix][io], self.sol.xO[ix][io]) )
