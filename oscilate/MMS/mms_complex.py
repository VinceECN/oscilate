# -*- coding: utf-8 -*-
r"""
Method of Multiple Scales (MMS) applied to the complex form of the equations (first-order, complex).

The complex coordinates :math:`z_i`, with :math:`x_i = z_i + \bar{z}_i`, are expanded as asymptotic series in
:math:`\epsilon`, and the first-order equations are solved order by order. The solutions are then transformed
back to the oscillator coordinates :math:`x_i`. As :math:`z_i` embeds :math:`x_i` and :math:`\dot{x}_i`, the
method differs from the oscillator form in how the higher-order solutions are accounted for: in the equation
of :math:`z_i`, only the terms in :math:`e^{+\textrm{j} \omega_{i,0} t_0}` are secular, so the higher-order
solutions can contribute to the oscillations of :math:`x_i` at :math:`\omega_{i,0}`, and their homogeneous
parts are set to zero, so that the amplitude :math:`A_i` captures all the oscillations of :math:`z_i` in
:math:`e^{+\textrm{j} \omega_{i,0} t_0}`. The results at higher orders therefore differ from those of the
oscillator form, and :math:`a_i` is the amplitude of :math:`z_i`, not of :math:`x_i`. See :ref:`mms_complex`.

The steps shared with the oscillator form are methods of :class:`~oscilate.MMS.mms.MultipleScalesSystem`; this
module gives the steps written with the unknowns :math:`z` (asymptotic series, system in :math:`t_0`, leading-order
and higher-order solutions, equations of the secular analysis) and the transformation of the solutions from
:math:`z` to :math:`x`, see the Notes of :class:`~oscilate.MMS.mms.MultipleScalesSystem`.

Workflow of :meth:`~oscilate.MMS.mms.MultipleScalesSystem.apply_MMS`
--------------------------------------------------------------------
1. :meth:`~MultipleScalesComplex.system_t0`: equations at each order, written with :math:`t_0` only.
2. :meth:`~MultipleScalesComplex.sol_order_0`: leading-order solutions.
3. :meth:`~oscilate.MMS.mms.MultipleScalesSystem.secular_analysis`: secular conditions and higher-order solutions.
4. :meth:`~oscilate.MMS.mms.MultipleScalesSystem.apply_MMS_shared`: polar coordinates, modulation equations,
   reconstitution.
5. :meth:`~MultipleScalesComplex.sol_xO`, :meth:`~MultipleScalesComplex.sol_z_complex`,
   :meth:`~MultipleScalesComplex.sol_z_polar`: solutions in :math:`x` and :math:`z`.
6. :meth:`~oscilate.MMS.mms.MultipleScalesSystem.sol_x_polar` and
   :meth:`~oscilate.MMS.mms.MultipleScalesSystem.sol_x_harmonics`: solution in polar form, and its harmonics.

Typical use::

    dyn.complex_form()
    mms = MultipleScalesComplex(dyn, eps, Ne, omega_ref, sub_scaling)
    mms.apply_MMS()
"""

#%% Imports
import logging
import warnings
from typing import TYPE_CHECKING

from sympy import Expr, Function, I, Symbol, dsolve, exp, sympify

from .. import sympy_functions as sfun
from .mms import ForcingMMS, MultipleScalesSystem, chain_rule_dfdt

logger = logging.getLogger(__name__)   # progress messages (see oscilate.messages)

#%% Coordinates container
class CoordMMSComplex:
    r"""
    Coordinates of the MMS in complex form.

    Parameters
    ----------
    mms : MultipleScalesSystem
        The multiple scales system (number of oscillators, time scales).

    Attributes
    ----------
    A : list of sympy.Function
        Complex amplitudes :math:`A_i` of the homogeneous leading-order solutions, functions of the slow times.
    B : list of list of sympy.Symbol
        Amplitudes :math:`B_{i,+}`, :math:`B_{i,-}` of the particular leading-order solutions (nonzero only for a
        hard forcing).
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
        B:     list[list[Symbol]]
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
            self.B.append( [Symbol(r'B_{{{},{}}}'.format(ix, pm), real=True) for pm in ["+","-"]] ) 


#%% Multiple scales complex class
class MultipleScalesComplex(MultipleScalesSystem):
    r"""
    The multiple scales system in complex form, i.e. 1st order complex differential equations.

    Parameters
    ----------
    dynamical_system, eps, Ne, omega_ref, sub_scaling, ratio_omegaMMS, amplitude_scaling, ratio_omega_osc, detunings
        See :class:`~oscilate.MMS.mms.MultipleScalesSystem`.

    Raises
    ------
    ValueError
        If the dynamical system is not written in complex form
        (:meth:`~oscilate.MMS.dyn_sys.DynamicalSystem.complex_form`).
    """

    # Class-level annotations for pyreverse
    if TYPE_CHECKING:
        coord   : CoordMMSComplex
        EqO     : list[list[Expr]]
        EqO_t0  : list[list[Expr]]
        forcing : ForcingMMS
        xO      : list[list[Function]]
        xO_t0   : list[list[Function]]
        zO      : list[list[Function]]
        zO_t0   : list[list[Function]]

    def __init__(self,
             dynamical_system, eps, Ne, omega_ref, sub_scaling,
             ratio_omegaMMS = 1, amplitude_scaling = 0, ratio_omega_osc = None, detunings = 0
             ):
        """
        Transform the dynamical system introducing asymptotic series of the oscillators' complex coordinates. 
        """

        # Initialise the parent class
        super().__init__(dynamical_system, eps, Ne, omega_ref, sub_scaling, ratio_omegaMMS=ratio_omegaMMS, amplitude_scaling=amplitude_scaling, ratio_omega_osc=ratio_omega_osc, detunings=detunings)
        
        # Information
        logger.info('   Complex form (1st order complex differential equations)')

        # Check that the dynamical system is in the appropriate form
        if not "complex" in dynamical_system.form:
            raise ValueError("The dynamical system is not written in complex form: call its method complex_form() "
                             "before the MMS.")
        
        # Coordinates
        self.coord = CoordMMSComplex(self)
        self.polar_coordinates()
        
        # Asymptotic series of z
        self.zO, sub_zO_t, sub_z = self.asymptotic_series(dynamical_system, amplitude_scaling=self.amplitude_scaling)
        self.sub.sub_zO_t = sub_zO_t
        self.sub.sub_z    = sub_z

        # Forcing
        self.forcing = self.forcing_MMS(dynamical_system)
        
        # Compute the MMS equations
        self.compute_EqO(dynamical_system)
        
    # Hooks of the complex form, used by the methods of MultipleScalesSystem
    form            = "complex"   # form of the equations
    _SECULAR_FACTOR = I           # factor of the secular terms (real/imag parts as in the oscillator form)

    def _sol_x_from_form(self):
        self.sol_xO()
        self.sol_z_complex()
        self.sol_z_polar()

    def asymptotic_series(self, dynamical_system, amplitude_scaling=0):
        r"""
        Define the asymptotic series on the oscillators' complex coordinates :math:`z_i`.

        Parameters
        ----------
        dynamical_system : DynamicalSystem
            The dynamical system, in complex form.
        amplitude_scaling : int, optional
            Order :math:`\lambda_0` of the leading term of the series.
            Default is 0.

        Returns
        -------
        zO : list of list of sympy.Function
            Terms :math:`z_{i,n}` of the series, functions of the time scales, for each oscillator :math:`i`
            and order :math:`n`.
        sub_zO_t : list of tuple
            Substitutions from the terms :math:`z_{i,n}(t)` and their first time derivatives to the terms
            :math:`z_{i,n}(\boldsymbol{t})` and their derivatives with respect to the time scales (chain rule).
        sub_z : list of tuple
            Substitutions from each :math:`z_i(t)` to its series of terms :math:`z_{i,n}(t)`.

        Notes
        -----
        The series expansion for oscillator :math:`i` (and for a leading order term :math:`\epsilon^0 = 1`) takes the form (see :ref:`mms_complex`)

        .. math::
            z_i(t) = z_{i,0}(t) + \epsilon z_{i,1}(t) + \epsilon^2 z_{i,2}(t) + \cdots + \epsilon^{N_e} z_{i,N_e}(t) + \mathcal{O}(\epsilon^{N_e+1}).

        On top of introducing the terms of the asymptotic series, this function prepares substitutions from

        1. dof :math:`z_i(t)` to temporary :math:`t`-dependent asymptotic terms :math:`z_{i,j}(t)`,

        2. Temporary :math:`z_{i,j}(t)` to the time scales-dependent terms :math:`z_{i,j}(\boldsymbol{t})`.

        The equations in complex form are of the first order: only the first time derivatives are substituted.
        """
        
        # Initialisation
        zO         = [] # Terms z00, z01, ..., z10, z11, ... of the asymptotic series of the zi
        sub_zO_t   = [] # Substitutions from zO(t) to zO(*tS)
        z_expanded = [] # z in terms of zO(t)
        sub_z      = [] # Substitutions from z to zO(t)
        
        for ix in range(self.ndof):
            
            # Initialisations 
            zO.append([])        # A list that will contain the different expansion orders of the current z
            zO_t = []            # Temporary zO(t) -> depend on the physical time t
            z_expanded.append(0) # Initialise the current z to 0
            
            for io in range(self.Ne+1):
            
                # Define time-dependent asymptotic terms
                zO_t.append(Function(r'z_{{{},{}}}'.format(ix,io), complex=True)(self.t))
                z_expanded[ix] += self.eps**(io+amplitude_scaling) * zO_t[io]
                
                # Define time scales-dependent asymptotic terms
                zO[ix].append(Function(zO_t[io].name, complex=True)(*self.tS))
                
                # Substitutions from zO(t) and its time derivative to zO(*tS) and its time scales derivatives
                sub_zO_t.extend( [(zO_t[io].diff(self.t,1), chain_rule_dfdt(zO[ix][io], self.tS, self.eps)), 
                                  (zO_t[io]               , zO[ix][io])] )
            
            # Substitutions from z to zO(t)
            sub_z.append((dynamical_system.z[ix], z_expanded[ix]))
        
        return zO, sub_zO_t, sub_z

    def system_t0(self):
        r"""
        Rewrite the system with the fast time scale as the only independent variable.

        Returns
        -------
        None
            Stores ``EqO_t0`` and ``zO_t0``.

        Notes
        -----
        This is a trick to use :func:`~sympy.solvers.ode.dsolve`, which only accepts functions of 1 variable, to solve higher order equations. 
        The higher order equations are rewritten in terms of temporary complex coordinates :math:`\tilde{z}_{i,j}(t_0)` in place of :math:`z_{i,j}(\boldsymbol{t})`, with :math:`i,j` denoting the oscillator number and :math:`\epsilon` order, respectively. 
        This is equivalent to temporary considering that :math:`\boldsymbol{A}(\boldsymbol{t}_s)` does not depend on the slow times, which is of no consequence as there are no slow time derivatives appearing in the higher order equations at this stage. 
        Indeed, they were either substituted using the complex modulation equations, or they disappeared when eliminating the secular terms. 
        """
        
        zO_t0  = [] # t0-dependent variables zij(t0). Higher time scales dependency is ignored.
        EqO_t0 = [] # Equations at each order with only t0 as an explicit variable.
        
        for ix in range(self.ndof):
            zO_t0 .append([ Function(r'\tilde{z_'+'{{{},{}}}'.format(ix,io)+'}', complex=True)(self.tS[0]) for io in range(0, 1+self.Ne) ]) 
            EqO_t0.append([ self.EqO[ix][0].subs(self.zO[ix][0], zO_t0[ix][0]).doit() ])
            
        self.EqO_t0 = EqO_t0
        self.zO_t0  = zO_t0

    def sol_order_0(self):
        r"""
        Compute the leading-order solutions for each oscillator. 

        Returns
        -------
        None
            Stores ``sol.zO``, ``sub.sub_zO`` and ``sub.sub_B``.

        Notes
        -----
        For oscillator :math:`i`, the homogeneous solution takes the general form
        
        .. math::
            z_{i,0}^{\textrm{h}}(\boldsymbol{t}) = A_i(\boldsymbol{t}_s) e^{\textrm{j} \omega_{i,0} t_0},
        
        where :math:`A_i(\boldsymbol{t}_s)` is an unknown complex amplitude.
        
        If the oscillator is subject to hard forcing (i.e. forcing appears at leading order), then the particular solution
        
        .. math::
            z_{i,0}^{\textrm{p}}(t_0, t_1) = B_{i,+} e^{\textrm{j} \omega t} + B_{i,-} e^{-\textrm{j} \omega t} = B_{i,+} e^{\textrm{j} (\omega_{\textrm{MMS}} t_0 + \sigma t_1)} + B_{i,-} e^{-\textrm{j} (\omega_{\textrm{MMS}} t_0 + \sigma t_1)}
        
        is also taken into account. :math:`B_{i, \pm}` are time-independent functions of the forcing parameters.
        """
        
        # Information
        logger.info('Definition of leading order multiple scales solutions')
        
        # Initialisation
        zO0    = [] # leading order solutions
        sub_zO = [] # Substitutions from zij to its solution
        sub_B  = [] # Substitutions from the particular solution amplitude Bi+/- to their expression
        
        # Compute the solutions
        for ix in range(self.ndof):
            
            # Homogeneous leading order solution 
            zO0_h_ix = self.coord.A[ix] * exp(I*self.omegas_O0[ix]*self.tS[0])
            
            # Particular leading order solution - if the equation is not homogeneous (due to hard forcing)
            if not self.EqO[ix][0] == self.zO[ix][0].diff(self.tS[0]) - I*self.omegas_O0[ix]*self.zO[ix][0]: 
                hint="default"
                
                # General solution, containing both homogeneous and particular solutions
                zO0_sol_general = ( dsolve(self.EqO_t0[ix][0], self.zO_t0[ix][0], hint=hint) ).rhs
                
                # Cancel the homogeneous solutions
                C      = list(zO0_sol_general.atoms(Symbol).difference(self.EqO[ix][0].atoms(Symbol)))
                sub_IC = [(Ci, 0) for Ci in C]
                zO0_p_ix = zO0_sol_general.subs(sub_IC).doit()
                
                # Get the real amplitude of the particular solution
                exp_keys = list(zO0_p_ix.atoms(exp))
                if exp_keys:
                    sub_B.append( (self.coord.B[ix][1], zO0_p_ix.coeff(exp_keys[0])) ) # exp(-I omega0 t0) solution
                    sub_B.append( (self.coord.B[ix][0], zO0_p_ix.coeff(exp_keys[1])) ) # exp(-I omega0 t0) solution
                else:
                    warnings.warn(f"Static hard forcing is currently not handled (oscillator {ix}).")
                
                # Rewrite the particular solution in terms of B for the sake of readability and computational efficiency
                zO0_p_ix = ( self.coord.B[ix][0] * exp(I*self.omega*self.t)  .subs([self.sub.sub_omega]).expand().subs(self.sub.sub_t).expand() + 
                             self.coord.B[ix][1] * exp(-I*self.omega*self.t) .subs([self.sub.sub_omega]).expand().subs(self.sub.sub_t).expand())
                    
            else:
                zO0_p_ix = sympify(0)
                
            # Total leading order solution
            zO0.append( zO0_h_ix + zO0_p_ix ) 
            sub_zO.append( ( self.zO[ix][0], zO0[ix] ) )
        
        # Store the solutions
        self.sol.zO = [[zO0_dof] for zO0_dof in zO0]
        self.sub.sub_zO = sub_zO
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
        
        # Substitutions from z(t0, t1, ...) to z(t0) at order io to use sy.dsolve() in the following
        sub_zO_t0 = [ (self.zO[ix][io], self.zO_t0[ix][io]) for ix in range(self.ndof) ]
        
        # Substitute the solutions at previous orders in the MMS equations and make it t0-dependent
        EqO_t0_sec = [ self.EqO[ix][io].subs(self.sub.sub_zO).subs(sub_zO_t0).doit() for ix in range(self.ndof) ] 
        
        # Substitute the low order DA to get rid of all A derivatives except the current one
        EqO_t0_sec = [ sfun.sub_deep(EqO_t0_sec[ix], sub_DA_sol[ix]) for ix in range(self.ndof) ]
        
        return EqO_t0_sec

    def sol_higher_order(self, io, ix):
        r"""
        Compute the higher order complex solutions :math:`z_{i,j}(\boldsymbol{t}_s),\; j>0`, from the equations
        ``EqO_t0`` written with the terms :math:`\tilde{z}_{i,j}(t_0)` (``zO_t0``) of :meth:`system_t0`.

        Parameters
        ----------
        io : int
            The order of :math:`\epsilon`.
        ix : int
            The dof number.

        Returns
        -------
        None
            Stores ``sol.zO`` and ``sub.sub_zO``.

        Notes
        -----
        The leading-order operator :math:`\textrm{D}_0 - \mathrm{j}\omega_i` is used to choose the hint of
        :func:`~sympy.solvers.ode.dsolve`.
        """
        
        # Hint for dsolve()
        if not self.EqO_t0[ix][io] == self.zO_t0[ix][io].diff(self.tS[0]) - I*self.omegas_O0[ix] * self.zO_t0[ix][io]:
            hint="nth_linear_constant_coeff_undetermined_coefficients"
        else:
            hint="default"
        
        # General solution, containing both homogeneous and particular solutions
        zO_sol_general = ( dsolve(self.EqO_t0[ix][io], self.zO_t0[ix][io], hint=hint) ).rhs
        
        # Cancel the homogeneous solutions to prevent initial-conditions leakage to higher orders
        C      = list(zO_sol_general.atoms(Symbol).difference(self.EqO_t0[ix][-1].atoms(Symbol)))
        sub_IC = [(Ci, 0) for Ci in C]
        
        # Append the solution for dof ix at order io, and the substitution from z to it
        self.sol.zO[ix].append(zO_sol_general.subs(sub_IC).doit())
        self.sub.sub_zO.append( (self.zO[ix][io], self.sol.zO[ix][io]) )

    def sol_xO(self):
        r"""
        Compute the x solutions at each order from the z ones.

        Returns
        -------
        None
            Stores ``sol.xO``.
        """

        self.sol.xO = []
        for ix in range(self.ndof):
            self.sol.xO.append([])
            for io in range(self.Ne+1):
                self.sol.xO[ix].append( self.sol.zO[ix][io] + self.sol.zO[ix][io].conjugate() )
    
    def sol_z_complex(self):
        r"""
        Compute the z solution from the zO solutions at each order.
        Keep it in terms of the complex coordinates A.

        Returns
        -------
        None
            Stores ``sol.z_complex``.
        """

        self.sol.z_complex = []
        for ix in range(self.ndof):
            z_ix = sum([self.eps**(io+self.amplitude_scaling) * self.sol.zO[ix][io] for io in range(self.Ne+1)])
            self.sol.z_complex.append( z_ix.collect(exp(I*self.omegas_O0[ix]*self.tS[0])) )

    def sol_z_polar(self):
        r"""
        Compute the z solution from the zO solutions at each order and introduce the polar coordinates

        Returns
        -------
        None
            Stores ``sol.z``.
        """

        # Prepare substitutions
        sub_t_back = [ (item[1], item[0]) for item in self.sub.sub_t]
        sub_sigma  = [ (self.eps*self.sigma, self.omega-self.omegaMMS)]

        # Compute the solutions in polar form
        self.sol.z = []
        for ix in range(self.ndof):
            z_ix = (sum([self.eps**(io+self.amplitude_scaling) * self.sol.zO[ix][io] for io in range(self.Ne+1)])
                    .subs(self.sub.sub_A).doit().expand()
                    .subs(self.sub.sub_phi).doit()
                    .subs(self.sub.sub_tS_to_t_func)
                    .subs(sub_t_back).subs(sub_sigma)
                    .simplify().expand() ) 
            self.sol.z.append( z_ix.collect(exp(I*self.omega*self.t)) )
