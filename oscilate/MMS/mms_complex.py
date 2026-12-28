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
module gives the leading-order solutions, the transformation of the solutions from :math:`z` to :math:`x`, and the
hooks of the complex form (see the Notes of :class:`~oscilate.MMS.mms.MultipleScalesSystem`).

Workflow of :meth:`~oscilate.MMS.mms.MultipleScalesSystem.apply_MMS`
--------------------------------------------------------------------
1. :meth:`~oscilate.MMS.mms.MultipleScalesSystem.system_t0`: equations at each order, written with :math:`t_0`
   only.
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

from .mms import ForcingMMS, MultipleScalesSystem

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
    dynamical_system, eps, Ne, omega_ref, sub_scaling, ratio_omegaMMS, eps_pow_0, ratio_omega_osc, detunings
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
             ratio_omegaMMS = 1, eps_pow_0 = 0, ratio_omega_osc = None, detunings = 0
             ):
        """
        Transform the dynamical system introducing asymptotic series of the oscillators' complex coordinates. 
        """

        # Initialise the parent class
        super().__init__(dynamical_system, eps, Ne, omega_ref, sub_scaling, ratio_omegaMMS=ratio_omegaMMS, eps_pow_0=eps_pow_0, ratio_omega_osc=ratio_omega_osc, detunings=detunings)
        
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
        self.zO, sub_zO_t, sub_z = self.asymptotic_series(dynamical_system, eps_pow_0=self.eps_pow_0)
        self.sub.sub_zO_t = sub_zO_t
        self.sub.sub_z    = sub_z

        # Forcing
        self.forcing = self.forcing_MMS(dynamical_system)
        
        # Compute the MMS equations
        self.compute_EqO(dynamical_system)
        
    # Hooks of the complex form, used by the methods of MultipleScalesSystem (unknowns u = z)
    _NAME             = "z"                # name of the unknowns
    _ASSUMPTION       = {"complex": True}  # assumption on the unknowns
    _DERIVATIVE_ORDER = 1                  # order of the time derivatives in the equations
    _SECULAR_FACTOR   = I                  # factor of the secular terms (real/imag parts as in the oscillator form)
    _HARMONICS        = True               # harmonics extracted by apply_MMS

    @property
    def _uO(self):
        return self.zO

    @property
    def _uO_t0(self):
        return self.zO_t0

    @_uO_t0.setter
    def _uO_t0(self, value):
        self.zO_t0 = value

    @property
    def _sol_uO(self):
        return self.sol.zO

    @property
    def _sub_u(self):
        return self.sub.sub_z

    @property
    def _sub_uO_t(self):
        return self.sub.sub_zO_t

    @property
    def _sub_uO(self):
        return self.sub.sub_zO

    def _variables(self, dynamical_system):
        return dynamical_system.z

    def _equations(self, dynamical_system):
        return dynamical_system.Eqz

    def _forcing_coeffs(self, dynamical_system):
        return dynamical_system.forcing.fFz

    def _operator_O0(self, u, ix):
        return u.diff(self.tS[0]) - I*self.omegas_O0[ix] * u

    def _sol_x_from_form(self):
        self.sol_xO()
        self.sol_z_complex()
        self.sol_z_polar()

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
            z_ix = sum([self.eps**(io+self.eps_pow_0) * self.sol.zO[ix][io] for io in range(self.Ne+1)])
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
            z_ix = (sum([self.eps**(io+self.eps_pow_0) * self.sol.zO[ix][io] for io in range(self.Ne+1)])
                    .subs(self.sub.sub_A).doit().expand()
                    .subs(self.sub.sub_phi).doit()
                    .subs(self.sub.sub_tS_to_t_func)
                    .subs(sub_t_back).subs(sub_sigma)
                    .simplify().expand() ) 
            self.sol.z.append( z_ix.collect(exp(I*self.omega*self.t)) )
