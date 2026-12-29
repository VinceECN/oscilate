# -*- coding: utf-8 -*-
r"""
Steady state of the modulation equations of the Method of Multiple Scales (MMS), and its stability.

At steady state, the amplitudes :math:`a_i` and the phases :math:`\beta_i` are constant, so the modulation
equations become the algebraic system

.. math::
    \begin{cases}
    \dot{a}_i & = 0, \\
    a_i \dot{\beta}_i & = 0.
    \end{cases}

In :class:`SteadyState`, the amplitudes and phases are symbols (``coord.a``, ``coord.beta``). See
:ref:`steady_state` and :ref:`stability`.

Results
-------
* Forced response (``sol_forced``): phase, detuning :math:`\sigma(a)`, amplitude :math:`a^2(\sigma)` when it can
  be solved, forcing amplitude :math:`F(a)`.
* Backbone curve (``sol_BBC``): free response without damping, frequency :math:`\omega(a)` and maximum
  displacement.
* Limit cycles (``sol_LC``): amplitude, frequency and maximum displacement of the free, self-sustained
  oscillations.
* Stability of the forced response (``sol_forced.stab``): Jacobian of the modulation equations in polar or
  Cartesian coordinates, eigenvalues, bifurcation curves and trace curves.

Typical use::

    ss = SteadyState(mms)
    ss.solve_forced(solve_dof=0)
    ss.solve_BBC(solve_dof=0, c=c)
    ss.stability_analysis_forced(coord="cartesian", eigenvalues=True, bifurcation_curves=True)
"""

#%% Imports
import logging
import warnings
from typing import TYPE_CHECKING, Union

from sympy import (Expr, Matrix, Rational, Symbol, cos, det, eye, pi, simplify, sin, solve, sqrt, srepr,
                   symbols, sympify, trace, zeros)
from sympy.simplify.fu import TR10

from .. import sympy_functions as sfun
from .mms import SolHarmonics, cartesian_to_polar

logger = logging.getLogger(__name__)   # progress messages (see oscilate.messages)

#%% Containers of the substitutions, forcing, coordinates, solutions and stability
class SubstitutionsSS:
    r"""
    Substitutions used in the steady state analysis.

    Parameters
    ----------
    mms : MultipleScalesSystem
        The multiple scales system.

    Attributes
    ----------
    sub_scaling_back, sub_B
        Those of `mms`.
    sub_SS : list of tuple
        Amplitudes and phases (functions of the slow times or of :math:`t`) to their steady-state symbols.
    sub_solve_forced, sub_solve_BBC, sub_solve_LC : list of tuple
        Substitutions used to solve for the forced response, the backbone curve and the limit cycles (zero
        amplitude of the other oscillators, solutions found).
    sub_solve_stab : list of tuple
        Substitutions of the forced response used in its stability analysis: ``sub_solve_forced`` and the
        solutions of the phase (and, in Cartesian coordinates, of the other coordinates and of the forcing).
    sub_phase : list of tuple
        :math:`\sin\beta` and :math:`\cos\beta` to their solutions.
    sub_free : list of tuple
        Forcing and damping set to zero, for the backbone curve.
    sub_cart, sub_polar : list of tuple
        Polar to Cartesian coordinates, and back.
    """

    # Class-level annotations for pyreverse
    if TYPE_CHECKING:
        sub_B               : list
        sub_SS              : list[tuple]
        sub_cart            : list[tuple[Expr]]
        sub_free            : list[tuple]
        sub_phase           : list[tuple[Expr]]
        sub_polar           : list[tuple[Expr]]
        sub_scaling_back    : list[tuple[Expr]]
        sub_solve_forced    : list[tuple[Expr]]
        sub_solve_BBC       : list[tuple[Expr]]
        sub_solve_LC        : list[tuple[Expr]]
        sub_solve_stab      : list[tuple[Expr]]
    
    def __init__(self, mms):
        
        self.sub_scaling_back = mms.sub.sub_scaling_back
        self.sub_B            = mms.sub.sub_B
        pass
        
    
class ForcingSS:
    r"""
    Forcing at steady state.

    Parameters
    ----------
    mms : MultipleScalesSystem
        The multiple scales system.

    Attributes
    ----------
    F : sympy.Symbol or 0
        Forcing amplitude :math:`F`.
    f_order : int
        Order of the forcing in :math:`\epsilon`.
    """

    # Class-level annotations for pyreverse
    if TYPE_CHECKING:
        F      : Symbol
        f_order: int
    
    def __init__(self, mms):
        self.F            = mms.forcing.F
        self.f_order      = mms.forcing.f_order
        
class CoordSS:
    r"""
    Coordinates at steady state.

    Attributes
    ----------
    a, beta : list of sympy.Symbol
        Amplitudes :math:`a_i` and autonomous phases :math:`\beta_i` (symbols).
    p, q : list of sympy.Symbol
        Cartesian coordinates, see :meth:`SteadyState.cartesian_coordinates`.
    """
    # Class-level annotations for pyreverse
    if TYPE_CHECKING:
        a   : list[Symbol]
        beta: list[Symbol]
        p   : list[Symbol]
        q   : list[Symbol]
    
    def __init__(self):
        pass

class SolSS:
    r"""
    Solutions and modulation equations at steady state.

    Parameters
    ----------
    ss : SteadyState
        The steady state (substitutions, number of oscillators).
    mms : MultipleScalesSystem
        The multiple scales system.

    Attributes
    ----------
    xO : list of list of sympy.Expr
        Solutions at each order, in polar form, at steady state (None for the orders not rewritten in polar
        form, see :meth:`~oscilate.MMS.mms.MultipleScalesSystem.sol_x_polar`).
    x : list of sympy.Expr
        Solutions, in polar form, at steady state (sum of the orders rewritten in polar form).
    x_harmonics : list of SolHarmonics
        Harmonics of the solutions.
    orders_polar : list of int
        Orders rewritten in polar form.
    fa, fbeta : list of sympy.Expr
        Modulation equations at steady state, and ``faO``, ``fbetaO`` at each order.
    fp, fq : list of sympy.Expr
        Modulation equations in Cartesian coordinates, see :meth:`SteadyState.modulation_equations_cartesian`.
    """

    # Class-level annotations for pyreverse       
    if TYPE_CHECKING:
        fa          : list[Expr]
        faO         : list[list[Expr]]
        fbeta       : list[Expr]
        fbetaO      : list[list[Expr]]
        fp          : list[Expr]
        fq          : list[Expr]
        orders_polar: list[int]
        x           : list[Expr]
        x_harmonics : list[SolHarmonics] 
        xO          : list[list[Expr]]
    
    def __init__(self, ss, mms):
        
        self.xO = []
        self.x  = []
        self.x_harmonics = []
        self.orders_polar = mms.sol.orders_polar

        for ix in range(ss.ndof):
            self.xO.append( [xio.subs(ss.sub.sub_SS) if xio is not None else None for xio in mms.sol.xO_polar[ix]] )
            self.x.append( mms.sol.x[ix].subs(ss.sub.sub_SS) )
            self.x_harmonics.append( SolHarmonics(self.x[-1], mms.omega, mms.t) )

class SolForced:
    r"""
    Forced response of one oscillator, the others having a zero amplitude.

    Attributes
    ----------
    solve_dof : int or None
        The oscillator solved for.
    fa, fbeta : sympy.Expr
        Modulation equations of that oscillator.
    sin_phase, cos_phase : tuple of sympy.Expr
        :math:`\sin\beta` and :math:`\cos\beta`, and their solutions.
    sigma : list of sympy.Expr
        Solutions :math:`\sigma(a)` (frequency response).
    a2 : list of sympy.Expr or None
        Solutions :math:`a^2(\sigma)`, None when they could not be found.
    F : sympy.Expr or None
        Forcing amplitude :math:`F(a)` (amplitude response).
    stab : Stability
        Stability analysis, see :meth:`SteadyState.stability_analysis_forced`.
    """

    # Class-level annotations for pyreverse    
    if TYPE_CHECKING:   
        a2          : Union[list[Expr], None]
        F           : Union[Expr, None]
        fa          : Expr
        fbeta       : Expr
        cos_phase   : tuple[Expr]
        sigma       : list[Expr]
        sin_phase   : tuple[Expr]
        solve_dof   : Union[int, None]
        stab        : Stability
    
    def __init__(self):
        pass

class SolBBC:
    r"""
    Backbone curve (BBC) of one oscillator, the others having a zero amplitude.

    Parameters
    ----------
    ss : SteadyState
        The steady state (substitutions, number of oscillators).
    mms : MultipleScalesSystem
        The multiple scales system.

    Attributes
    ----------
    solve_dof : int or None
        The oscillator solved for.
    beta : sympy.Expr
        Phase on the backbone curve.
    sigma, omega : sympy.Expr
        Detuning and frequency as functions of the amplitude.
    xO, x : list of sympy.Expr, sympy.Expr
        Solution at each order, and solution, on the backbone curve.
    x_harmonics : SolHarmonics
        Harmonics of the solution.
    xmax : sympy.Expr
        Maximum displacement.
    orders_polar : list of int
        Orders rewritten in polar form.
    """

    # Class-level annotations for pyreverse   
    if TYPE_CHECKING:   
        beta        : Expr
        omega       : Expr
        orders_polar: list[int]
        sigma       : Expr
        solve_dof   : Union[int, None]
        x           : Expr
        x_harmonics : SolHarmonics
        xmax        : Expr
        xO          : list[Expr]

    def __init__(self, ss, mms):
        
        self.orders_polar = mms.sol.orders_polar
            

class SolLC:
    r"""
    Limit cycle (LC) of one oscillator, the others having a zero amplitude.

    Parameters
    ----------
    ss : SteadyState
        The steady state (substitutions, number of oscillators).
    mms : MultipleScalesSystem
        The multiple scales system.

    Attributes
    ----------
    solve_dof : int or None
        The oscillator solved for.
    a, beta : sympy.Expr
        Amplitude and phase of the limit cycle.
    sigma, omega : sympy.Expr
        Detuning and frequency of the limit cycle.
    xO, x : list of sympy.Expr, sympy.Expr
        Solution at each order, and solution, on the limit cycle.
    x_harmonics : SolHarmonics
        Harmonics of the solution.
    xmax : sympy.Expr
        Maximum displacement.
    orders_polar : list of int
        Orders rewritten in polar form.
    """

    # Class-level annotations for pyreverse       
    if TYPE_CHECKING:   
        a           : Expr
        beta        : Expr
        omega       : Expr
        orders_polar: list[int]
        sigma       : Expr
        solve_dof   : Union[int, None]
        x           : Expr
        x_harmonics : SolHarmonics
        xmax        : Expr
        xO          : list[Expr]

    def __init__(self, ss, mms):
        
        self.orders_polar = mms.sol.orders_polar

class Stability:
    r"""
    Stability analysis of the forced response, see :meth:`SteadyState.stability_analysis_forced`.

    Attributes
    ----------
    analysis_coord : str
        Coordinates of the analysis, ``"polar"`` or ``"cartesian"``.
    Jsol, tr_Jsol, det_Jsol : sympy.Matrix, sympy.Expr, sympy.Expr
        Jacobian of the modulation equations on the solution, its trace and its determinant (rewritten in polar
        coordinates after a Cartesian analysis, if asked).
    Jsolc, tr_Jsolc, det_Jsolc : sympy.Matrix, sympy.Expr, sympy.Expr
        The same in Cartesian coordinates (Cartesian analysis only).
    eigvals : list of sympy.Expr
        Eigenvalues of the Jacobian.
    bif_a, bif_sigma : list of sympy.Expr
        Bifurcation curves (zeros of the determinant), in terms of :math:`a` and of :math:`\sigma`.
    tr_a, tr_sigma : list of sympy.Expr
        Trace curves (zeros of the trace), in terms of :math:`a` and of :math:`\sigma`.
    blocks, blocks_det, blocks_tr, blocks_eigvals : list
        Diagonal blocks of the Jacobian, and their determinants, traces and eigenvalues (analysis by blocks).
    blocks_bif_a, blocks_bif_sig, blocks_tr_a, blocks_tr_sig : list of list of sympy.Expr
        Bifurcation and trace curves of each block.
    """

    # Class-level annotations for pyreverse      
    if TYPE_CHECKING:   
        Jsol            : Matrix
        Jsolc           : Matrix
        analysis_coord  : str
        bif_a           : list[Expr]
        bif_sigma       : list[Expr]
        blocks          : list[Matrix]
        blocks_bif_a    : list[list[Expr]]
        blocks_bif_sig  : list[list[Expr]]
        blocks_det      : list[Expr]
        blocks_eigvals  : list[list[Expr]]
        blocks_tr       : list[Expr]
        blocks_tr_a     : list[list[Expr]]
        blocks_tr_sig   : list[list[Expr]]
        det_Jsol        : Expr
        det_Jsolc       : Expr
        eigvals         : list[Expr]
        tr_Jsol         : Expr
        tr_Jsolc        : Expr
        tr_a            : list[Expr]
        tr_sigma        : list[Expr]
        
    def __init__(self):
        pass  


#%% Steady state class
class SteadyState:
    r"""
    Steady state analysis of the multiple scales system.
    See :ref:`steady_state` for a detailed description of the dynamical system.

    Parameters
    ----------
    mms : MultipleScalesSystem
        The multiple scales system.
    """

    # Class-level annotations for pyreverse
    if TYPE_CHECKING:   
        coord:           CoordSS
        eps:             Symbol
        forcing:         ForcingSS
        ndof:            int
        omega:           Symbol
        omegaMMS:        Expr
        omega_ref:       Symbol
        ratio_omegaMMS:  Union[int, Rational]
        ratio_omega_osc: list[Union[int, Rational]]
        sigma:           Symbol
        sol_forced:      SolForced
        sol_BBC:         SolBBC
        sol_LC:          SolLC
        sub:             SubstitutionsSS
        t:               Symbol
        
    def __init__(self, mms):
        """
        Evaluate the MMS quantities at steady state. 
        """
        
        # Information
        logger.info('Initialisation of the steady state analysis')
        
        # Small parameter
        self.eps = mms.eps
        
        # MMS frequencies of interest
        self.omega_ref      = mms.omega_ref
        self.ratio_omegaMMS = mms.ratio_omegaMMS
        self.sigma          = mms.sigma
        self.omega          = mms.omega
        self.omegaMMS       = mms.omegaMMS

        # Time
        self.t = mms.t
        
        # Oscillators' internal resonances relations
        self.ratio_omega_osc = mms.ratio_omega_osc
        
        # Number of dof
        self.ndof = mms.ndof
        
        # Substitutions (initialisation)
        self.sub = SubstitutionsSS(mms)
    
        # Forcing
        self.forcing = ForcingSS(mms)
        
        # Coordinates
        self.coord = CoordSS()
        self.polar_coordinates_SS(mms)
        
        # Solutions
        self.sol        = SolSS(self, mms)
        self.sol_forced = SolForced()
        self.sol_BBC    = SolBBC(self, mms)
        self.sol_LC     = SolLC(self, mms)
                
        # Evolution equations at steady state
        self.modulation_equations_SS(mms)
        
    
    def polar_coordinates_SS(self, mms):
        """
        Introduce time-independent amplitudes and phases (polar coordinates).

        Parameters
        ----------
        mms : MultipleScalesSystem
            The multiple scales system.

        Returns
        -------
        None
            Stores ``coord.a``, ``coord.beta`` and ``sub.sub_SS``.
        """
        
        a, beta, sub_SS = [], [], []
        for ix in range(self.ndof):
            a   .append( symbols(r'a_{}'.format(ix),positive=True))
            beta.append( symbols(r'\beta_{}'.format(ix),real=True) )
            sub_SS .extend( [(mms.coord.a[ix]  , a[ix]), (mms.coord.beta[ix], beta[ix]),
                             (mms.coord.at[ix] , a[ix]), (mms.coord.betat[ix], beta[ix])] )
    
        self.coord.a    = a
        self.coord.beta = beta
        self.sub.sub_SS = sub_SS
        
    def modulation_equations_SS(self, mms):
        """
        Evaluate the modulation equations at steady state (polar system).

        Parameters
        ----------
        mms : MultipleScalesSystem
            The multiple scales system.

        Returns
        -------
        None
            Stores ``sol.fa``, ``sol.fbeta``, ``sol.faO`` and ``sol.fbetaO``.
        """
        
        fa, fbeta, faO, fbetaO = [], [], [], []
        for ix in range(self.ndof):
            fa    .append( mms.sol.fa[ix]   .subs(self.sub.sub_SS).doit().expand() .collect([cos(self.coord.beta[ix]), sin(self.coord.beta[ix])]) )
            fbeta .append( mms.sol.fbeta[ix].subs(self.sub.sub_SS).doit().expand() .collect([cos(self.coord.beta[ix]), sin(self.coord.beta[ix])]) )
        
            faO    .append( [mms.sol.faO[ix][io]   .subs(self.sub.sub_SS).doit().expand() .collect([cos(self.coord.beta[ix]), sin(self.coord.beta[ix])]) for io in range(mms.Ne+1)] )
            fbetaO .append( [mms.sol.fbetaO[ix][io].subs(self.sub.sub_SS).doit().expand() .collect([cos(self.coord.beta[ix]), sin(self.coord.beta[ix])]) for io in range(mms.Ne+1)] )
        
        self.sol.fa     = fa
        self.sol.fbeta  = fbeta
        self.sol.faO    = faO
        self.sol.fbetaO = fbetaO
        
        # Check if the modulation equations are autonomous
        if 't_1' in srepr(fa) or 't_1' in srepr(fbeta):
            warnings.warn("The modulation equations do not form an autonomous system (they depend on t_1).")

    def substitution_solve_dof(self, solve_dof):
        r"""
        Set every oscillator amplitude to 0 except the one to solve for.

        Parameters
        ----------
        solve_dof : int
            The oscillator solved for.

        Returns
        -------
        sub_solve : list of tuple
            Substitutions :math:`a_j \to 0` for :math:`j \neq` `solve_dof`.

        Notes
        -----
        If one wants to solve for :math:`a_i`, then the system is evaluated for :math:`a_j=0, \; \forall j \neq i`.
        """
        sub_solve = []
        for ix in range(self.ndof):
            if ix != solve_dof:
                sub_solve.append( (self.coord.a[ix], 0) )
                
        return sub_solve    

    def solve_forced(self, solve_dof=None):
        r"""
        Solve the forced response of an oscillator.

        Parameters
        ----------
        solve_dof : None or int, optional
            The oscillator to solve for. 
            If `None`, no oscillator is solved for.
            Default is `None`.
        
        Returns
        -------
        None
            Stores a new ``sol_forced`` (replacing a previous forced response, with its stability analysis),
            with ``sol_forced.solve_dof``, and ``sub.sub_solve_forced``, and the results of :meth:`solve_phase`, :meth:`solve_sigma`, :meth:`solve_a` and :meth:`solve_F`.

        Raises
        ------
        ValueError
            If the oscillator `solve_dof` is not forced.

        Notes
        -----
        Find the steady state solution for a given oscillator with the other oscillators' amplitude set to 0.

        To do so, one must choose an oscillator to chose for, say oscillator :math:`i`. Then, the following methods are called: 
        
        #. :meth:`~oscilate.MMS.steady_state.SteadyState.substitution_solve_dof`: Set the other oscillators' amplitude to 0, i.e. :math:`a_j = 0 \; \forall j \neq i`.

        #. :meth:`~oscilate.MMS.steady_state.SteadyState.solve_phase`: express the oscillator's phase :math:`\beta_i` as a function of its amplitude :math:`a_i`. 

        #. :meth:`~oscilate.MMS.steady_state.SteadyState.solve_sigma`: find the expression of :math:`\sigma(a_i)`.

        #. :meth:`~oscilate.MMS.steady_state.SteadyState.solve_a`: find the expression of :math:`a_i (\sigma, F)`.
                
        #. :meth:`~oscilate.MMS.steady_state.SteadyState.solve_F`: find the expression of :math:`F(a_i)`.

        """
        
        # Conditions for not solving the forced response
        if solve_dof==None or self.forcing.F==0:
            return
        
        # Information
        logger.info('Computing the forced response for oscillator {}'.format(solve_dof))
        
        # Store the oscillator that is solved for, in a new forced response (replacing a previous one)
        self.sol_forced = SolForced()
        self.sol_forced.solve_dof = solve_dof
        
        # Set the other oscillator's amplitudes to zero
        self.sub.sub_solve_forced = self.substitution_solve_dof(solve_dof)
        
        # Phase response (stop if no analytical solution was found)
        self.solve_phase()
        if not "sin_phase" in self.sol_forced.__dict__.keys():
            return
        
        # Frequency (detuning) response
        self.solve_sigma()
        
        # Frequency response (in terms of oscillator's amplitude)
        self.solve_a()
        
        # Amplitude (forcing) respose
        self.solve_F()
                
    def solve_phase(self):
        r"""
        Find solutions for the oscillator's phase :math:`\beta_i`. 
        The solutions actually returned are :math:`\sin(\beta_i)` and :math:`\cos(\beta_i)`.

        Returns
        -------
        None
            Stores ``sol_forced.fa``, ``sol_forced.fbeta``, ``sol_forced.sin_phase``, ``sol_forced.cos_phase``
            and ``sub.sub_phase``.

        Raises
        ------
        ValueError
            If the oscillator is not forced.

        Notes
        -----
        At steady state, one modulation equation is linear in :math:`\sin(\beta_i)` and the other in
        :math:`\cos(\beta_i)` (in either order), which gives each of them as a function of :math:`a_i`.
        Otherwise no analytical solution is implemented, and a warning is issued.
        """
        
        # Evaluate the modulation equations for a single oscillator responding
        fa_dof    = self.sol.fa[self.sol_forced.solve_dof]   .expand().subs(self.sub.sub_solve_forced)
        fbeta_dof = self.sol.fbeta[self.sol_forced.solve_dof].expand().subs(self.sub.sub_solve_forced)
        
        # Collect sin and cos terms of the phase in the modulation equations
        collect_sin_cos = self._phase_terms(fa_dof, fbeta_dof)
        dic_fa    = fa_dof   .collect(collect_sin_cos, evaluate=False)
        dic_fbeta = fbeta_dof.collect(collect_sin_cos, evaluate=False)
    
        # Check the possibility to solve using standard procedure (quadratic sum) -> enforce the presence of 3 keys : {1, sin(phase), cos(phase)}
        if ( (len(list(list(dic_fa.keys()) + list(dic_fbeta.keys()))) > 4) or # cos and sin terms both appear in the same expression 
             (collect_sin_cos[0].args != collect_sin_cos[1].args) ): # Too many phases involved
            warnings.warn(f"No analytical solution implemented for the phase of oscillator "
                          f"{self.sol_forced.solve_dof}: the forced response is not computed.")
            return
    
        # Compute the expression of sin/cos as a function of the amplitude
        logger.info('   Computing the phase response')
        
        sin_term, cos_term = collect_sin_cos[0], collect_sin_cos[1]
        if sin_term in dic_fa:   # sin in fa, cos in fbeta
            dic_sin, dic_cos = dic_fa, dic_fbeta
        elif cos_term in dic_fa: # cos in fa, sin in fbeta
            dic_sin, dic_cos = dic_fbeta, dic_fa
        else:
            raise ValueError(f"Oscillator {self.sol_forced.solve_dof} is not forced: there is no forced response "
                             f"to compute for it.")
        sin_phase = _solve_linear(dic_sin, sin_term)
        cos_phase = _solve_linear(dic_cos, cos_term)
    
        # Store the solutions
        self.sol_forced.fa    = fa_dof
        self.sol_forced.fbeta = fbeta_dof
        self.sol_forced.sin_phase = (sin_term, sin_phase)
        self.sol_forced.cos_phase = (cos_term, cos_phase)
        self.sub.sub_phase        = [self.sol_forced.sin_phase, self.sol_forced.cos_phase]

    def _phase_terms(self, fa_dof, fbeta_dof):
        r"""
        Find the sines and cosines of the phase :math:`\beta_i` in the modulation equations.

        Parameters
        ----------
        fa_dof : sympy.Expr
            Modulation equation of the amplitude :math:`a_i`, the other amplitudes being 0.
        fbeta_dof : sympy.Expr
            Modulation equation of the phase :math:`\beta_i`, the other amplitudes being 0.

        Returns
        -------
        collect_sin_cos : list of sympy.Expr
            The sines and cosines depending on :math:`\beta_i`, sines first.

        Raises
        ------
        ValueError
            If there is none: the oscillator is not forced.
        """
        
        collect_sin_cos = list(fa_dof.atoms(cos, sin)) + list(fbeta_dof.atoms(cos, sin))
        collect_sin_cos = [item for item in collect_sin_cos if item.has(self.coord.beta[self.sol_forced.solve_dof])]
        if not collect_sin_cos:   # no forcing term, so no phase in the modulation equations
            raise ValueError(f"Oscillator {self.sol_forced.solve_dof} is not forced: there is no forced response "
                             f"to compute for it.")
        
        # Sines first, cosines then
        return sorted(collect_sin_cos, key=lambda expr: {sin: 0, cos: 1}.get(expr.func, 2))
    
    def solve_sigma(self):
        r"""
        Solve the forced response in terms of the detuning :math:`\sigma`. 
        Returns :math:`\sigma(a_i)`.
        It is recalled that :math:`\omega = \omega_{\textrm{MMS}} + \epsilon \sigma`. 

        Returns
        -------
        None
            Stores ``sol_forced.Eq_sig`` and ``sol_forced.sigma``.
        """
        
        sin_phase = self.sol_forced.sin_phase[1]
        cos_phase = self.sol_forced.cos_phase[1]
        
        # Equation on sigma
        Eq_sig = (sin_phase**2).expand() + (cos_phase**2).expand() - 1
    
        # Solve
        if sfun.check_solvability(Eq_sig, self.sigma):
            logger.info('   Computing the frequency response')
            sol_sigma = sfun.solve_poly2(Eq_sig, self.sigma)
            sol_sigma = [sol_sigma_i.simplify() for sol_sigma_i in sol_sigma]
        else:
            warnings.warn("The frequency response is not computed: the equation in sigma is not of degree 2.")
            sol_sigma = None
        
        # Store the solution
        self.sol_forced.Eq_sig = Eq_sig
        self.sol_forced.sigma  = sol_sigma
    
    def solve_a(self):
        r"""
        Solve the forced response in terms of the oscillator's amplitude.
        For readability, the output actually returned is :math:`a_i^2(\sigma, F)`. 
        The equation is solved if it is a polynomial of degree 2 in :math:`a_i^2` (as for the Duffing
        oscillator) or of degree 1 (as for the linear oscillator).

        Returns
        -------
        None
            Stores ``sol_forced.Eq_a`` and ``sol_forced.a2``.
        """
        
        sin_phase = self.sol_forced.sin_phase[1]
        cos_phase = self.sol_forced.cos_phase[1]
        a         = self.coord.a[self.sol_forced.solve_dof]
        
        # Equation on a
        Eq_a = (sin_phase**2).expand() + (cos_phase**2).expand() - 1
        keys = Eq_a.expand().collect(a, evaluate=False)
        min_power = min(list(keys), key=lambda expr: sfun.get_exponent(expr, a))
        Eq_a = (Eq_a/min_power).expand()
        
        # Solve
        coeffs_a = Eq_a.collect(a, evaluate=False)
        if set(coeffs_a.keys()) in [set([1, a**4]), set([1, a**2, a**4])]:
            logger.info("   Computing the response with respect to the oscillator's amplitude")
            sol_a2 = sfun.solve_poly2(Eq_a, a**2)
            sol_a2 = [sol_a2_i.simplify() for sol_a2_i in sol_a2]
        elif set(coeffs_a.keys()) == set([1, a**2]):   # linear in a^2 (e.g. linear oscillator)
            logger.info("   Computing the response with respect to the oscillator's amplitude")
            sol_a2 = [_solve_linear(coeffs_a, a**2)]
        else:
            logger.info("   Not computing the response with respect to the oscillator's amplitude: the equation "
                        "to solve is not of degree 2")
            sol_a2 = None
        
        # Store the solutions
        self.sol_forced.Eq_a = Eq_a
        self.sol_forced.a2   = sol_a2
    
    def solve_F(self):
        r"""
        Solve the forced response in terms of the forcing amplitude :math:`F`. Returns :math:`F(a_i)`

        Returns
        -------
        None
            Stores ``sol_forced.Eq_F`` and ``sol_forced.F``.
        """
        
        sin_phase = self.sol_forced.sin_phase[1]
        cos_phase = self.sol_forced.cos_phase[1]
        F         = self.forcing.F
        
        # Equation on F
        Eq_F   = (((sin_phase*F).simplify()**2).expand() 
               + ( (cos_phase*F).simplify()**2).expand() 
               -    F**2).subs(self.sub.sub_B)
        keys = Eq_F.expand().collect(F, evaluate=False)
        min_power = min(list(keys), key=lambda expr: sfun.get_exponent(expr, F))
        Eq_F = (Eq_F/min_power).expand()
        
        # Solve
        if set(Eq_F.collect(F, evaluate=False).keys()) in [set([1, F**2]), set([1, F, F**2])]:
            logger.info('   Computing the response with respect to the forcing amplitude - 2nd order polynomial in F')
            sol_F = abs(sfun.solve_poly2(Eq_F, F)[1])
        elif set(Eq_F.collect(F, evaluate=False).keys()) == set([1, F**2, F**4]):
            logger.info('   Computing the response with respect to the forcing amplitude - 2nd order polynomial in F**2')
            sol_F = [sqrt(abs(F2)) for F2 in sfun.solve_poly2(Eq_F, F**2)]
        else:
            logger.info("   Not computing the response with respect to the forcing amplitude: the equation to "
                        "solve is not of degree 2")
            sol_F = None

        # Store the solutions
        self.sol_forced.Eq_F = Eq_F
        self.sol_forced.F    = sol_F    
    
    def solve_BBC(self, c=None, solve_dof=None):
        r"""
        Find the backbone curve (BBC) of a given oscillator with the other oscillators' amplitude set to 0.
        
        Parameters
        ----------
        c : list or None, optional
            Damping terms. They will be set to 0 to compute the backbone curve.
            Note that these are the scaled damping terms.
            Default is `None`, i.e. no damping term.
        solve_dof : None or int, optional
            The oscillator number to solve for. 
            If `None`, no oscillator is solved for.
            Default is `None`.

        Returns
        -------
        None
            Stores ``sol_BBC.solve_dof``, ``sub.sub_solve_BBC``, ``sol_BBC.beta``, ``sol_BBC.sigma``,
            ``sol_BBC.omega``, ``sub.sub_free``, ``sol_BBC.Eq_sig`` and ``sol_BBC.x_harmonics``, and the
            results of :meth:`solve_BBC_x` and :meth:`solve_BBC_xmax`.

        Notes
        -----
        The backbone curve describes the frequency of free oscillations as a function of the oscillator's amplitude.
        In the presence of small damping (as in the case in the MMS) the frequency of free oscillations is close from the resonance frequency. 
        The backbone curve can therefore be interpreted as the *backbone* of the forced response. 

        The backbone curve of oscillator :math:`i` typically takes the form

        .. math::
            \omega_{\textrm{BBC}}^{(i)} = k\omega_{i} + f_{\textrm{BBC}}^{(i)} (a_i),

        where :math:`k=1,\; k<1,\; k>1` are associated to direct, superharmonic and subharmonic responses, respectively. 
        """
        
        if solve_dof==None:
            return
        
        # Information
        logger.info('Computing the backbone curve for oscillator {}'.format(solve_dof))
        
        # Store the oscillator that is solved for
        self.sol_BBC.solve_dof = solve_dof

        # Set every oscillator amplitude to 0 except the one to solve for, and the phase to its solution
        self.sol_BBC.beta = self.ratio_omega_osc[solve_dof] / self.ratio_omegaMMS * pi/2
        sub_solve = self.substitution_solve_dof(solve_dof) + [(self.coord.beta[solve_dof], self.sol_BBC.beta)]
        
        # Substitutions for the free response
        if c is None:
            c = []
        elif not isinstance(c, list):
            c = [c]
        sub_free = [(self.forcing.F,0), *[(ci, 0) for ci in c]]
            
        # Compute the BBC equation
        Eq_BBC, self.sub.sub_solve_BBC = self.BBC_equation(sub_solve, sub_free)

        # Compute the backbone curve
        self.sol_BBC.sigma = solve(Eq_BBC, self.sigma)[0].expand().collect(self.coord.a[solve_dof])
        self.sol_BBC.omega = self.omegaMMS + self.eps*self.sol_BBC.sigma
        
        # Store additional information
        self.sub.sub_free = sub_free
        self.sol_BBC.Eq_sig = Eq_BBC

        # Oscillator's motion
        self.solve_BBC_x()

        # Oscillator's harmonics
        self.sol_BBC.x_harmonics = SolHarmonics(self.sol_BBC.x, self.omega, self.t)
        
        # Oscillator's peak amplitude
        self.solve_BBC_xmax()

    def solve_BBC_x(self):
        """
        Compute the displacement :math:`x` on the backbone curve (the amplitudes of the other oscillators being 0).

        Returns
        -------
        None
            Stores ``sol_BBC.xO`` and ``sol_BBC.x``.
        """
        solve_dof = self.sol_BBC.solve_dof
        harmonics = self.sol.x_harmonics[solve_dof].harmonics
        collect_h = [sin(h*self.omega*self.t) for h in harmonics] + [cos(h*self.omega*self.t) for h in harmonics]
        sub_solve  = self.substitution_solve_dof(solve_dof) + [(self.coord.beta[solve_dof], self.sol_BBC.beta)]   # other amplitudes 0

        self.sol_BBC.xO = [xio.subs(self.sub.sub_B).subs(sub_solve).subs(self.sub.sub_free).simplify() if xio is not None else None
                           for xio in self.sol.xO[solve_dof]] 
        self.sol_BBC.x  = self.sol.x[solve_dof].subs(self.sub.sub_B).subs(sub_solve).subs(self.sub.sub_free).simplify().expand().collect(collect_h)

    def solve_BBC_xmax(self):
        r"""
        Compute the maximum displacement :math:`x_{\textrm{max}}`, associated to the backbone curve.
        The choice of the time :math:`t_{\textrm{max}}` associated to :math:`x_{\textrm{max}}` is based on the fact that the leading order solution for oscillator :math:`i`, given by

        .. math::
            x^{\textrm{h}}_{i,0}(t) = a_i \cos\left( \frac{r_i}{r_{\textrm{MMS}}} \omega t - \beta_i\right),
 
        dominates, such that

        .. math::
            t_{\textrm{max}} = \beta_{i, \text{BBC}} \frac{r_{\textrm{MMS}}}{r_i \omega},

        where :math:`\beta_{i, \text{BBC}}` denotes the phase value associated to the backbone curve.
        Note that for a direct response,

        .. math::
            \beta_{i, \text{BBC}} = \frac{\pi}{2},

        such that the forcing and displacement are in phase quadrature on the backbone curve. 
        This phase value at resonance is multiplied by a rational in the case of secondary resonance. 

        Returns
        -------
        None
            Stores ``sol_BBC.xmax``.
        """

        tmax = self.sol_BBC.beta * self.ratio_omegaMMS / (self.ratio_omega_osc[self.sol_BBC.solve_dof]*self.omega)
        self.sol_BBC.xmax = self.sol_BBC.x.subs(self.t, tmax)

    def BBC_equation(self, sub_solve, sub_free):
        r"""
        Write the equation of the backbone curve, :math:`f_{\beta_i} = 0` on the phase of the backbone curve.

        Parameters
        ----------
        sub_solve : list of tuple
            Substitutions setting the amplitudes of the other oscillators to 0 and the phase to that of the
            backbone curve.
        sub_free : list of tuple
            Substitutions setting the forcing amplitude and the damping terms to 0.

        Returns
        -------
        Eq_BBC : sympy.Expr
            The equation of the backbone curve, in terms of :math:`\sigma` and :math:`a_i`.
        sub_solve_BBC : list of tuple
            `sub_solve`, followed by the substitutions of the coefficients :math:`B` of the particular solution,
            and of the forcing amplitude and damping terms.

        Notes
        -----
        If the forcing is weak (:math:`f_{\textrm{order}} \neq 0`) and the response is not superharmonic, the
        backbone curve is the free response: the forcing and damping are set to 0.
        Otherwise the backbone curve can be affected by the forcing (superharmonic resonance, or hard forcing):
        the forcing amplitude is the one given by :math:`f_{a_i} = 0`, if it can be solved for (the forcing
        and damping are set to 0 otherwise).
        """
        solve_dof = self.sol_BBC.solve_dof
        if self.forcing.f_order != 0 and self.ratio_omegaMMS>=1: # using the free response
            sub_solve_BBC = sub_solve + self.sub.sub_B + sub_free
        else:  # The backbone curve can be affected by the forcing (superharmonic resonance)
            sub_solve_BBC = sub_solve + self.sub.sub_B 
            Eq_F   = self.sol.fa[solve_dof].subs(sub_solve_BBC)
            sol_F_BBC = solve(Eq_F, self.forcing.F)
            if sol_F_BBC:
                F_BBC   = abs(sol_F_BBC[0])
                sub_solve_BBC = sub_solve_BBC + [(self.forcing.F, F_BBC)]
            else:
                sub_solve_BBC = sub_solve_BBC + sub_free
        return self.sol.fbeta[solve_dof].subs(sub_solve_BBC), sub_solve_BBC

    def solve_LC(self, solve_dof=None, betai=0):
        r"""
        Find the limit cycle (LC) of a given oscillator with the other oscillators' amplitude set to 0.
        
        Parameters
        ----------
        solve_dof : None or int, optional
            The oscillator number to solve for. 
            If `None`, no oscillator is solved for.
            Default is `None`.
        betai : int or Expr, optional
            The initial phase.
            Default is 0.

        Returns
        -------
        None
            Stores ``sol_LC.solve_dof``, ``sub.sub_solve_LC``, ``sol_LC.beta`` and ``sol_LC.x_harmonics``, and
            the results of :meth:`solve_LC_amplitude`, :meth:`solve_LC_frequency`, :meth:`solve_LC_x` and
            :meth:`solve_LC_xmax`.
        """

        if solve_dof==None:
            return
        
        # Information
        logger.info('Computing the limit cycle for oscillator {}'.format(solve_dof))
        
        # Store the oscillator that is solved for
        self.sol_LC.solve_dof = solve_dof

        # Set every oscillator amplitude to 0 except the one to solve for
        self.sub.sub_solve_LC = self.substitution_solve_dof(solve_dof)

        # Phase solution
        self.sol_LC.beta = sympify(betai)
        self.sub.sub_solve_LC.append((self.coord.beta[solve_dof], self.sol_LC.beta))

        # Amplitude solution
        self.solve_LC_amplitude()

        # Frequency solution
        self.solve_LC_frequency()

        # Oscillator's motion
        self.solve_LC_x()

        # Oscillator's harmonics
        self.sol_LC.x_harmonics = SolHarmonics(self.sol_LC.x, self.omega, self.t)

        # Oscillator's peak amplitude
        self.solve_LC_xmax()

    def solve_LC_amplitude(self):
        """
        Compute the amplitude of the homogeneous, leading order solution on the limit cycle.

        Returns
        -------
        None
            Stores ``sol_LC.a`` and ``sub.sub_solve_LC``.
        """
        self.sol_LC.a   = solve(self.sol.fa[self.sol_LC.solve_dof], self.coord.a[self.sol_LC.solve_dof])[0] # Amplitude solution
        self.sub.sub_solve_LC.append((self.coord.a[self.sol_LC.solve_dof], self.sol_LC.a))

    def solve_LC_frequency(self):
        """
        Compute the oscillation frequency on the limit cycle.

        Returns
        -------
        None
            Stores ``sol_LC.sigma``, ``sol_LC.omega`` and ``sub.sub_solve_LC``.
        """
        self.sol_LC.sigma = solve(self.sol.fbeta[self.sol_LC.solve_dof], self.sigma)[0].subs(self.coord.a[0], self.sol_LC.a) # Detuning solution
        self.sol_LC.omega = (self.omegaMMS + self.eps*self.sol_LC.sigma) # Frequency solution
        self.sub.sub_solve_LC.append((self.omega, self.sol_LC.omega))

    def solve_LC_x(self):
        """
        Compute the displacement :math:`x` on the limit cycle (the amplitudes of the other oscillators being 0).

        Returns
        -------
        None
            Stores ``sol_LC.xO`` and ``sol_LC.x``.
        """
        solve_dof = self.sol_LC.solve_dof
        harmonics = self.sol.x_harmonics[solve_dof].harmonics
        collect_h = [sin(h*self.omega*self.t) for h in harmonics] + [cos(h*self.omega*self.t) for h in harmonics]
        sub_solve  = self.substitution_solve_dof(solve_dof) + [(self.coord.beta[solve_dof], self.sol_LC.beta)]   # other amplitudes 0

        self.sol_LC.xO = [xio.subs(self.sub.sub_B).subs(sub_solve).simplify() if xio is not None else None
                          for xio in self.sol.xO[solve_dof]] 
        self.sol_LC.x  = self.sol.x[solve_dof].subs(self.sub.sub_B).subs(sub_solve).simplify().expand().collect(collect_h) # Using .subs(self.sub.sub_solve_LC) would result in too long expressions

    def solve_LC_xmax(self):
        r"""
        Compute the maximum displacement :math:`x_{\textrm{max}}` associated to the limit cycle.
        The choice of the time :math:`t_{\textrm{max}}` associated to :math:`x_{\textrm{max}}` is based on the fact that the leading order solution for oscillator :math:`i`, given by

        .. math::
            x^{\textrm{h}}_{i,0}(t) = a_i \cos\left( \frac{r_i}{r_{\textrm{MMS}}} \omega t - \beta_i\right),
 
        dominates, such that

        .. math::
            t_{\textrm{max}} = \beta_{i, \text{LC}} \frac{r_{\textrm{MMS}}}{r_i \omega},

        where :math:`\beta_{i, \text{LC}}` denotes the phase value associated to the Limit cycle.

        Returns
        -------
        None
            Stores ``sol_LC.xmax``.
        """

        tmax = self.sol_LC.beta * self.ratio_omegaMMS / (self.ratio_omega_osc[self.sol_LC.solve_dof]*self.omega)
        self.sol_LC.xmax = self.sol_LC.x.subs(self.t, tmax)

    def jacobian_polar(self):
        r"""
        Compute the Jacobian of the modulation equations systems expressed in polar coordinates (see :meth:`~oscilate.MMS.steady_state.SteadyState.stability_analysis_forced`).
        
        Returns
        -------
        J : sympy.Matrix
            Jacobian of the polar system.
        """
        
        J = zeros(2*self.ndof,2*self.ndof)
        
        for ii, (fai, fbetai, ai) in enumerate(zip(self.sol.fa, self.sol.fbeta, self.coord.a)):
            for jj, (aj, betaj) in enumerate(zip(self.coord.a, self.coord.beta)):
                J[2*ii,2*jj]     = fai.diff(aj)
                J[2*ii,2*jj+1]   = fai.diff(betaj)
                J[2*ii+1,2*jj]   = (fbetai/ai).simplify().diff(aj)
                J[2*ii+1,2*jj+1] = (fbetai/ai).simplify().diff(betaj)
        
        return J
        
        
    def cartesian_coordinates(self):
        r"""
        Define cartesian coordinates from the polar ones.

        Returns
        -------
        None
            Stores ``coord.p``, ``coord.q``, ``sub.sub_cart`` and ``sub.sub_polar``.

        Notes
        -----
        The homogeneous leading order solution for oscillator :math:`i` expressed in polar coordinates takes the form

        .. math::
            \begin{split}
            x_{i,0}^{\textrm{h}}(t) & = a_i \cos\left(\frac{r_i}{r_{\textrm{MMS}}}\omega t - \beta_i \right), \\
                                    & = a_i \cos(\beta_i) \cos\left(\frac{r_i}{r_{\textrm{MMS}}}\omega t\right) 
                                      + a_i \sin(\beta_i) \sin\left(\frac{r_i}{r_{\textrm{MMS}}}\omega t\right)
            \end{split}

        The polar coordinates are defined as

        .. math::
            \begin{cases}
            p_i = a_i \cos (\beta_i), \\
            q_i = a_i \sin (\beta_i),
            \end{cases}

        such that the leading order solution can be written as

        .. math::
            x_{i,0}^{\textrm{h}}(t) = p_i \cos\left(\frac{r_i}{r_{\textrm{MMS}}}\omega t\right) + q_i \sin\left(\frac{r_i}{r_{\textrm{MMS}}}\omega t\right).
        """

        # Define the cartesian coordinates
        p = [symbols(r'p_{}'.format(ix), real=True) for ix in range(0, self.ndof)]
        q = [symbols(r'q_{}'.format(ix), real=True) for ix in range(0, self.ndof)]
        
        # Define relations between the polar and cartesian coordinates
        a, beta = list(map(self.coord.__dict__.get, ["a", "beta"]))
        sub_cart  = []
        sub_polar = []
        for ix in range(self.ndof):
            sub_cart.append( (a[ix]*cos(beta[ix])     , p[ix]) )
            sub_cart.append( (a[ix]*sin(beta[ix])     , q[ix]) )
            sub_cart.append( (a[ix]**2*cos(2*beta[ix]), p[ix]**2 - q[ix]**2) )
            sub_cart.append( (a[ix]**2*sin(2*beta[ix]), 2*p[ix]*q[ix]) )
            sub_cart.append( (a[ix]**2                , p[ix]**2 + q[ix]**2) )
            
            sub_polar.append( (p[ix], a[ix]*cos(beta[ix])) )
            sub_polar.append( (q[ix], a[ix]*sin(beta[ix])) )
    
        # Store the results
        self.coord.p = p
        self.coord.q = q
        self.sub.sub_cart  = sub_cart
        self.sub.sub_polar = sub_polar
        
    
    def modulation_equations_cartesian(self):
        r"""
        Compute the modulation equations of the cartesian coordinates system.

        Returns
        -------
        None
            Stores ``sol.fp`` and ``sol.fq``.

        Notes
        -----
        Write the modulation equations using the cartesian coordinates (defined in :meth:`~oscilate.MMS.steady_state.SteadyState.cartesian_coordinates`). 
        For oscillator :math:`i`, this results in
        
        .. math::
            \begin{cases}
            \dfrac{\textrm{d} p_i}{\textrm{d} t} & = f_{p_i}(\boldsymbol{p}, \boldsymbol{q}), \\
            \dfrac{\textrm{d} q_i}{\textrm{d} t} & = f_{q_i}(\boldsymbol{p}, \boldsymbol{q}),
            \end{cases}
        
        where :math:`\boldsymbol{p}(t)` and :math:`\boldsymbol{q}(t)` are vectors containing the cartesian coordinates.
        """
        
        # Compute the functions fp(p,q) and fq(p,q)
        fp = []
        fq = []
        
        a, beta   = list(map(self.coord.__dict__.get, ["a", "beta"]))
        fa, fbeta = list(map(self.sol.__dict__.get, ["fa", "fbeta"]))
        
        for ix in range(self.ndof):
            fp.append( TR10( ( fa[ix]*cos(beta[ix]) - fbeta[ix]*sin(beta[ix]) ).expand().simplify()
                            ).expand().subs(self.sub.sub_cart) )
            
            fq.append( TR10( ( fa[ix]*sin(beta[ix]) + fbeta[ix]*cos(beta[ix]) ).expand().simplify()
                            ).expand().subs(self.sub.sub_cart) )
        
        # Check if the a and beta have all been substituted
        substitution_OK = self.check_cartesian_substitutions(a, beta, fp, fq)
        
        # Try additional substitutions if the change of coordinates is incomplete
        if not substitution_OK:
            fp, fq = self.additional_cartesian_substitutions(fp, fq)
            
            # Check if the a and beta have all been substituted
            substitution_OK = self.check_cartesian_substitutions(a, beta, fp, fq)
        
        if not substitution_OK:
            warnings.warn("The substitution from polar to cartesian coordinates is incomplete.")
        
        # Store the modulation equations
        self.sol.fp = fp
        self.sol.fq = fq
        
    def check_cartesian_substitutions(self, a, beta, fp, fq):
        r"""
        Check if substitutions from polar to cartesian coordinates are complete.
        
        Parameters
        ----------
        a : list of sympy.Symbol
            Amplitudes of the leading order solutions.
        beta : list of sympy.Symbol
            Phases of the leading order solutions.
        fp : list of sympy.Expr
            Evolution functions for the cartesian coordinates :math:`p_i`.
        fq : list of sympy.Expr
            Evolution functions for the cartesian coordinates :math:`q_i`.

        Returns
        -------
        substitution_OK : bool
            `True` if substitutions are complete.
            `False` otherwise.
        """
        polar_coordinates = a + beta
        substitution_OK   = True
        count             = 0
        while substitution_OK and count<self.ndof:
            for ix in range(self.ndof):
                symbols_fpq = list(fp[ix].atoms(Symbol)) + list(fq[ix].atoms(Symbol))

                for polar_coordinate in polar_coordinates:
                    if polar_coordinate in symbols_fpq:
                        substitution_OK = False
                        
                count += 1
        
        return substitution_OK
        
    def additional_cartesian_substitutions(self, fp, fq):
        r"""
        Reformulate the already-existing substitutions from polar to cartesian to try and substitute leftover polar terms.
        
        Parameters
        ----------
        fp : list of sympy.Expr
            Evolution functions for the cartesian coordinates :math:`p_i`.
            There are polar coordinates remaining.
        fq : list of sympy.Expr
            Evolution functions for the cartesian coordinates :math:`q_i`.
            There are polar coordinates remaining.

        Returns
        -------
        fp : list of sympy.Expr
            Evolution functions for the cartesian coordinates :math:`p_i`.
            Additional substitutions were performed to get rid of polar coordinates.
        fq : list of sympy.Expr
            Evolution functions for the cartesian coordinates :math:`q_i`.
            Additional substitutions were performed to get rid of polar coordinates.
        """
        
        sub_cart_add = [] # Additional substitutions required
        
        for f in fp+fq:
            # Terms that were not properly substituted
            left_polar_terms = list(f.atoms(sin, cos))
            
            # Check if unsubstituted terms were identified
            if left_polar_terms: 
                
                # Loop over the unsubstituted terms
                for term in left_polar_terms:
                    
                    # Loop over already-defined substitutions and look for the current unsubstituted term
                    for sub_cart_item in self.sub.sub_cart:
                        dic = sub_cart_item[0].collect(term, evaluate=False)
                        
                        # Identify possible additional substitutions
                        if term in dic.keys():
                            sub_cart_add.append( (term, solve(sub_cart_item[0]-sub_cart_item[1], term)[0].subs(self.sub.sub_cart)) )
        
        # Apply these new substitutions                                
        for ix in range(self.ndof):
            fp[ix] = fp[ix].subs(sub_cart_add)
            fq[ix] = fq[ix].subs(sub_cart_add)
            
        return fp, fq
    
    
    def jacobian_cartesian(self):
        r"""
        Compute the Jacobian of the modulation equations systems expressed in cartesian coordinates (see :meth:`~oscilate.MMS.steady_state.SteadyState.stability_analysis_forced`).
        
        Returns
        -------
        J : sympy.Matrix
            Jacobian of the cartesian system.
        """
        
        J = zeros(2*self.ndof,2*self.ndof)
        
        for ii, (fpi, fqi) in enumerate(zip(self.sol.fp, self.sol.fq)):
            for jj, (pj, qj) in enumerate(zip(self.coord.p, self.coord.q)):
                J[2*ii,2*jj]     = fpi.diff(pj)
                J[2*ii,2*jj+1]   = fpi.diff(qj)
                J[2*ii+1,2*jj]   = fqi.diff(pj)
                J[2*ii+1,2*jj+1] = fqi.diff(qj)
        
        return J

    def stability_analysis_forced(self, coord="cartesian", rewrite_polar=True, eigenvalues=False, bifurcation_curves=False, trace_curves=False, analyse_blocks=False, kwargs_bif=None):
        r"""
        Evaluate the stability of a steady state, forced solution. 
        See :ref:`stability` for a detailed description of the dynamical system.

        Parameters
        ----------
        coord : str, optional
            Either ``"cartesian"`` or ``"polar"``. 
            Specifies the coordinates to use for the stability analysis.
            ``"cartesian"`` is recommended as it prevents divisions by 0, which occur when at least one of the oscillator has a 0 ampliutude.
            Default is ``"cartesian"``.
        rewrite_polar : bool, optional
            Rewrite the Jacobian's determinant and trace in polar coordinates (if computed using cartesian ones).
            This can be time consuming and the current back substitutions from cartesian to polar coordinates are not always sufficient.
            Default is `True`.
        eigenvalues : bool, optional
            Compute the eigenvalues of the Jacobian.
            Default is `False`.
        bifurcation_curves : bool, optional
            Compute the bifurcation curves.
            Default is `False`.
        trace_curves : bool, optional
            Compute the trace curves, i.e. the zeros of the Jacobian's trace.
            Default is `False`.
        analyse_blocks : bool, optional
            Analyse the diagonal blocks of the Jacobian rather than the Jacobian itself. This is relevant if the Jacobian is block-diagonal.
            Default is `False`.
        kwargs_bif : dict or None, optional
            Passed to :meth:`~oscilate.MMS.steady_state.SteadyState.bifurcation_curves`
            Default is `None`, i.e. no keyword argument.

        Returns
        -------
        None
            Stores the stability analysis in ``sol_forced.stab`` (a :class:`Stability`): the Jacobian on the
            solution, its trace and determinant (``Jsol``, ``tr_Jsol``, ``det_Jsol``, and ``Jsolc``,
            ``tr_Jsolc``, ``det_Jsolc`` in Cartesian coordinates), the coordinates used (``analysis_coord``), and
            when asked the eigenvalues (``eigvals``), the bifurcation curves (``bif_a``, ``bif_sigma``), the trace
            curves (``tr_a``, ``tr_sigma``), and these quantities for each diagonal block (``blocks``,
            ``blocks_det``, ``blocks_tr``, ``blocks_eigvals``, ``blocks_bif_a``, ``blocks_bif_sig``,
            ``blocks_tr_a``, ``blocks_tr_sig``).
            Stores ``sub.sub_solve_stab``, the substitutions of the solution (``sub.sub_solve_forced`` is
            unchanged).

        Raises
        ------
        ValueError
            If no forced response was computed (:meth:`solve_forced`).

        Notes
        -----
        The analysis is done in five steps:

        #. ``_stability_jacobian``: the Jacobian of the modulation equations, in polar or Cartesian coordinates
           (:meth:`jacobian_polar` or :meth:`jacobian_cartesian`);
        #. ``_stability_substitutions``: the substitutions of the forced solution (``sub.sub_solve_stab``);
        #. ``_jacobian_on_solution``: the Jacobian on the solution, its trace and determinant, rewritten in polar
           coordinates if asked;
        #. ``_analyse_jacobian``: its eigenvalues, bifurcation curves and trace curves;
        #. or, with `analyse_blocks`, ``_analyse_blocks``: the same for each diagonal block.
        """

        # Keyword arguments of the bifurcation and trace curves
        if kwargs_bif is None:
            kwargs_bif = dict()
        
        # Check if a solution has been computed
        if not "sigma" in self.sol_forced.__dict__.keys():
            raise ValueError("There is no forced response to evaluate the stability of: call solve_forced() first.")
        
        # Information
        logger.info("Evaluating the stability of the solution of oscillator {}".format(self.sol_forced.solve_dof))
        
        # Create a Stability instance
        self.sol_forced.stab = Stability()

        # Jacobian of the modulation equations
        J = self._stability_jacobian(coord)

        # Substitutions of the forced solution
        self.sub.sub_solve_stab = self._stability_substitutions(coord)

        # Jacobian on the solution, its trace and determinant
        Jsol, tr_Jsol, det_Jsol = self._jacobian_on_solution(J, self.sub.sub_solve_stab, coord, rewrite_polar)

        # Eigenvalues, bifurcation curves and trace curves, of the Jacobian or of its diagonal blocks
        if not analyse_blocks:
            self._analyse_jacobian(Jsol, tr_Jsol, det_Jsol, eigenvalues, bifurcation_curves, trace_curves,
                                   kwargs_bif)
        else:
            if coord == "cartesian":
                Jsol = self.sol_forced.stab.Jsolc
            self._analyse_blocks(Jsol, coord, eigenvalues, bifurcation_curves, trace_curves, kwargs_bif)

    def _stability_jacobian(self, coord):
        r"""
        Compute the Jacobian of the modulation equations, in polar or Cartesian coordinates.

        Parameters
        ----------
        coord : str
            ``"cartesian"`` or ``"polar"``, see :meth:`stability_analysis_forced`.

        Returns
        -------
        J : sympy.Matrix
            The Jacobian.
            Stores ``sol_forced.stab.analysis_coord``, and in Cartesian coordinates the results of
            :meth:`cartesian_coordinates` and :meth:`modulation_equations_cartesian`.
        """

        # Introduce the cartesian coordinates and modulation equations
        if coord == "cartesian":
            logger.info("   Rewriting the system in cartesian coordinates")

            self.sol_forced.stab.analysis_coord = "cartesian"
            self.cartesian_coordinates()
            self.modulation_equations_cartesian()

        else:
            self.sol_forced.stab.analysis_coord = "polar"
        
        # Compute the Jacobian
        logger.info("   Computing the Jacobian")
        if coord=="cartesian":
            return self.jacobian_cartesian()
        return self.jacobian_polar()

    def _stability_substitutions(self, coord):
        r"""
        Write the substitutions of the forced solution, to evaluate the Jacobian on it.

        Parameters
        ----------
        coord : str
            ``"cartesian"`` or ``"polar"``, see :meth:`stability_analysis_forced`.

        Returns
        -------
        sub_solve_stab : list of tuple
            ``sub.sub_solve_forced`` (unchanged), followed by the substitutions of the solution.

        Notes
        -----
        The substitutions are those of :math:`F\sin(\beta_i)` and :math:`F\cos(\beta_i)` by their solutions
        (:meth:`solve_phase`). In Cartesian coordinates, they also set :math:`p_j = q_j = 0` for :math:`j \neq i`,
        and give :math:`F` from the modulation equation :math:`f_{p_i} = 0` (or :math:`f_{q_i} = 0`).
        """
        
        sub_solve_stab = list(self.sub.sub_solve_forced)

        # Set every oscillator amplitude to 0 except the one solved for
        if coord=="cartesian":
            for ix in range(self.ndof):
                if ix != self.sol_forced.solve_dof:
                    sub_solve_stab.extend( [(self.coord.p[ix], 0), (self.coord.q[ix], 0)] )
         
        # Use the steady state solutions to perform substitutions
        sub_solve_stab.extend( [(self.forcing.F*self.sol_forced.sin_phase[0], self.forcing.F*self.sol_forced.sin_phase[1]),
                                (self.forcing.F*self.sol_forced.cos_phase[0], self.forcing.F*self.sol_forced.cos_phase[1])] )
        
        if coord=="cartesian": 
            if self.forcing.F in self.sol.fp[self.sol_forced.solve_dof].atoms(Symbol): 
                sub_solve_stab.append( (self.forcing.F, solve(self.sol.fp[self.sol_forced.solve_dof].subs(sub_solve_stab), self.forcing.F)[0]) )
            else:
                sub_solve_stab.append( (self.forcing.F, solve(self.sol.fq[self.sol_forced.solve_dof].subs(sub_solve_stab), self.forcing.F)[0]) )
        
        return sub_solve_stab

    def _jacobian_on_solution(self, J, sub_solve_stab, coord, rewrite_polar):
        r"""
        Evaluate the Jacobian on the forced solution, with its trace and determinant.

        Parameters
        ----------
        J : sympy.Matrix
            The Jacobian, see :meth:`_stability_jacobian`.
        sub_solve_stab : list of tuple
            The substitutions of the forced solution, see :meth:`_stability_substitutions`.
        coord : str
            ``"cartesian"`` or ``"polar"``, see :meth:`stability_analysis_forced`.
        rewrite_polar : bool
            Rewrite the results in polar coordinates, if Cartesian ones were used.

        Returns
        -------
        Jsol : sympy.Matrix
            The Jacobian on the solution.
        tr_Jsol : sympy.Expr
            Its trace.
        det_Jsol : sympy.Expr
            Its determinant.
            Stores them in ``sol_forced.stab`` (``Jsol``, ``tr_Jsol``, ``det_Jsol``), and in Cartesian coordinates
            also before their rewriting in polar coordinates (``Jsolc``, ``tr_Jsolc``, ``det_Jsolc``).
        """

        # Evaluate the Jacobian on the solution
        Jsol = simplify(J.subs(sub_solve_stab)) 
        
        # Analyse the Jacobian
        tr_Jsol  = trace(Jsol).simplify()
        det_Jsol = det(Jsol).simplify()
        
        # Rewrite the results in polar form if cartesian coordinates were used (time consuming)
        if coord=="cartesian": 
            # Save cartesian results
            self.sol_forced.stab.Jsolc     = Jsol
            self.sol_forced.stab.tr_Jsolc  = tr_Jsol
            self.sol_forced.stab.det_Jsolc = det_Jsol
            
            # Write the results in polar form
            if rewrite_polar:
                logger.info("   Expressing the stability results in polar coordinates")
                Jsol     = cartesian_to_polar(Jsol, self.sub.sub_polar, sub_phase=self.sub.sub_phase)
                tr_Jsol  = cartesian_to_polar(tr_Jsol, self.sub.sub_polar, sub_phase=self.sub.sub_phase)
                det_Jsol = cartesian_to_polar(det_Jsol, self.sub.sub_polar, sub_phase=self.sub.sub_phase)

        # Store results
        self.sol_forced.stab.Jsol     = Jsol
        self.sol_forced.stab.tr_Jsol  = tr_Jsol
        self.sol_forced.stab.det_Jsol = det_Jsol
        
        return Jsol, tr_Jsol, det_Jsol

    def _analyse_jacobian(self, Jsol, tr_Jsol, det_Jsol, eigenvalues, bifurcation_curves, trace_curves, kwargs_bif):
        r"""
        Compute the eigenvalues, bifurcation curves and trace curves of the Jacobian on the solution.

        Parameters
        ----------
        Jsol : sympy.Matrix
            The Jacobian on the solution.
        tr_Jsol : sympy.Expr
            Its trace.
        det_Jsol : sympy.Expr
            Its determinant.
        eigenvalues, bifurcation_curves, trace_curves : bool
            The quantities to compute, see :meth:`stability_analysis_forced`.
        kwargs_bif : dict
            Passed to :meth:`bifurcation_curves` and :meth:`trace_curves`.

        Returns
        -------
        None
            Stores ``sol_forced.stab.eigvals``, ``bif_a``, ``bif_sigma``, ``tr_a`` and ``tr_sigma`` (those
            asked).
        """
        if eigenvalues:
            self.sol_forced.stab.eigvals = self.eigenvalues(Jsol)
        if bifurcation_curves:
            self.sol_forced.stab.bif_a, self.sol_forced.stab.bif_sigma = self.bifurcation_curves(det_Jsol, **kwargs_bif)
        if trace_curves:
            self.sol_forced.stab.tr_a, self.sol_forced.stab.tr_sigma = self.trace_curves(tr_Jsol, **kwargs_bif)

    def _analyse_blocks(self, Jsol, coord, eigenvalues, bifurcation_curves, trace_curves, kwargs_bif):
        r"""
        Analyse the 2x2 diagonal blocks of the Jacobian on the solution, if it is block-diagonal.

        Parameters
        ----------
        Jsol : sympy.Matrix
            The Jacobian on the solution (in Cartesian coordinates if they were used).
        coord : str
            ``"cartesian"`` or ``"polar"``, see :meth:`stability_analysis_forced`.
        eigenvalues, bifurcation_curves, trace_curves : bool
            The quantities to compute for each block, see :meth:`stability_analysis_forced`.
        kwargs_bif : dict
            Passed to :meth:`bifurcation_curves` and :meth:`trace_curves`.

        Returns
        -------
        None
            Stores in ``sol_forced.stab`` the blocks, their determinants and traces (in polar coordinates)
            (``blocks``, ``blocks_det``, ``blocks_tr``) and the quantities asked (``blocks_eigvals``,
            ``blocks_bif_a``, ``blocks_bif_sig``, ``blocks_tr_a``, ``blocks_tr_sig``).
        """
        logger.info("   Block analysis")

        if not sfun.is_block_diagonal(Jsol, 2):
            warnings.warn("The Jacobian is not block-diagonal: the block analysis is not performed.")
            return

        self.sol_forced.stab.blocks         = []
        self.sol_forced.stab.blocks_det     = []
        self.sol_forced.stab.blocks_tr      = []
        self.sol_forced.stab.blocks_eigvals = []
        self.sol_forced.stab.blocks_bif_a   = []
        self.sol_forced.stab.blocks_bif_sig = []
        self.sol_forced.stab.blocks_tr_a    = []
        self.sol_forced.stab.blocks_tr_sig  = []

        for idx in range(0, Jsol.rows, 2):
            A = Jsol[idx:idx+2, idx:idx+2] 
            self.sol_forced.stab.blocks.append(A)
            detA = det(A)
            trA  = trace(A) 
            if coord=="cartesian":
                detA = cartesian_to_polar(detA, self.sub.sub_polar, sub_phase=self.sub.sub_phase).factor()
                trA  = cartesian_to_polar(trA, self.sub.sub_polar, sub_phase=self.sub.sub_phase).factor()
            
            self.sol_forced.stab.blocks_det.append(detA)
            self.sol_forced.stab.blocks_tr.append(trA)

            if eigenvalues:
                eigvalsA = self.eigenvalues(A, detA=detA, trA=trA)
                if coord=="cartesian":
                    eigvalsA = [cartesian_to_polar(eigval, self.sub.sub_polar, sub_phase=self.sub.sub_phase) for eigval in eigvalsA]
                self.sol_forced.stab.blocks_eigvals.append(eigvalsA)

            if bifurcation_curves:
                bif_aA, bif_sigA = self.bifurcation_curves(detA, **kwargs_bif)
                self.sol_forced.stab.blocks_bif_a.append(bif_aA)
                self.sol_forced.stab.blocks_bif_sig.append(bif_sigA)

            if trace_curves:
                tr_aA, tr_sigA = self.trace_curves(trA, **kwargs_bif)
                self.sol_forced.stab.blocks_tr_a.append(tr_aA)
                self.sol_forced.stab.blocks_tr_sig.append(tr_sigA)

    def eigenvalues(self, A, detA=None, trA=None):
        r"""
        Computes the eigenvalues of a matrix :math:`\textrm{A}`.

        Parameters
        ----------
        A : sympy.Matrix
            The matrix whose eigenvalues are to be computed.
        detA : sympy.Expr or None, optional
            Determinant of A.
            Default is `None`.
        trA : sympy.Expr or None, optional
            Trace of A.
            Default is `None`.

        Returns
        -------
        eigvals : list
            The eigenvalues of :math:`\textrm{A}`.
        """

        logger.info("   Computing eigenvalues")
        
        if A.shape == (2,2) and (detA, trA) != (None, None):
            eigvals = [Rational(1,2)* (trA - sqrt(trA**2 - 4*detA)), 
                       Rational(1,2)* (trA + sqrt(trA**2 - 4*detA))]
        else:
            lamb        = symbols(r"\lambda")
            eig_problem = A - lamb * eye(*A.shape)
            detEP       = eig_problem.det()
            eigvals     = solve(detEP, lamb)
        
        return eigvals
            
    def bifurcation_curves(self, detJ, sol_type="forced", var_a=False, var_sig=True, solver=sfun.solve_poly2):
        r"""
        Compute bifurcation curves, defined by the simple bifurcation points of the slow time system obtained for any forcing frequency and amplitude. 

        Parameters
        ----------
        detJ : sympy.Expr
            The determinant of the matrix.
        sol_type : str, optional
            The solution type, among `{"forced", "BBC", "LC"}`
            Default is `"forced"`.
        var_a : bool, optional
            Consider the :math:`i^{\textrm{th}}` oscillator's amplitude :math:`a_i` as the variable and find the bifurcation curve as an expression for :math:`a_i`.
            `detJ` is rarely a quadratic polynomial in :math:`a_i`, so this can rarely be computed easily.
            Default is `False`.
        var_sig : bool, optional
            Consider the detuning :math:`\sigma` as the variable and find the bifurcation curve as an expression for :math:`\sigma`.
            `detJ` is often a quadratic polynomial in :math:`\sigma`, so this can often be computed.
            Default is `True`.
        solver : function, optional
            The solver to use to compute the bifurcation curves.
            Available are solver called as `solve(expr, x)`, which solve `expr=0` for `x`.
            :func:`~sympy.solvers.solvers.solve` can be used but is sometimes slow.
            Default is :func:`~oscilate.sympy_functions.solve_poly2`.

        Returns
        -------
        bif_a : list
            The bifurcation curves for :math:`a_i^2`.
        bif_sig : list
            The bifurcation curves for :math:`\sigma`. 

        Raises
        ------
        ValueError
            If `sol_type` is unknown, or if no stability analysis was performed on the solution.

        Notes
        -----
        Simple bifurcations are associated to real eigenvalues of the Jacobian matrix crossing the imaginary axis, hence passing through 0. As the determinant is the product of the eigenvalues, the zeros of the determinant give the bifurcation points of the system. 
        """
        
        logger.info("   Computing bifurcation curves")

        # Get the solution to evaluate the stability of
        if sol_type=="forced": 
            sol = self.sol_forced
        elif sol_type=="BBC":
            sol = self.sol_BBC
        elif sol_type=="LC":
            sol = self.sol_LC
        else:
            raise ValueError(f"Unknown solution type {sol_type!r}. Use 'forced', 'BBC' or 'LC'.")

        # Check if a stability analysis was performed
        if not "stab" in sol.__dict__.keys() or not "Jsol" in sol.stab.__dict__.keys():
            raise ValueError(f"No stability analysis was performed on the {sol_type} solution.")

        # Check if the stability analysis is expressed in polar coordinates
        if "p" in self.coord.__dict__.keys():
            cartesian_coordinates = self.coord.p + self.coord.q
            symbols_det = list(detJ.atoms(Symbol)) 
            for cartesian_coordinate in cartesian_coordinates:
                if cartesian_coordinate in symbols_det:
                    warnings.warn("The substitutions from cartesian back to polar coordinates are incomplete: try "
                                  "other substitutions manually, or compute the determinant of the Jacobian with "
                                  "its blocks if possible.")

        # Compute the bifurcation curves from the determinant of the Jacobian
        if var_a and sfun.check_solvability(detJ, self.coord.a[sol.solve_dof]**2):
            bif_a = solver(detJ, self.coord.a[sol.solve_dof]**2)
        else:
            bif_a = []

        if var_sig and sfun.check_solvability(detJ, self.sigma):
            bif_sig = solver(detJ, self.sigma)
        else:
            bif_sig = []
        
        # Return
        return bif_a, bif_sig
    
    def trace_curves(self, trJ, sol_type="forced", var_a=False, var_sig=True, solver=sfun.solve_poly2):
        r"""
        Compute curves capturing the variations of the trace of the Jacobian. For 2 by 2 Jacobians, a negative trace with a positive determinant indicates a stable response.

        Parameters
        ----------
        trJ : sympy.Expr
            The trace of the matrix.
        sol_type : str, optional
            The solution type, among `{"forced", "BBC", "LC"}`
            Default is `"forced"`.
        var_a : bool, optional
            Consider the :math:`i^{\textrm{th}}` oscillator's amplitude :math:`a_i` as the variable and find the trace curve as an expression for :math:`a_i`.
            Default is `False`.
        var_sig : bool, optional
            Consider the detuning :math:`\sigma` as the variable and find the trace curve as an expression for :math:`\sigma`.
            Default is `True`.
        solver : function, optional
            The solver to use to compute the trace curves.
            Available are solver called as `solve(expr, x)`, which solve `expr=0` for `x`.
            :func:`~sympy.solvers.solvers.solve` can be used but is sometimes slow.
            Default is :func:`~oscilate.sympy_functions.solve_poly2`.

        Returns
        -------
        tr_a : list
            The trace curves for :math:`a_i^2`.
        tr_sig : list
            The trace curves for :math:`\sigma`. 
        Raises
        ------
        ValueError
            If `sol_type` is unknown, or if no stability analysis was performed on the solution.

        """
        
        logger.info("   Computing trace curves")

        # Get the solution to evaluate the stability of
        if sol_type=="forced": 
            sol = self.sol_forced
        elif sol_type=="BBC":
            sol = self.sol_BBC
        elif sol_type=="LC":
            sol = self.sol_LC
        else:
            raise ValueError(f"Unknown solution type {sol_type!r}. Use 'forced', 'BBC' or 'LC'.")

        # Check if a stability analysis was performed
        if not "stab" in sol.__dict__.keys() or not "Jsol" in sol.stab.__dict__.keys():
            raise ValueError(f"No stability analysis was performed on the {sol_type} solution.")

        # Check if the stability analysis is expressed in polar coordinates
        if "p" in self.coord.__dict__.keys():
            cartesian_coordinates = self.coord.p + self.coord.q
            symbols_tr = list(trJ.atoms(Symbol)) 
            for cartesian_coordinate in cartesian_coordinates:
                if cartesian_coordinate in symbols_tr:
                    warnings.warn("The substitutions from cartesian back to polar coordinates are incomplete: try "
                                  "other substitutions manually, or compute the trace of the Jacobian with "
                                  "its blocks if possible.")

        # Add curves related to the trace of the Jacobian if it is not a constant
        if var_a and self.coord.a[sol.solve_dof] in trJ.atoms(Symbol):
            tr_a   = solver(trJ, self.coord.a[sol.solve_dof]**2)
        else:
            tr_a = []
        
        if var_sig and self.sigma in list(trJ.atoms(Symbol)):
            tr_sig = solver(trJ, self.sigma)
        else:
            tr_sig = []
        
        # Return
        return tr_a, tr_sig


#%% Helpers
def _solve_linear(coeffs, term):
    r"""
    Solve an equation :math:`c_0 + c_1 u = 0` for the term :math:`u`.

    Parameters
    ----------
    coeffs : dict
        Coefficients of the equation, as given by ``collect(..., evaluate=False)``: :math:`c_0` under the key 1
        (missing if it is 0), :math:`c_1` under the key `term`.
    term : sympy.Expr
        The term :math:`u` to solve for.

    Returns
    -------
    sol : sympy.Expr
        :math:`-c_0/c_1`, simplified.
    """
    if 1 in coeffs.keys():
        return (coeffs[1] / (-coeffs[term])).simplify()
    return sympify(0)
