# -*- coding: utf-8 -*-
r"""
oscilate: Oscillators' nonlinear analysis through SymboliC ImpLementATion of the mEthod of multiple scales.

Subpackages and modules:

* :mod:`oscilate.MMS`: the Method of Multiple Scales and the analysis of its results;
* :mod:`oscilate.sympy_functions`: sympy helpers;
* :mod:`oscilate.messages`: progress messages, shown by default and turned off with :func:`verbose`.

Typical use::

    from oscilate import MMS
    mms = MMS.MultipleScalesOscillator(dyn, eps, Ne, omega0, sub_scaling)
"""

#%% Version, read from the metadata of the installed package (written in pyproject.toml only)
from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("oscilate")
except PackageNotFoundError:   # source tree used without being installed
    __version__ = "unknown"

#%% Public API
from . import messages
from .messages import verbose
from . import MMS
from . import sympy_functions
