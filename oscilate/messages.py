# -*- coding: utf-8 -*-
r"""
Messages of the package: progress of the computations, written with :mod:`logging`.

Each module writes its progress with its own logger, ``logging.getLogger(__name__)``, a child of the logger
``oscilate``. The messages are shown by default, on the standard output, as plain lines (like ``print``), so
the user sees which step of the computation is running. :func:`verbose` turns them off or on.

Messages of the package, by kind:

* progress: ``logger.info``, shown by default;
* details useful when debugging: ``logger.debug``, hidden by default;
* doubtful or incomplete results (the computation goes on): :func:`warnings.warn`;
* calls that cannot give a result: exceptions (``ValueError``, ``TypeError``).

The handler of the logger ``oscilate`` is its own and its messages are not passed to the root logger, so that
they are not shown twice when the user configures :mod:`logging` too.

Typical use::

    import oscilate
    oscilate.verbose(False)     # no progress messages
    oscilate.verbose("DEBUG")   # progress and details
"""

#%% Imports
import logging
import sys

#%% Logger of the package
LOGGER_NAME = "oscilate"   # parent of the loggers of the modules (oscilate.MMS.mms, ...)


class _StdoutHandler(logging.StreamHandler):
    r"""
    Handler writing on the current standard output, read at each message (as ``print`` does), so that the
    messages follow a redirection of ``sys.stdout`` (pytest, Jupyter, ...).
    """

    @property
    def stream(self):
        return sys.stdout

    @stream.setter
    def stream(self, value):
        pass   # the stream is always the current sys.stdout


def _set_up_logger():
    r"""
    Give the logger ``oscilate`` a handler writing the messages on the standard output, at the level ``INFO``.

    Returns
    -------
    logger : logging.Logger
        The logger ``oscilate``.
    """
    logger = logging.getLogger(LOGGER_NAME)
    if not logger.handlers:   # once, even if the module is reloaded
        handler = _StdoutHandler()
        handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    return logger


def verbose(level=True):
    r"""
    Turn the progress messages of the package on or off.

    Parameters
    ----------
    level : bool or str or int, optional
        ``True`` to show the progress messages, ``False`` to hide them, or a level of :mod:`logging`
        (``"DEBUG"``, ``"INFO"``, ``"WARNING"``, ... or the corresponding integer).
        The warnings (:func:`warnings.warn`) are not affected.
        Default is True.

    Returns
    -------
    None
    """
    if level is True:
        level = logging.INFO
    elif level is False:
        level = logging.WARNING
    logging.getLogger(LOGGER_NAME).setLevel(level)


_set_up_logger()
