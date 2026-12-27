# -*- coding: utf-8 -*-
r"""
Tests of the messages of the package (:mod:`oscilate.messages`): the progress messages are shown by default,
on the standard output, and :func:`oscilate.verbose` turns them off or on.

The progress message tested is the one written when a dynamical system is created (fast).
"""

#%% Imports
import logging

import pytest

import oscilate
from oscilate import MMS

#%% Parameters of the tests
MESSAGE = "Creation of the dynamical system"   # progress message of MMS.DynamicalSystem


#%% Helpers
@pytest.fixture
def restore_verbose():
    """
    Restore the level of the messages after the test (shown, as by default).

    Returns
    -------
    None
    """
    yield
    oscilate.verbose(True)


def _create_dynamical_system(s):
    r"""
    Create the dynamical system of the Duffing oscillator, which writes a progress message.

    Parameters
    ----------
    s : types.SimpleNamespace
        Symbols of the Duffing oscillator (fixture `duffing_symbols`).

    Returns
    -------
    None
    """
    Eq = s.x.diff(s.t, 2) + s.omega0**2*s.x + s.gamma*s.x**3 + s.c*s.x.diff(s.t)
    MMS.DynamicalSystem(s.t, s.x, Eq, s.omega0, F=s.F)


#%% Tests
def test_progress_shown_by_default(duffing_symbols, capsys):
    """
    By default, the progress messages are written on the standard output, as plain lines.
    """
    _create_dynamical_system(duffing_symbols)
    assert MESSAGE + "\n" in capsys.readouterr().out


def test_verbose_false_hides_the_progress(duffing_symbols, capsys, restore_verbose):
    """
    verbose(False) hides the progress messages, verbose(True) shows them again.
    """
    oscilate.verbose(False)
    _create_dynamical_system(duffing_symbols)
    assert MESSAGE not in capsys.readouterr().out
    oscilate.verbose(True)
    _create_dynamical_system(duffing_symbols)
    assert MESSAGE in capsys.readouterr().out


def test_verbose_with_a_level(restore_verbose):
    """
    verbose("DEBUG") sets the level of the loggers of all the modules.
    """
    oscilate.verbose("DEBUG")
    assert logging.getLogger("oscilate.MMS.steady_state").getEffectiveLevel() == logging.DEBUG


def test_messages_not_passed_to_the_root_logger():
    """
    The messages are not passed to the root logger, so they are not shown twice when the user configures
    logging too.
    """
    assert logging.getLogger("oscilate").propagate is False
