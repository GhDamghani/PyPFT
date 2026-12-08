"""Parametrization over every implementation of an algorithm.

Each algorithm with more than one implementation names them in an ``Enum``
(``DHTImplementation``, ``DFTImplementation``, ``PFTImplementation``). A test
suite runs over every member of that enum, so an implementation added later
inherits every test, and a failure names the implementation that failed.

``over_strategies`` parametrizes one test; ``strategy_fixture`` builds the
``implementation`` fixture a whole suite's ``conftest.py`` shares.
"""

from collections.abc import Callable
from enum import Enum

import pytest

#: The argument name every strategy-parametrized test and fixture uses.
IMPLEMENTATION_ARGNAME = "implementation"


def strategy_params(strategies: type[Enum]) -> list:
    """Every member of ``strategies`` as a ``pytest.param``, identified by name.

    :param strategies: The implementation enum of one algorithm.
    :type strategies: type[Enum]
    :returns: One ``pytest.param`` per member, its id the member's name.
    :rtype: list

    """
    return [pytest.param(member, id=member.name) for member in strategies]


def over_strategies(strategies: type[Enum]) -> pytest.MarkDecorator:
    """Parametrize a test's ``implementation`` argument over every member.

    :param strategies: The implementation enum of one algorithm.
    :type strategies: type[Enum]
    :returns: The ``pytest.mark.parametrize`` decorator.
    :rtype: pytest.MarkDecorator

    """
    return pytest.mark.parametrize(
        argnames=IMPLEMENTATION_ARGNAME, argvalues=strategy_params(strategies)
    )


def strategy_fixture(strategies: type[Enum]) -> Callable:
    """Build an ``implementation`` fixture yielding every member in turn.

    Assign the result to a module-level name ``implementation`` in a
    ``conftest.py``.

    :param strategies: The implementation enum of one algorithm.
    :type strategies: type[Enum]
    :returns: The fixture function.
    :rtype: Callable

    """

    @pytest.fixture(name=IMPLEMENTATION_ARGNAME, params=strategy_params(strategies))
    def _implementation(request: pytest.FixtureRequest) -> Enum:
        return request.param

    return _implementation
