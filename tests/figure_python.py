"""Which Python the figure tests draw with: the one the tools themselves would find. The skip reason is the same in
every file, so that a machine without matplotlib shows it as one known gap."""
import pytest

from dissolve import figure_support


@pytest.fixture
def figure_python():
    figure_support._python_with_matplotlib.cache_clear()
    found = figure_support._python_with_matplotlib()
    if found is None:
        pytest.skip("figures are not tested here: no Python on the path has matplotlib")
    return found
