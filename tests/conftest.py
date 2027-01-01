"""Shared test configuration and fixtures.

Test gates (--runslow, RUN_SLOW_TESTS and so on), markers and shared fixtures
come from the pytest-inspect-evals plugin, which loads automatically.
"""

import logging
from collections.abc import Iterator

import pytest


def pytest_configure(config: pytest.Config) -> None:
    logging.basicConfig(level=logging.INFO)


@pytest.fixture(scope="session", autouse=True)
def _isolate_inspect_data_dir(
    tmp_path_factory: pytest.TempPathFactory,
) -> Iterator[None]:
    """Redirect Inspect AI's XDG data dir to a temporary directory for the test session.

    Inspect initializes its trace/data directory via ``platformdirs.user_data_path``
    (which reads ``XDG_DATA_HOME`` at runtime on Linux/macOS). Redirecting it for the
    session avoids writing trace/state files into ``~/.local/share/inspect_ai`` and
    prevents ``OSError: Read-only file system`` in read-only-``$HOME`` sandboxes.
    """
    data_dir = tmp_path_factory.mktemp("xdg_data_home")
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("XDG_DATA_HOME", str(data_dir))
        yield
