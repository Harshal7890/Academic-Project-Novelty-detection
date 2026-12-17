"""
Pytest configuration and shared auth override fixtures for API test suites.
"""

import pytest

from src.api.auth import ClerkUser, get_current_user
from src.api.main import app


DEFAULT_TEST_USER = ClerkUser(
    user_id="test_clerk_user_1",
    email="test.student@university.edu",
    name="Test Student",
    session_id="sess_test_1",
)


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "real_auth: opt out of automatic test auth override to test real Clerk JWT verification",
    )


@pytest.fixture(autouse=True)
def _override_clerk_auth_for_legacy_tests(request):
    """
    Provide a default authenticated ClerkUser for existing API functional tests,
    unless the test explicitly opts into real auth testing via @pytest.mark.real_auth.
    """
    if request.node.get_closest_marker("real_auth"):
        app.dependency_overrides.pop(get_current_user, None)
        yield
        app.dependency_overrides.pop(get_current_user, None)
        return

    app.dependency_overrides[get_current_user] = lambda: DEFAULT_TEST_USER
    yield
    app.dependency_overrides.pop(get_current_user, None)
