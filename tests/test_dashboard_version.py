"""Ensure the generated offline and service headers identify their package."""
import unittest

from dashboard.build import render
from spec2epsilon.__version__ import __version__


class DashboardVersionTests(unittest.TestCase):
    def test_rendered_versions(self):
        for server in (False, True):
            with self.subTest(server=server):
                page = render(server=server)
                self.assertIn(f'>v{__version__}</span>', page)
                self.assertNotIn("PACKAGE_VERSION", page)
                expected_mode = "true" if server else "false"
                self.assertIn(f"const backend={expected_mode}", page)
