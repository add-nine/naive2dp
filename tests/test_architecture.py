import unittest

from tools.check_design import check, inspect_source


class Architecture(unittest.TestCase):
    def test_rules(self):
        self.assertEqual(list(check()), [])

    def test_forbidden(self):
        for s in (
            "import bench",
            "import backend",
            "from .device import Oracle",
            "q.ask(x)",
            "q.observe(x)",
            'name="abc012_d"',
            "from subprocess import run",
        ):
            with self.subTest(source=s):
                self.assertTrue(list(inspect_source(s, "inference", {"device": "observation"})))
        self.assertFalse(list(inspect_source("propose(x)", "inference", {})))
