import argparse
import unittest

from pyrolysis_lignocellulosic_ai_training.cli_types import positive_int


class PositiveIntTests(unittest.TestCase):
    def test_parses_positive_integer(self):
        self.assertEqual(positive_int("12"), 12)

    def test_rejects_non_integer(self):
        with self.assertRaisesRegex(argparse.ArgumentTypeError, "must be an integer"):
            positive_int("not-an-integer")

    def test_rejects_zero_and_negative_values(self):
        for value in ("0", "-1"):
            with self.subTest(value=value):
                with self.assertRaisesRegex(argparse.ArgumentTypeError, "must be greater than zero"):
                    positive_int(value)
