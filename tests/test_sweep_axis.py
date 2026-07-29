"""Tests for sweep axis ordering helpers (downsample / numeric)."""

from __future__ import annotations

import unittest

import pandas as pd

from metrics_dashboard.sweep_axis import ordered_param_values, sweep_is_numeric


class SweepAxisTest(unittest.TestCase):
    def test_downsample_fraction_numeric_order(self) -> None:
        vals = pd.Series(["0.5", "0.1", "1.0", "0.2"])
        order = ordered_param_values(vals, intervention_name="downsample")
        self.assertEqual(order, ["0.1", "0.2", "0.5", "1.0"])
        self.assertTrue(sweep_is_numeric(vals, intervention_name="downsample"))

    def test_numeric_sort_without_intervention_name(self) -> None:
        vals = pd.Series(["10", "2", "1"])
        order = ordered_param_values(vals)
        self.assertEqual(order, ["1", "2", "10"])
        self.assertTrue(sweep_is_numeric(vals))

    def test_non_numeric_falls_back_to_lexical(self) -> None:
        vals = pd.Series(["b", "a", "c"])
        order = ordered_param_values(vals)
        self.assertEqual(order, ["a", "b", "c"])
        self.assertFalse(sweep_is_numeric(vals))


if __name__ == "__main__":
    unittest.main()
