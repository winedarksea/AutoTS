# -*- coding: utf-8 -*-
"""Test shaping tools."""
import unittest

import pandas as pd

from autots.tools.shaping import freq_to_timedelta


class TestFreqToTimedelta(unittest.TestCase):
    def test_month_start_is_not_milliseconds(self):
        # "MS" is month start; pd.to_timedelta would parse it as milliseconds
        self.assertEqual(freq_to_timedelta("MS"), pd.Timedelta(days=28))
        self.assertEqual(freq_to_timedelta("1MS"), pd.Timedelta(days=28))

    def test_calendar_multiple_is_applied(self):
        self.assertEqual(freq_to_timedelta("2MS"), pd.Timedelta(days=56))
        self.assertEqual(freq_to_timedelta("3M"), pd.Timedelta(days=84))
        self.assertEqual(freq_to_timedelta("2ME"), pd.Timedelta(days=56))
        self.assertEqual(freq_to_timedelta("2Y"), pd.Timedelta(days=728))
        self.assertEqual(freq_to_timedelta("2YE"), pd.Timedelta(days=728))

    def test_fixed_frequencies_unchanged(self):
        self.assertEqual(freq_to_timedelta("D"), pd.Timedelta(days=1))
        self.assertEqual(freq_to_timedelta("2W"), pd.Timedelta(days=14))
        self.assertEqual(freq_to_timedelta("12h"), pd.Timedelta(hours=12))
        self.assertEqual(freq_to_timedelta("15min"), pd.Timedelta(minutes=15))
