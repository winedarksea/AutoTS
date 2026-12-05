# -*- coding: utf-8 -*-
"""Random seasonal lags follow the data frequency's own cycles during a search."""
import random
import threading
import unittest
from unittest import mock

import numpy as np
import pandas as pd

from autots import AutoTS
from autots.evaluator.auto_model import RandomTemplate
from autots.tools import seasonal
from autots.tools.seasonal import (
    frequency_seasonality,
    seasonal_int,
    seasonal_periods_for_frequency,
)


class TestSeasonalPeriodsForFrequency(unittest.TestCase):
    def test_fixed_step_frequencies(self):
        self.assertEqual(seasonal_periods_for_frequency("10s"), [6, 360])
        self.assertEqual(seasonal_periods_for_frequency("5min"), [12, 288, 2016])
        self.assertEqual(seasonal_periods_for_frequency("15min"), [4, 96, 672])
        self.assertEqual(seasonal_periods_for_frequency("h"), [24, 168])
        self.assertEqual(seasonal_periods_for_frequency("D"), [7, 364])

    def test_calendar_frequencies(self):
        self.assertEqual(seasonal_periods_for_frequency("W"), [52])
        self.assertEqual(seasonal_periods_for_frequency("MS"), [12])
        self.assertEqual(seasonal_periods_for_frequency("QS"), [4])
        self.assertEqual(seasonal_periods_for_frequency("B"), [5, 260])
        self.assertEqual(seasonal_periods_for_frequency("YS"), [])

    def test_unknown_frequency_and_history_limit(self):
        self.assertEqual(seasonal_periods_for_frequency("infer"), [])
        self.assertEqual(seasonal_periods_for_frequency(None), [])
        self.assertEqual(seasonal_periods_for_frequency("5min", max_period=1000), [12, 288])
        self.assertEqual(seasonal_periods_for_frequency("D", max_period=100), [7])


class TestFrequencySeasonalityContext(unittest.TestCase):
    def test_draws_include_the_frequency_cycle_only_inside_the_context(self):
        random.seed(0)
        outside = {seasonal_int() for _ in range(3000)}
        self.assertNotIn(360, outside)
        with frequency_seasonality("10s"):
            inside = [seasonal_int() for _ in range(3000)]
        share = inside.count(360) / len(inside)
        self.assertGreater(share, 0.08)
        self.assertLess(share, 0.25)
        self.assertNotIn(360, {seasonal_int() for _ in range(3000)})

    def test_size_limits_still_hold(self):
        random.seed(0)
        with frequency_seasonality("5min"):
            self.assertLessEqual(max(seasonal_int(very_small=True) for _ in range(1000)), 30)
            self.assertLessEqual(max(seasonal_int(small=True) for _ in range(1000)), 364)

    def test_state_is_restored_after_an_error(self):
        with self.assertRaises(RuntimeError):
            with frequency_seasonality("h"):
                raise RuntimeError("search failed")
        self.assertEqual(seasonal._frequency_seasonal_periods.get(), ())

    def test_overlapping_threads_keep_their_own_cycles(self):
        # interleave two contexts: each thread must read only its own set, and nothing leaks out
        first_entered, second_entered, first_exited = (threading.Event() for _ in range(3))
        observed = {}

        def first_search():
            with frequency_seasonality("10s"):
                first_entered.set()
                second_entered.wait(5)
                observed["first"] = seasonal._frequency_seasonal_periods.get()
            first_exited.set()

        def second_search():
            first_entered.wait(5)
            with frequency_seasonality("h"):
                second_entered.set()
                first_exited.wait(5)
                observed["second"] = seasonal._frequency_seasonal_periods.get()

        threads = [threading.Thread(target=first_search), threading.Thread(target=second_search)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(10)
        self.assertEqual(observed, {"first": (6, 360), "second": (24, 168)})
        self.assertEqual(seasonal._frequency_seasonal_periods.get(), ())

    def test_seeded_draws_unchanged_without_a_known_frequency(self):
        random.seed(5)
        plain = [seasonal_int() for _ in range(50)]
        random.seed(5)
        with frequency_seasonality("infer"):
            unknown = [seasonal_int() for _ in range(50)]
        self.assertEqual(plain, unknown)


GENETIC_GENERATIONS = 3


class TestSearchTemplatesUseFrequency(unittest.TestCase):
    def test_random_template_draws_the_ten_second_hourly_lag(self):
        random.seed(0)
        np.random.seed(0)
        with frequency_seasonality("10s"):
            template = RandomTemplate(200, model_list=["SeasonalNaive"])
        self.assertTrue(template["ModelParameters"].str.contains('"lag_1": 360').any())

    def test_genetic_generations_draw_the_inferred_frequency_cycle(self):
        # frequency="infer" leaves the starting template with only the fixed lag table
        # (random ints stop at 100), so a 360 lag can only come from a genetic generation
        # that saw the inferred 10-second frequency. Every draw is forced onto the frequency
        # cycles because only a few SeasonalNaive lags are redrawn per generation.
        index = pd.date_range("2024-01-01", periods=900, freq="10s")
        cycle = np.sin(np.arange(900) * 2 * np.pi / 360)
        rng = np.random.default_rng(0)
        df = pd.DataFrame(
            {"a": 10 + cycle + rng.normal(0, 0.1, 900), "b": 5 - cycle + rng.normal(0, 0.1, 900)},
            index=index,
        )
        model = AutoTS(
            forecast_length=30,
            frequency="infer",
            # naive families only: some date-feature methods are slow on 10-second indexes
            model_list=["SeasonalNaive", "LastValueNaive", "AverageValueNaive"],
            transformer_list="superfast",
            max_generations=GENETIC_GENERATIONS,
            num_validations=0,
            random_seed=7,
            verbose=0,
        )
        with mock.patch.object(seasonal, "FREQUENCY_SEASONAL_PROBABILITY", 1.0):
            model = model.fit(df)
        self.assertEqual(model.predict().forecast.shape, (30, 2))
        tried = model.results()
        seasonal_naive = tried["Model"] == "SeasonalNaive"
        has_cycle_lag = tried["ModelParameters"].str.contains('"lag_1": 360')
        self.assertFalse((seasonal_naive & has_cycle_lag & (tried["Generation"] == 0)).any())
        self.assertTrue((seasonal_naive & has_cycle_lag & (tried["Generation"] > 0)).any())
        self.assertEqual(seasonal._frequency_seasonal_periods.get(), ())


if __name__ == "__main__":
    unittest.main()
