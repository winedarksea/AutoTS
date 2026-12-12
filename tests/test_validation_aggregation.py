# -*- coding: utf-8 -*-
"""Validation-round aggregation and per-series scoring used by model selection."""
import unittest

import numpy as np
import pandas as pd

from autots.evaluator.auto_model import (
    TemplateEvalObject,
    generate_score,
    generate_score_per_series,
    validation_aggregation,
)

CUSTOM_ONLY_WEIGHTING = {'custom_weighting': 1}


def result_rows(rows):
    """rows: list of (model_id, validation_round, custom_value, smape_value)."""
    frame = pd.DataFrame(
        [
            {
                'ID': model_id,
                'Model': 'M_' + model_id,
                'ModelParameters': '{}',
                'TransformationParameters': '{}',
                'Ensemble': 0,
                'Runs': 1,
                'ValidationRound': validation_round,
                'custom': custom,
                'custom_weighted': custom,
                'smape': smape,
                'smape_weighted': smape,
                # distinct per model: per-series scoring de-duplicates on it
                'mae': custom,
                'mae_weighted': custom,
                'spl': 1.0,
                'spl_weighted': 1.0,
                'Score': 1.0,
                'Exceptions': np.nan,
                'TotalRuntime': pd.Timedelta(seconds=1),
                'TotalRuntimeSeconds': 1.0,
            }
            for model_id, validation_round, custom, smape in rows
        ]
    )
    return TemplateEvalObject(model_results=frame)


def aggregate(rows, metric_weighting=CUSTOM_ONLY_WEIGHTING):
    return validation_aggregation(
        result_rows(rows), metric_weighting=metric_weighting
    ).model_results.set_index('ID')


def eligible_best(aggregated, num_validations, metric_weighting=CUSTOM_ONLY_WEIGHTING):
    """Mirror AutoTS selection: full-round models only, lowest re-score wins."""
    eligible = aggregated[aggregated['Runs'] >= num_validations + 1].reset_index()
    scores = generate_score(
        eligible, metric_weighting=metric_weighting, num_validations=num_validations
    )
    return eligible['ID'].iloc[int(np.argmin(scores.to_numpy()))]


class TestValidationAggregation(unittest.TestCase):
    def test_round_with_nan_objective_does_not_count(self):
        aggregated = aggregate(
            [('a', 0, 0.3, 1), ('a', 1, np.nan, 1), ('b', 0, 0.6, 1), ('b', 1, 0.6, 1)]
        )
        self.assertEqual(aggregated.loc['a', 'Runs'], 1)
        self.assertEqual(aggregated.loc['b', 'Runs'], 2)
        # before the fix 'a' kept its one good round (mean 0.3) with Runs 2 and won
        self.assertEqual(eligible_best(aggregated, num_validations=1), 'b')

    def test_infinite_objective_does_not_count(self):
        aggregated = aggregate(
            [('a', 0, 0.3, 1), ('a', 1, np.inf, 1), ('b', 0, 0.6, 1), ('b', 1, 0.6, 1)]
        )
        self.assertEqual(aggregated.loc['a', 'Runs'], 1)
        self.assertEqual(eligible_best(aggregated, num_validations=1), 'b')

    def test_duplicated_round_does_not_mask_a_missing_one(self):
        aggregated = aggregate(
            [('a', 0, 0.3, 1), ('a', 0, 0.3, 1), ('b', 0, 0.6, 1), ('b', 1, 0.6, 1)]
        )
        self.assertEqual(aggregated.loc['a', 'Runs'], 1)
        self.assertEqual(eligible_best(aggregated, num_validations=1), 'b')

    def test_round_no_model_can_score_is_dropped_for_all(self):
        aggregated = aggregate(
            [
                ('a', 0, 0.3, 1),
                ('a', 1, np.nan, 1),
                ('b', 0, 0.6, 1),
                ('b', 1, np.nan, 1),
            ]
        )
        self.assertEqual(aggregated['Runs'].max(), 1)
        self.assertAlmostEqual(aggregated.loc['a', 'custom'], 0.3)

    def test_unweighted_nan_metric_is_ignored(self):
        # smape carries no weight here, so its NaN must not drop the round
        aggregated = aggregate(
            [('a', 0, 0.3, np.nan), ('a', 1, 0.4, 1), ('b', 0, 0.6, 1)]
        )
        self.assertEqual(aggregated.loc['a', 'Runs'], 2)

    def test_without_weighting_keeps_old_behaviour(self):
        aggregated = aggregate(
            [('a', 0, 0.3, 1), ('a', 1, np.nan, 1)], metric_weighting=None
        )
        self.assertEqual(aggregated.loc['a', 'Runs'], 2)


class TestPerSeriesScoreFallback(unittest.TestCase):
    def per_series_results(self):
        index = pd.Index(['good', 'bad'], name='ID')
        results = result_rows([('good', 0, 0.1, 1), ('bad', 0, 0.9, 1)])
        results.per_series_mae = pd.DataFrame(
            {'s1': [1.0, 3.0], 's2': [2.0, 1.0]}, index=index
        )
        results.per_series_spl = pd.DataFrame(
            {'s1': [1.0, 2.0], 's2': [4.0, 1.0]}, index=index
        )
        return results

    def test_custom_only_weighting_ranks_series_by_mae_plus_spl(self):
        scores = generate_score_per_series(
            self.per_series_results(), CUSTOM_ONLY_WEIGHTING, total_validations=1
        )
        self.assertFalse((scores == 0).all().all())
        self.assertEqual(scores['s1'].idxmin(), 'good')
        self.assertEqual(scores['s2'].idxmin(), 'bad')

    def test_weighted_per_series_metric_is_unchanged(self):
        scores = generate_score_per_series(
            self.per_series_results(), {'mae_weighting': 1}, total_validations=1
        )
        np.testing.assert_allclose(scores.loc['good'].to_numpy(), [1.0, 2.0])


if __name__ == '__main__':
    unittest.main()
