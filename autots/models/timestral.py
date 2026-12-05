"""Mistral Timestral pretrained forecasters, zero-shot.

Install: `pip install git+https://github.com/mistralai/timestral.git` (not on
PyPI; Python >= 3.10, torch >= 2.4). Code is Apache-2.0; weights are under a
Modified MIT license on the Hugging Face Hub and download on first use.
"""

import random

from autots.models.foundation_base import FoundationModelBase


class Timestral(FoundationModelBase):
    """Zero-shot Timestral forecasts via `timestral.TimestralForecaster`.

    Args:
        checkpoint (str): one of `checkpoint_aliases` keys, or a hub repo id / local path
        context_length (int): most recent observations used (model trained to 32768)
        regression_type (str): 'User' passes future_regressor as known-future covariates
        joint_series (bool): forecast all series as variates of one item
        device (str): None for auto (cuda > cpu; MPS rejects its float64 ops)
        batch_size (int): series per forward pass
        cache_dir (str): Hugging Face cache override
    """

    checkpoint_aliases = {
        "Timestral-5M": "mistralai/Timestral-5M",
        "Timestral-28M": "mistralai/Timestral-28M",
        "Timestral-123M": "mistralai/Timestral-123M",
        "Timestral-209M": "mistralai/Timestral-209M",
    }
    default_checkpoint = "Timestral-28M"

    def __init__(self, name: str = "Timestral", **kwargs):
        FoundationModelBase.__init__(self, name=name, **kwargs)

    def _load_backend(self, repo_id, device):
        from timestral import TimestralForecaster

        return TimestralForecaster.from_pretrained(
            repo_id, device=device, cache_dir=self.cache_dir
        )

    def _infer_quantiles(self, pipeline, context, prediction_length, known_covariates):
        # context was already trimmed to context_length at fit, so the forecaster's
        # own max_context (trained length) never truncates further
        forecast = pipeline.forecast(
            context,
            prediction_length=prediction_length,
            known_covariates=known_covariates,
        )
        return list(forecast.quantile_levels), forecast.quantiles.float().cpu().numpy()

    def get_new_params(self, method: str = 'random'):
        """Weighted random params; never imports the backend.

        Non-deep search skips Timestral-209M and 16384 context (slow, rarely won on the
        chain11 GIFT-Eval search; 16384 caused its one wall-clock timeout) and
        mostly skips 5M (never in a winning model there).
        """
        checkpoints = list(self.checkpoint_aliases.keys())
        contexts = [512, 2048, 16384]
        if method in ("fast", "superfast"):
            weights = [0.4, 0.6, 0.0, 0.0]
            context_weights = [0.5, 0.5, 0.0]
        elif "deep" in method:
            weights = [0.1, 0.4, 0.3, 0.2]
            context_weights = [0.25, 0.5, 0.25]
        else:
            weights = [0.1, 0.65, 0.25, 0.0]
            context_weights = [0.3, 0.7, 0.0]
        return {
            "checkpoint": random.choices(checkpoints, weights)[0],
            "context_length": random.choices(contexts, context_weights)[0],
            "regression_type": self._regression_type_choice(method),
            "joint_series": random.choices([False, True], [0.75, 0.25])[0],
        }
