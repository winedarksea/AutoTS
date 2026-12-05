"""Amazon Chronos pretrained forecasters (Chronos-2 and Chronos-3), zero-shot.

Install: `pip install chronos-forecasting` (Python >= 3.10, torch). Weights are
Apache-2.0 and download to the Hugging Face cache on first use.
"""

import random

import numpy as np

from autots.models.foundation_base import FoundationModelBase


class Chronos(FoundationModelBase):
    """Zero-shot Chronos forecasts via `chronos.BaseChronosPipeline`.

    One AutoTS name covers both families: Chronos-2 and Chronos-3 checkpoints share
    the same numpy predict interface.

    Args:
        checkpoint (str): one of `checkpoint_aliases` keys, or a hub repo id / local path
        context_length (int): most recent observations used (Chronos-2 caps at 8192)
        regression_type (str): 'User' passes future_regressor as known-future covariates
        joint_series (bool): forecast all series as variates of one multivariate item
        device (str): None for auto (cuda > mps for Chronos-2 only > cpu)
        batch_size (int): series per forward pass
        cache_dir (str): Hugging Face cache override
    """

    checkpoint_aliases = {
        "chronos-2-small": "autogluon/chronos-2-small",  # 28M
        "chronos-2": "amazon/chronos-2",  # 120M
        "chronos-3-tiny": "amazon/chronos-3-tiny",  # 25M
        "chronos-3-mini": "amazon/chronos-3-mini",  # 46M
        "chronos-3-small": "amazon/chronos-3-small",  # 156M
    }
    default_checkpoint = "chronos-2-small"

    def __init__(self, name: str = "Chronos", **kwargs):
        FoundationModelBase.__init__(self, name=name, **kwargs)

    def _supports_mps(self):
        # Chronos-3 runs float64 ops that MPS rejects; Chronos-2 runs on MPS
        return "chronos-2" in str(self.resolve_checkpoint())

    def _load_backend(self, repo_id, device):
        from chronos import BaseChronosPipeline

        load_kwargs = {"device_map": device}
        if self.cache_dir is not None:
            load_kwargs["cache_dir"] = self.cache_dir
        return BaseChronosPipeline.from_pretrained(repo_id, **load_kwargs)

    def _infer_quantiles(self, pipeline, context, prediction_length, known_covariates):
        context_length = min(self.context_length, pipeline.model_context_length)
        if known_covariates is None:
            inputs = context
        else:
            history_length = context.shape[-1]
            inputs = []
            for item_idx in range(context.shape[0]):
                covariates = known_covariates[item_idx]
                target = context[item_idx]
                inputs.append(
                    {
                        "target": target[0] if target.shape[0] == 1 else target,
                        "past_covariates": {
                            f"regr_{c}": covariates[c, :history_length]
                            for c in range(covariates.shape[0])
                        },
                        "future_covariates": {
                            f"regr_{c}": covariates[c, history_length:]
                            for c in range(covariates.shape[0])
                        },
                    }
                )
        predictions = pipeline.predict(
            inputs,
            prediction_length=prediction_length,
            batch_size=self.batch_size,
            context_length=context_length,
            cross_learning=False,
        )
        # each element is (V, Q, H); stack to (B, V, Q, H) then move Q last
        stacked = np.stack([p.float().cpu().numpy() for p in predictions], axis=0)
        return list(pipeline.quantiles), np.moveaxis(stacked, 2, -1)

    def get_new_params(self, method: str = 'random'):
        """Weighted random params; never imports the backend.

        Non-deep search skips the slow tail (chronos-3-small, contexts > 2048): on the
        chain11 GIFT-Eval search they rarely won and caused the one wall-clock timeout.
        Weights follow win rates there (chronos-2 overrepresented among winners).
        """
        checkpoints = list(self.checkpoint_aliases.keys())
        contexts = [512, 2048, 8192]
        if method in ("fast", "superfast"):
            weights = [0.6, 0.0, 0.4, 0.0, 0.0]
            context_weights = [0.5, 0.5, 0.0]
        elif "deep" in method:
            weights = [0.25, 0.25, 0.2, 0.15, 0.15]
            context_weights = [0.25, 0.5, 0.25]
        else:
            weights = [0.3, 0.35, 0.25, 0.1, 0.0]
            context_weights = [0.3, 0.7, 0.0]
        return {
            "checkpoint": random.choices(checkpoints, weights)[0],
            "context_length": random.choices(contexts, context_weights)[0],
            "regression_type": self._regression_type_choice(method),
            "joint_series": random.choices([False, True], [0.75, 0.25])[0],
        }
