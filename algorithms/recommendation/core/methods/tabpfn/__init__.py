"""TabPFN prediction from case responses and one current probe batch.

The optional TabPFN package and model artifacts are not loaded on import.
"""

from .predictor import feature_table, predict_from_probes

__all__ = ["feature_table", "predict_from_probes"]
