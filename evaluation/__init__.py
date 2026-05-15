"""
Evaluation module for Left Atrium Segmentation Pipeline.

This module provides evaluation utilities and metrics computation.
"""

from evaluation.evaluate import (
    Evaluator,
    evaluate_model,
    generate_predictions,
)

__all__ = [
    "Evaluator",
    "evaluate_model",
    "generate_predictions",
]
