"""Paper regression metrics for six Zernike coefficients.

The implementation follows compute_regression_metrics_v2 used in this study.
"""
from __future__ import annotations

import numpy as np

NOLL_INDICES = (4, 5, 6, 7, 8, 11)
SCALES_WAVES_RMS = np.array([12.0, 5.0, 5.0, 1.5, 1.5, 1.5])


def prediction_metrics(predictions: np.ndarray, targets: np.ndarray) -> dict:
    """Return paper MAE/RMSE (waves RMS) and nMAE/nRMSE (unitless).

    Inputs are [N, 6] arrays in Noll order 4, 5, 6, 7, 8, 11.
    A row with any nonfinite prediction is excluded, as in the source code.
    All targets must be finite; at least one prediction row must be finite.
    """
    prediction = np.asarray(predictions, dtype=np.float64)
    target = np.asarray(targets, dtype=np.float64)
    if prediction.ndim != 2 or prediction.shape[1] != 6 or prediction.shape != target.shape or len(prediction) == 0:
        raise ValueError('predictions and targets must have the same nonempty [N, 6] shape')
    if not np.all(np.isfinite(target)):
        raise ValueError('targets must be finite')
    valid = np.all(np.isfinite(prediction), axis=1)
    if not np.any(valid):
        raise ValueError('no sample has finite predictions')
    residual = prediction[valid] - target[valid]
    normalized = residual / SCALES_WAVES_RMS[None, :]
    per_mode_mae = np.mean(np.abs(residual), axis=0)
    per_mode_rmse = np.sqrt(np.mean(np.square(residual), axis=0))
    return {
        'sample_count': int(len(prediction)),
        'finite_sample_count': int(np.count_nonzero(valid)),
        'per_noll_mae_waves_rms': dict(zip(map(str, NOLL_INDICES), map(float, per_mode_mae))),
        'per_noll_rmse_waves_rms': dict(zip(map(str, NOLL_INDICES), map(float, per_mode_rmse))),
        'mean_mae_waves_rms': float(np.mean(per_mode_mae)),
        'mean_rmse_waves_rms': float(np.mean(per_mode_rmse)),
        'normalized_mae': float(np.mean(np.abs(normalized))),
        'normalized_rmse': float(np.sqrt(np.mean(np.square(normalized)))),
    }
