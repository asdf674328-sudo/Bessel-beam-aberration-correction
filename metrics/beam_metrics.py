"""Standalone optical beam metrics from the frozen optical quality metric contract.

Functions below preserve the source calculations. Input images are 2-D measured
intensity arrays. Center coordinates are (x column, y row) in pixels.
Outputs are unitless except FWHM and radial coordinates, which are pixels.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.optimize import least_squares
from scipy.signal import find_peaks
from scipy.special import j0


def load_contract() -> dict:
    """Return the frozen numerical parameters from beam_contract.json."""
    return json.loads(Path(__file__).with_name('beam_contract.json').read_text(encoding='utf-8'))


def main_lobe_center(image: np.ndarray, smoothing_sigma_px: float = 6.0,
                     refinement_radius_px: float = 32.0) -> tuple[float, float]:
    """Return the per-frame main-lobe center (x, y) in image pixels."""
    array = np.asarray(image, dtype=np.float64)
    if array.ndim != 2 or not np.isfinite(array).all() or float(array.sum()) <= np.finfo(np.float64).eps:
        raise ValueError('image must be a nonempty finite 2-D intensity array')
    if smoothing_sigma_px <= 0 or refinement_radius_px <= 0:
        raise ValueError('center parameters must be positive')
    smoothed = gaussian_filter(array, sigma=float(smoothing_sigma_px), mode='nearest')
    peak_y, peak_x = np.unravel_index(int(np.argmax(smoothed)), smoothed.shape)
    radius = int(math.ceil(refinement_radius_px))
    x0, x1 = max(0, peak_x-radius), min(array.shape[1], peak_x+radius+1)
    y0, y1 = max(0, peak_y-radius), min(array.shape[0], peak_y+radius+1)
    local = array[y0:y1, x0:x1]
    yy, xx = np.ogrid[y0:y1, x0:x1]
    mask = (xx-peak_x)**2 + (yy-peak_y)**2 <= refinement_radius_px**2
    weights = np.where(mask, local, 0.0)
    total = float(weights.sum())
    if total <= np.finfo(np.float64).eps:
        return float(peak_x), float(peak_y)
    xp, yp = weights.sum(axis=0), weights.sum(axis=1)
    return (float(np.dot(np.arange(x0, x1, dtype=np.float64), xp)/total),
            float(np.dot(np.arange(y0, y1, dtype=np.float64), yp)/total))


# Input: 2-D intensity, center (x,y) px, annulus radii px. Output: median background intensity.
def _annulus_background(image: np.ndarray, center: Sequence[float], inner: int, outer: int) -> float:
    cx, cy = map(float, center)
    margin = int(math.ceil(outer)) + 2
    x0, x1 = max(0, int(math.floor(cx)) - margin), min(image.shape[1], int(math.floor(cx)) + margin + 1)
    y0, y1 = max(0, int(math.floor(cy)) - margin), min(image.shape[0], int(math.floor(cy)) + margin + 1)
    local = image[y0:y1, x0:x1]
    yy, xx = np.indices(local.shape, dtype=np.float64)
    rr = np.hypot(xx + x0 - cx, yy + y0 - cy)
    values = local[(rr >= inner) & (rr <= outer)]
    return 0.0 if values.size == 0 else float(np.median(values))

# Input: 2-D intensity, center (x,y) px, radius px. Output: radius bins px and mean intensity per bin.
def _radial_profile(image: np.ndarray, center: Sequence[float], radius: int) -> tuple[np.ndarray, np.ndarray]:
    cx, cy = map(float, center)
    margin = int(radius) + 3
    x0, x1 = max(0, int(math.floor(cx)) - margin), min(image.shape[1], int(math.floor(cx)) + margin + 1)
    y0, y1 = max(0, int(math.floor(cy)) - margin), min(image.shape[0], int(math.floor(cy)) + margin + 1)
    local = image[y0:y1, x0:x1]
    yy, xx = np.indices(local.shape, dtype=np.float64)
    bins = np.floor(np.hypot(xx + x0 - cx, yy + y0 - cy)).astype(np.int32)
    valid = bins <= radius
    selected = bins[valid]
    sums = np.bincount(selected.ravel(), weights=local[valid].ravel(), minlength=radius + 1)
    counts = np.bincount(selected.ravel(), minlength=radius + 1)
    profile = np.divide(sums, counts, out=np.zeros_like(sums, dtype=np.float64), where=counts > 0)
    return np.arange(radius + 1, dtype=np.float64), profile

# Input: radial mean intensity and peak search radius px. Output: FWHM diameter px or None.
def _radial_fwhm(profile: np.ndarray, peak_search_radius: int) -> float | None:
    peak_index = int(np.argmax(profile[: min(peak_search_radius, len(profile))]))
    peak = float(profile[peak_index])
    if peak <= 0:
        return None
    half = peak / 2.0
    for index in range(peak_index + 1, len(profile)):
        if profile[index] <= half:
            y1, y2 = float(profile[index - 1]), float(profile[index])
            radius = float(index) if abs(y2 - y1) < 1e-12 else float(index - 1) + (half - y1) / (y2 - y1)
            return float(2.0 * radius)
    return None

# Input: radial mean intensity and frozen peak settings. Output: peak radii px and unitless peak/main ratios.
def _sidelobes(profile: np.ndarray, settings: Mapping[str, Any]) -> dict[str, Any]:
    peak_search = int(settings["main_peak_search_radius_px"])
    main_index = int(np.argmax(profile[: min(peak_search, len(profile))]))
    main_peak = float(profile[main_index])
    if main_peak <= 0:
        return {"main_peak_radius_px": None, "first_minimum_radius_px": None, "sidelobes": []}
    normalized = profile / main_peak
    minimum_skip = int(settings["minimum_skip_after_main_peak_px"])
    minima, _ = find_peaks(
        -normalized[main_index + minimum_skip :],
        prominence=float(settings["minimum_prominence_normalized"]),
        distance=int(settings["minimum_distance_px"]),
    )
    if len(minima) == 0:
        return {"main_peak_radius_px": float(main_index), "first_minimum_radius_px": None, "sidelobes": []}
    first_minimum = int(minima[0]) + main_index + minimum_skip
    sidelobe_skip = int(settings["sidelobe_skip_after_first_minimum_px"])
    peaks, _ = find_peaks(
        normalized[first_minimum + sidelobe_skip :],
        prominence=float(settings["sidelobe_prominence_normalized"]),
        distance=int(settings["sidelobe_distance_px"]),
    )
    peaks = peaks + first_minimum + sidelobe_skip
    count = int(settings["sidelobe_count"])
    return {
        "main_peak_radius_px": float(main_index),
        "first_minimum_radius_px": float(first_minimum),
        "sidelobes": [
            {"order": order, "radius_px": float(index), "peak_to_main_ratio": float(normalized[index])}
            for order, index in enumerate(peaks[:count], start=1)
        ],
    }

# Input: 2-D intensity, center (x,y) px, disk radius px. Output: summed intensity within disk.
def _disk_energy(image: np.ndarray, center: Sequence[float], radius: float) -> float:
    cx, cy = map(float, center)
    margin = int(math.ceil(radius)) + 2
    x0, x1 = max(0, int(math.floor(cx)) - margin), min(image.shape[1], int(math.floor(cx)) + margin + 1)
    y0, y1 = max(0, int(math.floor(cy)) - margin), min(image.shape[0], int(math.floor(cy)) + margin + 1)
    local = image[y0:y1, x0:x1]
    yy, xx = np.indices(local.shape, dtype=np.float64)
    mask = np.hypot(xx + x0 - cx, yy + y0 - cy) <= radius
    return float(local[mask].sum())

# Input: 2-D intensity, center (x,y) px, radius px. Output: unitless RMS error and score.
def _circular_symmetry(image: np.ndarray, center: Sequence[float], radius: int) -> dict[str, float | None]:
    cx, cy = map(float, center)
    margin = int(radius) + 3
    x0, x1 = max(0, int(math.floor(cx)) - margin), min(image.shape[1], int(math.floor(cx)) + margin + 1)
    y0, y1 = max(0, int(math.floor(cy)) - margin), min(image.shape[0], int(math.floor(cy)) + margin + 1)
    local = image[y0:y1, x0:x1]
    yy, xx = np.indices(local.shape, dtype=np.float64)
    bins = np.floor(np.hypot(xx + x0 - cx, yy + y0 - cy)).astype(np.int32)
    valid = bins <= radius
    selected, values = bins[valid], local[valid]
    sums = np.bincount(selected.ravel(), weights=values.ravel(), minlength=radius + 1)
    counts = np.bincount(selected.ravel(), minlength=radius + 1)
    means = np.divide(sums, counts, out=np.zeros_like(sums, dtype=np.float64), where=counts > 0)
    residual = values - means[selected]
    signal = float(np.sum(values**2))
    if signal <= 0:
        return {"error": None, "score": None}
    error = math.sqrt(float(np.sum(residual**2)) / signal)
    return {"error": float(error), "score": float(1.0 - error)}

# Input: observed and fitted normalized radial intensities. Output: unitless R2 and normalized error.
def _fit_quality(observed: np.ndarray, fitted: np.ndarray) -> dict[str, float | None]:
    residual = observed - fitted
    ss_res = float(np.sum(residual**2))
    ss_tot = float(np.sum((observed - float(np.mean(observed))) ** 2))
    rmse = float(np.sqrt(np.mean(residual**2)))
    span = float(np.max(observed) - np.min(observed))
    return {
        "r_squared": None if ss_tot <= 1e-15 else float(1.0 - ss_res / ss_tot),
        "rmse": rmse,
        "nrmse": None if span <= 1e-12 else float(rmse / span),
    }

# Input: first minimum radius px. Output: initial radial spatial frequency rad/px.
def _initial_k(first_minimum: float | None) -> float:
    return 2.4048255577 / float(first_minimum) if first_minimum is not None and first_minimum > 1 else 0.12

# Input: radii px, radial intensities and frozen fit bounds. Output: J0-squared fit and unitless R2.
def _fit_j0_squared(radius: np.ndarray, profile: np.ndarray, first_minimum: float | None, settings: Mapping[str, Any]) -> dict[str, Any]:
    observed = profile / max(float(np.max(profile)), 1e-12)
    def model(values: np.ndarray) -> np.ndarray:
        return values[0] * j0(values[1] * radius) ** 2 + values[2]
    result = least_squares(
        lambda values: model(values) - observed,
        x0=np.array([1.0, _initial_k(first_minimum), 0.0]),
        bounds=(np.asarray(settings["lower_bounds"], dtype=np.float64), np.asarray(settings["upper_bounds"], dtype=np.float64)),
    )
    return {"success": bool(result.success), "amplitude": float(result.x[0]), "k_r_rad_per_px": float(result.x[1]), "offset": float(result.x[2]), **_fit_quality(observed, model(result.x))}

# Input: radii px, radial intensities and frozen fit bounds. Output: Bessel-Gauss fit diagnostics.
def _fit_bessel_gauss(radius: np.ndarray, profile: np.ndarray, first_minimum: float | None, settings: Mapping[str, Any]) -> dict[str, Any]:
    observed = profile / max(float(np.max(profile)), 1e-12)
    def model(values: np.ndarray) -> np.ndarray:
        return values[0] * j0(values[1] * radius) ** 2 * np.exp(-2.0 * (radius / values[2]) ** 2) + values[3]
    result = least_squares(
        lambda values: model(values) - observed,
        x0=np.array([1.0, _initial_k(first_minimum), 180.0, 0.0]),
        bounds=(np.asarray(settings["lower_bounds"], dtype=np.float64), np.asarray(settings["upper_bounds"], dtype=np.float64)),
    )
    return {"success": bool(result.success), "amplitude": float(result.x[0]), "k_r_rad_per_px": float(result.x[1]), "gaussian_envelope_width_px": float(result.x[2]), "offset": float(result.x[3]), **_fit_quality(observed, model(result.x))}

# Input: 2-D intensity, center (x,y) px and frozen contract. Output: single-frame beam metrics.
def _analyze_frame_core_v1(
    image: np.ndarray, center: Sequence[float], contract: Mapping[str, Any], *, include_fits: bool,
) -> dict[str, Any]:
    geometry, radial, peak, fits = (contract[name] for name in ("geometry", "radial_profile", "peak_finding", "fits"))
    background = _annulus_background(image, center, int(geometry["background_annulus_inner_radius_px"]), int(geometry["background_annulus_outer_radius_px"]))
    corrected = np.clip(np.asarray(image, dtype=np.float64) - background, 0.0, None)
    radius, profile = _radial_profile(corrected, center, int(geometry["analysis_radius_px"]))
    width = int(radial["smoothing_width_px"])
    smoothed = np.convolve(profile, np.ones(width, dtype=np.float64) / width, mode="same")
    normalized = smoothed / max(float(np.max(smoothed)), 1e-12)
    sidelobes = _sidelobes(smoothed, peak)
    first_minimum = sidelobes["first_minimum_radius_px"]
    analysis_energy = _disk_energy(corrected, center, float(geometry["analysis_radius_px"]))
    main_energy = None if first_minimum is None else _disk_energy(corrected, center, first_minimum)
    symmetry = _circular_symmetry(corrected, center, int(geometry["symmetry_radius_px"]))
    result = {
        "background_estimate": float(background),
        "main_lobe_center_xy_px": [float(center[0]), float(center[1])],
        "fwhm_diameter_px": _radial_fwhm(smoothed, int(peak["main_peak_search_radius_px"])),
        "first_minimum_radius_px": first_minimum,
        "sidelobes": sidelobes["sidelobes"],
        "energy_within_analysis_radius": float(analysis_energy),
        "main_lobe_energy": None if main_energy is None else float(main_energy),
        "main_lobe_energy_fraction": None if main_energy is None or analysis_energy <= 0 else float(main_energy / analysis_energy),
        "circular_symmetry": {
            "analysis_radius_px": int(geometry["symmetry_radius_px"]),
            "normalized_rms_nonaxisymmetric_error": symmetry["error"],
            "score_1_minus_error": symmetry["score"],
            "interpretation": "lower error is better; higher score is better",
        },
    }
    if include_fits:
        result["j0_squared_fit"] = _fit_j0_squared(radius, normalized, first_minimum, fits["j0_squared"])
        result["bessel_gauss_fit"] = _fit_bessel_gauss(radius, normalized, first_minimum, fits["bessel_gauss"])
    return result

# Input: 2-D intensity, center (x,y) px and frozen contract. Output: all optical metrics.
def analyze_frame_v1(image: np.ndarray, center: Sequence[float], contract: Mapping[str, Any]) -> dict[str, Any]:
    return _analyze_frame_core_v1(image, center, contract, include_fits=True)

def beam_metrics(image: np.ndarray, center_xy_px: tuple[float, float] | None = None) -> dict:
    """Return symmetry error, first sidelobe ratio, J0² R² and FWHM.

    Input: a 2-D measured intensity image; optional center (x, y) in pixels.
    Output: dictionary with unitless errors, ratios and R²; FWHM in pixels.
    The frozen contract fixes background, radii, smoothing and fit bounds.
    """
    array = np.asarray(image, dtype=np.float64)
    if array.ndim != 2 or not np.isfinite(array).all():
        raise ValueError('image must be a finite 2-D array')
    center = main_lobe_center(array) if center_xy_px is None else center_xy_px
    full = analyze_frame_v1(array, center, load_contract())
    lobes = full['sidelobes']
    return {
        'center_xy_px': list(map(float, center)),
        'circular_symmetry_error': full['circular_symmetry']['normalized_rms_nonaxisymmetric_error'],
        'first_sidelobe_peak_ratio': lobes[0]['peak_to_main_ratio'] if lobes else None,
        'j0_squared_r_squared': full['j0_squared_fit']['r_squared'],
        'fwhm_diameter_px': full['fwhm_diameter_px'],
    }


def fwhm_cv(position_mean_fwhm_px: np.ndarray) -> float:
    """Return sample SD (ddof=1) / mean of position mean FWHM values.

    Input: one mean FWHM in pixels per axial position, normally 51 values.
    Output: unitless coefficient of variation (multiply by 100 for percent).
    """
    values = np.asarray(position_mean_fwhm_px, dtype=np.float64)
    if values.ndim != 1 or len(values) < 2 or not np.isfinite(values).all() or np.mean(values) <= 0:
        raise ValueError('need at least two finite positive-mean FWHM values')
    return float(np.std(values, ddof=1) / np.mean(values))
