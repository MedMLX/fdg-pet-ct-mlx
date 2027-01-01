"""Image-space approximation of a reconstructed PET volume.

This applies simple multiplicative, additive, blur and noise steps directly to the
SUV image. It does not simulate projection physics, attenuation correction or
reconstruction.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from medmlx_core.typing import MlxRuntime

from fdg_pet_ct_mlx._core import (
    MAX_BLUR_RADIUS,
    acquire_activity,
    blur_volume,
    validate_count_scale,
)
from fdg_pet_ct_mlx.profiles import FdgScannerProfile

if TYPE_CHECKING:
    from mlx.core import array

__all__ = ["MAX_BLUR_RADIUS", "apply_acquisition_model", "gaussian_blur", "validate_count_scale"]


def apply_acquisition_model(
    activity: array,
    ct_hu: array,
    *,
    scanner: FdgScannerProfile,
    count_level: float,
    spacing_mm: tuple[float, float, float],
    seed: int,
    mx: MlxRuntime,
) -> array:
    """Turn a synthetic activity volume into a PET-like SUV volume.

    Steps, in order, all in float32:

    1. Multiply by a CT-dependent factor ``exp(-0.02 * clip((HU + 1000) / 1000, 0, 3))``.
       This is a fixed heuristic, not a physical attenuation model: air gives 1.0 and
       HU of 2000 or more gives about 0.94.
    2. If ``scatter_fraction + randoms_fraction > 0``, add a uniform offset equal to
       that sum times the mean of the whole volume (background voxels included, so the
       offset depends on the grid extent).
    3. Blur with ``gaussian_blur`` using ``scanner.fwhm_mm`` and ``spacing_mm``.
    4. Convert to expected counts ``lam = SUV * counts_per_suv * count_level``, draw
       ``max(lam + sqrt(max(lam, 0)) * N(0, 1), 0)`` (a Gaussian approximation to
       Poisson noise, independent per voxel), and divide back by the same factor.

    Args:
        activity: Finite nonnegative SUV volume, shape ``(X, Y, Z)``.
        ct_hu: Finite CT in Hounsfield units on the same grid and in the same axis order as
            ``activity``. Registration and resampling are the caller's job.
        scanner: Scatter/randoms fractions in [0, 1], nonnegative finite blur FWHM,
            and positive finite counts per SUV.
        count_level: Positive finite multiplier on ``scanner.counts_per_suv``. Their
            product must be representable as a positive normal float32 value.
        spacing_mm: Finite positive voxel spacing in mm for each array axis.
        seed: Seed for the noise draw. Add ``2**32`` to the activity seed to
            avoid reusing an activity noise field.
        mx: The ``mlx.core`` module.

    Returns:
        Evaluated finite float32 SUV array with the shape of ``activity``. Counts are
        floored at zero before division. Float32 overflow raises an error.

    Raises:
        ValueError: If the grids, input voxels, scanner parameters, count scale or
            resulting SUV values are invalid.
    """
    return acquire_activity(
        activity,
        ct_hu,
        scanner=scanner,
        count_level=count_level,
        spacing_mm=spacing_mm,
        seed=seed,
        mx=mx,
        validate_ct=True,
    )


def gaussian_blur(
    volume: array,
    fwhm_mm: tuple[float, float, float],
    spacing_mm: tuple[float, float, float],
    mx: MlxRuntime,
) -> array:
    """Blur a volume with a separable Gaussian, one 1-D pass per array axis.

    For each axis, ``sigma = fwhm / (2 * sqrt(2 * ln 2)) / spacing`` in voxels. The
    kernel is truncated at ``ceil(3 * sigma)`` voxels (at least 1, at most
    ``MAX_BLUR_RADIUS``) and normalized to sum to 1. The volume is zero-padded, so
    values near the borders are pulled toward zero. An axis with zero FWHM is skipped.

    Args:
        volume: Nonempty 3-D array.
        fwhm_mm: Finite nonnegative blur FWHM in mm for each array axis.
        spacing_mm: Finite positive voxel spacing in mm for each array axis.
        mx: The ``mlx.core`` module.

    Returns:
        Float32 array with the shape of ``volume``, already evaluated.

    Raises:
        ValueError: If the volume shape, FWHM, spacing or kernel radius is invalid.
    """
    blurred = blur_volume(volume, fwhm_mm, spacing_mm, mx)
    mx.eval(blurred)
    return blurred
