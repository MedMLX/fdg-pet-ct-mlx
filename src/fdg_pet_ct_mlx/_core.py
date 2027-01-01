"""Shared native synthesis paths behind the validated public APIs and file runner."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING

from medmlx_core.typing import MlxRuntime

from fdg_pet_ct_mlx.profiles import FdgOrganProfile, FdgScannerProfile, TissueActivity

if TYPE_CHECKING:
    from mlx.core import array

# MAISI label IDs run 0..200 (200 is the body envelope label in mlx-generate-ctmr masks), so the
# lookup tables always cover at least that range.
_LOOKUP_MIN = 201
MAX_FLOAT32 = float.fromhex("0x1.fffffep127")
# Metal can flush subnormal float32 values to zero. Count scales must remain
# positive and finite in the precision used for the noise and division.
_MIN_NORMAL_FLOAT32 = 2.0**-126
# FWHM = 2*sqrt(2*ln 2) * sigma for a Gaussian (about 2.3548).
_FWHM_SIGMA = 2.0 * math.sqrt(2.0 * math.log(2.0))
# Bound 1-D Gaussian kernel radius so pathological FWHM/spacing ratios cannot OOM.
MAX_BLUR_RADIUS = 4096


def validate_count_scale(counts_per_suv: float, count_level: float) -> float:
    """Return the positive normal float32 count divisor, or reject invalid inputs."""
    if (
        not math.isfinite(counts_per_suv)
        or counts_per_suv <= 0
        or not math.isfinite(count_level)
        or count_level <= 0
    ):
        raise ValueError("counts_per_suv and count_level must be finite and positive")
    result = counts_per_suv * count_level
    if not _MIN_NORMAL_FLOAT32 <= result <= MAX_FLOAT32:
        raise ValueError("count_level * counts_per_suv must be a positive normal float32 value")
    return result


def blur_volume(
    volume: array,
    fwhm_mm: tuple[float, float, float],
    spacing_mm: tuple[float, float, float],
    mx: MlxRuntime,
) -> array:
    """Blur a 3-D volume with a separable zero-padded Gaussian per axis.

    Each axis is evaluated before the next is built, so one pass's temporaries are
    live at a time.
    """
    if volume.ndim != 3 or volume.size == 0:
        raise ValueError("blur volume must be a nonempty 3D array")
    if len(fwhm_mm) != 3 or any(not math.isfinite(v) or v < 0 for v in fwhm_mm):
        raise ValueError("blur FWHM must contain three finite nonnegative values")
    if len(spacing_mm) != 3 or any(not math.isfinite(v) or v <= 0 for v in spacing_mm):
        raise ValueError("blur spacing must contain three finite positive values")
    blurred = volume.astype(mx.float32)
    for axis, (fwhm, spacing) in enumerate(zip(fwhm_mm, spacing_mm, strict=True)):
        sigma = (fwhm / _FWHM_SIGMA) / spacing
        if not math.isfinite(sigma):
            raise ValueError("blur FWHM / spacing exceeds the finite range")
        if sigma < _MIN_NORMAL_FLOAT32:
            continue
        blurred = _smooth_axis(blurred, _gaussian_kernel(sigma, mx), axis, mx)
        mx.eval(blurred)
    return blurred


def _gaussian_kernel(sigma: float, mx: MlxRuntime) -> array:
    # Truncate at 3 sigma; the kernel is symmetric, so conv1d's correlation equals
    # convolution.
    scaled_radius = 3.0 * sigma
    if not math.isfinite(scaled_radius) or scaled_radius > MAX_BLUR_RADIUS:
        raise ValueError(
            f"blur FWHM / spacing exceeds the maximum kernel radius ({MAX_BLUR_RADIUS} voxels)"
        )
    radius = max(1, math.ceil(scaled_radius))
    axis = mx.arange(-radius, radius + 1, dtype=mx.float32)
    scaled = axis / mx.array(sigma, dtype=mx.float32)
    kernel = mx.exp(mx.array(-0.5, dtype=mx.float32) * scaled**2)
    return kernel / mx.sum(kernel)


def _smooth_axis(volume: array, kernel: array, axis: int, mx: MlxRuntime) -> array:
    # MLX convolutions are channels-last: (batch, length, channels). Fold every
    # other axis into the batch and use a single channel.
    moved = mx.moveaxis(volume, axis, -1)
    length = moved.shape[-1]
    flat = mx.reshape(moved, (-1, length, 1))
    weight = mx.reshape(kernel, (1, -1, 1))
    pad = kernel.shape[0] // 2
    out = mx.conv1d(flat, weight, padding=pad)
    return mx.moveaxis(mx.reshape(out, moved.shape), -1, axis)


def _sample_uptake(ids: array, means: array, stds: array, noise: array, mx: MlxRuntime) -> array:
    return mx.maximum(means[ids] + stds[ids] * noise, mx.array(0.0, dtype=mx.float32))


def _attenuate(activity: array, ct_hu: array, mx: MlxRuntime) -> array:
    hu = ct_hu.astype(mx.float32)
    shifted = (hu + mx.array(1000.0, dtype=mx.float32)) / mx.array(1000.0, dtype=mx.float32)
    mu = mx.clip(shifted, 0.0, 3.0)
    residual = mx.exp(mx.array(-0.02, dtype=mx.float32) * mu)
    return activity.astype(mx.float32) * residual


def _add_count_noise(
    volume: array, noise: array, counts_per: array, mx: MlxRuntime
) -> tuple[array, array]:
    lam = volume * counts_per
    zero = mx.array(0.0, dtype=mx.float32)
    raw_counts = lam + mx.sqrt(mx.maximum(lam, zero)) * noise
    counts = mx.maximum(raw_counts, zero)
    suv = counts / counts_per
    valid = mx.all(mx.isfinite(lam) & mx.isfinite(raw_counts) & mx.isfinite(suv) & (suv >= 0))
    return suv, valid


def sample_activity(
    ids: array,
    profile: FdgOrganProfile,
    *,
    seed: int,
    mx: MlxRuntime,
    evaluate: bool = True,
) -> array:
    """Sample from validated int32 IDs or the runner's compact uint8 MAISI grid."""
    profile_labels = [label for spec in profile.tissues.values() for label in spec.maisi_labels]
    size = max(max(profile_labels, default=0) + 1, _LOOKUP_MIN)
    default = profile.tissues["unclassified_soft_tissue"]
    means_host = (*profile.lookup_table(size), default.suv_mean)
    stds_host = (
        *tissue_table(profile.tissues, size, lambda tissue: tissue.suv_std), default.suv_std
    )
    for mean_val, std_val in zip(means_host, stds_host, strict=True):
        if (
            math.isfinite(mean_val)
            and math.isfinite(std_val)
            and abs(mean_val) + abs(std_val) > MAX_FLOAT32
        ):
            raise ValueError("activity profile mean + std exceeds float32 maximum")
    # Send every ID >= size to one extra table slot holding the unclassified values, so
    # table size does not depend on the largest input ID.
    ids = mx.minimum(ids, size)
    means = mx.array(means_host, dtype=mx.float32)
    stds = mx.array(stds_host, dtype=mx.float32)
    noise = mx.random.normal(ids.shape, dtype=mx.float32, key=mx.random.key(seed))
    activity = _sample_uptake(ids, means, stds, noise, mx)
    if evaluate:
        finite = mx.all(mx.isfinite(activity))
        mx.eval(activity, finite)
        if not bool(finite.item()):
            raise ValueError("activity synthesis produced non-finite SUV values")
    return activity


def tissue_table(
    tissues: Mapping[str, TissueActivity], size: int, value: Callable[[TissueActivity], float]
) -> tuple[float, ...]:
    """Map label IDs below ``size`` to their tissue's ``value``, or the unclassified one."""
    table = [value(tissues["unclassified_soft_tissue"])] * size
    for tissue in tissues.values():
        for label in tissue.maisi_labels:
            if label < 0:
                raise ValueError("Profile MAISI label IDs must be nonnegative")
            if label < size:
                table[label] = value(tissue)
    return tuple(table)


def acquire_activity(
    activity: array,
    ct_hu: array,
    *,
    scanner: FdgScannerProfile,
    count_level: float,
    spacing_mm: tuple[float, float, float],
    seed: int,
    mx: MlxRuntime,
    validate_ct: bool,
    validate_activity: bool = True,
) -> array:
    """Acquire PET, omitting host-validated input scans for the runner while checking output.

    Generated activity is still checked: even finite profile values can overflow
    when converted to the native float32 arithmetic.
    """

    if activity.ndim != 3 or activity.size == 0 or activity.shape != ct_hu.shape:
        raise ValueError("activity and CT must share the same 3D grid and be nonempty")
    fractions = (scanner.scatter_fraction, scanner.randoms_fraction)
    if any(not math.isfinite(value) or not 0.0 <= value <= 1.0 for value in fractions):
        raise ValueError("scatter and randoms fractions must be finite and in [0, 1]")
    counts_per = validate_count_scale(scanner.counts_per_suv, count_level)
    valid_activity = (
        mx.all(mx.isfinite(activity) & (activity >= 0)) if validate_activity else None
    )
    valid_ct = mx.all(mx.isfinite(ct_hu)) if validate_ct else None
    # Evaluate stage by stage: one lazy graph for the whole acquisition keeps every
    # stage's temporaries alive until the end. The operations and their order are
    # unchanged, so the values are too.
    volume = _attenuate(activity, ct_hu, mx)
    del activity, ct_hu
    mx.eval(volume, *(value for value in (valid_activity, valid_ct) if value is not None))
    floor_fraction = scanner.scatter_fraction + scanner.randoms_fraction
    if floor_fraction > 0.0:
        volume = volume + mx.mean(volume) * mx.array(floor_fraction, dtype=mx.float32)
    volume = blur_volume(volume, scanner.fwhm_mm, spacing_mm, mx)
    noise = mx.random.normal(volume.shape, dtype=mx.float32, key=mx.random.key(seed))
    suv, finite = _add_count_noise(volume, noise, mx.array(counts_per, dtype=mx.float32), mx)
    del volume, noise
    mx.eval(suv, finite)
    if valid_activity is not None and not bool(valid_activity.item()):
        raise ValueError("activity voxels must be finite and nonnegative")
    if valid_ct is not None and not bool(valid_ct.item()):
        raise ValueError("CT voxels must be finite")
    if not bool(finite.item()):
        raise ValueError("acquisition produced non-finite SUV values")
    return suv
