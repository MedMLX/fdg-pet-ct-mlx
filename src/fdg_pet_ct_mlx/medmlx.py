"""Explicit-profile, weight-free FDG PET synthesis using fdg-pet-ct-mlx."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import cast

import numpy as np
from medmlx_core.declarations import EstimateImage, ModelDeclaration
from medmlx_core.errors import InvalidInputError, ModelExecutionError
from medmlx_core.files import PathLike, input_file, output_targets, publish
from medmlx_core.geometry import same_grid
from medmlx_core.outputs import artifact
from medmlx_core.volumes import StoredScalar, read_volume, write_like
from numpy.typing import NDArray

from fdg_pet_ct_mlx._core import MAX_FLOAT32

MODEL: ModelDeclaration = {
    "id": "fdg-pet-ct",
    "requires_weights": False,
    "label": "Synthetic FDG PET",
    "task": "generation",
    "run": "fdg_pet_ct_mlx.medmlx:run",
    "validate_arguments": "fdg_pet_ct_mlx.medmlx:validate_arguments",
    "estimate_peak_bytes": "fdg_pet_ct_mlx.medmlx:estimate_peak_bytes",
    "cohort": "fdg_pet_ct_mlx.medmlx:load_model",
    # Measured MLX peak for a 400x400x284 whole-body CT; larger inputs need more.
    "peak_memory_gb": 1.4,
    "readiness": "fdg_pet_ct_mlx.medmlx:readiness",
    "summary": "Weight-free PET SUV synthesis from CT, MAISI labels and explicit profiles.",
    "example_arguments": {
        "image_path": "ct.nii.gz",
        "label_map_path": "labels.nii.gz",
        "profile_path": "profile.json",
        "output_dir": "fdg_pet_out",
    },
}

_MAX_SEED = 4294967294
# Measured 400x400x284 whole-body CT (~1.4 GB / 181.8 MB per float32 volume ~= 7.7 buffers).
_REF_VOXELS = 400 * 400 * 284
_WORKING_BUFFERS = 8


def _validate_options(count_level: float, seed: int) -> float:
    """Validate count_level and seed, returning count_level as a finite positive float."""
    validated = _number(count_level, "count_level", positive=True)
    if type(seed) is not int or not 0 <= seed <= _MAX_SEED:
        raise InvalidInputError(f"seed must be an integer in [0, {_MAX_SEED}]")
    return validated


def validate_arguments(
    *,
    count_level: float = 1.0,
    seed: int = 0,
    **_: object,
) -> None:
    """Validate FDG PET synthesis options without reading files or loading MLX."""
    _validate_options(count_level, seed)


def estimate_peak_bytes(
    *,
    arguments: Mapping[str, object],
    images: Sequence[EstimateImage],
    device: Mapping[str, object] | None = None,
    reference_peak_bytes: int | None = None,
) -> int | None:
    """Estimate weight-free FDG PET MLX peak bytes from the co-registered 3D grid."""
    if type(reference_peak_bytes) is not int or reference_peak_bytes <= 0:
        return None
    if not images or len(images) > 2:
        return None
    ref_shape: list[int] | None = None
    for image in images:
        shape = image["shape"]
        if len(shape) != 3 or not all(type(n) is int and 0 < n < 2**31 for n in shape):
            return None
        if ref_shape is None:
            ref_shape = shape
        elif shape != ref_shape:
            return None
    if ref_shape is None:
        return None
    # Keep the measured 400x400x284 peak as a floor; weight-free synthesis allocates
    # full-volume float32 working buffers directly on the input grid with no resampling.
    extra = max(0, math.prod(ref_shape) - _REF_VOXELS)
    return reference_peak_bytes + 4 * _WORKING_BUFFERS * extra


@dataclass(frozen=True)
class Tissue:
    """Caller-provided activity mean and standard deviation in SUV, with MAISI IDs."""

    suv_mean: float
    suv_std: float
    maisi_labels: tuple[int, ...]


@dataclass(frozen=True)
class Organs:
    """Validated tissue profiles, including the fallback for unlisted MAISI labels."""

    tissues: Mapping[str, Tissue]

    def lookup_table(self, size: int) -> tuple[float, ...]:
        """Map labels below ``size`` to mean SUV; use the fallback for unlisted IDs."""
        table = [self.tissues["unclassified_soft_tissue"].suv_mean] * size
        for tissue in self.tissues.values():
            for label in tissue.maisi_labels:
                if label < 0:
                    raise ValueError("Profile MAISI label IDs must be nonnegative")
                if 0 <= label < size:
                    table[label] = tissue.suv_mean
        return tuple(table)


@dataclass(frozen=True)
class Scanner:
    """Image-space acquisition parameters; FWHM follows the three array axes in mm."""

    scatter_fraction: float
    randoms_fraction: float
    fwhm_mm: tuple[float, float, float]
    counts_per_suv: float


def _object(value: object, name: str, keys: set[str] | None = None) -> dict[str, object]:
    # JSON object with string keys; if ``keys`` is given they must match exactly.
    if not isinstance(value, dict) or not all(
        isinstance(key, str) for key in cast(dict[object, object], value)
    ):
        raise InvalidInputError(f"{name} must be a JSON object")
    result = cast(dict[str, object], value)
    if keys is not None and set(result) != keys:
        raise InvalidInputError(f"{name} must contain exactly: {', '.join(sorted(keys))}")
    return result


def _number(
    value: object,
    name: str,
    *,
    positive: bool = False,
    maximum: float | None = None,
) -> float:
    # JSON number (not bool): finite and >= 0, or > 0 if ``positive``; capped at ``maximum``.
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise InvalidInputError(f"{name} must be a finite number")
    result = float(value)
    if not math.isfinite(result) or result < 0 or (positive and result == 0):
        domain = "positive" if positive else "nonnegative"
        raise InvalidInputError(f"{name} must be finite and {domain}")
    if maximum is not None and result > maximum:
        raise InvalidInputError(f"{name} must be at most {maximum}")
    return result


def _profiles(path: Path) -> tuple[Organs, Scanner]:
    """Parse caller-owned profiles; no tissue statistics or scanner presets are invented."""
    try:
        raw: object = json.loads(path.read_text())
    except (OSError, ValueError) as error:
        raise InvalidInputError(f"Cannot read profile_path: {error}") from error
    profile = _object(raw, "profile", {"tissues", "scanner"})
    tissues: dict[str, Tissue] = {}
    assigned: set[int] = set()
    for name, raw_tissue in _object(profile["tissues"], "tissues").items():
        tissue = _object(raw_tissue, name, {"suv_mean", "suv_std", "maisi_labels"})
        raw_ids = tissue["maisi_labels"]
        if not isinstance(raw_ids, list):
            raise InvalidInputError(f"{name}.maisi_labels must be a list of integers")
        ids: list[int] = []
        for label in cast(list[object], raw_ids):
            if isinstance(label, bool) or not isinstance(label, int) or not 0 <= label <= 200:
                raise InvalidInputError("Profile MAISI label IDs must be integers in [0, 200]")
            if label in assigned:
                raise InvalidInputError(f"MAISI label {label} is assigned more than once")
            assigned.add(label)
            ids.append(label)
        suv_mean = _number(tissue["suv_mean"], f"{name}.suv_mean", maximum=MAX_FLOAT32)
        suv_std = _number(tissue["suv_std"], f"{name}.suv_std", maximum=MAX_FLOAT32)
        with np.errstate(over="ignore"):
            sum_overflow = suv_mean + suv_std > MAX_FLOAT32 or not np.isfinite(
                np.float32(suv_mean) + np.float32(suv_std)
            )
        if sum_overflow:
            raise InvalidInputError(
                f"{name}.suv_mean + {name}.suv_std must be representable as a finite float32"
            )
        tissues[name] = Tissue(suv_mean, suv_std, tuple(ids))
    if "unclassified_soft_tissue" not in tissues:
        raise InvalidInputError("tissues requires unclassified_soft_tissue for unlisted labels")
    scanner = _object(
        profile["scanner"],
        "scanner",
        {
            "scatter_fraction",
            "randoms_fraction",
            "fwhm_mm",
            "counts_per_suv",
        },
    )
    raw_fwhm = scanner["fwhm_mm"]
    if not isinstance(raw_fwhm, list) or len(cast(list[object], raw_fwhm)) != 3:
        raise InvalidInputError("scanner.fwhm_mm requires three axis FWHM values in mm")
    fwhm = [_number(value, "scanner.fwhm_mm") for value in cast(list[object], raw_fwhm)]
    return Organs(tissues), Scanner(
        _number(scanner["scatter_fraction"], "scatter_fraction", maximum=1),
        _number(scanner["randoms_fraction"], "randoms_fraction", maximum=1),
        (fwhm[0], fwhm[1], fwhm[2]),
        _number(scanner["counts_per_suv"], "counts_per_suv", positive=True),
    )


def _label_ids(data: NDArray[StoredScalar]) -> NDArray[np.uint8]:
    """Validate label values read at full source precision and compact to uint8 MAISI IDs."""
    if data.dtype.kind in "iu":
        integers = cast(NDArray[np.integer], data)
        if integers.min() < 0 or integers.max() > 200:
            raise InvalidInputError("MAISI labels must be finite integer IDs in [0, 200]")
        return np.asfortranarray(data, dtype=np.uint8)
    if data.dtype.kind != "f":
        raise InvalidInputError("MAISI labels must be finite integer IDs in [0, 200]")
    values = np.asarray(data, dtype=np.float64)
    if (
        not np.isfinite(values).all()
        or (values < 0).any()
        or (values > 200).any()
        or (values != np.floor(values)).any()
    ):
        raise InvalidInputError("MAISI labels must be finite integer IDs in [0, 200]")
    return np.asfortranarray(values, dtype=np.uint8)


OUTPUT_NAME = "pet.nii.gz"


def run(
    *,
    image_path: PathLike,
    label_map_path: PathLike,
    profile_path: PathLike,
    output_dir: PathLike,
    count_level: float = 1.0,
    seed: int = 0,
    overwrite: bool = False,
) -> dict[str, object]:
    """Synthesize PET SUV on the input CT grid with explicit organ and scanner profiles.

    No learned weights are used. The independent provider owns activity sampling
    and acquisition approximation. This adapter does not simulate projection
    physics/reconstruction, resample inputs, add lesions, or establish clinical validity.
    To synthesize several cases in one process, use :func:`load_model`.

    Args:
        image_path: Finite scalar 3-D NIfTI CT in HU, with spatial units in
            mm, m or micron (unset is mm).
        label_map_path: Co-registered NIfTI MAISI label map, integer IDs in [0, 200],
            with the CT shape and affine (absolute tolerance 1e-5); spatial units
            mm, m or micron (unset is mm).
        profile_path: JSON object containing exactly ``tissues`` and ``scanner``.
            Each tissue contains exactly nonnegative ``suv_mean`` and
            ``suv_std`` (SUV), each representable as a finite float32, and a list of
            globally unique integer ``maisi_labels`` in [0, 200].
            ``unclassified_soft_tissue`` is required for unlisted IDs.
            Scanner contains exactly ``scatter_fraction`` and ``randoms_fraction``
            in [0, 1], ``fwhm_mm`` as three finite nonnegative values in array-axis
            order, and finite positive ``counts_per_suv``. No profile is built in.
        output_dir: Write pet.nii.gz as float32 SUV, retaining the CT shape/affine.
        count_level: Finite positive multiplier on scanner counts_per_suv; their
            product must be a positive normal float32 value.
        seed: Integer in [0, 4294967294]. Activity uses seed; acquisition uses seed+1.
        overwrite: Replace pet.nii.gz only when true. Input/output aliases are refused.

    Returns:
        ``{"outputs": {"image": path}, "artifacts": {"image": ...}, "details": {...}}``:
        the absolute ``pet.nii.gz`` path, a ``synthetic_image`` artifact in SUV on the
        ``image_path`` grid (``image_physical``), and explicit image-space synthesis
        settings.
    """
    count_level = _validate_options(count_level, seed)
    image = input_file("image_path", image_path).resolve()
    labels = input_file("label_map_path", label_map_path).resolve()
    profile = input_file("profile_path", profile_path).resolve()
    destination = output_targets(
        output_dir, {"image": OUTPUT_NAME}, overwrite=overwrite, inputs=[image, labels, profile]
    )["image"]
    organs, scanner = _profiles(profile)
    from fdg_pet_ct_mlx.acquisition import validate_count_scale

    try:
        validate_count_scale(scanner.counts_per_suv, count_level)
    except ValueError as error:
        raise InvalidInputError(str(error)) from error
    ct = read_volume(image, role="image_path")
    hu, affine = ct.data, ct.affine
    ct_shape = hu.shape
    label_volume = read_volume(labels, role="label_map_path", dtype=None)
    if not same_grid(ct_shape, affine, label_volume.data.shape, label_volume.affine, atol_mm=1e-5):
        raise InvalidInputError("CT and labels must share shape and affine; no resampling occurs")
    ids = _label_ids(label_volume.data)
    del label_volume
    # cal_min/cal_max are the CT's display range in HU; zero marks them unset for SUV.
    header = ct.header.copy()
    header["cal_min"] = header["cal_max"] = np.zeros((), np.float32)
    # Retain only header metadata and shape for write_like so CT voxels can be freed.
    grid = replace(ct, data=np.broadcast_to(np.float32(0), ct_shape), header=header)
    del ct
    spacing = np.linalg.norm(affine[:3, :3], axis=0)
    from medmlx_core.runtime import import_mlx

    from fdg_pet_ct_mlx._core import acquire_activity, sample_activity

    mx = import_mlx()
    ids_ref = [ids]
    hu_ref = [hu]
    del ids, hu
    try:
        # Pop host arrays as each MLX copy is created so neither host volume stays
        # live during acquisition, and keep activity/CT unbound so acquire_activity
        # releases both GPU buffers right after attenuation.
        pet = acquire_activity(
            sample_activity(mx.array(ids_ref.pop()), organs, seed=seed, mx=mx, evaluate=False),
            mx.array(hu_ref.pop()),
            scanner=scanner,
            count_level=count_level,
            spacing_mm=(float(spacing[0]), float(spacing[1]), float(spacing[2])),
            seed=seed + 1,
            mx=mx,
            validate_ct=False,
            validate_activity=False,
        )
    except ValueError as error:
        raise InvalidInputError(str(error)) from error
    result: NDArray[np.float32] = np.asarray(pet, dtype=np.float32)
    del pet
    if result.shape != ct_shape:
        raise ModelExecutionError("FDG synthesis returned invalid shape")
    publish({destination: lambda path: write_like(path, result, grid, dtype=np.float32)})
    return {
        "outputs": {"image": destination.as_posix()},
        "artifacts": {
            "image": artifact(
                kind="synthetic_image",
                coordinate_space="image_physical",
                grid_of="image_path",
                units="SUV",
            )
        },
        "details": {
            "method": "image-space FDG synthesis",
            "units": "SUV",
            "seed": seed,
            "count_level": count_level,
            "shape": list(result.shape),
            "profile_path": profile.as_posix(),
            "requires_human_review": True,
        },
    }


class FdgPetModel:
    """Serial FDG PET syntheses in one process until :meth:`close`.

    There are no weights to keep. The model keeps MLX imported and its compiled
    Metal kernels warm across cases, which a one-shot run in a new process
    recompiles every time; each :meth:`run` call has the one-shot :func:`run`
    contract, and MLX's buffer cache is cleared after each call.
    """

    def __init__(self) -> None:
        """Import MLX, raising ``MissingDependencyError`` without a Metal GPU."""
        from medmlx_core.runtime import import_mlx

        self._mx = import_mlx()
        self._open = True

    def run(
        self,
        *,
        image_path: PathLike,
        label_map_path: PathLike,
        profile_path: PathLike,
        output_dir: PathLike,
        count_level: float = 1.0,
        seed: int = 0,
        overwrite: bool = False,
    ) -> dict[str, object]:
        """Synthesize PET SUV for one case; see :func:`run`.

        Raises:
            RuntimeError: The model is closed.
        """
        if not self._open:
            raise RuntimeError("FDG PET model is closed")
        try:
            return run(
                image_path=image_path, label_map_path=label_map_path,
                profile_path=profile_path, output_dir=output_dir, count_level=count_level,
                seed=seed, overwrite=overwrite,
            )
        finally:
            # Return this case's freed buffers before the next case.
            self._mx.clear_cache()

    def close(self) -> None:
        """Clear MLX's buffer cache; later :meth:`run` calls raise ``RuntimeError``."""
        self._open = False
        self._mx.clear_cache()

    def __enter__(self) -> FdgPetModel:
        """Return this model for a ``with`` block that closes it on exit."""
        return self

    def __exit__(self, *args: object) -> None:
        """Close the model."""
        self.close()


def load_model() -> FdgPetModel:
    """Prepare one process for several FDG PET syntheses, or for a MedMLX cohort.

    Close the returned model, or use it as a context manager, when done.
    """
    return FdgPetModel()


def readiness() -> dict[str, object]:
    """Check installed package metadata; profiles and input contents are validated by run."""
    try:
        version("fdg-pet-ct-mlx")
        version("nibabel")
    except PackageNotFoundError as error:
        return {
            "ready": False,
            "reason": str(error),
            "setup_hint": "Install or repair fdg-pet-ct-mlx in this Python environment.",
        }
    return {"ready": True, "reason": None, "setup_hint": None}
