"""Explicit-profile, weight-free FDG PET synthesis using fdg-pet-ct-mlx."""

from __future__ import annotations

import gzip
import json
import math
import zlib
from collections.abc import Mapping
from dataclasses import dataclass, replace
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import TYPE_CHECKING, cast

import numpy as np
from medmlx_core.errors import InvalidInputError, MissingDependencyError, ModelExecutionError
from medmlx_core.files import PathLike, input_file, output_targets, publish
from medmlx_core.geometry import same_grid
from medmlx_core.outputs import artifact
from medmlx_core.typing import MlxRuntime
from medmlx_core.volumes import read_volume, write_like
from numpy.typing import NDArray

from fdg_pet_ct_mlx._core import MAX_FLOAT32

if TYPE_CHECKING:
    from nibabel import Nifti1Image

MODEL = {
    "id": "fdg-pet-ct",
    "requires_weights": False,
    "label": "Synthetic FDG PET",
    "task": "generation",
    "run": "fdg_pet_ct_mlx.medmlx:run",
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
                if label < size:
                    table[label] = tissue.suv_mean
        return tuple(table)


@dataclass(frozen=True)
class Scanner:
    """Image-space acquisition parameters; FWHM follows the three array axes in mm."""

    scatter_fraction: float
    randoms_fraction: float
    fwhm_mm: tuple[float, float, float]
    counts_per_suv: float


# NIfTI spatial unit code (low three bits of ``xyzt_units``) -> millimeters per unit.
# 0 is unspecified, taken as millimeters; 1 is meter, 2 millimeter, 3 micron.
_UNIT_TO_MM = {0: 1.0, 1: 1000.0, 2: 1.0, 3: 0.001}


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


def _load_label_ids(image: Nifti1Image) -> NDArray[np.uint8]:
    """Validate scaled source values in slabs and retain only uint8 MAISI IDs.

    The image's persistent proxy reads increasing contiguous z slabs, so compressed
    NIfTI data is not reopened and decompressed from the start for every chunk.
    Inspect the proxy's scaled dtype, since an integer file can yield fractions.
    Float64 validation preserves fractions that would disappear in float32.
    """
    shape = image.shape
    ids = np.empty(shape, dtype=np.uint8, order="F")
    # Target 8 MiB of FP64 values per chunk, with at least one XY plane.
    depth = max(1, (8 * 1024**2) // (shape[0] * shape[1] * 8))
    for start in range(0, shape[2], depth):
        section = (slice(None), slice(None), slice(start, start + depth))
        source = image.dataobj[section]
        if source.dtype.kind in "iu":
            integers = cast(NDArray[np.integer], source)
            if integers.min() < 0 or integers.max() > 200:
                raise InvalidInputError("MAISI labels must be finite integer IDs in [0, 200]")
            ids[section] = source
            continue
        if source.dtype.kind != "f":
            raise InvalidInputError("MAISI labels must be finite integer IDs in [0, 200]")
        values = np.asarray(source, dtype=np.float64)
        if (
            not np.isfinite(values).all()
            or (values < 0).any()
            or (values > 200).any()
            or (values != np.floor(values)).any()
        ):
            raise InvalidInputError("MAISI labels must be finite integer IDs in [0, 200]")
        ids[section] = values
    return ids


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
    count_level = _number(count_level, "count_level", positive=True)
    if type(seed) is not int or not 0 <= seed <= 4294967294:
        raise InvalidInputError("seed must be an integer in [0, 4294967294]")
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
    try:
        import nibabel as nib
        from nibabel.filebasedimages import ImageFileError
        from nibabel.spatialimages import HeaderDataError
    except ImportError as error:
        raise MissingDependencyError(
            "Reinstall fdg-pet-ct-mlx to restore its NIfTI I/O dependency.",
        ) from error
    read_errors = (
        OSError,
        ValueError,
        ImageFileError,
        HeaderDataError,
        EOFError,
        gzip.BadGzipFile,
        zlib.error,
    )
    try:
        segmentation = nib.load(labels, keep_file_open=True)
    except read_errors as error:
        raise InvalidInputError(f"Cannot load labels NIfTI: {error}") from error
    if not isinstance(segmentation, nib.Nifti1Image | nib.Nifti2Image):
        raise InvalidInputError("Labels must be a NIfTI image")
    unit_code = int(segmentation.header["xyzt_units"]) & 0x07
    if unit_code not in _UNIT_TO_MM:
        raise InvalidInputError(
            "Labels spatial unit code must be unspecified, meter, millimeter or micron"
        )
    if segmentation.affine is None:
        raise InvalidInputError("Labels require an affine")
    label_affine = np.array(segmentation.affine, dtype=np.float64)
    label_affine[:3] *= _UNIT_TO_MM[unit_code]
    if not same_grid(hu.shape, affine, segmentation.shape, label_affine, atol_mm=1e-5):
        raise InvalidInputError("CT and labels must share shape and affine; no resampling occurs")
    try:
        ids = _load_label_ids(segmentation)
    except read_errors as error:
        raise InvalidInputError(f"Cannot load labels NIfTI: {error}") from error
    del segmentation
    spacing = np.linalg.norm(affine[:3, :3], axis=0)
    from medmlx_core.runtime import import_mlx

    from fdg_pet_ct_mlx._core import acquire_activity, sample_activity

    mx = cast(MlxRuntime, import_mlx())
    try:
        # Let acquisition release its activity map as soon as attenuation finishes.
        pet = acquire_activity(
            sample_activity(mx.array(ids), organs, seed=seed, mx=mx, evaluate=False),
            mx.array(hu),
            scanner=scanner,
            count_level=count_level,
            spacing_mm=(float(spacing[0]), float(spacing[1]), float(spacing[2])),
            seed=seed + 1,
            mx=mx,
            validate_ct=False,
            validate_activity=False,
        )
        del ids
    except ValueError as error:
        raise InvalidInputError(str(error)) from error
    result: NDArray[np.float32] = np.asarray(pet, dtype=np.float32)
    if result.shape != hu.shape:
        raise ModelExecutionError("FDG synthesis returned invalid shape")
    # cal_min/cal_max are the CT's display range in HU; zero marks them unset for SUV.
    header = ct.header.copy()
    header["cal_min"] = header["cal_max"] = np.zeros((), np.float32)
    grid = replace(ct, header=header)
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
