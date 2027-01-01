"""Property-based tests covering float32 overflow, blur caps, corrupt NIfTIs, and fallback IDs."""

from __future__ import annotations

import gzip
import json
import math
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

import nibabel as nib
import numpy as np
import numpy.typing as npt
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from medmlx_core.errors import InvalidInputError
from medmlx_core.runtime import import_mlx

from fdg_pet_ct_mlx._core import MAX_BLUR_RADIUS, MAX_FLOAT32
from fdg_pet_ct_mlx.acquisition import apply_acquisition_model, gaussian_blur
from fdg_pet_ct_mlx.activity import synthesize_activity_map
from fdg_pet_ct_mlx.medmlx import Organs, Scanner, Tissue, run

if TYPE_CHECKING:
    from mlx.core import array


def _write_case(
    root: Path,
    *,
    ct_data: npt.NDArray[np.float32],
    label_data: npt.NDArray[np.generic],
    ct_affine: npt.NDArray[np.float64] | None = None,
    label_affine: npt.NDArray[np.float64] | None = None,
    tissues: dict[str, dict[str, object]] | None = None,
    fwhm_mm: tuple[float, float, float] = (0.0, 0.0, 0.0),
    counts_per_suv: float = 100.0,
) -> dict[str, str]:
    base_affine = np.diag([2.0, 3.0, 4.0, 1.0])
    ct_mat = base_affine.copy() if ct_affine is None else ct_affine.copy()
    lbl_mat = base_affine.copy() if label_affine is None else label_affine.copy()
    ct_img = nib.Nifti1Image(ct_data, ct_mat)
    ct_img.header.set_xyzt_units("mm")
    ct_path = root / "ct.nii.gz"
    nib.save(ct_img, ct_path)

    lbl_img = nib.Nifti1Image(label_data, lbl_mat)
    lbl_img.header.set_xyzt_units("mm")
    lbl_img.header.set_data_dtype(label_data.dtype)
    lbl_path = root / "labels.nii.gz"
    nib.save(lbl_img, lbl_path)

    profile: dict[str, object] = {
        "tissues": tissues
        if tissues is not None
        else {
            "unclassified_soft_tissue": {
                "suv_mean": 0.0,
                "suv_std": 0.0,
                "maisi_labels": [],
            }
        },
        "scanner": {
            "scatter_fraction": 0.0,
            "randoms_fraction": 0.0,
            "fwhm_mm": list(fwhm_mm),
            "counts_per_suv": counts_per_suv,
        },
    }
    profile_path = root / "profile.json"
    profile_path.write_text(json.dumps(profile))
    return {
        "image_path": str(ct_path),
        "label_map_path": str(lbl_path),
        "profile_path": str(profile_path),
        "output_dir": str(root / "out"),
    }


@settings(max_examples=12, deadline=None)
@given(
    frac=st.floats(min_value=0.51, max_value=0.99, allow_nan=False, allow_infinity=False),
    scale_exp=st.floats(min_value=0.0, max_value=0.45, allow_nan=False, allow_infinity=False),
)
def test_prop_float32_sum_overflow_rejected_before_execution(
    frac: float, scale_exp: float
) -> None:
    """suv_mean + suv_std exceeding MAX_FLOAT32 raises InvalidInputError before execution."""
    suv_mean = float(MAX_FLOAT32 * frac)
    suv_std = float(min(MAX_FLOAT32, MAX_FLOAT32 * (1.0 - frac + 0.05 + scale_exp)))
    if suv_mean + suv_std <= MAX_FLOAT32:
        suv_std = MAX_FLOAT32
    with tempfile.TemporaryDirectory() as tmp:
        args = _write_case(
            Path(tmp),
            ct_data=np.zeros((2, 2, 2), dtype=np.float32),
            label_data=np.ones((2, 2, 2), dtype=np.uint8),
            tissues={
                "unclassified_soft_tissue": {
                    "suv_mean": suv_mean,
                    "suv_std": suv_std,
                    "maisi_labels": [],
                }
            },
        )
        with pytest.raises(InvalidInputError, match="float32"):
            run(
                image_path=args["image_path"],
                label_map_path=args["label_map_path"],
                profile_path=args["profile_path"],
                output_dir=args["output_dir"],
            )
    mx = import_mlx()
    organs = Organs({"unclassified_soft_tissue": Tissue(suv_mean, suv_std, ())})
    with pytest.raises(ValueError, match="float32"):
        synthesize_activity_map(mx.ones((2, 2, 2), dtype=mx.int32), organs, seed=0, mx=mx)


@settings(max_examples=12, deadline=None)
@given(
    excess=st.floats(min_value=1.01, max_value=1e6, allow_nan=False, allow_infinity=False),
    axis=st.integers(min_value=0, max_value=2),
)
def test_prop_blur_radius_cap_prevents_oom(excess: float, axis: int) -> None:
    """Pathological fwhm/spacing exceeding MAX_BLUR_RADIUS raises before allocation."""
    mx = import_mlx()
    fwhm_sigma = 2.0 * math.sqrt(2.0 * math.log(2.0))
    fwhm_val = (MAX_BLUR_RADIUS * excess / 3.0) * fwhm_sigma
    fwhm = [0.0, 0.0, 0.0]
    fwhm[axis] = fwhm_val
    fwhm_tuple = (fwhm[0], fwhm[1], fwhm[2])
    vol = mx.ones((2, 2, 2), dtype=mx.float32)
    with pytest.raises(ValueError, match="maximum kernel radius"):
        gaussian_blur(vol, fwhm_tuple, (1.0, 1.0, 1.0), mx)

    with tempfile.TemporaryDirectory() as tmp:
        args = _write_case(
            Path(tmp),
            ct_data=np.zeros((2, 2, 2), dtype=np.float32),
            label_data=np.ones((2, 2, 2), dtype=np.uint8),
            ct_affine=np.eye(4),
            label_affine=np.eye(4),
            fwhm_mm=fwhm_tuple,
        )
        with pytest.raises(InvalidInputError, match="maximum kernel radius"):
            run(
                image_path=args["image_path"],
                label_map_path=args["label_map_path"],
                profile_path=args["profile_path"],
                output_dir=args["output_dir"],
            )


@settings(max_examples=12, deadline=None)
@given(
    mode=st.sampled_from(["garbage_nii", "garbage_gz", "truncated_gz", "truncated_payload"]),
    payload=st.binary(min_size=0, max_size=64),
)
def test_prop_corrupt_label_nifti_raises_invalid_input(mode: str, payload: bytes) -> None:
    """Corrupt or truncated label NIfTI files raise InvalidInputError."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        args = _write_case(
            root,
            ct_data=np.zeros((2, 3, 4), dtype=np.float32),
            label_data=np.ones((2, 3, 4), dtype=np.uint8),
        )
        if mode == "garbage_nii":
            bad = root / "corrupt.nii"
            bad.write_bytes(payload)
        elif mode == "garbage_gz":
            bad = root / "corrupt.nii.gz"
            bad.write_bytes(payload)
        elif mode == "truncated_gz":
            bad = root / "trunc.nii.gz"
            raw = Path(args["label_map_path"]).read_bytes()
            bad.write_bytes(raw[: max(1, len(raw) // 2)])
        else:
            # Valid gzip wrapping a valid NIfTI header on the CT grid with truncated voxel bytes.
            valid_nii = root / "full.nii"
            nib.save(
                nib.Nifti1Image(
                    np.ones((2, 3, 4), dtype=np.float32), np.diag([2.0, 3.0, 4.0, 1.0])
                ),
                valid_nii,
            )
            raw_nii = valid_nii.read_bytes()
            bad = root / "trunc_payload.nii.gz"
            bad.write_bytes(gzip.compress(raw_nii[:360]))

        with pytest.raises(InvalidInputError, match="label_map_path"):
            run(
                image_path=args["image_path"],
                label_map_path=str(bad),
                profile_path=args["profile_path"],
                output_dir=args["output_dir"],
            )


@settings(max_examples=12, deadline=None)
@given(
    unlisted_id=st.integers(min_value=201, max_value=2**31 - 1),
    seed=st.integers(min_value=0, max_value=10000),
)
def test_prop_large_unlisted_label_ids_route_to_unclassified(
    unlisted_id: int, seed: int
) -> None:
    """Any valid int32 label ID >= 201 routes to unclassified_soft_tissue."""
    mx = import_mlx()
    organs = Organs(
        {
            "unclassified_soft_tissue": Tissue(3.5, 0.25, ()),
            "organ": Tissue(10.0, 0.0, (1,)),
        }
    )
    large_labels = mx.full((2, 3, 4), unlisted_id, dtype=mx.int32)
    fallback_labels = mx.full((2, 3, 4), 200, dtype=mx.int32)
    actual = synthesize_activity_map(large_labels, organs, seed=seed, mx=mx)
    expected = synthesize_activity_map(fallback_labels, organs, seed=seed, mx=mx)
    np.testing.assert_array_equal(
        np.asarray(actual, dtype=np.float32), np.asarray(expected, dtype=np.float32)
    )


def test_runtime_float32_overflow_raises_invalid_input() -> None:
    """Runtime float32 overflow in acquisition raises InvalidInputError, not ValueError."""
    with tempfile.TemporaryDirectory() as tmp:
        args = _write_case(
            Path(tmp),
            ct_data=np.zeros((2, 3, 4), dtype=np.float32),
            label_data=np.ones((2, 3, 4), dtype=np.uint8),
            tissues={
                "unclassified_soft_tissue": {
                    "suv_mean": 1e37,
                    "suv_std": 0.0,
                    "maisi_labels": [],
                }
            },
            counts_per_suv=100.0,
        )
        with pytest.raises(InvalidInputError, match="non-finite"):
            run(
                image_path=args["image_path"],
                label_map_path=args["label_map_path"],
                profile_path=args["profile_path"],
                output_dir=args["output_dir"],
            )


def test_consecutive_seeds_give_independent_noise(tmp_path: Path) -> None:
    """One case's acquisition noise is not the next seed's activity noise."""
    args = _write_case(
        tmp_path,
        ct_data=np.zeros((32, 32, 32), dtype=np.float32),
        label_data=np.ones((32, 32, 32), dtype=np.uint8),
        tissues={"unclassified_soft_tissue": {
            "suv_mean": 2.0, "suv_std": 0.4, "maisi_labels": [],
        }},
    )
    scans: list[npt.NDArray[np.float32]] = []
    for seed in (7, 8):
        run(
            image_path=args["image_path"], label_map_path=args["label_map_path"],
            profile_path=args["profile_path"], output_dir=tmp_path / str(seed), seed=seed,
        )
        output = nib.load(tmp_path / str(seed) / "pet.nii.gz")
        assert isinstance(output, nib.Nifti1Image)
        scans.append(output.get_fdata(dtype=np.float32).ravel())
    # Independent fields of 32768 voxels correlate by about 0.006; a shared one gives 0.3.
    assert abs(float(np.corrcoef(scans[0], scans[1])[0, 1])) < 0.03


def test_negative_profile_label_id_rejected() -> None:
    """Negative label IDs in tissue profiles raise instead of indexing from the list end."""
    mx = import_mlx()
    organs = Organs(
        {
            "unclassified_soft_tissue": Tissue(1.0, 0.0, ()),
            "bad": Tissue(5.0, 0.0, (-1,)),
        }
    )
    labels = mx.zeros((2, 2, 2), dtype=mx.int32)
    with pytest.raises(ValueError, match="nonnegative"):
        synthesize_activity_map(labels, organs, seed=0, mx=mx)


def test_count_noise_overflow_not_masked_by_negative_noise(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Overflowing expected counts raises even when all Gaussian noise draws are negative."""
    mx = import_mlx()

    def _negative_normal(shape: tuple[int, ...], **_kwargs: object) -> array:
        return mx.full(shape, -1.0, dtype=mx.float32)

    monkeypatch.setattr(mx.random, "normal", _negative_normal)
    activity = mx.full((2, 2, 2), 1e37, dtype=mx.float32)
    ct = mx.zeros((2, 2, 2), dtype=mx.float32)
    scanner = Scanner(0.0, 0.0, (0.0, 0.0, 0.0), 100.0)
    with pytest.raises(ValueError, match="non-finite"):
        apply_acquisition_model(
            activity,
            ct,
            scanner=scanner,
            count_level=1.0,
            spacing_mm=(1.0, 1.0, 1.0),
            seed=0,
            mx=mx,
        )
