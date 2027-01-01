"""Property-based tests covering float32 overflow, blur caps, corrupt NIfTIs, and fallback IDs."""

from __future__ import annotations

import json
import math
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


@pytest.mark.parametrize(
    ("suv_mean", "suv_std"),
    [
        (float(MAX_FLOAT32 * 0.6), float(MAX_FLOAT32 * 0.5)),
        (float(MAX_FLOAT32 * 0.99), float(MAX_FLOAT32 * 0.05)),
    ],
)
def test_float32_sum_overflow_rejected_before_execution(
    tmp_path: Path, suv_mean: float, suv_std: float
) -> None:
    """suv_mean + suv_std exceeding MAX_FLOAT32 raises InvalidInputError before execution."""
    args = _write_case(
        tmp_path,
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


def test_blur_radius_cap_prevents_oom(tmp_path: Path) -> None:
    """Pathological fwhm/spacing exceeding MAX_BLUR_RADIUS raises before allocation."""
    mx = import_mlx()
    fwhm_sigma = 2.0 * math.sqrt(2.0 * math.log(2.0))
    fwhm_val = (MAX_BLUR_RADIUS * 1.1 / 3.0) * fwhm_sigma
    vol = mx.ones((2, 2, 2), dtype=mx.float32)
    for axis in (0, 1, 2):
        fwhm = [0.0, 0.0, 0.0]
        fwhm[axis] = fwhm_val
        with pytest.raises(ValueError, match="maximum kernel radius"):
            gaussian_blur(vol, (fwhm[0], fwhm[1], fwhm[2]), (1.0, 1.0, 1.0), mx)

    args = _write_case(
        tmp_path,
        ct_data=np.zeros((2, 2, 2), dtype=np.float32),
        label_data=np.ones((2, 2, 2), dtype=np.uint8),
        ct_affine=np.eye(4),
        label_affine=np.eye(4),
        fwhm_mm=(fwhm_val, 0.0, 0.0),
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


def test_runtime_float32_overflow_raises_invalid_input(tmp_path: Path) -> None:
    """Runtime float32 overflow in acquisition raises InvalidInputError, not ValueError."""
    args = _write_case(
        tmp_path,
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
