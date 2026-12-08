"""Property-based tests covering geometry, units, overflow, blur caps, and corrupt NIfTIs."""

from __future__ import annotations

import gzip
import itertools
import json
import math
import tempfile
from pathlib import Path
from typing import cast

import nibabel as nib
import numpy as np
import numpy.typing as npt
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from medmlx_core.errors import InvalidInputError
from medmlx_core.runtime import import_mlx
from medmlx_core.typing import MlxRuntime
from scipy.ndimage import gaussian_filter

from fdg_pet_ct_mlx._core import MAX_BLUR_RADIUS, MAX_FLOAT32
from fdg_pet_ct_mlx.acquisition import gaussian_blur
from fdg_pet_ct_mlx.activity import synthesize_activity_map
from fdg_pet_ct_mlx.medmlx import Organs, Tissue, run

_UNIT_SCALES: dict[str, float] = {
    "unknown": 1.0,
    "mm": 1.0,
    "meter": 1000.0,
    "micron": 0.001,
}


def _write_case(
    root: Path,
    *,
    ct_data: npt.NDArray[np.float32],
    label_data: npt.NDArray[np.generic],
    ct_affine: npt.NDArray[np.float64] | None = None,
    label_affine: npt.NDArray[np.float64] | None = None,
    ct_unit: str = "mm",
    label_unit: str = "mm",
    cal_range: tuple[float, float] = (0.0, 0.0),
    tissues: dict[str, dict[str, object]] | None = None,
    fwhm_mm: tuple[float, float, float] = (0.0, 0.0, 0.0),
    counts_per_suv: float = 100.0,
    label_suffix: str = ".nii.gz",
    scl_slope: float | None = None,
    scl_inter: float | None = None,
) -> dict[str, str]:
    base_affine = np.diag([2.0, 3.0, 4.0, 1.0])
    ct_mat = base_affine.copy() if ct_affine is None else ct_affine.copy()
    lbl_mat = base_affine.copy() if label_affine is None else label_affine.copy()
    ct_img = nib.Nifti1Image(ct_data, ct_mat)
    ct_img.header.set_xyzt_units(ct_unit)
    ct_img.header["cal_min"], ct_img.header["cal_max"] = cal_range
    ct_path = root / "ct.nii.gz"
    nib.save(ct_img, ct_path)

    lbl_img = nib.Nifti1Image(label_data, lbl_mat)
    lbl_img.header.set_xyzt_units(label_unit)
    lbl_img.header.set_data_dtype(label_data.dtype)
    if scl_slope is not None and scl_inter is not None:
        lbl_img.header["scl_slope"], lbl_img.header["scl_inter"] = scl_slope, scl_inter
    lbl_path = root / f"labels{label_suffix}"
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
    field=st.sampled_from(["suv_mean", "suv_std"]),
    exponent=st.integers(min_value=39, max_value=300),
)
def test_prop_profile_values_beyond_float32_rejected(field: str, exponent: int) -> None:
    """Commit 23bbe31: profile SUV values above float32 max raise InvalidInputError."""
    with tempfile.TemporaryDirectory() as tmp:
        tissues: dict[str, dict[str, object]] = {
            "unclassified_soft_tissue": {
                "suv_mean": 1.0,
                "suv_std": 0.1,
                "maisi_labels": [],
            }
        }
        tissues["unclassified_soft_tissue"][field] = 10.0**exponent
        args = _write_case(
            Path(tmp),
            ct_data=np.zeros((2, 3, 4), dtype=np.float32),
            label_data=np.ones((2, 3, 4), dtype=np.uint8),
            tissues=tissues,
        )
        with pytest.raises(InvalidInputError, match=f"unclassified_soft_tissue.{field}"):
            run(
                image_path=args["image_path"],
                label_map_path=args["label_map_path"],
                profile_path=args["profile_path"],
                output_dir=args["output_dir"],
            )


@settings(max_examples=12, deadline=None)
@given(
    frac=st.floats(min_value=0.51, max_value=0.99, allow_nan=False, allow_infinity=False),
    scale_exp=st.floats(min_value=0.0, max_value=0.45, allow_nan=False, allow_infinity=False),
)
def test_prop_float32_sum_overflow_rejected_before_execution(
    frac: float, scale_exp: float
) -> None:
    """Bug 2: suv_mean + suv_std > MAX_FLOAT32 raises InvalidInputError before execution."""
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
    mx = cast(MlxRuntime, import_mlx())
    organs = Organs({"unclassified_soft_tissue": Tissue(suv_mean, suv_std, ())})
    with pytest.raises(ValueError, match="float32"):
        synthesize_activity_map(mx.ones((2, 2, 2), dtype=mx.int32), organs, seed=0, mx=mx)


@settings(max_examples=10, deadline=None)
@given(
    axes=st.sampled_from(list(itertools.permutations((0, 1, 2)))),
    flip_mask=st.integers(min_value=0, max_value=7),
)
def test_prop_world_space_orientation_preserved(
    axes: tuple[int, int, int], flip_mask: int
) -> None:
    """Commit 23bbe31: arbitrary axis permutations/flips keep PET on its organ in world space."""
    ct = np.zeros((3, 4, 5), dtype=np.float32)
    labels = np.zeros((3, 4, 5), dtype=np.uint8)
    labels[1, 1:3, 2:4] = 1
    base_affine = np.diag([2.0, 3.0, 4.0, 1.0])
    base_affine[:3, 3] = [-10.0, 20.0, 5.0]

    def reorient(
        arr: npt.NDArray[np.generic],
    ) -> tuple[npt.NDArray[np.generic], npt.NDArray[np.float64]]:
        data = np.transpose(arr, axes)
        vmap = np.zeros((4, 4))
        vmap[3, 3] = 1.0
        for new, old in enumerate(axes):
            if (flip_mask >> new) & 1:
                data = np.flip(data, new)
                vmap[old, new], vmap[old, 3] = -1.0, data.shape[new] - 1.0
            else:
                vmap[old, new] = 1.0
        return data, base_affine @ vmap

    ct_r, affine_r = reorient(ct)
    lbl_r, _ = reorient(labels)
    with tempfile.TemporaryDirectory() as tmp:
        args = _write_case(
            Path(tmp),
            ct_data=np.asarray(ct_r, dtype=np.float32),
            label_data=np.asarray(lbl_r, dtype=np.uint8),
            ct_affine=affine_r,
            label_affine=affine_r,
            tissues={
                "unclassified_soft_tissue": {"suv_mean": 0.0, "suv_std": 0.0, "maisi_labels": []},
                "organ": {"suv_mean": 2.0, "suv_std": 0.0, "maisi_labels": [1]},
            },
            counts_per_suv=1e12,
        )
        out = run(
            image_path=args["image_path"],
            label_map_path=args["label_map_path"],
            profile_path=args["profile_path"],
            output_dir=args["output_dir"],
        )
        pet_img = nib.load(cast(dict[str, str], out["outputs"])["image"])
        assert isinstance(pet_img, nib.Nifti1Image)
        assert pet_img.affine is not None
        np.testing.assert_array_equal(pet_img.affine, affine_r)
        pet = pet_img.get_fdata()
        pet_world = np.argwhere(pet > 0) @ pet_img.affine[:3, :3].T + pet_img.affine[:3, 3]
        lbl_world = np.argwhere(lbl_r == 1) @ affine_r[:3, :3].T + affine_r[:3, 3]
        np.testing.assert_allclose(pet_world, lbl_world)


@settings(max_examples=12, deadline=None)
@given(
    ct_unit=st.sampled_from(["unknown", "mm", "meter", "micron"]),
    label_unit=st.sampled_from(["unknown", "mm", "meter", "micron"]),
    match_physical=st.booleans(),
)
def test_prop_spatial_units_consistent_between_ct_and_labels(
    ct_unit: str, label_unit: str, match_physical: bool
) -> None:
    """Commit 011d70d + Bug 1: meter/micron/mm/unknown convert consistently to mm."""
    ct_scale = _UNIT_SCALES[ct_unit]
    lbl_scale = _UNIT_SCALES[label_unit]
    if not match_physical and ct_scale == lbl_scale:
        # Force a physical mismatch when scales coincide.
        label_unit = "meter" if ct_unit != "meter" else "mm"
        lbl_scale = _UNIT_SCALES[label_unit]

    mm_affine = np.diag([2.0, 3.0, 4.0, 1.0])
    mm_affine[:3, 3] = [1.0, 2.0, 3.0]
    ct_affine = mm_affine.copy()
    ct_affine[:3] /= ct_scale
    if match_physical:
        lbl_affine = mm_affine.copy()
        lbl_affine[:3] /= lbl_scale
    else:
        # Same raw matrix as CT despite differing unit scales -> physical mismatch.
        lbl_affine = ct_affine.copy()

    with tempfile.TemporaryDirectory() as tmp:
        args = _write_case(
            Path(tmp),
            ct_data=np.zeros((2, 3, 4), dtype=np.float32),
            label_data=np.ones((2, 3, 4), dtype=np.uint8),
            ct_affine=ct_affine,
            label_affine=lbl_affine,
            ct_unit=ct_unit,
            label_unit=label_unit,
        )
        if match_physical:
            res = run(
                image_path=args["image_path"],
                label_map_path=args["label_map_path"],
                profile_path=args["profile_path"],
                output_dir=args["output_dir"],
            )
            assert Path(cast(dict[str, str], res["outputs"])["image"]).is_file()
        else:
            with pytest.raises(InvalidInputError, match="share shape and affine"):
                run(
                    image_path=args["image_path"],
                    label_map_path=args["label_map_path"],
                    profile_path=args["profile_path"],
                    output_dir=args["output_dir"],
                )


@settings(max_examples=12, deadline=None)
@given(
    cal_min=st.floats(min_value=-5000.0, max_value=5000.0, allow_nan=False, allow_infinity=False),
    cal_max=st.floats(min_value=-5000.0, max_value=5000.0, allow_nan=False, allow_infinity=False),
)
def test_prop_clears_ct_display_range_on_pet_header(cal_min: float, cal_max: float) -> None:
    """Commit 4227070: PET output always resets cal_min/cal_max to 0.0."""
    with tempfile.TemporaryDirectory() as tmp:
        args = _write_case(
            Path(tmp),
            ct_data=np.zeros((2, 3, 4), dtype=np.float32),
            label_data=np.ones((2, 3, 4), dtype=np.uint8),
            cal_range=(cal_min, cal_max),
        )
        res = run(
            image_path=args["image_path"],
            label_map_path=args["label_map_path"],
            profile_path=args["profile_path"],
            output_dir=args["output_dir"],
        )
        out = nib.load(cast(dict[str, str], res["outputs"])["image"])
        assert isinstance(out, nib.Nifti1Image)
        assert (float(out.header["cal_min"]), float(out.header["cal_max"])) == (0.0, 0.0)


@settings(max_examples=12, deadline=None)
@given(
    shape=st.tuples(
        st.integers(min_value=2, max_value=6),
        st.integers(min_value=2, max_value=6),
        st.integers(min_value=2, max_value=6),
    ),
    bad_idx=st.tuples(
        st.integers(min_value=0, max_value=5),
        st.integers(min_value=0, max_value=5),
        st.integers(min_value=0, max_value=5),
    ),
    bad_value=st.sampled_from([1.0 + 2.0**-30, -1.0, 201.0, float("nan"), float("inf")]),
)
def test_prop_slabbed_label_loader_roundtrip_and_rejection(
    shape: tuple[int, int, int], bad_idx: tuple[int, int, int], bad_value: float
) -> None:
    """Commit 42cd7cf: runner preserves valid label IDs in [0, 200] and rejects invalid voxels."""
    rng = np.random.default_rng(0)
    raw = rng.integers(0, 2, size=shape, dtype=np.uint8)
    tissues: dict[str, dict[str, object]] = {
        "unclassified_soft_tissue": {"suv_mean": 0.0, "suv_std": 0.0, "maisi_labels": []},
        "organ": {"suv_mean": 2.0, "suv_std": 0.0, "maisi_labels": [1]},
    }
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        args = _write_case(
            root,
            ct_data=np.zeros(shape, dtype=np.float32),
            label_data=raw,
            tissues=tissues,
            counts_per_suv=1e12,
        )
        res = run(
            image_path=args["image_path"],
            label_map_path=args["label_map_path"],
            profile_path=args["profile_path"],
            output_dir=args["output_dir"],
        )
        out = nib.load(cast(dict[str, str], res["outputs"])["image"])
        assert isinstance(out, nib.Nifti1Image)
        pet = out.get_fdata(dtype=np.float32)
        np.testing.assert_array_equal(pet > 0, raw == 1)

        f64 = raw.astype(np.float64)
        idx = (bad_idx[0] % shape[0], bad_idx[1] % shape[1], bad_idx[2] % shape[2])
        f64[idx] = bad_value
        bad_img = nib.Nifti1Image(f64, np.diag([2.0, 3.0, 4.0, 1.0]))
        bad_img.header.set_xyzt_units("mm")
        bad_img.header.set_data_dtype(np.float64)
        bad_path = root / "bad.nii.gz"
        nib.save(bad_img, bad_path)
        with pytest.raises(InvalidInputError, match="finite integer IDs"):
            run(
                image_path=args["image_path"],
                label_map_path=str(bad_path),
                profile_path=args["profile_path"],
                output_dir=args["output_dir"] + "-bad",
            )


@settings(max_examples=12, deadline=None)
@given(
    shape=st.tuples(
        st.integers(min_value=2, max_value=6),
        st.integers(min_value=2, max_value=6),
        st.integers(min_value=2, max_value=6),
    ),
    fwhm=st.tuples(
        st.floats(min_value=0.0, max_value=6.0, allow_nan=False, allow_infinity=False),
        st.floats(min_value=0.0, max_value=6.0, allow_nan=False, allow_infinity=False),
        st.floats(min_value=0.0, max_value=6.0, allow_nan=False, allow_infinity=False),
    ),
    spacing=st.tuples(
        st.floats(min_value=0.5, max_value=3.0, allow_nan=False, allow_infinity=False),
        st.floats(min_value=0.5, max_value=3.0, allow_nan=False, allow_infinity=False),
        st.floats(min_value=0.5, max_value=3.0, allow_nan=False, allow_infinity=False),
    ),
)
def test_prop_gaussian_blur_matches_scipy(
    shape: tuple[int, int, int],
    fwhm: tuple[float, float, float],
    spacing: tuple[float, float, float],
) -> None:
    """Commit 42cd7cf: conv1d zero-padded blur preserves shape and matches SciPy."""
    mx = cast(MlxRuntime, import_mlx())
    values = np.linspace(0.0, 2.0, num=math.prod(shape), dtype=np.float32).reshape(shape)
    sigma = tuple(
        f / (2.0 * math.sqrt(2.0 * math.log(2.0))) / s for f, s in zip(fwhm, spacing, strict=True)
    )
    radius = tuple(max(1, math.ceil(3.0 * s)) if s > 0.0 else 0 for s in sigma)
    expected = gaussian_filter(values, sigma=sigma, radius=radius, mode="constant", cval=0.0)
    result = gaussian_blur(mx.array(values), fwhm, spacing, mx)
    assert result.shape == shape
    np.testing.assert_allclose(np.asarray(result, dtype=np.float32), expected, atol=2e-6, rtol=2e-5)


@settings(max_examples=12, deadline=None)
@given(
    excess=st.floats(min_value=1.01, max_value=1e6, allow_nan=False, allow_infinity=False),
    axis=st.integers(min_value=0, max_value=2),
)
def test_prop_blur_radius_cap_prevents_oom(excess: float, axis: int) -> None:
    """Bug 3: pathological fwhm/spacing exceeding MAX_BLUR_RADIUS raises before allocation."""
    mx = cast(MlxRuntime, import_mlx())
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
    """Bug 1: corrupt or truncated label NIfTI files raise InvalidInputError."""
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

        with pytest.raises(InvalidInputError, match="Cannot load labels NIfTI"):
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
    """Commit 42cd7cf: any valid int32 ID >= 201 routes to unclassified_soft_tissue."""
    mx = cast(MlxRuntime, import_mlx())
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
    """Bug 2: runtime float32 overflow in acquisition raises InvalidInputError, not ValueError."""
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
