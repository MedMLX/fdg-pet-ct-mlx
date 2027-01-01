<div align="center">

# FDG PET/CT

Simulate FDG PET scans from CT and organ labels with scanner blur, scatter and count noise.

[![PyPI](https://img.shields.io/pypi/v/fdg-pet-ct-mlx)](https://pypi.org/project/fdg-pet-ct-mlx/)
[![Python](https://img.shields.io/pypi/pyversions/fdg-pet-ct-mlx)](https://pypi.org/project/fdg-pet-ct-mlx/)
[![Downloads](https://raw.githubusercontent.com/MedMLX/.github/badges/fdg-pet-ct-mlx.svg)](https://github.com/MedMLX/.github/blob/badges/README.md)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue)](https://github.com/MedMLX/fdg-pet-ct-mlx/blob/v0.6.1/LICENSE)
[![Apple Silicon](https://img.shields.io/badge/Apple_Silicon-MLX-black?logo=apple)](https://github.com/ml-explore/mlx)
[![MedMLX](https://img.shields.io/badge/MedMLX-A51C30)](https://github.com/MedMLX/medmlx)

<a href="https://github.com/MedMLX/fdg-pet-ct-mlx/blob/v0.6.1/README.md#run"><img src="https://raw.githubusercontent.com/MedMLX/fdg-pet-ct-mlx/main/docs/showcase.png" alt="Synthetic FDG PET generated from CT and organ labels" width="100%"></a>

<sub>CT from [FDG-PET-CT-Lesions](https://doi.org/10.7937/gkr0-xv29) (TCIA, CC BY 4.0). The PET overlay is simulated.</sub>

[Install the simulator](https://github.com/MedMLX/fdg-pet-ct-mlx/blob/v0.6.1/README.md#install) · [Get started with MedMLX](https://medmlx.org/get-started/)

</div>

| Input | Output |
| :--- | :--- |
| Aligned CT + organ labels + profiles | Synthetic PET SUV volume |

| Model | Weights download | Peak MLX memory | Measured on |
| :--- | ---: | ---: | :--- |
| `fdg-pet-ct` | None | 1.4 GB | 400×400×284 whole-body CT |

## Install

Use Python 3.13 or 3.14 on an Apple Silicon Mac with Metal. In a fresh project folder,
create a virtual environment with [uv](https://docs.astral.sh/uv/getting-started/installation/).

```bash
uv venv --python 3.13
source .venv/bin/activate
uv pip install "fdg-pet-ct-mlx>=0.6.1"
```

## Run

With aligned CT and MAISI label volumes and your own profile JSON:

```python
from fdg_pet_ct_mlx import run

result = run(
    image_path="ct.nii.gz",
    label_map_path="labels.nii.gz",
    profile_path="profiles.json",
    output_dir="outputs",
    seed=7,
)
print(result["outputs"]["image"])
```

`run` checks the image geometry and your profiles, then writes `pet.nii.gz` on the CT
grid. No model weights are needed. Synthesis is in image space, without projection
physics or reconstruction.

To synthesize several cases in one process, use `load_model`; it keeps MLX and its
compiled kernels warm between cases. Each `model.run` call takes the arguments of `run`:

```python
from fdg_pet_ct_mlx import load_model

with load_model() as model:
    for index, case in enumerate(["case1", "case2"]):
        model.run(
            image_path=f"{case}/ct.nii.gz", label_map_path=f"{case}/labels.nii.gz",
            profile_path="profiles.json", output_dir=f"out/{case}", seed=2 * index,
        )
```

Give each case its own seed. Cases with the same seed and grid size get the same noise.
With 0.6.1, keep case seeds at least 2 apart; see `seed` below.

### Inputs and outputs

| Argument | Meaning |
| --- | --- |
| `image_path` | One finite scalar 3D CT in NIfTI, in HU, with spatial units in mm, m or micron (unset is mm) |
| `label_map_path` | MAISI label map: IDs integers in [0, 200], with the CT's shape and affine (absolute tolerance `1e-5`); spatial units in mm, m or micron (unset is mm) |
| `profile_path` | Profile JSON, described below |
| `output_dir` | Directory for `pet.nii.gz` |
| `count_level` | Finite positive multiplier on `counts_per_suv`; default 1.0 |
| `seed` | Integer from 0 to 4294967294, default `0`. Activity sampling uses `seed`. Acquisition noise uses `seed + 1` in 0.6.1 and `seed + 2**32` in the unreleased development version. |
| `overwrite` | `False` by default; an existing `pet.nii.gz` is replaced only when `True` |

Arguments are keyword-only. Volumes are never registered or resampled.

The profile JSON holds exactly two objects. The package ships no tissue statistics or
scanner presets.

| Object | Field | Requirement |
| :--- | :--- | :--- |
| `tissues` | One entry per tissue name | `unclassified_soft_tissue` is required and covers unlisted labels |
| | `suv_mean`, `suv_std` | Nonnegative with `\|suv_mean\| + \|suv_std\|` at most the float32 maximum (about 3.4e38) |
| | `maisi_labels` | Integer IDs in [0, 200], unique across tissues |
| `scanner` | `scatter_fraction`, `randoms_fraction` | In [0, 1] |
| | `fwhm_mm` | Three finite nonnegative values in array-axis order (kernel radius capped at 4096 voxels) |
| | `counts_per_suv` | Finite and positive; its product with `count_level` must be a positive normal float32 |

- **Output:** float32 SUV (body-weight convention, with no weight or dose normalization)
  on the CT grid, with the CT's header, so its spatial units are the CT's and its display
  range (`cal_min`, `cal_max`) is unset.
- **Return value:** `{"outputs": {"image": path}, "artifacts": {"image": ...}, "details": {...}}`:
  the `image` artifact marks a synthetic SUV image on the CT grid, and `details` holds run
  metadata.
- **Errors:** invalid inputs raise `InvalidInputError`.

### Python API

```python
from dataclasses import dataclass

import mlx.core as mx

from fdg_pet_ct_mlx.acquisition import apply_acquisition_model
from fdg_pet_ct_mlx.activity import synthesize_activity_map


@dataclass(frozen=True)
class Tissue:
    suv_mean: float
    suv_std: float
    maisi_labels: tuple[int, ...]


@dataclass(frozen=True)
class Organs:
    tissues: dict[str, Tissue]

    def lookup_table(self, size: int) -> tuple[float, ...]:
        table = [self.tissues["unclassified_soft_tissue"].suv_mean] * size
        for tissue in self.tissues.values():
            for label in tissue.maisi_labels:
                if 0 <= label < size:
                    table[label] = tissue.suv_mean
        return tuple(table)


@dataclass(frozen=True)
class Scanner:
    scatter_fraction: float = 0.05
    randoms_fraction: float = 0.02
    fwhm_mm: tuple[float, float, float] = (5.0, 5.0, 5.0)
    counts_per_suv: float = 100.0


organs = Organs({
    "background": Tissue(0.0, 0.0, (0,)),
    "unclassified_soft_tissue": Tissue(1.0, 0.1, (1,)),
})
labels = mx.ones((16, 16, 16), dtype=mx.int32)
activity = synthesize_activity_map(labels, organs, seed=7, mx=mx)
pet = apply_acquisition_model(
    activity, mx.zeros(labels.shape, dtype=mx.float32), scanner=Scanner(),
    count_level=1.0, spacing_mm=(2.0, 2.0, 2.0), seed=7 + 2**32, mx=mx,
)
print(pet.shape, pet.dtype)  # (16, 16, 16), float32
```

These profile values are placeholders, not calibrated tissue statistics or a scanner
preset. Any object with the attributes documented in `fdg_pet_ct_mlx.profiles` works.

- `synthesize_activity_map` maps 3D integer or integral float MAISI labels in
  [0, 2³¹ − 1] to SUV. Boolean, complex and invalid label volumes raise `ValueError`.
- `apply_acquisition_model` applies, in order:
  1. the CT factor `exp(-0.02 * clip((HU + 1000) / 1000, 0, 3))`, a fixed heuristic, not
     measured attenuation;
  2. a scatter and randoms offset;
  3. a separable Gaussian blur, zero-padded and truncated at 3 sigma;
  4. a Gaussian approximation to count noise.

  Its arrays must be 3D with matching shapes.
- `spacing_mm` and `fwhm_mm` follow array-axis order, whatever the orientation. Matching
  shapes do not prove alignment; register the volumes first.
- Each noisy step draws one MLX normal field from `mx.random.key(seed)`. Add `2**32` to the
  activity seed for the acquisition step, so that no case repeats another case's noise. The
  result is an MLX float32 SUV array on the input grid.

## Use with MedMLX

Follow the [MedMLX MCP setup guide](https://github.com/MedMLX/medmlx/blob/main/docs/mcp.md) to run `fdg-pet-ct` from an MCP client.

For the CLI and MCP server, install the `generate` group in an isolated tool
environment. Skip the install if you already have `medmlx[all,mcp]`.

```sh
uv tool install --python 3.13 "medmlx[generate,mcp]>=0.17.0"
medmlx doctor fdg-pet-ct
medmlx describe fdg-pet-ct
```

The simulated image is `outputs/cli-pet/pet.nii.gz`. The CT and label map must share a grid.

```sh
medmlx run fdg-pet-ct image_path=ct.nii.gz label_map_path=labels.nii.gz \
  profile_path=profiles.json seed=7 output_dir=outputs/cli-pet
```

## License

[Apache-2.0](https://github.com/MedMLX/fdg-pet-ct-mlx/blob/v0.6.1/LICENSE). See [third-party notices](https://github.com/MedMLX/fdg-pet-ct-mlx/blob/v0.6.1/THIRD_PARTY_NOTICES.md).
