# Numerical and Structural Invariants

This document summarizes the invariants enforced by `fdg-pet-ct-mlx`, their formal Z3 proofs under `tests/proofs/`, and their Hypothesis property tests in `tests/test_properties.py`.

## Z3 SMT-LIB Proofs

Every `.smt2` proof negates the target invariant and checks unsatisfiability (`unsat`) in a decidable fragment (`QF_LIA`, `QF_LRA`, or addition-only `QF_FP`) using `z3 -T:15 -smt2`.

| Proof file | Fragment | Invariant verified |
| --- | --- | --- |
| [conv1d_padding_and_radius_bounds.smt2](../tests/proofs/conv1d_padding_and_radius_bounds.smt2) | `QF_LIA` | Bounded kernel radius `1 <= radius <= 4096` gives `kernel_len in [3, 8193]`, `pad == radius`, exact `conv1d` output length preservation (`out_len == axis_len`), valid slab bounds, and 2-variable linear stride bounds. |
| [label_lookup_bounds.smt2](../tests/proofs/label_lookup_bounds.smt2) | `QF_LIA` | Clamping `ids < table_size` with `table_size >= 201` keeps lookup indices in `[0, table_size]` and maps all `id >= table_size` to `unclassified_soft_tissue`. |
| [unit_scale_consistency.smt2](../tests/proofs/unit_scale_consistency.smt2) | `QF_LRA` | NIfTI spatial unit conversion (`0 -> 1`, `1 -> 1000`, `2 -> 1`, `3 -> 0.001`) preserves physical grid agreement across units and separates `mm` vs `meter` grids sharing raw numbers beyond `atol = 1e-5`. |
| [float32_sum_overflow.smt2](../tests/proofs/float32_sum_overflow.smt2) | `QF_FP` | Guarding `suv_mean + suv_std` against IEEE-754 float32 infinity ensures `max(suv_mean + suv_std, 0)` is finite, non-NaN, and nonnegative. |
| [acquisition_nonnegativity.smt2](../tests/proofs/acquisition_nonnegativity.smt2) | `QF_LRA` | CT attenuation `mu = clip((hu + 1000) / 1000, 0, 3)` lies in `[0, 3]`, `scatter + randoms` lies in `[0, 2]`, and clamped acquisition counts are nonnegative. |

Run all proofs via:

```bash
.venv/bin/pytest tests/proofs/test_proofs.py
```

## Hypothesis Property Coverage

`tests/test_properties.py` exercises randomized inputs across the core contracts:

- Rejects `suv_mean` or `suv_std` above `MAX_FLOAT32` (`InvalidInputError` naming the field) and `suv_mean + suv_std` float32 sum overflow before execution.
- Verifies runtime float32 overflow in `_core` surfaces as `InvalidInputError` from `run()`.
- Verifies world-space label alignment across arbitrary 3-D axis permutations and flips.
- Verifies `unknown`/`mm`/`meter`/`micron` unit conversion consistency between CT and label maps, and clearing `cal_min`/`cal_max` on `pet.nii.gz`.
- Verifies slabbed `_load_label_ids` precision and rejection across z-slabs, unlisted label ID routing (`>= 201`), `gaussian_blur` parity with SciPy, `MAX_BLUR_RADIUS` OOM protection, and corrupt/truncated label NIfTI error handling.
