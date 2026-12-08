"""Z3 SMT-LIB invariant verification runner."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

PROOFS_DIR = Path(__file__).resolve().parent
PROOFS = sorted(PROOFS_DIR.glob("*.smt2"))


@pytest.mark.parametrize("proof", PROOFS, ids=[path.name for path in PROOFS])
def test_z3_proof_unsat(proof: Path) -> None:
    """Every SMT-LIB invariant query must be solved as unsat within the timeout."""
    z3 = shutil.which("z3")
    if z3 is None:
        pytest.skip("z3 binary not found on PATH")
    completed = subprocess.run(
        [z3, "-T:15", "-smt2", str(proof)],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    lines = [line.strip() for line in completed.stdout.splitlines() if line.strip()]
    assert lines == ["unsat"], f"{proof.name} returned {completed.stdout!r} {completed.stderr!r}"
