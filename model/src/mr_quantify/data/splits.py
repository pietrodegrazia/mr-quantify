"""Read official CAMUS train/val/test patient splits from database_split/."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class PatientSplits:
    train: list[str]
    val: list[str]
    test: list[str]


def _read_ids(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text().splitlines() if line.strip()]


def load_split(camus_root: Path | str) -> PatientSplits:
    root = Path(camus_root)
    split_dir = root / "database_split"
    return PatientSplits(
        train=_read_ids(split_dir / "subgroup_training.txt"),
        val=_read_ids(split_dir / "subgroup_validation.txt"),
        test=_read_ids(split_dir / "subgroup_testing.txt"),
    )
