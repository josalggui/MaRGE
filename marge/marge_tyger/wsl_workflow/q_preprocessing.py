"""Prepare the relative-Q profile using only files inside this package."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .noise_profile import fit, sha, validate_profile
from .q_profile_mrd import matToMRD


def _artifact_directory(mat_path: Path) -> Path:
    if mat_path.parent.name.casefold() == "mat":
        directory = mat_path.parent.with_name("mrd")
    else:
        directory = mat_path.parent / "mrd"
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def prepare_q_profile(
    raw_data_path: str | Path,
    *,
    exclude_noise: tuple[int, ...] = (),
) -> tuple[np.ndarray, Path]:
    """Create or reuse a source-verified single-echo Q profile."""
    raw = Path(raw_data_path).expanduser().resolve()
    if not raw.is_file():
        raise FileNotFoundError(raw)

    artifact_dir = _artifact_directory(raw)
    source_mrd = artifact_dir / f"{raw.stem}.mrd"
    profile_path = artifact_dir / f"{raw.stem}.noise_profile.json"

    if not source_mrd.exists():
        print(f"SNRAware WSL | MAT -> Q-profile MRD: {source_mrd}")
        matToMRD(str(raw), str(source_mrd))

    if not profile_path.exists():
        fit(
            SimpleNamespace(
                input=str(source_mrd),
                profile=str(profile_path),
                noise_origin="dedicated",
                exclude_noise=list(exclude_noise),
            )
        )

    profile = json.loads(profile_path.read_text(encoding="utf-8"))
    q, _selected, _total_noise = validate_profile(profile)
    if profile["source_sha256"] != sha(source_mrd):
        raise ValueError(
            "The WSL Q profile belongs to a different MRD. Remove the stale "
            "MRD/profile artifacts and run the preprocessing again."
        )
    return q, profile_path


__all__ = ["prepare_q_profile"]
