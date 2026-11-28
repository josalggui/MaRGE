"""Configuration owned exclusively by the WSL workflow."""

from __future__ import annotations

from dataclasses import dataclass
import os


RPK_DOCKER_IMAGE = "ghcr.io/mrilab-i3m/rare-recon:v2"
RPK_RECONSTRUCTION_SCRIPT = "stream_recon_RARE.py"
RPK_CP_BATCH_SIZE = 1000

# SNRAware denoising (single echo): same meaning as loc_workflow/config.py — keep both equal.
SNRAWARE_SIGMA_FACTOR = 0.95
KSPACE_FILTER_SIGMA = 1.0


@dataclass(frozen=True)
class WslSettings:
    """Settings required to cross the Windows/WSL process boundary."""

    distribution: str = ""
    tyger_executable: str = "tyger"
    denoising_yml: str = ""

    @classmethod
    def from_environment(cls) -> "WslSettings":
        """Load WSL overrides without leaking them into global Tyger config."""
        return cls(
            distribution=os.environ.get("MARGE_WSL_DISTRO", "").strip(),
            tyger_executable=os.environ.get("MARGE_WSL_TYGER", "tyger").strip(),
            denoising_yml=os.environ.get("MARGE_WSL_DENOISING_YML", "").strip(),
        )
