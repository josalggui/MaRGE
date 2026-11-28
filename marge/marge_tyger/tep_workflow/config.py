"""Create deterministic per-noise-scale TEP configuration artifacts."""

from __future__ import annotations

import math
from pathlib import Path


DEFAULT_NOISE_SCALE = 1.25
RPK_DOCKER_IMAGE = "ghcr.io/mrilab-i3m/rare-recon:v2"
RPK_RECONSTRUCTION_SCRIPT = "stream_recon_RARE.py"
RPK_CP_BATCH_SIZE = 1000


def validate_noise_scale(value: float) -> float:
    """Return one finite, strictly positive TEP noise scale."""
    noise_scale = float(value)
    if not math.isfinite(noise_scale) or noise_scale <= 0:
        raise ValueError(f"noise_scale must be finite and positive, got {value!r}")
    return noise_scale


def noise_scale_token(value: float) -> str:
    """Return a stable filename-safe representation of one scale."""
    text = format(validate_noise_scale(value), ".12g")
    return text.replace("-", "m").replace("+", "p").replace(".", "p")


def denoising_yml_for_noise_scale(
    template: str | Path,
    artifact_directory: str | Path,
    noise_scale: float,
) -> Path:
    """Create/reuse a derived YAML with the requested noise scaling factor."""
    template = Path(template).resolve()
    artifact_directory = Path(artifact_directory).resolve()
    noise_scale = validate_noise_scale(noise_scale)
    lines = template.read_text(encoding="utf-8").splitlines(keepends=True)

    matches = 0
    for index, line in enumerate(lines[:-1]):
        if line.strip() != "- --noise.scaling-factor":
            continue
        next_line = lines[index + 1]
        indentation = next_line[: len(next_line) - len(next_line.lstrip())]
        newline = "\r\n" if next_line.endswith("\r\n") else "\n"
        lines[index + 1] = f"{indentation}- '{noise_scale:.12g}'{newline}"
        matches += 1
    if matches != 1:
        raise ValueError(
            f"Expected exactly one --noise.scaling-factor in {template}; "
            f"found {matches}."
        )

    artifact_directory.mkdir(parents=True, exist_ok=True)
    destination = artifact_directory / (
        f"denoising_noise_scale_{noise_scale_token(noise_scale)}.yml"
    )
    content = "".join(lines)
    if destination.is_file() and destination.read_text(encoding="utf-8") == content:
        return destination
    temporary = destination.with_suffix(destination.suffix + ".partial")
    temporary.write_text(content, encoding="utf-8")
    temporary.replace(destination)
    return destination


__all__ = [
    "DEFAULT_NOISE_SCALE",
    "denoising_yml_for_noise_scale",
    "noise_scale_token",
    "validate_noise_scale",
]
