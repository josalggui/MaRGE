"""Reviewed SNRAware TEP pipeline for single-echo RARE acquisitions."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .config import (
    DEFAULT_NOISE_SCALE,
    denoising_yml_for_noise_scale,
    noise_scale_token,
    validate_noise_scale,
)
from .mat_to_mrd import matToMRD
from .mrd_to_mat import export
from .preprocessing import apply, fit, sha
from .pipeline import (
    mrd_artifact_directory,
    run_tyger_pipeline,
    tyger_output_is_current,
)
from .models import validate_model


ROOT = Path(__file__).resolve().parent
NOISE_YML = ROOT / "configs" / "noise_adjustment.yml"
DENOISING_YML = ROOT / "configs" / "denoising.yml"


def denoisingTyger(
    raw_data_path: str | Path,
    output_field: str,
    output_field_k: str,
    *,
    exclude_noise: tuple[int, ...] = (),
    rerun_tyger: bool = False,
    model: str = "329m",
    q_correction: bool = True,
    noise_scale: float = DEFAULT_NOISE_SCALE,
) -> np.ndarray:
    """Prepare and denoise one RARE acquisition, returning a complex 3-D image."""
    raw = Path(raw_data_path).expanduser().resolve()
    if not raw.is_file():
        raise FileNotFoundError(raw)
    model = validate_model(model, "TEP")
    noise_scale = validate_noise_scale(noise_scale)
    for config in (NOISE_YML, DENOISING_YML):
        if not config.is_file():
            raise FileNotFoundError(config)

    artifact_dir = mrd_artifact_directory(raw)
    denoising_yml = denoising_yml_for_noise_scale(
        DENOISING_YML, artifact_dir, noise_scale
    )
    scale_token = noise_scale_token(noise_scale)
    source_mrd = artifact_dir / f"{raw.stem}.mrd"
    profile = artifact_dir / f"{raw.stem}.noise_profile.json"
    corrected_mrd = artifact_dir / f"{raw.stem}_corrected.mrd"
    output_mrd = artifact_dir / f"{raw.stem}_ia_ns_{scale_token}.mrd"

    if not source_mrd.exists():
        print(f"SNRAware | MAT -> MRD: {source_mrd}")
        matToMRD(str(raw), str(source_mrd))

    input_mrd = source_mrd
    if q_correction:
        if not profile.exists():
            fit(
                SimpleNamespace(
                    input=str(source_mrd),
                    profile=str(profile),
                    noise_origin="dedicated",
                    exclude_noise=list(exclude_noise),
                )
            )
        if not corrected_mrd.exists():
            apply(
                SimpleNamespace(
                    input=str(source_mrd),
                    profile=str(profile),
                    output=str(corrected_mrd),
                )
            )
        else:
            report_path = corrected_mrd.with_suffix(".report.json")
            if not report_path.is_file():
                raise FileNotFoundError(f"Corrected MRD has no report: {report_path}")
            report = json.loads(report_path.read_text(encoding="utf-8"))
            if report.get("output_sha256") != sha(corrected_mrd):
                raise ValueError("Corrected MRD does not match its verification report.")
        input_mrd = corrected_mrd
    else:
        print("SNRAware TEP | Q correction disabled; using the source MRD.")

    if rerun_tyger or not tyger_output_is_current(
        input_mrd, output_mrd, NOISE_YML, denoising_yml
    ):
        run_tyger_pipeline(
            input_mrd,
            output_mrd,
            NOISE_YML,
            denoising_yml,
        )

    image = np.asarray(export(
        str(output_mrd),
        str(raw),
        output_field,
        output_field_k,
    ))
    print(f"SNRAware | Saved {output_field!r} and {output_field_k!r} in {raw}")
    if image.ndim == 4 and image.shape[0] == 1:
        return image[0]
    if image.ndim != 3:
        raise ValueError(f"Expected a 3-D reconstructed image, got {image.shape}")
    return image


__all__ = ["denoisingTyger"]
