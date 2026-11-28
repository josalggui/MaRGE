"""Reviewed SNRAware TEP pipeline for double-echo RARE acquisitions."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import scipy.io as sio

from .config import (
    DEFAULT_NOISE_SCALE,
    denoising_yml_for_noise_scale,
    noise_scale_token,
    validate_noise_scale,
)
from .double_mat_to_mrd import matToMRD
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


def _as_volume(image: np.ndarray) -> np.ndarray:
    """Return one reconstructed image as a 3-D NumPy array."""
    image = np.asarray(image)
    if image.ndim == 4 and image.shape[0] == 1:
        image = image[0]
    if image.ndim != 3:
        raise ValueError(f"Expected a 3-D reconstructed image, got {image.shape}")
    return image


def _denoise_echo(
    raw: Path,
    input_field: str,
    suffix: str,
    output_field: str,
    output_field_k: str,
    *,
    exclude_noise: tuple[int, ...],
    rerun_tyger: bool,
    q_correction: bool,
    noise_scale: float,
) -> np.ndarray:
    """Prepare, correct, denoise and export one echo."""
    artifact_dir = mrd_artifact_directory(raw)
    denoising_yml = denoising_yml_for_noise_scale(
        DENOISING_YML, artifact_dir, noise_scale
    )
    scale_token = noise_scale_token(noise_scale)
    source_mrd = artifact_dir / f"{raw.stem}_{suffix}.mrd"
    profile = artifact_dir / f"{raw.stem}_{suffix}.noise_profile.json"
    corrected_mrd = artifact_dir / f"{raw.stem}_{suffix}_corrected.mrd"
    output_mrd = artifact_dir / f"{raw.stem}_{suffix}_ia_ns_{scale_token}.mrd"

    if not source_mrd.exists():
        print(f"SNRAware {suffix} | MAT -> MRD: {source_mrd}")
        matToMRD(str(raw), str(source_mrd), input_field)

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
                raise ValueError(
                    f"Corrected {suffix} MRD does not match its verification report."
                )
        input_mrd = corrected_mrd
    else:
        print(f"SNRAware {suffix} | Q correction disabled.")

    if rerun_tyger or not tyger_output_is_current(
        input_mrd, output_mrd, NOISE_YML, denoising_yml
    ):
        run_tyger_pipeline(
            input_mrd,
            output_mrd,
            NOISE_YML,
            denoising_yml,
        )

    image = export(
        str(output_mrd),
        str(raw),
        f"{output_field}_{suffix}",
        f"{output_field_k}_{suffix}",
    )
    print(f"SNRAware {suffix} | Exported result to {raw}")
    return _as_volume(image)


def _save_combined_magnitude(
    raw: Path,
    output_field: str,
    output_field_k: str,
    odd: np.ndarray,
    even: np.ndarray,
) -> np.ndarray:
    """Save the historical magnitude-average product and its paired original."""
    if odd.shape != even.shape:
        raise ValueError(f"Odd/even shapes differ: {odd.shape} vs {even.shape}")

    combined = (np.abs(odd) + np.abs(even)) / 2
    values = sio.loadmat(
        raw,
        variable_names=[
            f"{output_field}_odd_ori",
            f"{output_field}_even_ori",
        ],
    )
    odd_original_name = f"{output_field}_odd_ori"
    even_original_name = f"{output_field}_even_ori"
    if odd_original_name not in values or even_original_name not in values:
        raise KeyError("Paired odd/even original images were not exported by SNRAware.")

    odd_original = np.squeeze(values[odd_original_name])
    even_original = np.squeeze(values[even_original_name])
    if odd_original.shape != combined.shape or even_original.shape != combined.shape:
        raise ValueError(
            "Odd/even paired-original shapes do not match the processed images."
        )
    combined_original = (np.abs(odd_original) + np.abs(even_original)) / 2

    raw_data = sio.loadmat(raw)
    all_image = f"{output_field}_all"
    all_kspace = f"{output_field_k}_all"
    raw_data[all_image] = combined
    raw_data[all_kspace] = np.fft.fftshift(
        np.fft.fftn(np.fft.fftshift(combined))
    )
    raw_data[all_image + "_ori"] = combined_original
    raw_data[all_kspace + "_ori"] = np.fft.fftshift(
        np.fft.fftn(np.fft.fftshift(combined_original))
    )
    raw_data = {key: value for key, value in raw_data.items() if not key.startswith("__")}
    sio.savemat(raw, raw_data)
    return combined


def denoisingTyger_double(
    rawData_path: str | Path,
    output_field: str,
    output_field_k: str,
    input_echoes: str,
    *,
    exclude_noise: tuple[int, ...] = (),
    rerun_tyger: bool = False,
    model: str = "329m",
    q_correction: bool = True,
    noise_scale: float = DEFAULT_NOISE_SCALE,
) -> np.ndarray:
    """Denoise odd, even or both echoes and return a 3-D NumPy image.

    input_echoes is case-insensitive and must be odd, even or all. Each echo is
    corrected and denoised independently with its own source-bound profile and
    fresh covariance. For all, the returned image remains the historical
    average of the two processed magnitudes.
    """
    raw = Path(rawData_path).expanduser().resolve()
    if not raw.is_file():
        raise FileNotFoundError(raw)
    model = validate_model(model, "TEP")
    noise_scale = validate_noise_scale(noise_scale)
    for config in (NOISE_YML, DENOISING_YML):
        if not config.is_file():
            raise FileNotFoundError(config)

    selection = input_echoes.strip().lower()
    if selection not in {"odd", "even", "all"}:
        raise ValueError(
            f"input_echoes must be 'odd', 'even' or 'all'; got {input_echoes!r}"
        )

    odd = None
    even = None
    if selection in {"odd", "all"}:
        odd = _denoise_echo(
            raw,
            "sampled_odd",
            "odd",
            output_field,
            output_field_k,
            exclude_noise=exclude_noise,
            rerun_tyger=rerun_tyger,
            q_correction=q_correction,
            noise_scale=noise_scale,
        )
    if selection in {"even", "all"}:
        even = _denoise_echo(
            raw,
            "sampled_eve",
            "even",
            output_field,
            output_field_k,
            exclude_noise=exclude_noise,
            rerun_tyger=rerun_tyger,
            q_correction=q_correction,
            noise_scale=noise_scale,
        )

    if selection == "odd":
        return odd
    if selection == "even":
        return even
    return _save_combined_magnitude(
        raw,
        output_field,
        output_field_k,
        odd,
        even,
    )


__all__ = ["denoisingTyger_double"]
