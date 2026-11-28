"""Run only the Tyger execution step inside WSL.

MAT/MRD conversion stays in the Windows MaRGE process.  The MRD byte stream is
sent to the Tyger CLI through stdin and returned through stdout, so the Linux
distribution never owns a temporary acquisition file.
"""

from __future__ import annotations

import io
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import scipy.io as sio

from .config import SNRAWARE_SIGMA_FACTOR, WslSettings
from .mat_to_mrd import matToMRD
from .models import model_yml, validate_model
from .mrd_to_mat import export
from .q_preprocessing import prepare_q_profile


def _creation_flags() -> int:
    """Avoid opening an extra console window when MaRGE runs as a GUI."""
    return getattr(subprocess, "CREATE_NO_WINDOW", 0)


def _decode_output(value: bytes) -> str:
    """Decode Linux UTF-8 and UTF-16 diagnostics emitted by wsl.exe."""
    if not value:
        return ""
    if b"\x00" in value:
        try:
            return value.decode("utf-16-le", errors="replace").strip("\ufeff\x00")
        except UnicodeDecodeError:
            pass
    return value.decode("utf-8", errors="replace")


def _wsl_base_command(settings: WslSettings) -> list[str]:
    if os.name != "nt":
        raise RuntimeError("SNRAware WSL mode is only available from Windows.")

    wsl = shutil.which("wsl.exe") or shutil.which("wsl")
    if not wsl:
        raise FileNotFoundError(
            "wsl.exe was not found. Install WSL2 and ensure it is available in PATH."
        )

    command = [wsl]
    if settings.distribution:
        command.extend(["--distribution", settings.distribution])
    return command


def _windows_to_wsl_path(path: Path, base_command: list[str]) -> str:
    completed = subprocess.run(
        [*base_command, "--exec", "wslpath", "-a", "-u", str(path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        creationflags=_creation_flags(),
    )
    if completed.returncode != 0:
        error = _decode_output(completed.stderr).strip() or "unknown wslpath error"
        raise RuntimeError(f"Could not translate the Tyger YAML path for WSL: {error}")

    translated = _decode_output(completed.stdout).strip()
    if not translated:
        raise RuntimeError("wslpath returned an empty path for the Tyger YAML file.")
    return translated


def _wsl_yml_path(
    base_command: list[str], model: str, settings: WslSettings
) -> str:
    if settings.denoising_yml:
        if model != "large":
            raise ValueError(
                "MARGE_WSL_DENOISING_YML overrides model selection. "
                "Clear it to select small or medium."
            )
        return settings.denoising_yml
    return _windows_to_wsl_path(model_yml(model), base_command)


def _run_tyger_in_wsl(
    in_bytes: bytes, model: str, settings: WslSettings
) -> bytes:
    base_command = _wsl_base_command(settings)
    yml_path = _wsl_yml_path(base_command, model, settings)
    if not settings.tyger_executable:
        raise ValueError("The WSL Tyger executable cannot be empty.")

    command = [
        *base_command,
        "--exec",
        settings.tyger_executable,
        "run",
        "exec",
        "-f",
        yml_path,
    ]
    print(f"SNRAware WSL | executing Tyger in WSL with YAML: {yml_path}")
    started = time.time()
    completed = subprocess.run(
        command,
        input=in_bytes,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        creationflags=_creation_flags(),
    )

    if completed.stderr:
        sys.stderr.write(_decode_output(completed.stderr))
        sys.stderr.flush()

    print(f"SNRAware WSL | Tyger exec time: {time.time() - started:.2f} s")
    if completed.returncode != 0:
        error = _decode_output(completed.stderr).strip()
        raise RuntimeError(
            f"WSL Tyger execution failed with returncode={completed.returncode}"
            + (f": {error}" if error else "")
        )
    if not completed.stdout:
        raise RuntimeError("WSL Tyger execution returned empty stdout.")
    return completed.stdout


def denoisingTyger(
    rawData_path: str,
    output_field: str,
    output_field_k: str,
    noise_scale: float = SNRAWARE_SIGMA_FACTOR,
    exclude_noise: tuple[int, ...] = (),
    model: str = "large",
    q_correction: bool = True,
    *,
    settings: WslSettings | None = None,
):
    """Denoise a RARE MAT file with the Tyger CLI inside WSL."""
    settings = settings or WslSettings.from_environment()
    raw_path = Path(rawData_path).expanduser().resolve()
    if not raw_path.is_file():
        raise FileNotFoundError(f"rawData_path does not exist: {raw_path}")
    if not float(noise_scale) > 0:
        raise ValueError(f"noise_scale must be positive, got {noise_scale!r}")
    model = validate_model(model)
    if not settings.denoising_yml:
        model_yml(model)

    q_relative = None
    if q_correction:
        print("SNRAware WSL | step 1/4: fitting/reusing TEP Q profile...")
        q_relative, profile_path = prepare_q_profile(
            raw_path, exclude_noise=exclude_noise
        )
        print(f"SNRAware WSL | Q profile: {profile_path}")
    else:
        print("SNRAware WSL | step 1/4: Q correction disabled.")

    print("SNRAware WSL | step 2/4: corrected MAT -> MRD in Windows memory...")
    mrd_buffer = io.BytesIO()
    matToMRD(
        input=str(raw_path),
        output_file=mrd_buffer,
        noise_scale=float(noise_scale),
        readout_divisor=q_relative,
    )
    in_bytes = mrd_buffer.getvalue()
    if not in_bytes:
        raise RuntimeError("MAT -> MRD conversion returned an empty stream.")

    print("SNRAware WSL | step 3/4: MRD -> WSL Tyger -> MRD...")
    out_bytes = _run_tyger_in_wsl(in_bytes, model, settings)

    print(f"SNRAware WSL | step 4/4: MRD -> MAT ({raw_path})...")
    export(
        mrd_input=io.BytesIO(out_bytes),
        mat_in_path=str(raw_path),
        mat_out_path=str(raw_path),
        out_field=output_field,
        out_field_k=output_field_k if output_field_k else None,
    )

    mat_out = sio.loadmat(raw_path)
    if output_field not in mat_out:
        raise RuntimeError(f"Expected output field {output_field!r} was not saved in {raw_path}")
    print(f"SNRAware WSL | {output_field!r} saved in {raw_path}")
    return mat_out[output_field]


__all__ = ["denoisingTyger"]
