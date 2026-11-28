"""RARE PK reconstruction with Tyger executed inside WSL.

MAT/MRD conversion remains in the Windows MaRGE process. Only the Tyger CLI
execution crosses into WSL, using stdin/stdout for the binary MRD stream.
"""

from __future__ import annotations

import io
from pathlib import Path
import subprocess
import sys
import time

from . import config
from .config import WslSettings
from .denoising import (
    _creation_flags,
    _decode_output,
    _windows_to_wsl_path,
    _wsl_base_command,
)
from .rpk_mat_to_mrd import matToMRD
from .rpk_mrd_to_mat import export


def _yaml_path(raw_data_path: Path) -> Path:
    """Return the historical acquisition-adjacent YAML path."""
    parts = list(raw_data_path.parts)
    try:
        index = parts.index("mat")
    except ValueError:
        return raw_data_path.with_suffix(".yml")
    parts[index] = "yml"
    path = Path(*parts).with_suffix(".yml")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _write_yaml(
    recon_type: str,
    bo_fit_path: str,
    sign: list[int],
    destination: Path,
) -> Path:
    try:
        bo_fit = Path(bo_fit_path).read_text(encoding="utf-8").strip()
    except (FileNotFoundError, IsADirectoryError, OSError):
        print(f"BoFit file not found at {bo_fit_path}. Using default value.")
        bo_fit = "0*x+0*y+0*z"

    bo_fit = bo_fit.replace("\n", " ")
    sign_text = "[" + ",".join(str(value) for value in sign) + "]"
    destination.write_text(
        f"""job:
  codespec:
    image: {config.RPK_DOCKER_IMAGE}
    buffers:
      inputs:
        - input
      outputs:
        - output
    args:
      - python3
      - {config.RPK_RECONSTRUCTION_SCRIPT}
      - -i
      - $(INPUT_PIPE)
      - -o
      - $(OUTPUT_PIPE)
      - -r
      - '{recon_type}'
      - -s
      - "{sign_text}"
      - -BoFit
      - >
        {bo_fit}
    resources:
      requests:
        cpu: 1
      gpu: 1
""",
        encoding="utf-8",
    )
    print(f"RPK WSL | YAML generated: {destination}")
    return destination


def reconTygerRARE(
    rawData_path: str,
    recon_type: str,
    boFit_path: str,
    sign: list[int],
    output_field: str,
    input_field: str | None,
    *,
    settings: WslSettings | None = None,
):
    """Run RARE PK reconstruction through the Tyger CLI installed in WSL."""
    settings = settings or WslSettings.from_environment()
    raw_path = Path(rawData_path).expanduser().resolve()
    if not raw_path.is_file():
        raise FileNotFoundError(raw_path)

    yaml_path = _write_yaml(
        recon_type,
        boFit_path,
        sign,
        _yaml_path(raw_path),
    )

    print("RPK WSL | step 1/3: MAT -> MRD in Windows memory...")
    input_buffer = io.BytesIO()
    matToMRD(
        input=str(raw_path),
        output_file=input_buffer,
        input_field=input_field or "",
    )
    input_bytes = input_buffer.getvalue()
    if not input_bytes:
        raise RuntimeError("RPK MAT -> MRD conversion returned an empty stream.")

    base_command = _wsl_base_command(settings)
    wsl_yaml = _windows_to_wsl_path(yaml_path, base_command)
    if not settings.tyger_executable:
        raise ValueError("The WSL Tyger executable cannot be empty.")
    command = [
        *base_command,
        "--exec",
        settings.tyger_executable,
        "run",
        "exec",
        "-f",
        wsl_yaml,
    ]

    print(f"RPK WSL | step 2/3: executing Tyger with YAML: {wsl_yaml}")
    started = time.time()
    completed = subprocess.run(
        command,
        input=input_bytes,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        creationflags=_creation_flags(),
    )
    if completed.stderr:
        sys.stderr.write(_decode_output(completed.stderr))
        sys.stderr.flush()
    if completed.returncode != 0:
        error = _decode_output(completed.stderr).strip()
        raise RuntimeError(
            f"RPK WSL Tyger execution failed with returncode={completed.returncode}"
            + (f": {error}" if error else "")
        )
    if not completed.stdout:
        raise RuntimeError("RPK WSL Tyger execution returned empty stdout.")
    print(f"RPK WSL | Tyger exec time: {time.time() - started:.2f} s")

    print(f"RPK WSL | step 3/3: MRD -> MAT ({raw_path})...")
    image = export(io.BytesIO(completed.stdout), str(raw_path), output_field)
    print(f"RPK WSL | {output_field!r} saved in {raw_path}")
    return image


__all__ = ["reconTygerRARE"]
