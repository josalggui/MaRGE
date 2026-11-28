"""Reusable Python runner for the two-stage Tyger SNRAware pipeline."""

from __future__ import annotations

import json
import hashlib
import shlex
import shutil
import subprocess
import sys
from pathlib import Path


def _sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def mrd_artifact_directory(mat_path: str | Path) -> Path:
    """Return/create the MRD artifact directory associated with a MAT file."""
    mat_path = Path(mat_path).expanduser().resolve()
    if mat_path.parent.name.casefold() == "mat":
        directory = mat_path.parent.with_name("mrd")
    else:
        # Keep ad-hoc/legacy MAT files usable without placing artifacts beside
        # the MAT itself.
        directory = mat_path.parent / "mrd"
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def tyger_output_is_current(
    input_mrd: str | Path,
    output_mrd: str | Path,
    noise_yml: str | Path | None = None,
    denoising_yml: str | Path | None = None,
) -> bool:
    """Return whether an output was generated from this exact input MRD."""
    input_mrd = Path(input_mrd).resolve()
    output_mrd = Path(output_mrd).resolve()
    provenance_path = output_mrd.with_suffix(".tyger.json")
    if not output_mrd.is_file() or not provenance_path.is_file():
        return False
    try:
        provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    current = (
        provenance.get("input_sha256") == _sha256(input_mrd)
        and provenance.get("output_sha256") == _sha256(output_mrd)
    )
    if noise_yml is not None:
        current = current and provenance.get("noise_yml_sha256") == _sha256(noise_yml)
    if denoising_yml is not None:
        current = current and provenance.get("denoising_yml_sha256") == _sha256(
            denoising_yml
        )
    return current


def _tyger_command(*arguments: str) -> list[str]:
    """Use native Tyger or the real Git Bash shell while preserving streams."""
    if shutil.which("tyger"):
        return ["tyger", *arguments]
    bash = Path(r"C:\Program Files\Git\bin\bash.exe")
    if bash.is_file():
        return [str(bash), "-lc", shlex.join(["tyger", *arguments])]
    raise FileNotFoundError(
        "Tyger is not on PATH and Git Bash was not found at " f"{bash}."
    )


def _run_text(command: list[str]) -> str:
    print("+", subprocess.list2cmdline(command))
    completed = subprocess.run(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )
    if completed.stderr:
        print(completed.stderr, file=sys.stderr, end="")
    if completed.returncode != 0:
        raise RuntimeError(
            f"Command failed with return code {completed.returncode}: "
            f"{subprocess.list2cmdline(command)}"
        )
    output = completed.stdout.strip()
    if not output:
        raise RuntimeError(f"Command returned empty stdout: {command!r}")
    return output


def _resource_id(output: str) -> str:
    lines = [line.strip() for line in output.splitlines() if line.strip()]
    if not lines:
        raise RuntimeError("Tyger did not return a resource identifier.")
    return lines[-1]


def run_tyger_pipeline(
    input_mrd: str | Path,
    output_mrd: str | Path,
    noise_yml: str | Path,
    denoising_yml: str | Path,
) -> dict[str, str]:
    """Calculate fresh covariance and run SNRAware on the same input MRD."""
    input_mrd = Path(input_mrd).resolve()
    output_mrd = Path(output_mrd).resolve()
    noise_yml = Path(noise_yml).resolve()
    denoising_yml = Path(denoising_yml).resolve()
    for path in (input_mrd, noise_yml, denoising_yml):
        if not path.is_file():
            raise FileNotFoundError(path)

    input_id = _resource_id(_run_text(_tyger_command("buffer", "create")))
    print(f"Uploading {input_mrd} to Tyger buffer {input_id}...")
    with input_mrd.open("rb") as source:
        uploaded = subprocess.run(
            _tyger_command("buffer", "write", input_id),
            stdin=source,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
    if uploaded.stderr:
        print(uploaded.stderr.decode(errors="replace"), file=sys.stderr, end="")
    if uploaded.returncode != 0:
        raise RuntimeError("Writing the input Tyger buffer failed.")

    covariance_id = _resource_id(_run_text(_tyger_command("buffer", "create")))
    noise_run_id = _resource_id(
        _run_text(
            _tyger_command(
                "run", "create", "-f", noise_yml.as_posix(),
                "--buffer", f"noisecovariance={covariance_id}",
                "--buffer", f"input={input_id}",
            )
        )
    )

    recon_id = _resource_id(
        _run_text(
            _tyger_command(
                "buffer", "create", "--tag", "scan_type=3D", "--tag", "recon=ai"
            )
        )
    )
    reconstruction_run_id = _resource_id(
        _run_text(
            _tyger_command(
                "run", "create", "-f", denoising_yml.as_posix(),
                "--buffer", f"noisecovariance={covariance_id}",
                "--buffer", f"input={input_id}",
                "--buffer", f"recon={recon_id}",
            )
        )
    )

    output_mrd.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_mrd.with_suffix(output_mrd.suffix + ".partial")
    if temporary.exists():
        raise FileExistsError(f"Incomplete previous output exists: {temporary}")
    try:
        with temporary.open("wb") as destination:
            downloaded = subprocess.run(
                _tyger_command("buffer", "read", recon_id),
                stdout=destination,
                stderr=subprocess.PIPE,
                check=False,
            )
        if downloaded.stderr:
            print(downloaded.stderr.decode(errors="replace"), file=sys.stderr, end="")
        if downloaded.returncode != 0:
            raise RuntimeError("Reading the output Tyger buffer failed.")
        temporary.replace(output_mrd)
    except Exception:
        if temporary.exists():
            temporary.unlink()
        raise

    provenance = {
        "input_mrd": str(input_mrd),
        "input_sha256": _sha256(input_mrd),
        "output_mrd": str(output_mrd),
        "output_sha256": _sha256(output_mrd),
        "input_buffer": input_id,
        "covariance_buffer": covariance_id,
        "noise_run": noise_run_id,
        "reconstruction_buffer": recon_id,
        "reconstruction_run": reconstruction_run_id,
        "noise_yml": str(noise_yml),
        "noise_yml_sha256": _sha256(noise_yml),
        "denoising_yml": str(denoising_yml),
        "denoising_yml_sha256": _sha256(denoising_yml),
    }
    output_mrd.with_suffix(".tyger.json").write_text(
        json.dumps(provenance, indent=2), encoding="utf-8"
    )
    return provenance


__all__ = [
    "mrd_artifact_directory",
    "run_tyger_pipeline",
    "tyger_output_is_current",
]
