"""Tyger local denoising pipeline for single-echo RARE acquisitions."""

import io
import os
import sys
import time
import subprocess
import scipy.io as sio

from .mat_to_mrd import matToMRD
from .mrd_to_mat import export
from .q_preprocessing import prepare_q_profile
from .models import model_yml
from .config import SNRAWARE_SIGMA_FACTOR

# Ruta fija al YML de Tyger, en el mismo directorio que este archivo
# SI SE MODIFICA EL MÉTODO DE CREACIÓN DE YML HAY QUE CAMBIAR ESTAS LINEAS
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_DEFAULT_YML = os.path.join(_THIS_DIR, "tyger_local_denoising.yml")


def denoisingTyger(rawData_path: str,
                   output_field: str,
                   output_field_k: str,
                   noise_scale: float = SNRAWARE_SIGMA_FACTOR,
                   exclude_noise: tuple[int, ...] = (),
                   model: str = "large",
                   q_correction: bool = True):
    """
    Run the Tyger local denoising pipeline on a RARE acquisition.

    Converts the input .mat file to MRD in memory, submits the job to Tyger
    using the preconfigured local denoising YAML, and writes the denoised image
    and k-space back into the .mat file.

    Args:
        rawData_path (str): Path to the .mat file containing the raw k-space data.
        output_field (str): .mat field name where the denoised image will be stored.
        output_field_k (str): .mat field name where the denoised k-space will be stored.
        noise_scale (float, optional): factor on the real image-noise sigma given to the model
            (after Q correction, 329m-like k-space filter and sqrt(pF)). Defaults to
            config.SNRAWARE_SIGMA_FACTOR.

    Returns:
        np.ndarray: Denoised image array with shape (sl, ph, rd).

    Raises:
        FileNotFoundError: If rawData_path or the Tyger YML file do not exist.
        RuntimeError: If tyger run exec fails or returns empty output.
    """
    # ------------------------------------------------------------------
    # 0. Cheking preconditions
    # ------------------------------------------------------------------
    if not os.path.exists(rawData_path):
        raise FileNotFoundError(f"rawData_path does not exist: {rawData_path}")

    denoising_yml = model_yml(model)

    # ------------------------------------------------------------------
    # 1. MAT -> MRD 
    # ------------------------------------------------------------------
    q_relative = None
    if q_correction:
        print("Tyger denoising | step 1/4: fitting/reusing TEP Q profile...")
        q_relative, profile_path = prepare_q_profile(
            rawData_path, exclude_noise=exclude_noise
        )
        print(f"Tyger denoising | Q profile: {profile_path}")
    else:
        print("Tyger denoising | step 1/4: Q correction disabled.")

    print("Tyger denoising | step 2/4: corrected MAT -> local MRD (en memoria)...")
    mrd_buffer = io.BytesIO()
    matToMRD(
        input=rawData_path,
        output_file=mrd_buffer,
        noise_scale=noise_scale,
        readout_divisor=q_relative,
    )
    mrd_buffer.seek(0)
    in_bytes = mrd_buffer.getvalue()

    # ------------------------------------------------------------------
    # 2. Tyger run exec  (MRD bytes -> remote GPU -> MRD bytes)
    # ------------------------------------------------------------------
    print(f"Tyger denoising | step 3/4: model={model}, tyger run exec -f {denoising_yml} ...")
    start = time.time()

    p = subprocess.run(
        ["tyger", "run", "exec", "-f", str(denoising_yml)],
        input=in_bytes,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    if p.stderr:
        sys.stderr.write(p.stderr.decode("utf-8", errors="replace"))
        sys.stderr.flush()

    dt = time.time() - start
    print(f"Tyger denoising | Tyger exec time: {dt:.2f} s")

    if p.returncode != 0:
        raise RuntimeError(f"tyger run exec failed with returncode={p.returncode}")

    out_bytes = p.stdout
    if not out_bytes:
        raise RuntimeError("tyger run exec returned empty stdout")

    # ------------------------------------------------------------------
    # 3. MRD -> MAT original  
    # ------------------------------------------------------------------
    print(f"Tyger denoising | step 4/4: MRD -> MAT ({rawData_path})...")
    out_buf = io.BytesIO(out_bytes)
    out_buf.seek(0)

    export(
        mrd_input=out_buf,
        mat_in_path=rawData_path,
        mat_out_path=rawData_path, 
        out_field=output_field,
        out_field_k=output_field_k if output_field_k else None,
    )

    print(f"Tyger denoising | '{output_field}' and '{output_field_k}' saved at {rawData_path}")

    mat_out = sio.loadmat(rawData_path)
    return mat_out[output_field]

