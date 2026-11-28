"""Image reconstruction helpers shared by the WSL diagnostic launchers."""

from pathlib import Path

import numpy as np
from scipy.io import loadmat

from .noise_profile import correct


def load_kspace(raw_path: str | Path) -> np.ndarray:
    """Load single-echo RARE k-space as (slice, phase, readout)."""
    raw_path = Path(raw_path)
    mat = loadmat(raw_path)
    n_points = np.asarray(mat["nPoints"]).squeeze().astype(int)
    if n_points.size != 3:
        raise ValueError(f"Expected three nPoints values, got {n_points!r}")

    sampled = np.asarray(mat["sampledCartesian"])
    expected_samples = int(np.prod(n_points))
    if sampled.ndim != 2 or sampled.shape[1] < 4:
        raise ValueError("sampledCartesian must be a 2-D array with a signal column.")
    if sampled.shape[0] != expected_samples:
        raise ValueError(
            f"sampledCartesian has {sampled.shape[0]} samples; "
            f"expected {expected_samples} from nPoints."
        )

    shape = tuple(n_points[[2, 1, 0]])
    return sampled[:, 3].reshape(shape).astype(np.complex64, copy=False)


def apply_q_correction(kspace: np.ndarray, q_relative: np.ndarray) -> np.ndarray:
    """Apply the phase-preserving Q divisor to every k-space readout."""
    q_relative = np.asarray(q_relative, dtype=float)
    if kspace.shape[-1] != q_relative.size:
        raise ValueError(
            f"Q profile length {q_relative.size} does not match "
            f"readout length {kspace.shape[-1]}."
        )

    corrected = np.empty_like(kspace, dtype=np.complex64)
    for slice_index in range(kspace.shape[0]):
        for phase_index in range(kspace.shape[1]):
            corrected[slice_index, phase_index, :] = correct(
                kspace[slice_index, phase_index, :][None, :], q_relative
            )[0]
    return corrected


def reconstruct_magnitude(kspace: np.ndarray) -> np.ndarray:
    """Return a centered orthonormal 3-D magnitude reconstruction."""
    image = np.fft.fftshift(
        np.fft.ifftn(np.fft.ifftshift(kspace), norm="ortho")
    )
    return np.abs(image)


def normalize_magnitude(
    image: np.ndarray,
    *,
    percentile: float = 99.5,
    mask: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    """Normalize a magnitude volume using a robust scale inside one mask."""
    array = np.asarray(image)
    values = (
        np.abs(array).astype(np.float64, copy=False)
        if np.iscomplexobj(array)
        else array.astype(np.float64, copy=False)
    )
    if not 0 < percentile <= 100:
        raise ValueError(f"percentile must be in (0, 100], got {percentile!r}.")
    if not np.isfinite(values).all():
        raise ValueError("Image contains non-finite values.")

    if mask is None:
        selected = np.abs(values).ravel()
    else:
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != values.shape:
            raise ValueError(
                f"Mask shape {mask.shape} does not match image shape {values.shape}."
            )
        if not np.any(mask):
            raise ValueError("Mask does not contain any selected voxels.")
        selected = np.abs(values[mask])

    scale = float(np.percentile(selected, percentile))
    if scale <= np.finfo(float).eps:
        raise ValueError("Image intensity scale is zero; normalization is undefined.")
    return values / scale, scale


def denoised_signal_mask(
    denoised: np.ndarray,
    *,
    threshold_fraction: float = 0.05,
    reference_percentile: float = 99.5,
) -> tuple[np.ndarray, float]:
    """Build a signal mask from a robust fraction of the denoised magnitude."""
    values = np.abs(np.asarray(denoised)).astype(np.float64, copy=False)
    if not 0 < threshold_fraction < 1:
        raise ValueError(
            f"threshold_fraction must be in (0, 1), got {threshold_fraction!r}."
        )
    if not 0 < reference_percentile <= 100:
        raise ValueError(
            f"reference_percentile must be in (0, 100], got {reference_percentile!r}."
        )
    if not np.isfinite(values).all():
        raise ValueError("Denoised image contains non-finite values.")

    reference = float(np.percentile(values, reference_percentile))
    threshold = threshold_fraction * reference
    if threshold <= np.finfo(float).eps:
        raise ValueError("Denoised image has no usable signal for masking.")
    mask = values >= threshold
    if np.count_nonzero(mask) < 2:
        raise ValueError("Denoised signal mask contains fewer than two voxels.")
    return mask, threshold


__all__ = [
    "apply_q_correction",
    "denoised_signal_mask",
    "load_kspace",
    "normalize_magnitude",
    "reconstruct_magnitude",
]

