"""Small, dependency-free spatial-structure metrics for 2-D residuals."""

from __future__ import annotations

import numpy as np


def _validated_inputs(
    residual: np.ndarray,
    mask: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(residual, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError(f"Expected a 2-D residual, got shape {values.shape}.")
    if min(values.shape) < 2:
        raise ValueError("Residual dimensions must contain at least two pixels.")
    if not np.isfinite(values).all():
        raise ValueError("Residual contains non-finite values.")
    if mask is None:
        selected = np.ones(values.shape, dtype=bool)
    else:
        selected = np.asarray(mask, dtype=bool)
        if selected.shape != values.shape:
            raise ValueError(
                f"Mask shape {selected.shape} does not match residual shape {values.shape}."
            )
    if np.count_nonzero(selected) < 2:
        raise ValueError("Residual mask must contain at least two pixels.")
    return values, selected


def _neighbour_pairs(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    horizontal = mask[:, :-1] & mask[:, 1:]
    vertical = mask[:-1, :] & mask[1:, :]
    if np.count_nonzero(horizontal) + np.count_nonzero(vertical) == 0:
        raise ValueError("Residual mask contains no connected four-neighbour pixels.")
    return horizontal, vertical


def morans_i(residual: np.ndarray, mask: np.ndarray | None = None) -> float:
    """Global Moran's I with equal four-neighbour (rook) weights.

    Values near zero indicate little global spatial autocorrelation. Positive
    values indicate clustered residual structure; negative values indicate an
    alternating/checkerboard tendency.
    """
    values, selected = _validated_inputs(residual, mask)
    centered = values - values[selected].mean()
    denominator = float(np.sum(centered[selected] ** 2))
    if denominator <= np.finfo(float).eps:
        return float("nan")

    horizontal, vertical = _neighbour_pairs(selected)
    edge_count = int(np.count_nonzero(horizontal) + np.count_nonzero(vertical))
    pair_products = float(
        np.sum((centered[:, :-1] * centered[:, 1:])[horizontal])
        + np.sum((centered[:-1, :] * centered[1:, :])[vertical])
    )
    # Each undirected edge contributes twice to W and to the numerator.
    return float((np.count_nonzero(selected) / edge_count) * (pair_products / denominator))


def gearys_c(residual: np.ndarray, mask: np.ndarray | None = None) -> float:
    """Geary's C with equal four-neighbour (rook) weights.

    A value near one indicates locally unstructured noise. Values below one
    indicate positive local autocorrelation; values above one indicate strong
    local alternation.
    """
    values, selected = _validated_inputs(residual, mask)
    centered = values - values[selected].mean()
    denominator = float(np.sum(centered[selected] ** 2))
    if denominator <= np.finfo(float).eps:
        return float("nan")

    horizontal, vertical = _neighbour_pairs(selected)
    edge_count = int(np.count_nonzero(horizontal) + np.count_nonzero(vertical))
    squared_differences = float(
        np.sum(((values[:, :-1] - values[:, 1:]) ** 2)[horizontal])
        + np.sum(((values[:-1, :] - values[1:, :]) ** 2)[vertical])
    )
    selected_count = int(np.count_nonzero(selected))
    return float(((selected_count - 1) / (2 * edge_count)) * (squared_differences / denominator))


def residual_structure_metrics(
    residual: np.ndarray,
    mask: np.ndarray | None = None,
) -> dict[str, float]:
    """Return the two complementary residual-structure indicators."""
    return {
        "morans_i": morans_i(residual, mask=mask),
        "gearys_c": gearys_c(residual, mask=mask),
    }


def residual_volume_structure_metrics(
    residual: np.ndarray,
    mask: np.ndarray | None = None,
) -> dict[str, float]:
    """Return global Moran/Geary metrics for a 3-D six-neighbour volume.

    The accumulation is performed slice by slice so the calculation does not
    allocate several additional arrays with the size of the complete volume.
    """
    values = np.asarray(residual, dtype=np.float64)
    if values.ndim != 3:
        raise ValueError(f"Expected a 3-D residual, got shape {values.shape}.")
    if min(values.shape) < 2:
        raise ValueError("Residual dimensions must contain at least two voxels.")
    if not np.isfinite(values).all():
        raise ValueError("Residual contains non-finite values.")
    if mask is None:
        selected = np.ones(values.shape, dtype=bool)
    else:
        selected = np.asarray(mask, dtype=bool)
        if selected.shape != values.shape:
            raise ValueError(
                f"Mask shape {selected.shape} does not match residual shape "
                f"{values.shape}."
            )

    selected_count = int(np.count_nonzero(selected))
    if selected_count < 2:
        raise ValueError("Residual mask must contain at least two voxels.")

    selected_sum = 0.0
    for slice_index in range(values.shape[0]):
        slice_mask = selected[slice_index]
        selected_sum += float(np.sum(values[slice_index][slice_mask]))
    mean = selected_sum / selected_count

    denominator = 0.0
    pair_products = 0.0
    squared_differences = 0.0
    edge_count = 0
    previous_values: np.ndarray | None = None
    previous_centered: np.ndarray | None = None
    previous_mask: np.ndarray | None = None

    for slice_index in range(values.shape[0]):
        slice_values = values[slice_index]
        slice_mask = selected[slice_index]
        centered = slice_values - mean
        denominator += float(np.sum(centered[slice_mask] ** 2))

        horizontal = slice_mask[:, :-1] & slice_mask[:, 1:]
        vertical = slice_mask[:-1, :] & slice_mask[1:, :]
        edge_count += int(np.count_nonzero(horizontal) + np.count_nonzero(vertical))
        pair_products += float(
            np.sum((centered[:, :-1] * centered[:, 1:])[horizontal])
            + np.sum((centered[:-1, :] * centered[1:, :])[vertical])
        )
        squared_differences += float(
            np.sum(((slice_values[:, :-1] - slice_values[:, 1:]) ** 2)[horizontal])
            + np.sum(((slice_values[:-1, :] - slice_values[1:, :]) ** 2)[vertical])
        )

        if previous_mask is not None:
            through_plane = previous_mask & slice_mask
            edge_count += int(np.count_nonzero(through_plane))
            pair_products += float(
                np.sum((previous_centered * centered)[through_plane])
            )
            squared_differences += float(
                np.sum(((previous_values - slice_values) ** 2)[through_plane])
            )

        previous_values = slice_values
        previous_centered = centered
        previous_mask = slice_mask

    if edge_count == 0:
        raise ValueError("Residual mask contains no connected six-neighbour voxels.")
    if denominator <= np.finfo(float).eps:
        return {"morans_i": float("nan"), "gearys_c": float("nan")}
    return {
        "morans_i": float(
            (selected_count / edge_count) * (pair_products / denominator)
        ),
        "gearys_c": float(
            ((selected_count - 1) / (2 * edge_count))
            * (squared_differences / denominator)
        ),
    }


def residual_complex_volume_structure_metrics(
    residual: np.ndarray,
) -> dict[str, float]:
    """Return global six-neighbour metrics for a complete complex 3-D volume.

    Moran's numerator uses the real part of the Hermitian neighbour product;
    Geary's numerator uses squared complex differences. Both therefore retain
    information from the real and imaginary channels while returning real
    scalar indicators.
    """
    values = np.asarray(residual, dtype=np.complex128)
    if values.ndim != 3:
        raise ValueError(f"Expected a 3-D residual, got shape {values.shape}.")
    if min(values.shape) < 2:
        raise ValueError("Residual dimensions must contain at least two voxels.")
    if not np.isfinite(values).all():
        raise ValueError("Residual contains non-finite values.")

    voxel_count = int(values.size)
    mean = np.sum(values, dtype=np.complex128) / voxel_count
    denominator = 0.0
    pair_products = 0.0
    squared_differences = 0.0
    edge_count = 0
    previous_values: np.ndarray | None = None
    previous_centered: np.ndarray | None = None

    for slice_index in range(values.shape[0]):
        slice_values = values[slice_index]
        centered = slice_values - mean
        denominator += float(np.sum(np.abs(centered) ** 2))

        pair_products += float(
            np.sum(np.real(np.conj(centered[:, :-1]) * centered[:, 1:]))
            + np.sum(np.real(np.conj(centered[:-1, :]) * centered[1:, :]))
        )
        squared_differences += float(
            np.sum(np.abs(slice_values[:, :-1] - slice_values[:, 1:]) ** 2)
            + np.sum(np.abs(slice_values[:-1, :] - slice_values[1:, :]) ** 2)
        )
        edge_count += int(
            slice_values.shape[0] * (slice_values.shape[1] - 1)
            + (slice_values.shape[0] - 1) * slice_values.shape[1]
        )

        if previous_values is not None and previous_centered is not None:
            pair_products += float(
                np.sum(np.real(np.conj(previous_centered) * centered))
            )
            squared_differences += float(
                np.sum(np.abs(previous_values - slice_values) ** 2)
            )
            edge_count += int(slice_values.size)

        previous_values = slice_values
        previous_centered = centered

    if denominator <= np.finfo(float).eps:
        return {"morans_i": float("nan"), "gearys_c": float("nan")}
    return {
        "morans_i": float(
            (voxel_count / edge_count) * (pair_products / denominator)
        ),
        "gearys_c": float(
            ((voxel_count - 1) / (2 * edge_count))
            * (squared_differences / denominator)
        ),
    }


def joseba_residual_moran_metrics(
    residual: np.ndarray,
) -> dict[str, float | int | None]:
    """Reproduce el Moran por slices de Joseba_SNRAware sobre ``abs(R)``.

    Cada slice usa vecinos rook 2-D, sin máscara ni conexiones entre slices.
    La media solo se define cuando todos los slices tienen un score válido; la
    desviación estándar es la muestral (``ddof=1``), como en el checker de
    Joseba.
    """
    values = np.asarray(residual)
    if values.ndim != 3:
        raise ValueError(f"Expected a 3-D residual, got shape {values.shape}.")
    if not np.isfinite(values).all():
        raise ValueError("Residual contains non-finite values.")

    scores: list[float] = []
    for residual_slice in values:
        magnitude = np.abs(residual_slice).astype(np.float64, copy=False)
        height, width = magnitude.shape
        centered = magnitude - magnitude.mean()
        denominator = float(np.sum(centered * centered))
        edge_count = height * (width - 1) + (height - 1) * width
        if denominator and edge_count:
            score = float(
                magnitude.size
                / edge_count
                * (
                    np.sum(centered[:, :-1] * centered[:, 1:])
                    + np.sum(centered[:-1, :] * centered[1:, :])
                )
                / denominator
            )
            scores.append(score)

    slice_count = int(values.shape[0])
    all_valid = len(scores) == slice_count
    return {
        "joseba_moran_mean": float(np.mean(scores)) if all_valid else None,
        "joseba_moran_sample_sd": (
            float(np.std(scores, ddof=1))
            if all_valid and slice_count > 1
            else None
        ),
        "joseba_moran_valid_slices": len(scores),
        "joseba_moran_slices": slice_count,
    }


__all__ = [
    "gearys_c",
    "joseba_residual_moran_metrics",
    "morans_i",
    "residual_structure_metrics",
    "residual_complex_volume_structure_metrics",
    "residual_volume_structure_metrics",
]
