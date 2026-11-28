"""SNRAware model definitions owned by the Ubuntu local workflow."""

from pathlib import Path


MODELS = ("small", "medium", "large")
MODEL_PARAMETER_COUNTS = {
    "small": "27.7 M",
    "medium": "55.1 M",
    "large": "109 M",
}


def validate_model(model: str) -> str:
    normalized = str(model).strip().lower()
    if normalized not in MODELS:
        raise ValueError(
            f"SNRAware model {model!r} is not available for Local. "
            f"Choose one of: {', '.join(MODELS)}."
        )
    return normalized


def model_yml(model: str) -> Path:
    model = validate_model(model)
    path = Path(__file__).resolve().parent / "configs" / f"denoising_{model}.yml"
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


__all__ = ["MODELS", "MODEL_PARAMETER_COUNTS", "model_yml", "validate_model"]
