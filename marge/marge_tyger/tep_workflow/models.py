"""Model definitions owned exclusively by the isolated TEP workflow."""


MODELS = ("329m",)
MODEL_PARAMETER_COUNTS = {"329m": "329 M"}


def validate_model(model: str, backend: str = "TEP") -> str:
    """Normalize and validate the model supported by TEP."""
    normalized = str(model).strip().lower()
    if normalized not in MODELS:
        raise ValueError(
            f"SNRAware model {model!r} is not available for {backend}. "
            f"Choose one of: {', '.join(MODELS)}."
        )
    return normalized


__all__ = ["MODELS", "MODEL_PARAMETER_COUNTS", "validate_model"]
