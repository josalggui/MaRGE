"""Command-line entry point for the isolated Ubuntu local workflow."""

from __future__ import annotations

import argparse

from .denoising import denoisingTyger
from .double_denoising import denoisingTyger_double
from .config import SNRAWARE_SIGMA_FACTOR
from .models import MODELS


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Denoise a RARE MAT acquisition through Tyger from Ubuntu."
    )
    parser.add_argument("input", help="Path to the input .mat acquisition")
    parser.add_argument(
        "--echo", choices=("single", "odd", "even", "all"), default="single"
    )
    parser.add_argument("--model", choices=MODELS, default="large")
    parser.add_argument("--output-field", default="image3D_den")
    parser.add_argument("--output-k-field", default="kSpace3D_den")
    parser.add_argument(
        "--noise-scale",
        type=float,
        default=None,
        help="Single-echo factor on the real noise sigma (default: config.SNRAWARE_SIGMA_FACTOR); "
             "the legacy double-echo path does not use it.",
    )
    parser.add_argument("--exclude-noise", type=int, action="append", default=[])
    parser.add_argument("--no-q-correction", action="store_true")
    return parser


def main() -> None:
    args = _parser().parse_args()
    if args.echo == "single":
        denoisingTyger(
            args.input,
            args.output_field,
            args.output_k_field,
            noise_scale=SNRAWARE_SIGMA_FACTOR if args.noise_scale is None else args.noise_scale,
            exclude_noise=tuple(args.exclude_noise),
            model=args.model,
            q_correction=not args.no_q_correction,
        )
        return

    if args.noise_scale is not None:
        raise ValueError(
            "The preserved double-echo local converter does not support --noise-scale."
        )
    if args.exclude_noise:
        raise ValueError(
            "The preserved double-echo local path does not support --exclude-noise."
        )
    denoisingTyger_double(
        args.input,
        args.output_field,
        args.output_k_field,
        args.echo,
        model=args.model,
        q_correction=not args.no_q_correction,
    )


if __name__ == "__main__":
    main()
